"""Validate the CW-on-CW (known-attack) Stage 1 result from saved features.

For every detector trained and tuned on CW, run six checks without
regenerating attacks or explanations:

  V1 refit      Refit the CW-trained and PGD-trained detectors from saved
                features and compare test CW AUC with the saved tables.
  V2 bootstrap  Paired bootstrap (test and calibration sources resampled) of
                CW-trained minus PGD-trained CW AUC and TPR at 5% FPR.
  V3 null       Train-label permutation null for the CW-trained detector.
  V4 matched    Both arms trained on the SAME sources (successful for PGD and
                CW), full pool plus 10 random 80% subsamples.
  V5 splits     Source-grouped 5-fold CV, repeated 5 times, over all
                train/dev/test sources (C fixed at the selected value).
  V6 leakage +  Source partitions disjoint; CW test images paired with clean
     size       test images; detector score vs CW L2 perturbation size.

Usage (repository root, project environment):
    python -m experiments.validate_cw_on_cw --output results/cw_on_cw_validation
"""

import argparse
import csv
import json
import time
import warnings
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr

from analysis.bootstrap import fast_auc, paired_bootstrap
from analysis.calibration import calibrate_threshold
from detectors.logistic import GradCAMLogisticDetector
from experiments.resnet_representation import Corpus, RepresentationBank
from experiments.slice_belief import SliceBeliefStudy
from experiments.slice_belief_analysis import FeatureBank

ALPHA = 0.05
IN_CFG = "configs/experiments/slice_belief_imagenette_fixed1000.yaml"
C32_CFG = "configs/experiments/slice_belief_cifar10_native32_fixed1000.yaml"
EXPLANATION_METHODS = ("gradcam", "slice", "belief", "slice_signed", "belief_signed", "confidence")
LABELS = {"gradcam": "Grad-CAM", "slice": "SLICE", "belief": "BELIEF", "slice_signed": "SLICE signed",
          "belief_signed": "BELIEF signed", "confidence": "Confidence baseline",
          "resnet_pool": "ResNet pooled", "dinov2_observer": "DINOv2"}
# (dataset, config, method, feature source, saved CW-trained table, saved PGD-trained table)
SETUPS = [("Imagenette", IN_CFG, m, "explanations",
           "results/slice_belief_fixed1000_cw_train/stage1_detection.csv",
           "results/slice_belief_fixed1000/tables/stage1_detection.csv") for m in EXPLANATION_METHODS]
SETUPS += [
    ("Imagenette", IN_CFG, "resnet_pool", "results/resnet_representation_fixed1000_cw_train/features",
     "results/resnet_representation_fixed1000_cw_train/stage1_detection.csv",
     "results/resnet_representation_fixed1000_complete/stage1_detection.csv"),
    ("Imagenette", IN_CFG, "dinov2_observer", "results/dinov2_observer_fixed1000/features",
     "results/dinov2_observer_fixed1000_cw_train/stage1_detection.csv",
     "results/dinov2_observer_fixed1000/stage1_detection.csv"),
    ("CIFAR-10", C32_CFG, "resnet_pool", "results/resnet_representation_cifar10_native32/features",
     "results/resnet_representation_cifar10_native32_cw_train/stage1_detection.csv",
     "results/resnet_representation_cifar10_native32/stage1_detection.csv"),
    ("CIFAR-10", C32_CFG, "dinov2_observer", "results/dinov2_observer_cifar10_native32/features",
     "results/dinov2_observer_cifar10_native32_cw_train/stage1_detection.csv",
     "results/dinov2_observer_cifar10_native32/stage1_detection.csv"),
]


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def saved_cw_auc(path, method):
    """Saved test CW AUC for one method from a stage1_detection.csv (NaN if absent)."""
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["attack"] == "cw" and row["method"] == method:
                return float(row["auc"])
    return float("nan")


class Data:
    """Uniform (X, source ids, rows) access over explanation and representation banks."""

    def __init__(self, config, method, source):
        self.method = method
        self.config = config
        if source == "explanations":
            self.bank = FeatureBank(SliceBeliefStudy(config))
        else:
            self.bank = RepresentationBank(Corpus(config), source)
            if self.bank.method != method:
                raise ValueError(f"{source} holds {self.bank.method}, expected {method}")

    def get(self, partition, variant):
        X, ids, rows = self.bank.features(partition, variant, self.method)
        return np.asarray(X, dtype=np.float64), np.asarray(ids).astype(str), rows


def keep(X, ids, sources):
    mask = np.isin(ids, sorted(sources))
    return X[mask], ids[mask]


def fit(neg, pos, C, config):
    X = np.vstack([neg, pos])
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    return GradCAMLogisticDetector(seed=config["seed"], max_iter=config["detector"]["max_iter"], C=C).fit(X, y)


def select(neg, pos, dev_neg, dev_pos, config):
    """Same rule as Stage 1: first C on the grid with the highest development AUC."""
    best = None
    for C in config["detector"]["C_grid"]:
        model = fit(neg, pos, C, config)
        auc = fast_auc(model.score_samples(dev_neg), model.score_samples(dev_pos))
        if best is None or auc > best[2]:
            best = (model, C, auc)
    return best


def validate(dataset, config, method, source, saved_cw_path, saved_pgd_path, args, out):
    started = time.perf_counter()
    data = Data(config, method, source)
    tr0, tr0_ids, _ = data.get("train", "clean")
    dv0, dv0_ids, _ = data.get("dev", "clean")
    cal, _, _ = data.get("cal", "clean")
    te0, te0_ids, _ = data.get("test", "clean")
    arms = {}
    for attack in ("pgd", "cw"):
        tr1, tr1_ids, _ = data.get("train", attack)
        dv1, dv1_ids, _ = data.get("dev", attack)
        arms[attack] = dict(tr=tr1, tr_ids=tr1_ids, dv=dv1, dv_ids=dv1_ids)
    te_cw, te_cw_ids, te_cw_rows = data.get("test", "cw")
    label = LABELS[method]
    base = {"dataset": dataset, "features": label, "method": method}

    # V1: refit both arms on the original splits
    fitted = {}
    for attack, arm in arms.items():
        model, C, dev_auc = select(tr0, arm["tr"], dv0, arm["dv"], config)
        cal_scores = model.score_samples(cal)
        threshold = calibrate_threshold(cal_scores, ALPHA)["threshold"]
        clean_scores, cw_scores = model.score_samples(te0), model.score_samples(te_cw)
        fitted[attack] = dict(model=model, C=C, dev_auc=dev_auc, cal=cal_scores, threshold=threshold,
                              clean=clean_scores, cw=cw_scores, auc=fast_auc(clean_scores, cw_scores),
                              tpr=float(np.mean(cw_scores > threshold)) if len(cw_scores) else float("nan"))
    cw, pgd = fitted["cw"], fitted["pgd"]
    summary = dict(base, n_train_clean=len(tr0), n_train_cw=len(arms["cw"]["tr"]), n_train_pgd=len(arms["pgd"]["tr"]),
                   n_test_clean=len(te0), n_test_cw=len(te_cw),
                   cw_trained_C=cw["C"], cw_trained_dev_auc=cw["dev_auc"],
                   pgd_trained_cw_auc=pgd["auc"], cw_trained_cw_auc=cw["auc"],
                   pgd_trained_cw_tpr5=pgd["tpr"], cw_trained_cw_tpr5=cw["tpr"],
                   saved_cw_trained_cw_auc=saved_cw_auc(saved_cw_path, method),
                   saved_pgd_trained_cw_auc=saved_cw_auc(saved_pgd_path, method))
    summary["refit_matches_saved_cw"] = abs(summary["saved_cw_trained_cw_auc"] - cw["auc"]) < 1e-6
    summary["refit_matches_saved_pgd"] = abs(summary["saved_pgd_trained_cw_auc"] - pgd["auc"]) < 1e-6

    # V2: paired bootstrap, CW-trained minus PGD-trained, on the same test CW images
    boot = paired_bootstrap(
        {"pgd_trained": {"clean": pgd["clean"], "positive": pgd["cw"], "calibration": pgd["cal"]},
         "cw_trained": {"clean": cw["clean"], "positive": cw["cw"], "calibration": cw["cal"]}},
        "pgd_trained", te0_ids, te_cw_ids, args.replicates, ALPHA, seed=config["seed"])["cw_trained"]
    summary.update(cw_trained_auc_ci_low=boot["auc"][0], cw_trained_auc_ci_high=boot["auc"][1],
                   auc_gain=boot["auc_diff"][0], auc_gain_ci_low=boot["auc_diff"][1], auc_gain_ci_high=boot["auc_diff"][2],
                   tpr5_gain=boot["tpr_diff"][0], tpr5_gain_ci_low=boot["tpr_diff"][1],
                   tpr5_gain_ci_high=boot["tpr_diff"][2])

    # V3: label-permutation null (C fixed at the selected value)
    rng = np.random.default_rng(config["seed"])
    X = np.vstack([tr0, arms["cw"]["tr"]])
    y = np.r_[np.zeros(len(tr0)), np.ones(len(arms["cw"]["tr"]))]
    null = []
    for _ in range(args.permutations):
        model = GradCAMLogisticDetector(seed=config["seed"], max_iter=config["detector"]["max_iter"],
                                        C=cw["C"]).fit(X, rng.permutation(y))
        null.append(fast_auc(model.score_samples(te0), model.score_samples(te_cw)))
    null = np.asarray(null)
    summary.update(null_auc_mean=float(null.mean()), null_auc_p95=float(np.percentile(null, 95)),
                   null_auc_max=float(null.max()),
                   null_p_value=float((1 + np.sum(null >= cw["auc"])) / (1 + len(null))))

    # V4: matched sources (both attacks successful), full pool + 80% subsamples
    common_tr = set(arms["pgd"]["tr_ids"]) & set(arms["cw"]["tr_ids"])
    common_dv = set(arms["pgd"]["dv_ids"]) & set(arms["cw"]["dv_ids"])
    matched_rows = []
    pool = np.array(sorted(common_tr))
    draws = [("all", pool)] + [(f"sub{s}", np.random.default_rng(1000 + s).choice(pool, int(0.8 * len(pool)), replace=False))
                               for s in range(args.subsamples)]
    dv0_m, _ = keep(dv0, dv0_ids, common_dv)
    for name, chosen in draws:
        chosen = set(chosen)
        neg, _ = keep(tr0, tr0_ids, chosen)
        aucs = {}
        for attack, arm in arms.items():
            pos, _ = keep(arm["tr"], arm["tr_ids"], chosen)
            dev_pos, _ = keep(arm["dv"], arm["dv_ids"], common_dv)
            model, C, _ = select(neg, pos, dv0_m, dev_pos, config)
            aucs[attack] = fast_auc(model.score_samples(te0), model.score_samples(te_cw))
        matched_rows.append(dict(base, draw=name, n_sources=len(chosen), pgd_trained_cw_auc=aucs["pgd"],
                                 cw_trained_cw_auc=aucs["cw"], gain=aucs["cw"] - aucs["pgd"]))
    subs = [r for r in matched_rows if r["draw"] != "all"]
    summary.update(matched_n=len(pool), matched_gain_all=matched_rows[0]["gain"],
                   matched_gain_sub_mean=float(np.mean([r["gain"] for r in subs])) if subs else float("nan"),
                   matched_gain_sub_sd=float(np.std([r["gain"] for r in subs], ddof=1)) if len(subs) > 1 else float("nan"),
                   matched_cw_better_share=float(np.mean([r["gain"] > 0 for r in subs])) if subs else float("nan"))

    # V5: source-grouped CV over every source with a CW variant (train + dev + test)
    clean_all = {**dict(zip(tr0_ids, tr0)), **dict(zip(dv0_ids, dv0)), **dict(zip(te0_ids, te0))}
    cw_all = {**dict(zip(arms["cw"]["tr_ids"], arms["cw"]["tr"])), **dict(zip(arms["cw"]["dv_ids"], arms["cw"]["dv"])),
              **dict(zip(te_cw_ids, te_cw))}
    sources = np.array(sorted(clean_all))
    cv_rows = []
    for repeat in range(args.cv_repeats):
        order = np.random.default_rng(config["seed"] + repeat).permutation(sources)
        for fold, held in enumerate(np.array_split(order, args.cv_folds)):
            held = set(held)
            train_src = [s for s in sources if s not in held]
            neg = np.stack([clean_all[s] for s in train_src])
            pos = np.stack([cw_all[s] for s in train_src if s in cw_all])
            model = fit(neg, pos, cw["C"], config)
            h_neg = np.stack([clean_all[s] for s in sorted(held)])
            h_pos = [cw_all[s] for s in sorted(held) if s in cw_all]
            if not h_pos:
                continue
            cv_rows.append(dict(base, repeat=repeat, fold=fold, n_test_clean=len(h_neg), n_test_cw=len(h_pos),
                                auc=fast_auc(model.score_samples(h_neg), model.score_samples(np.stack(h_pos)))))
    cv = np.array([r["auc"] for r in cv_rows])
    summary.update(cv_auc_mean=float(cv.mean()), cv_auc_sd=float(cv.std(ddof=1)),
                   cv_auc_min=float(cv.min()), cv_auc_max=float(cv.max()), cv_folds=len(cv))

    # V6: leakage and perturbation size
    partitions = {p: set(data.get(p, "clean")[1]) for p in ("train", "dev", "cal", "test")}
    names = list(partitions)
    summary["partitions_disjoint"] = all(not (partitions[a] & partitions[b])
                                         for i, a in enumerate(names) for b in names[i + 1:])
    summary["test_cw_paired_with_clean"] = set(te_cw_ids) <= partitions["test"]
    l2 = np.array([float(r["l2"]) for r in te_cw_rows])
    rho, rho_p = spearmanr(cw["cw"], l2)
    edges = np.quantile(l2, [1 / 3, 2 / 3])
    tercile = np.digitize(l2, edges)
    size_rows = []
    for t, name in enumerate(("smallest", "middle", "largest")):
        mask = tercile == t
        size_rows.append(dict(base, l2_tercile=name, n=int(mask.sum()), mean_l2=float(l2[mask].mean()),
                              cw_trained_tpr5=float(np.mean(cw["cw"][mask] > cw["threshold"]))))
    summary.update(score_vs_l2_spearman=float(rho), score_vs_l2_p=float(rho_p),
                   tpr5_smallest_l2=size_rows[0]["cw_trained_tpr5"], tpr5_largest_l2=size_rows[2]["cw_trained_tpr5"])
    summary["seconds"] = round(time.perf_counter() - started, 1)
    print(f"{dataset:10} {label:20} CW AUC {pgd['auc']:.3f} -> {cw['auc']:.3f} "
          f"(gain {summary['auc_gain']:+.3f} [{summary['auc_gain_ci_low']:+.3f}, {summary['auc_gain_ci_high']:+.3f}]) "
          f"null p {summary['null_p_value']:.3f} CV {summary['cv_auc_mean']:.3f}+/-{summary['cv_auc_sd']:.3f} "
          f"({summary['seconds']}s)", flush=True)
    return summary, matched_rows, cv_rows, size_rows


def fmt(x, d=3, sign=False):
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def report(summaries, args, out):
    lines = ["# CW-on-CW validation", "",
             "Each row is a Stage 1 detector trained and tuned on CW (known-attack setting), validated from saved "
             "features without regenerating attacks or explanations. AUC is on successful CW test attacks vs all "
             "clean test images; detection is TPR at the frozen 5% clean-calibration threshold.", "",
             "## V1-V3: refit, paired bootstrap and permutation null", "",
             "| Dataset | Features | CW AUC, PGD-trained | CW AUC, CW-trained | Refit = saved | AUC gain [95% CI] | "
             "Detection gain, pp [95% CI] | Null AUC 95th pct | Null p |",
             "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    for s in summaries:
        lines.append(
            f"| {s['dataset']} | {s['features']} | {fmt(s['pgd_trained_cw_auc'])} | {fmt(s['cw_trained_cw_auc'])} | "
            f"{'yes' if s['refit_matches_saved_cw'] else 'NO'} | {fmt(s['auc_gain'], sign=True)} "
            f"[{fmt(s['auc_gain_ci_low'], sign=True)}, {fmt(s['auc_gain_ci_high'], sign=True)}] | "
            f"{100 * s['tpr5_gain']:+.1f} [{100 * s['tpr5_gain_ci_low']:+.1f}, {100 * s['tpr5_gain_ci_high']:+.1f}] | "
            f"{fmt(s['null_auc_p95'])} | {s['null_p_value']:.3f} |")
    lines += ["", "## V4-V6: matched sources, split robustness, leakage and perturbation size", "",
              "| Dataset | Features | Matched sources | Gain, all matched | Gain, 80% subsamples (mean ± sd) | "
              "CW-trained better | CV AUC mean ± sd [min, max] | Partitions disjoint | Score vs CW L2 (Spearman) | "
              "Detection, smallest vs largest L2 third |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |"]
    for s in summaries:
        lines.append(
            f"| {s['dataset']} | {s['features']} | {s['matched_n']} | {fmt(s['matched_gain_all'], sign=True)} | "
            f"{fmt(s['matched_gain_sub_mean'], sign=True)} ± {fmt(s['matched_gain_sub_sd'])} | "
            f"{100 * s['matched_cw_better_share']:.0f}% | {fmt(s['cv_auc_mean'])} ± {fmt(s['cv_auc_sd'])} "
            f"[{fmt(s['cv_auc_min'])}, {fmt(s['cv_auc_max'])}] | "
            f"{'yes' if s['partitions_disjoint'] and s['test_cw_paired_with_clean'] else 'NO'} | "
            f"{fmt(s['score_vs_l2_spearman'], 2, sign=True)} | "
            f"{100 * s['tpr5_smallest_l2']:.0f}% vs {100 * s['tpr5_largest_l2']:.0f}% |")
    lines += ["", f"Settings: {args.replicates} bootstrap replicates, {args.permutations} label permutations, "
              f"{args.subsamples} matched 80% subsamples, {args.cv_repeats}×{args.cv_folds}-fold source-grouped CV "
              "(C fixed at the CW-trained detector's selected value).",
              "", "Files: `summary.csv` (all numbers), `matched.csv`, `cv_folds.csv`, `perturbation_size.csv`, `run.json`."]
    (out / "VALIDATION.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="results/cw_on_cw_validation")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--subsamples", type=int, default=10)
    parser.add_argument("--cv-repeats", type=int, default=5)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--only", help="Comma-separated methods to run (default: all)")
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} already contains files; choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=UserWarning)
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    configs = {}
    summaries, matched, cv, size = [], [], [], []
    only = set(args.only.split(",")) if args.only else None
    for dataset, cfg_path, method, source, saved_cw, saved_pgd in SETUPS:
        if only and method not in only:
            continue
        config = configs.setdefault(cfg_path, yaml.safe_load(Path(cfg_path).read_text()))
        s, m, c, z = validate(dataset, config, method, source, saved_cw, saved_pgd, args, out)
        summaries.append(s); matched += m; cv += c; size += z
        write_csv(out / "summary.csv", summaries)
    write_csv(out / "matched.csv", matched)
    write_csv(out / "cv_folds.csv", cv)
    write_csv(out / "perturbation_size.csv", size)
    (out / "run.json").write_text(json.dumps({"args": vars(args), "setups": [list(x) for x in SETUPS]}, indent=2))
    report(summaries, args, out)
    print(f"Saved validation to {out}")


if __name__ == "__main__":
    main()
