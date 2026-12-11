"""DINOv3 observer features on an existing ResNet attack corpus (CIFAR-10 native-32 or Imagenette).

The corpus is chosen by --config: configs/experiments/cifar10_native32_regen.yaml (or the
original native-32 config) for CIFAR-10, configs/experiments/slice_belief_imagenette_fixed1000.yaml
for Imagenette.

Run from the repository root with python -m experiments.dinov3_representation.
Mirrors the DINOv2 observer run of experiments.resnet_representation: the frozen
DINOv3 backbone observes the unchanged ResNet-targeted images; the original ResNet
eligibility/success masks, partitions, detector family (training-only scaling +
logistic regression, C chosen on development AUC) and clean-calibrated thresholds
are reused. Stage 1 (PGD- or CW-trained) and matched-mixture Stage 2 use the shared
SliceBeliefAnalysis / ResNetStage2 code paths, so all representations are scored
identically. Never generates images, attacks, or explanations.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml

import experiments.resnet_representation as representation
from experiments.resnet_representation import Corpus, RepresentationBank, ResNetStage2, summarize_stages, write_csv
from experiments.slice_belief_analysis import CLEAN, SliceBeliefAnalysis
from encoders.dinov3_observer import DEFAULT_DINOV3_BACKBONE, DINOV3_BACKBONES, DinoV3Observer, observer_method
from models.controlled_classifier import build_classifier

DEFAULT_CONFIG = "configs/experiments/slice_belief_cifar10_native32_fixed1000.yaml"
DEFAULT_BATCH_SIZE = 50
# Register DINOv3 caches with the shared Stage 2 representation bank (runtime only).
for _key, _spec in DINOV3_BACKBONES.items():
    representation.FEATURE_DIMENSIONS[observer_method(_key)] = _spec["dimension"]


def _synchronize(device):
    """Input: torch.device. Output: None; waits for queued CUDA work."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def extract(corpus, destination, device, batch_size, observer, prediction_policy="strict"):
    """Extract DINOv3 features for every corpus row, auditing tensor hashes and ResNet predictions.

    Input: Corpus, Path, torch.device, int batch size, DinoV3Observer, 'strict' or 'record'.
    Output: None; writes <block>.npz feature archives and provenance.json under destination.
    """
    model = build_classifier(corpus.config).to(device).eval()
    observer.to(device).eval()
    provenance = {"method": observer.method, "feature_dimension": observer.dimension,
                  "weights": corpus.provenance["weights"], "attack_target": "ResNet-50",
                  "success_mask_source": "saved ResNet predictions", "prediction_policy": prediction_policy,
                  "corpus_files": corpus.fingerprint, "device": str(device), "torch": torch.__version__,
                  "normalization": "ImageNet normalization once per encoder on unchanged raw pixels",
                  "observer": observer.provenance(), "blocks": {}}
    mismatches = []
    for key, rows in sorted(corpus.blocks.items()):
        name = f"{key[0]}_{key[1]}"
        images = torch.load(corpus.path(key), map_location="cpu", weights_only=True)
        digest = hashlib.sha256(images.contiguous().numpy().tobytes()).hexdigest()
        if digest[:16] != corpus.provenance["tensors"][name]:
            raise ValueError(f"Saved tensor hash mismatch: {name}")
        vectors, elapsed = [], 0.0
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size]
            batch = (batch.float() / 255 if batch.dtype == torch.uint8 else batch.float()).to(device)
            if not torch.isfinite(batch).all() or batch.min() < 0 or batch.max() > 1:
                raise ValueError(f"Images must be finite raw [0,1] pixels: {name}")
            _synchronize(device)
            before = time.perf_counter()
            features = observer(batch)
            _synchronize(device)
            elapsed += time.perf_counter() - before
            if features.shape != (len(batch), observer.dimension) or not torch.isfinite(features).all():
                raise ValueError(f"Expected finite {observer.dimension}-dimensional features")
            predictions = model(batch).argmax(1).cpu().numpy()
            expected = np.array([r["pred"] for r in rows[start:start + len(batch)]])
            for j in np.flatnonzero(predictions != expected):
                mismatches.append({"block": name, "source_id": rows[start + j]["source_id"],
                                   "saved_prediction": int(expected[j]), "local_prediction": int(predictions[j])})
            vectors.append(features.cpu().numpy())
        np.savez_compressed(destination / f"{name}.npz", features=np.concatenate(vectors),
                            source_ids=np.array([r["source_id"] for r in rows]))
        provenance["blocks"][name] = {"tensor_sha256": digest, "rows": len(rows), "feature_seconds": elapsed,
                                      "seconds_per_image": elapsed / len(rows)}
        print(f"{name}: {len(rows)} x {observer.dimension} {observer.method} features", flush=True)
    provenance["prediction_mismatch_count"] = len(mismatches)
    if mismatches:
        write_csv(destination / "prediction_mismatches.csv", mismatches)
        if prediction_policy == "strict":
            raise ValueError("ResNet predictions differ from the saved corpus; see prediction_mismatches.csv "
                             "or rerun with --prediction-policy record and a NEW --output directory.")
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2))


class ObserverStage1(SliceBeliefAnalysis):
    """Stage 1 on cached representation features via the shared SliceBeliefAnalysis scoring.

    Input (constructor): config dict, Corpus, RepresentationBank, Path output folder.
    """

    def __init__(self, config, corpus, bank, output):
        """Input: dict, Corpus, RepresentationBank, Path. Output: None (no parent init: no explanations)."""
        self.config, self.corpus, self.bank, self.tables = config, corpus, bank, Path(output)
        self.alphas = config["evaluation"]["fpr_targets"]
        self.test_attacks = config["partition_attacks"]["test"]
        self.noise = list(config["noise"])

    def run(self, train_attack="pgd"):
        """Input: str training attack. Output: None; stage1_*.csv, scores, thresholds, detector."""
        cfg, method = self.config, self.bank.method
        for partition in ("train", "dev"):
            if train_attack not in cfg["partition_attacks"][partition]:
                raise ValueError(f"Attack {train_attack!r} is not available in the {partition} partition")
        pos = self.bank.features("train", train_attack, method)[0]
        neg = self.bank.features("train", CLEAN, method)[0]
        dev = [(self.bank.features("dev", CLEAN, method)[0], self.bank.features("dev", train_attack, method)[0])]
        model, C, dev_auc = self.detector(pos, neg, dev, cfg["seed"])
        thresholds, cal_scores = self.thresholds(model, method)
        rows, noise_rows, raw = self.evaluate(model, method, thresholds, self.test_attacks)
        detection = [{"method": method, "C": C, "dev_auc": dev_auc, **row} for row in rows]
        noise = [{"method": method, **row} for row in noise_rows]
        scores = []
        for partition, variant, values in [("cal", CLEAN, cal_scores), ("test", CLEAN, raw["clean"])] + [
                ("test", v, raw[v]) for v in self.test_attacks + self.noise]:
            _, ids, _ = self.bank.features(partition, variant, method)
            scores.extend({"source_id": str(s), "partition": partition, "variant": variant, "score": float(x)}
                          for s, x in zip(ids, values))
        write_csv(self.tables / "stage1_detection.csv", detection)
        write_csv(self.tables / "stage1_noise.csv", noise)
        write_csv(self.tables / "scores.csv", scores)
        (self.tables / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
        (self.tables / "evaluation.json").write_text(json.dumps({
            "config": cfg, "corpus_files": self.corpus.fingerprint, "method": method,
            "feature_dimension": self.bank.dimension, "attack_target": "ResNet-50",
            "train_attack": train_attack, "C": C, "dev_auc": dev_auc}, indent=2))
        joblib.dump(model, self.tables / "detector.joblib")


def describe_setup(output, observer_provenance):
    """Input: Path output, dict observer provenance. Output: None; fixes the encoder line of SETUP.md."""
    path = Path(output) / "SETUP.md"
    if path.is_file():
        lines = path.read_text().splitlines()
        lines[2] = (f"Frozen DINOv3 `{observer_provenance['model']}` supplies "
                    f"{observer_provenance['feature_dimension']}-dimensional embeddings "
                    f"({observer_provenance['feature']}) while observing ResNet attacks.")
        path.write_text("\n".join(lines) + "\n")


def main():
    """Input: CLI. Output: None; DINOv3 feature cache, Stage 1/2 tables and summaries."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output", required=True, help="New output directory")
    parser.add_argument("--backbone", choices=sorted(DINOV3_BACKBONES), default=DEFAULT_DINOV3_BACKBONE)
    parser.add_argument("--stage", choices=("stage1", "stage2", "both"), default="both")
    parser.add_argument("--features", help="Reuse an existing DINOv3 features/ directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--prediction-policy", choices=("strict", "record"), default="strict")
    parser.add_argument("--train-attack", default="pgd", help="Stage 1 training attack (Stage 2 fixes its own arms)")
    args = parser.parse_args()
    if args.train_attack != "pgd" and args.stage != "stage1":
        parser.error("--train-attack applies to Stage 1 only")
    # FP32 audit path: TF32 can flip borderline ResNet predictions (see the native-32 EXPERIMENT.md).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = yaml.safe_load(Path(args.config).read_text())
    corpus = Corpus(cfg)
    output = Path(args.output)
    protected = [corpus.root.resolve(), Path(cfg["paths"]["results_dir"]).resolve()]
    if any(output.resolve() == p or p in output.resolve().parents for p in protected):
        raise ValueError("Output must be separate from the explanation corpus and results")
    output.mkdir(parents=True, exist_ok=False)
    if args.features:
        feature_dir = Path(args.features)
        cached = json.loads((feature_dir / "provenance.json").read_text())
        if cached["method"] != observer_method(args.backbone) or cached["corpus_files"] != corpus.fingerprint:
            raise ValueError("Cached feature encoder or corpus does not match this run")
        observer_provenance = cached["observer"]
    else:
        feature_dir = output / "features"
        feature_dir.mkdir()
        observer = DinoV3Observer(device=args.device, backbone=args.backbone)
        extract(corpus, feature_dir, torch.device(args.device), args.batch_size, observer, args.prediction_policy)
        observer_provenance = observer.provenance()
    if args.stage in ("stage1", "both"):
        ObserverStage1(cfg, corpus, RepresentationBank(corpus, feature_dir), output).run(args.train_attack)
    if args.stage in ("stage2", "both"):
        ResNetStage2(cfg, feature_dir, output, existing_output=True).run()
    (output / "run.json").write_text(json.dumps({
        "stage": args.stage, "encoder": "dinov3", "backbone": args.backbone, "train_attack": args.train_attack,
        "config": args.config, "features": str(feature_dir.resolve()), "reused_features": bool(args.features),
        "corpus_files": corpus.fingerprint}, indent=2))
    summarize_stages(output, cfg)
    describe_setup(output, observer_provenance)
    print(f"Saved DINOv3 {args.backbone} representation results to {output}")


if __name__ == "__main__":
    main()
