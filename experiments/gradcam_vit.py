"""Matched Grad-CAM-ViT and ResNet Grad-CAM on the saved ResNet attack corpora.

Run python -m experiments.gradcam_vit --dataset all --output results/gradcam_vit
from the project root. --smoke checks development batches without writing files.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from analysis.bootstrap import paired_bootstrap
from encoders.dinov3_observer import weights_sha256
from experiments.dinov3_representation import ObserverStage1
from experiments.resnet_representation import (
    Corpus, FEATURE_DIMENSIONS, RepresentationBank, ResNetStage2, sha, synchronize, write_csv,
)
from explainers.gradcam import GradCAMExplainer
from explainers.perturbation import PerturbationQueryEngine, ProbabilityAdapter
from explainers.superpixel_maps import superpixel_means
from explainers.vectorizer import GradCAMVectorizer
from models.controlled_classifier import build_classifier
from models.dinov3_classifier import DinoV3Classifier
from utils.controlled_data import derive_seed

CONFIGS = {
    "imagenette": "configs/experiments/slice_belief_imagenette_fixed1000.yaml",
    # This work directory contains the regenerated corpus plus its Quickshift masks.
    "cifar10": "configs/experiments/slice_belief_cifar10_native32_tuned.yaml",
}
METHODS = ("gradcam_vit", "gradcam")
FEATURE_DIMENSIONS.update(dict.fromkeys(METHODS, 196))


def make_explainer(config, method, device):
    dataset = config["dataset"]["name"]
    if method == "gradcam":
        model = build_classifier(config).to(device)
        layer = config["model"]["target_layer"]
        return GradCAMExplainer(model, model.target_layer(layer)), {
            "model": "ResNet-50", "target_layer": layer, "weights_sha256": weights_sha256(model),
        }

    path = Path(f"data/processed/models/dinov3_vits16_{dataset}_head.pt")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["encoder"] != "dinov3_vits16" or checkpoint["dataset"] != dataset
            or checkpoint["image_size"] != config["dataset"]["image_size"]):
        raise ValueError(f"Classifier head does not match dataset or encoder: {path}")
    model = DinoV3Classifier(backbone="vits16", head_state=checkpoint["state_dict"])
    digest = weights_sha256(model.backbone)
    if digest != checkpoint["encoder_weights_sha256"]:
        raise ValueError(f"Classifier head and backbone weights differ: {path}")
    model.requires_grad_(False).eval().to(device)
    # The CLS logit depends on the patches before the last attention operation.
    prefix = model.backbone.num_prefix_tokens
    layer = model.backbone.blocks[-1].norm1
    return GradCAMExplainer(model, layer, num_prefix_tokens=prefix), {
        "model": checkpoint["model"], "weights_sha256": digest, "head": str(path),
        "head_sha256": sha(path), "target_layer": "blocks[-1].norm1", "prefix_tokens": prefix,
    }


def load_images(corpus, key):
    images = torch.load(corpus.path(key), map_location="cpu", weights_only=True)
    digest = hashlib.sha256(images.contiguous().numpy().tobytes()).hexdigest()
    if digest[:16] != corpus.provenance["tensors"]["_".join(key)]:
        raise ValueError(f"Tensor hash mismatch: {key}")
    if images.shape != (len(corpus.blocks[key]), 3, 224, 224):
        raise ValueError(f"Incorrect tensor shape: {key}")
    images = images.float() / 255 if images.dtype == torch.uint8 else images.float()
    if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError(f"Invalid raw pixels: {key}")
    return images, digest


def check_batch(explainer, corpus, device, batch_size):
    images = load_images(corpus, ("dev", "clean"))[0][:batch_size].to(device)
    maps, predicted = explainer.explain(images)
    with torch.no_grad():
        if not torch.equal(predicted, explainer.model(images).argmax(1)):
            raise ValueError("Grad-CAM predictions differ from classifier")
    if maps.shape != images[:, 0].shape or not torch.isfinite(maps).all() or not maps.any():
        raise ValueError("Invalid or entirely empty development heatmaps")
    print(f"Development check passed for {len(images)} inputs", flush=True)


def fidelity(engine, image, labels, prediction, cam, sigma, ranks, seed):
    """Five-step deletion using the same fill and random order as the explanation study."""
    context = engine.context(image, labels, prediction, sigma)
    count = context.num_segments
    scores = superpixel_means(cam, labels, count)
    order = np.argsort(-scores, kind="stable")
    random = np.random.default_rng(seed).permutation(count)
    masks = torch.ones(2, ranks, count)
    for arm, ranking in enumerate((order[scores[order] > 0], random)):
        for k in range(ranks):
            masks[arm, k, ranking[:k + 1]] = 0
    drops = context.prob0 - engine.query(context, masks.flatten(0, 1)).reshape(2, ranks)
    return drops.mean(1).tolist()


def extract(corpus, output, method, explainer, info, device, batch_size):
    cfg = corpus.config
    features = output / "features"
    features.mkdir(parents=True)
    vectorizer = GradCAMVectorizer(cfg["explainers"]["grid_size"])
    engine = PerturbationQueryEngine(ProbabilityAdapter(explainer.model), device)
    sigma = json.loads((corpus.root / "sigma.json").read_text())["sigma"]
    provenance = dict(info, method=method, feature_dimension=196, corpus_files=corpus.fingerprint,
                      attack_target="ResNet-50", success_mask_source="saved ResNet predictions",
                      device=str(device), torch=torch.__version__, batch_size=batch_size,
                      deletion_sigma=sigma, blocks={})
    quality, stability, deletion = [], [], []
    for key, rows in sorted(corpus.blocks.items()):
        partition, variant = key
        name = "_".join(key)
        images, digest = load_images(corpus, key)
        vectors, predictions, elapsed = [], [], 0.
        probe = name in ("test_clean", "test_pgd")
        if probe:
            with np.load(corpus.root / "segments" / f"{name}.npz") as data:
                segments = dict(zip(data["index"], data["segments"]))
        for start in range(0, len(rows), batch_size):
            batch = images[start:start + batch_size].to(device)
            synchronize(device)
            before = time.perf_counter()
            maps, pred = explainer.explain(batch)
            vectors.append(vectorizer.transform(maps))
            predictions.extend(pred.tolist())
            synchronize(device)
            elapsed += time.perf_counter() - before
            if not probe:
                continue
            cams = maps.cpu().numpy()
            for j, cam in enumerate(cams):
                i = start + j
                row = rows[i]
                if not row["explain"]:
                    continue
                source = row["source_id"]
                aopc, random = fidelity(
                    engine, batch[j], segments[i], predictions[i], cam, sigma, cfg["quality"]["aopc_ranks"],
                    derive_seed(cfg["seed"], source, variant, "random_rank"))
                deletion.append(dict(variant=variant, source_id=source, aopc=aopc, random=random))
        matrix = np.concatenate(vectors)
        ids = np.array([r["source_id"] for r in rows])
        np.savez_compressed(features / f"{name}.npz", features=matrix, source_ids=ids, predictions=predictions)
        selected = np.array([r["explain"] for r in rows])
        if partition == "test":
            quality.append(dict(variant=variant, n=int(selected.sum()),
                                empty=int((matrix[selected].max(1) == 0).sum())))
            if probe:
                panel = [i for i, r in enumerate(rows) if r["stability_panel"] == "True" and r["explain"]]
                repeats = [vectorizer.transform(explainer.explain(images[panel].to(device))[0])
                           for _ in range(cfg["quality"]["repeats"])]
                for i, diff in zip(panel, np.ptp(repeats, axis=0).max(1)):
                    stability.append(dict(variant=variant, source_id=ids[i], max_feature_range=diff))
        block = dict(tensor_sha256=digest, rows=len(rows), feature_seconds=elapsed)
        if method == "gradcam":
            block["prediction_mismatches"] = sum(p != r["pred"] for p, r in zip(predictions, rows))
        provenance["blocks"][name] = block
        print(f"{method} {name}: {len(rows)} images, extraction {elapsed:.2f}s", flush=True)
    (features / "provenance.json").write_text(json.dumps(provenance, indent=2))
    write_csv(output / "quality.csv", quality)
    write_csv(output / "stability.csv", stability)
    write_csv(output / "fidelity.csv", deletion)


def stage1_intervals(corpus, output, train_attack):
    """Align both detectors by source ID before resampling calibration and test scores."""
    tables = {}
    for method in METHODS:
        path = output / method / train_attack / "scores.csv"
        with path.open(newline="") as stream:
            tables[method] = {(r["partition"], r["variant"], r["source_id"]): float(r["score"])
                              for r in csv.DictReader(stream)}

    def ids(partition, variant):
        return np.array([r["source_id"] for r in corpus.selected((partition, variant))])

    clean, cal = ids("test", "clean"), ids("cal", "clean")
    intervals = []
    for attack in corpus.config["partition_attacks"]["test"]:
        positive = ids("test", attack)
        scores = {method: dict(clean=np.array([table["test", "clean", s] for s in clean]),
                               positive=np.array([table["test", attack, s] for s in positive]),
                               calibration=np.array([table["cal", "clean", s] for s in cal]))
                  for method, table in tables.items()}
        result = paired_bootstrap(scores, "gradcam", clean, positive,
                                  corpus.config["evaluation"]["bootstrap_replicates"], alpha=.05,
                                  seed=derive_seed(corpus.config["seed"], train_attack, attack) % 2**32)
        for method, stats in result.items():
            row = dict(method=method, attack=attack)
            for metric, values in stats.items():
                row[metric + "_low"], row[metric + "_high"] = values[-2:]
            intervals.append(row)
    write_csv(output / f"{train_attack}_bootstrap.csv", intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*CONFIGS, "all"], default="all")
    parser.add_argument("--output", type=Path, default=Path("results/gradcam_vit"))
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for dataset, config in CONFIGS.items():
        if args.dataset not in (dataset, "all"):
            continue
        cfg = yaml.safe_load(Path(config).read_text())
        corpus = Corpus(cfg)
        output = args.output / dataset
        if not args.smoke:
            output.mkdir(parents=True, exist_ok=False)
        for method in METHODS:
            print(dataset, method, flush=True)
            explainer, info = make_explainer(cfg, method, device)
            check_batch(explainer, corpus, device, args.batch_size)
            if not args.smoke:
                extract(corpus, output / method, method, explainer, info, device, args.batch_size)
            del explainer
        if args.smoke:
            continue
        for method in METHODS:
            directory = output / method
            bank = RepresentationBank(corpus, directory / "features")
            for attack in ("pgd", "cw"):
                tables = directory / attack
                tables.mkdir()
                ObserverStage1(cfg, corpus, bank, tables).run(attack)
            ResNetStage2(cfg, directory / "features", directory / "stage2").run()
        for attack in ("pgd", "cw"):
            stage1_intervals(corpus, output, attack)
        print(f"Completed {output}", flush=True)


if __name__ == "__main__":
    main()
