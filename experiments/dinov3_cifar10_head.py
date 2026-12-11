"""Train the DINOv3 CIFAR-10 classifier head (frozen backbone, reference BN + linear head).

Run from the repository root:
    python -m experiments.dinov3_cifar10_head --backbone convnext_base --device cuda

Steps: (1) embed the official CIFAR-10 train/test splits with the frozen DINOv3
backbone after bilinear 32->224 upsampling (the native-32 corpus preprocessing);
(2) train ``BatchNorm1d -> Linear`` on the official TRAIN split, selecting the epoch
on a seeded held-out part of TRAIN; (3) report official TEST accuracy and accuracy on
the 1,000 fixed native-32 corpus sources. The test split is never used for selection.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torchvision.datasets import CIFAR10

from encoders.dinov3_observer import DINOV3_BACKBONES, load_dinov3_backbone, weights_sha256
from models.dinov3_classifier import CIFAR10_NUM_CLASSES, build_dinov3_head
from utils.datasets import IMAGENET_MEAN, IMAGENET_STD

CONFIG_DEFAULT = "configs/encoders/dinov3.yaml"
CORPUS_MANIFEST_DEFAULT = "data/processed/slice_belief_cifar10_native32_fixed1000/manifest.csv"
CORPUS_PARTITIONS = ("train", "dev", "cal", "test")
SPLIT_TRAIN, SPLIT_TEST = "train", "test"


def upsample_uint8(images, size):
    """Input: uint8 ndarray[N,32,32,3], int size. Output: float Tensor[N,3,size,size] in [0,1]
    (bilinear, align_corners=False, clamped; identical to experiments.slice_belief.upsample)."""
    tensor = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
    return F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False).clamp(0, 1)


@torch.no_grad()
def embed_split(backbone, images, size, device, batch_size, use_amp):
    """Input: frozen backbone, uint8 ndarray[N,32,32,3], int size, device, int batch, bool amp.
    Output: float32 ndarray[N,D] pooled DINOv3 features."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    outputs = []
    for start in range(0, len(images), batch_size):
        batch = upsample_uint8(images[start:start + batch_size], size).to(device)
        context = (torch.autocast("cuda", dtype=torch.float16) if use_amp and device.type == "cuda"
                   else torch.autocast("cpu", enabled=False))
        with context:
            features = backbone((batch - mean) / std)
        outputs.append(features.float().cpu())
        if (start // batch_size) % 50 == 0:
            print(f"  embedded {start + len(batch)}/{len(images)}", flush=True)
    return torch.cat(outputs).numpy()


def cached_embeddings(backbone_name, backbone, split, dataset, config, device):
    """Input: backbone key/module, split name, CIFAR10 dataset, config dict, device.
    Output: (float32 ndarray[N,D] features, int64 ndarray[N] labels); cached on disk."""
    directory = Path(config["paths"]["embeddings_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{split}_clean_dinov3_{backbone_name}_{config['image_size']}.npz"
    labels = np.asarray(dataset.targets, dtype=np.int64)
    if path.is_file():
        with np.load(path) as archive:
            if np.array_equal(archive["labels"], labels):
                return archive["features"], labels
    started = time.perf_counter()
    features = embed_split(backbone, dataset.data, config["image_size"], device,
                           config["feature_extraction"]["batch_size"], config["feature_extraction"]["use_amp"])
    np.savez_compressed(path, features=features, labels=labels)
    print(f"{split}: {features.shape} DINOv3 features in {time.perf_counter() - started:.0f}s", flush=True)
    return features, labels


def accuracy(head, features, labels, device):
    """Input: head, float ndarray[N,D], int ndarray[N], device. Output: (float accuracy, ndarray predictions)."""
    head.eval()
    with torch.no_grad():
        logits = head(torch.from_numpy(features).float().to(device))
    predictions = logits.argmax(1).cpu().numpy()
    return float((predictions == labels).mean()), predictions


def train_head(train_x, train_y, val_x, val_y, hidden, config, device):
    """Train the reference head with AdamW + cross-entropy; keep the best validation epoch.

    Input: float ndarrays/labels for fit and validation, int hidden size, config dict, device.
    Output: (best state dict, list[dict] per-epoch history, int best epoch).
    """
    settings = config["head_training"]
    torch.manual_seed(config["seed"])
    head = build_dinov3_head(hidden, CIFAR10_NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    X = torch.from_numpy(train_x).float().to(device)
    y = torch.from_numpy(train_y).to(device)
    generator = torch.Generator().manual_seed(config["seed"])
    history, best = [], None
    for epoch in range(1, settings["epochs"] + 1):
        head.train()
        order = torch.randperm(len(X), generator=generator).to(device)
        total = 0.0
        for start in range(0, len(X), settings["batch_size"]):
            index = order[start:start + settings["batch_size"]]
            loss = F.cross_entropy(head(X[index]), y[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss) * len(index)
        val_accuracy, _ = accuracy(head, val_x, val_y, device)
        history.append({"epoch": epoch, "train_loss": total / len(X), "val_accuracy": val_accuracy})
        if best is None or val_accuracy > best[0]:
            best = (val_accuracy, epoch, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
    return best[2], history, best[1]


def corpus_sources(manifest_path):
    """Input: manifest CSV path. Output: list[(partition, test-split index, label)] of the 1,000 sources."""
    with open(manifest_path, newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["partition"] in CORPUS_PARTITIONS]
    return [(r["partition"], int(r["path"].split("#")[1]), int(r["imagenet_label"])) for r in rows]


def main():
    """Input: CLI. Output: None; head checkpoint, metrics JSON and history CSV."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=CONFIG_DEFAULT)
    parser.add_argument("--backbone", choices=sorted(DINOV3_BACKBONES), default="convnext_base")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--corpus-manifest", default=CORPUS_MANIFEST_DEFAULT)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    device = torch.device(args.device)
    backbone, spec = load_dinov3_backbone(args.backbone)
    backbone = backbone.to(device).eval()
    datasets = {split: CIFAR10(config["cifar10"]["root"], train=split == SPLIT_TRAIN, download=False)
                for split in (SPLIT_TRAIN, SPLIT_TEST)}
    embedded = {split: cached_embeddings(args.backbone, backbone, split, data, config, device)
                for split, data in datasets.items()}
    train_x, train_y = embedded[SPLIT_TRAIN]
    test_x, test_y = embedded[SPLIT_TEST]
    permutation = np.random.default_rng(config["seed"]).permutation(len(train_x))
    held = permutation[:config["cifar10"]["validation_size"]]
    fit = permutation[config["cifar10"]["validation_size"]:]
    state, history, best_epoch = train_head(train_x[fit], train_y[fit], train_x[held], train_y[held],
                                            spec["dimension"], config, device)
    head = build_dinov3_head(spec["dimension"], CIFAR10_NUM_CLASSES).to(device)
    head.load_state_dict(state)
    test_accuracy, test_predictions = accuracy(head, test_x, test_y, device)
    sources = corpus_sources(args.corpus_manifest)
    per_partition = {}
    for partition in CORPUS_PARTITIONS:
        index = np.array([i for p, i, _ in sources if p == partition])
        labels = np.array([label for p, _, label in sources if p == partition])
        if not np.array_equal(test_y[index], labels):
            raise ValueError("Corpus manifest labels differ from the CIFAR-10 test split")
        per_partition[partition] = float((test_predictions[index] == labels).mean())
    head_dir = Path(config["paths"]["head_dir"])
    head_dir.mkdir(parents=True, exist_ok=True)
    head_path = head_dir / f"dinov3_{args.backbone}_cifar10_head.pt"
    torch.save({"state_dict": state, "backbone": spec["timm_name"], "training_split": "official_cifar10_train",
                "image_size": config["image_size"], "best_epoch": best_epoch,
                "backbone_weights_sha256": weights_sha256(backbone)}, head_path)
    results = Path(config["paths"]["results_dir"])
    results.mkdir(parents=True, exist_ok=True)
    metrics = {"experiment": "dinov3_cifar10_head", "backbone": spec["timm_name"],
               "feature": spec["feature"], "embedding_dimension": spec["dimension"],
               "head": "BatchNorm1d -> Linear (reference OralAgent DinoV3Classifier default head)",
               "image_size": config["image_size"], "preprocessing": "bilinear 32->224 upsample, ImageNet normalization",
               "training_split": "official_cifar10_train", "fit_samples": int(len(fit)),
               "validation_samples": int(len(held)), "best_epoch": best_epoch,
               "best_validation_accuracy": max(h["val_accuracy"] for h in history),
               "test_split": "official_cifar10_test", "test_samples": int(len(test_x)),
               "test_accuracy": test_accuracy, "corpus_source_accuracy": per_partition,
               "corpus_source_accuracy_all": float(np.mean([test_predictions[i] == label for _, i, label in sources])),
               "head_checkpoint": str(head_path), "settings": config["head_training"]}
    (results / f"{args.backbone}_metrics.json").write_text(json.dumps(metrics, indent=2))
    with (results / f"{args.backbone}_history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
