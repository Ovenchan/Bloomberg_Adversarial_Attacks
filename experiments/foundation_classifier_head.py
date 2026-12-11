"""Matched classifier heads for frozen DINOv2 / DINOv3 encoders on CIFAR-10 and Imagenette.

Run from the repository root:
    python -m experiments.foundation_classifier_head --dataset imagenette --encoder dinov3_convnext_base

Every encoder gets the same treatment, so classification quality can be compared across
encoders and datasets:
  (1) embed the official TRAIN and TEST splits with the frozen encoder, using the corpus
      preprocessing: CIFAR-10 bilinear 32->224 upsampling; Imagenette resize 232, centre
      crop 224 and uint8 quantisation. ImageNet normalisation happens inside the observer.
  (2) train the reference ``BatchNorm1d -> Linear`` head on TRAIN, selecting the epoch on a
      seeded held-out part of TRAIN. This uses the unchanged train_head of
      experiments.dinov3_cifar10_head.
  (3) report TEST accuracy (CIFAR-10 test / Imagenette val) and the accuracy on the 1,000
      attack-corpus sources, which are drawn from that test split.
The test split is never used for selection. Embeddings are cached per (dataset, encoder).
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

from encoders.dinov2_observer import DinoV2Observer
from encoders.dinov3_observer import DINOV3_BACKBONES, DinoV3Observer
from experiments.dinov3_cifar10_head import accuracy, train_head, upsample_uint8
from models.dinov3_classifier import CIFAR10_NUM_CLASSES, build_dinov3_head
from utils.controlled_data import image_transform

CONFIG_DEFAULT = "configs/encoders/foundation_heads.yaml"
DATASETS = ("cifar10", "imagenette")
DINOV2_ENCODER = "dinov2_vits14"
DINOV2_DIMENSION = 384
DINOV3_PREFIX = "dinov3_"
ENCODERS = (DINOV2_ENCODER, *(DINOV3_PREFIX + key for key in DINOV3_BACKBONES))
NUM_CLASSES = CIFAR10_NUM_CLASSES          # both datasets have 10 classes
SPLIT_TRAIN, SPLIT_TEST = "train", "test"
CORPUS_PARTITIONS = ("train", "dev", "cal", "test")
PIXEL_LEVELS = 255
PROGRESS_EVERY = 50


# ---------------------------------------------------------------- encoders

def build_observer(encoder, device):
    """Input: str encoder key (see ENCODERS), torch.device.
    Output: (nn.Module raw [0,1] images -> features, dict description with dimension/model/feature).
    """
    if encoder == DINOV2_ENCODER:
        observer = DinoV2Observer(device=device)
        return observer, {"model": "dinov2_vits14 (torch.hub facebookresearch/dinov2)",
                          "feature": "CLS token", "dimension": DINOV2_DIMENSION,
                          "weights_sha256": observer.weights_sha256()}
    if encoder.startswith(DINOV3_PREFIX) and encoder[len(DINOV3_PREFIX):] in DINOV3_BACKBONES:
        backbone = encoder[len(DINOV3_PREFIX):]
        observer = DinoV3Observer(device=device, backbone=backbone)
        spec = DINOV3_BACKBONES[backbone]
        return observer, {"model": spec["timm_name"], "feature": spec["feature"], "dimension": spec["dimension"],
                          "weights_sha256": observer.weights_sha256()}
    raise ValueError(f"Unknown encoder {encoder!r}; choose from {ENCODERS}")


# ---------------------------------------------------------------- image sources

class SplitSource:
    """Base class: one official split as labelled batches of raw [0,1] pixels at the corpus size.

    Subclasses implement labels(), batches(batch_size) and corpus_index(manifest rows).
    """

    def labels(self):
        """Output: int64 ndarray[N] class indices."""
        raise NotImplementedError

    def batches(self, batch_size):
        """Input: int batch size. Output: iterator of float Tensor[B,3,S,S] in [0,1], in split order."""
        raise NotImplementedError

    def corpus_index(self, rows):
        """Input: list[dict] corpus manifest rows. Output: (int ndarray split indices, int ndarray labels)."""
        raise NotImplementedError


class Cifar10Split(SplitSource):
    """Official CIFAR-10 split, bilinearly upsampled 32 -> size like the native-32 corpus."""

    def __init__(self, root, split, size):
        """Input: str data root, 'train'/'test', int output size. Output: None."""
        self.dataset = datasets.CIFAR10(root, train=split == SPLIT_TRAIN, download=False)
        self.size = size

    def labels(self):
        """Output: int64 ndarray[N] class indices."""
        return np.asarray(self.dataset.targets, dtype=np.int64)

    def batches(self, batch_size):
        """Input: int batch size. Output: iterator of float Tensor[B,3,S,S] in [0,1]."""
        for start in range(0, len(self.dataset.data), batch_size):
            yield upsample_uint8(self.dataset.data[start:start + batch_size], self.size)

    def corpus_index(self, rows):
        """Input: manifest rows ('...#<test index>'). Output: (ndarray indices, ndarray labels)."""
        return (np.array([int(r["path"].split("#")[1]) for r in rows]),
                np.array([int(r["imagenet_label"]) for r in rows]))


class _QuantizedImages(Dataset):
    """Input: list[(path, label)], transform. Output items: float Tensor[3,S,S] of exact k/255 pixels."""

    def __init__(self, samples, transform):
        """Input: list of (str path, int label), torchvision transform. Output: None."""
        self.samples, self.transform = samples, transform

    def __len__(self):
        """Output: int number of images."""
        return len(self.samples)

    def __getitem__(self, index):
        """Input: int index. Output: float Tensor[3,S,S] quantised like utils.controlled_data.load_images."""
        image = self.transform(Image.open(self.samples[index][0]).convert("RGB"))
        return (image * PIXEL_LEVELS).round() / PIXEL_LEVELS


class ImagenetteSplit(SplitSource):
    """Official Imagenette train / val split (val = test), resized and cropped like the corpus."""

    def __init__(self, root, split, size, resize_size, variant, num_workers):
        """Input: data root, 'train'/'test', crop size, resize size, Imagenette size tag, int workers."""
        official = "train" if split == SPLIT_TRAIN else "val"
        self.dataset = datasets.Imagenette(root=root, split=official, size=variant, download=False)
        self.samples = [(str(path), int(label)) for path, label in self.dataset._samples]
        self.transform = image_transform(resize_size, size)
        self.num_workers = num_workers

    def labels(self):
        """Output: int64 ndarray[N] class indices (torchvision wnid order, as in the corpus manifest)."""
        return np.array([label for _, label in self.samples], dtype=np.int64)

    def batches(self, batch_size):
        """Input: int batch size. Output: iterator of float Tensor[B,3,S,S] in [0,1]."""
        loader = DataLoader(_QuantizedImages(self.samples, self.transform), batch_size=batch_size,
                            shuffle=False, num_workers=self.num_workers)
        yield from loader

    def corpus_index(self, rows):
        """Input: manifest rows (val image paths). Output: (ndarray indices, ndarray labels)."""
        position = {Path(path).parent.name + "/" + Path(path).name: i for i, (path, _) in enumerate(self.samples)}
        normalized = [Path(r["path"].replace("\\", "/")) for r in rows]
        index = [position[path.parent.name + "/" + path.name] for path in normalized]
        return np.array(index), np.array([int(r["class_index"]) for r in rows])


def build_source(dataset, split, config):
    """Input: str dataset, str split, dict config. Output: SplitSource."""
    cfg, size = config["datasets"][dataset], config["image_size"]
    if dataset == "cifar10":
        return Cifar10Split(cfg["root"], split, size)
    if dataset == "imagenette":
        return ImagenetteSplit(cfg["root"], split, size, cfg["resize_size"], cfg["size"],
                               config["feature_extraction"]["num_workers"])
    raise ValueError(f"Unknown dataset {dataset!r}")


# ---------------------------------------------------------------- pipeline

@torch.no_grad()
def embed(observer, source, device, batch_size, use_amp):
    """Input: observer, SplitSource, torch.device, int batch size, bool amp.
    Output: float32 ndarray[N,D] frozen features.
    """
    outputs = []
    for step, batch in enumerate(source.batches(batch_size)):
        batch = batch.to(device)
        context = (torch.autocast("cuda", dtype=torch.float16) if use_amp and device.type == "cuda"
                   else torch.autocast("cpu", enabled=False))
        with context:
            outputs.append(observer(batch).float().cpu())
        if step % PROGRESS_EVERY == 0:
            print(f"  embedded {sum(len(o) for o in outputs)}", flush=True)
    return torch.cat(outputs).numpy()


def cached_embeddings(dataset, encoder, split, config, device, observer_factory):
    """Input: dataset/encoder/split names, config, device, callable () -> observer.
    Output: (float32 ndarray[N,D] features, int64 ndarray[N] labels, SplitSource); cached on disk.
    """
    source = build_source(dataset, split, config)
    labels = source.labels()
    directory = Path(config["paths"]["embeddings_dir"]) / dataset
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{split}_clean_{encoder}_{config['image_size']}.npz"
    if path.is_file():
        with np.load(path) as archive:
            if np.array_equal(archive["labels"], labels):
                return archive["features"], labels, source
    started = time.perf_counter()
    settings = config["feature_extraction"]
    features = embed(observer_factory(), source, device, settings["batch_size"], settings["use_amp"])
    np.savez_compressed(path, features=features, labels=labels)
    print(f"{dataset}/{split}: {features.shape} {encoder} features in {time.perf_counter() - started:.0f}s",
          flush=True)
    return features, labels, source


def corpus_accuracy(manifest, source, predictions, labels):
    """Accuracy of the trained head on the attack-corpus sources (all drawn from the test split).

    Input: Path manifest CSV, test SplitSource, int ndarray test predictions, int ndarray test labels.
    Output: (dict partition -> accuracy, float overall accuracy). Raises if labels disagree.
    """
    with open(manifest, newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["partition"] in CORPUS_PARTITIONS]
    index, corpus_labels = source.corpus_index(rows)
    if not np.array_equal(labels[index], corpus_labels):
        raise ValueError("Corpus manifest labels differ from the official test split")
    correct = predictions[index] == corpus_labels
    partitions = np.array([r["partition"] for r in rows])
    return ({p: float(correct[partitions == p].mean()) for p in CORPUS_PARTITIONS}, float(correct.mean()))


def run(dataset, encoder, config, device):
    """Train and evaluate one (dataset, encoder) head.

    Input: str dataset, str encoder, dict config, torch.device. Output: dict metrics (also written to disk).
    """
    state = {}

    def observer_factory():
        """Output: observer module, built lazily (only if an embedding cache is missing)."""
        if "observer" not in state:
            state["observer"], state["description"] = build_observer(encoder, device)
        return state["observer"]

    train_x, train_y, _ = cached_embeddings(dataset, encoder, SPLIT_TRAIN, config, device, observer_factory)
    test_x, test_y, test_source = cached_embeddings(dataset, encoder, SPLIT_TEST, config, device, observer_factory)
    if "description" not in state:
        observer_factory()
    description = state["description"]
    held_size = config["datasets"][dataset]["validation_size"]
    permutation = np.random.default_rng(config["seed"]).permutation(len(train_x))
    held, fit = permutation[:held_size], permutation[held_size:]
    head_state, history, best_epoch = train_head(train_x[fit], train_y[fit], train_x[held], train_y[held],
                                                 description["dimension"], config, device)
    head = build_dinov3_head(description["dimension"], NUM_CLASSES).to(device)
    head.load_state_dict(head_state)
    test_accuracy, test_predictions = accuracy(head, test_x, test_y, device)
    per_partition, corpus_all = corpus_accuracy(config["datasets"][dataset]["corpus_manifest"], test_source,
                                                test_predictions, test_y)
    head_dir = Path(config["paths"]["head_dir"])
    head_dir.mkdir(parents=True, exist_ok=True)
    head_path = head_dir / f"{encoder}_{dataset}_head.pt"
    torch.save({"state_dict": head_state, "encoder": encoder, "model": description["model"], "dataset": dataset,
                "image_size": config["image_size"], "best_epoch": best_epoch,
                "encoder_weights_sha256": description["weights_sha256"]}, head_path)
    metrics = {"experiment": "foundation_classifier_head", "dataset": dataset, "encoder": encoder,
               "model": description["model"], "feature": description["feature"],
               "embedding_dimension": description["dimension"],
               "head": "BatchNorm1d -> Linear (reference OralAgent DinoV3Classifier default head)",
               "image_size": config["image_size"], "preprocessing": config["datasets"][dataset]["preprocessing"],
               "fit_samples": int(len(fit)), "validation_samples": int(len(held)), "best_epoch": best_epoch,
               "best_validation_accuracy": max(h["val_accuracy"] for h in history),
               "test_samples": int(len(test_x)), "test_accuracy": test_accuracy,
               "corpus_source_accuracy": per_partition, "corpus_source_accuracy_all": corpus_all,
               "head_checkpoint": str(head_path), "encoder_weights_sha256": description["weights_sha256"],
               "settings": config["head_training"]}
    results = Path(config["paths"]["results_dir"])
    results.mkdir(parents=True, exist_ok=True)
    (results / f"{dataset}_{encoder}_metrics.json").write_text(json.dumps(metrics, indent=2))
    with (results / f"{dataset}_{encoder}_history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(f"{dataset} {encoder}: test {test_accuracy:.4f} corpus {corpus_all:.4f} (epoch {best_epoch})", flush=True)
    return metrics


def write_summary(config):
    """Input: dict config. Output: None; summary.csv over every metrics file present."""
    results = Path(config["paths"]["results_dir"])
    rows = []
    for dataset in DATASETS:
        for encoder in config["encoders"]:
            path = results / f"{dataset}_{encoder}_metrics.json"
            if path.is_file():
                m = json.loads(path.read_text())
                rows.append({"dataset": dataset, "encoder": encoder, "dimension": m["embedding_dimension"],
                             "test_accuracy": m["test_accuracy"], "corpus_source_accuracy": m["corpus_source_accuracy_all"],
                             "best_epoch": m["best_epoch"], "test_samples": m["test_samples"]})
    if rows:
        with (results / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    """Input: CLI --dataset, --encoder (each repeatable / 'all'). Output: None; heads, metrics, summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=CONFIG_DEFAULT)
    parser.add_argument("--dataset", nargs="+", choices=(*DATASETS, "all"), default=["all"])
    parser.add_argument("--encoder", nargs="+", choices=(*ENCODERS, "all"), default=["all"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    device = torch.device(args.device)
    chosen_datasets = DATASETS if "all" in args.dataset else args.dataset
    chosen_encoders = config["encoders"] if "all" in args.encoder else args.encoder
    for dataset in chosen_datasets:
        for encoder in chosen_encoders:
            run(dataset, encoder, config, device)
    write_summary(config)


if __name__ == "__main__":
    main()
