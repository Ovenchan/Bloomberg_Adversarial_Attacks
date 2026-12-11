"""DINOv3 backbones and the DINOv3 observer of the unchanged ResNet attack corpus.

The reference classifier (OralAgent ``model_DINOv3/dinov3_classifier.py``) builds a
DINOv3 ConvNeXt-Base backbone with Hugging Face ``AutoModel`` and classifies its
``pooler_output``. The official ``facebook/dinov3-*`` Hugging Face repositories are
gated, so the identical LVD-1689M weights are loaded from timm's public mirrors.
For ConvNeXt, timm's ``num_classes=0`` head is global average pooling followed by the
final LayerNorm, which is the same vector as the Hugging Face ``pooler_output``.

The observer, like ``encoders.dinov2_observer.DinoV2Observer``, maps raw [0, 1]
pixels to a frozen embedding. It never resizes, re-attacks, or sees ResNet logits.
"""

import hashlib

import torch
from torch import nn

from utils.datasets import IMAGENET_MEAN, IMAGENET_STD

DINOV3_BACKBONES = {
    # Reference architecture (OralAgent dinov3_classifier.py, hidden_size=1024).
    "convnext_base": {
        "timm_name": "convnext_base.dinov3_lvd1689m",
        "dimension": 1024,
        "feature": "pooler output: LayerNorm(global average pool of the last stage)",
        "create_kwargs": {},
    },
    # Dimension-matched ViT comparison with the 384-d DINOv2 ViT-S/14 observer.
    "vits16": {
        "timm_name": "vit_small_patch16_dinov3.lvd1689m",
        "dimension": 384,
        "feature": "final-norm CLS token",
        "create_kwargs": {"global_pool": "token"},
    },
}
DEFAULT_DINOV3_BACKBONE = "convnext_base"
OBSERVER_METHOD_TEMPLATE = "dinov3_{backbone}_observer"


def observer_method(backbone):
    """Input: str backbone key. Output: str method name stored in feature provenance."""
    return OBSERVER_METHOD_TEMPLATE.format(backbone=backbone)


def load_dinov3_backbone(backbone=DEFAULT_DINOV3_BACKBONE):
    """Load a pretrained, headless DINOv3 backbone.

    Input: str key of DINOV3_BACKBONES.
    Output: (nn.Module mapping normalized Tensor[N,3,H,W] -> Tensor[N,D], dict spec).
    """
    import timm  # local import: only DINOv3 experiments need timm

    if backbone not in DINOV3_BACKBONES:
        raise ValueError(f"Unknown DINOv3 backbone {backbone!r}; choose from {sorted(DINOV3_BACKBONES)}")
    spec = DINOV3_BACKBONES[backbone]
    model = timm.create_model(spec["timm_name"], pretrained=True, num_classes=0, **spec["create_kwargs"])
    if model.num_features != spec["dimension"]:
        raise ValueError(f"Unexpected DINOv3 feature dimension {model.num_features}")
    config = model.pretrained_cfg
    if tuple(config["mean"]) != tuple(IMAGENET_MEAN) or tuple(config["std"]) != tuple(IMAGENET_STD):
        raise ValueError("DINOv3 weights expect a normalization other than ImageNet mean/std")
    return model, spec


def weights_sha256(module):
    """Input: nn.Module. Output: str SHA-256 over sorted state-dict names, shapes and bytes."""
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((value.dtype, tuple(value.shape))).encode())
        digest.update(value.float().numpy().tobytes() if value.is_floating_point() else value.numpy().tobytes())
    return digest.hexdigest()


class DinoV3Observer(nn.Module):
    """Raw [0,1] input -> frozen DINOv3 embedding (no classification head).

    Input (constructor): str device, str backbone key, optional preloaded backbone module.
    """

    def __init__(self, device="cpu", backbone=DEFAULT_DINOV3_BACKBONE, module=None):
        """Input: str device, str backbone key, optional nn.Module. Output: None."""
        super().__init__()
        if module is None:
            module, spec = load_dinov3_backbone(backbone)
        else:
            spec = DINOV3_BACKBONES[backbone]
        self.backbone_name = backbone
        self.spec = spec
        self.method = observer_method(backbone)
        self.dimension = spec["dimension"]
        self.backbone = module
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.to(device).eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def forward(self, images):
        """Input: Tensor[N,3,H,W] raw pixels in [0,1]. Output: Tensor[N,D] float32 embeddings."""
        return self.backbone((images - self.mean) / self.std).float()

    def weights_sha256(self):
        """Output: str fingerprint of the loaded backbone weights (the timm mirror is unpinned)."""
        return weights_sha256(self.backbone)

    def provenance(self):
        """Output: dict describing the observer for feature provenance files."""
        return {"model": self.spec["timm_name"], "backbone": self.backbone_name,
                "weights_source": f"timm/{self.spec['timm_name']} (public mirror of DINOv3 LVD-1689M)",
                "weights_sha256": self.weights_sha256(), "feature": self.spec["feature"],
                "feature_dimension": self.dimension, "classification_head": None}
