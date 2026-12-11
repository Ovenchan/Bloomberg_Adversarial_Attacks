"""Differentiable DINOv3 CIFAR-10 classifier.

Follows the reference OralAgent ``model_DINOv3/dinov3_classifier.py``: a DINOv3
backbone whose pooled output feeds ``BatchNorm1d(hidden) -> Linear(hidden, classes)``.
As with ``models.dinov2_classifier.DinoV2Classifier``, the model accepts raw [0, 1]
pixels and applies ImageNet normalization internally, so it is usable by
gradient-based attacks with pixel-space budgets. Only the head is trained; the
backbone stays frozen.
"""

import torch
from torch import nn

from encoders.dinov3_observer import DEFAULT_DINOV3_BACKBONE, DINOV3_BACKBONES, load_dinov3_backbone
from utils.datasets import IMAGENET_MEAN, IMAGENET_STD

CIFAR10_NUM_CLASSES = 10


def build_dinov3_head(hidden_size, num_classes=CIFAR10_NUM_CLASSES):
    """Reference default head.

    Input: int backbone feature size, int number of classes.
    Output: nn.Sequential(BatchNorm1d(hidden_size), Linear(hidden_size, num_classes)).
    """
    return nn.Sequential(nn.BatchNorm1d(hidden_size, affine=True), nn.Linear(hidden_size, num_classes))


class DinoV3Classifier(nn.Module):
    """Raw [0,1] images -> frozen DINOv3 pooled features -> trainable BN + linear head.

    Input (constructor): str backbone key, int num_classes, optional preloaded backbone
        module, optional head state dict.
    """

    def __init__(self, backbone=DEFAULT_DINOV3_BACKBONE, num_classes=CIFAR10_NUM_CLASSES,
                 module=None, head_state=None):
        """Input: str, int, optional nn.Module, optional dict. Output: None."""
        super().__init__()
        if module is None:
            module, _ = load_dinov3_backbone(backbone)
        self.backbone_name = backbone
        self.hidden_size = DINOV3_BACKBONES[backbone]["dimension"]
        self.backbone = module
        self.head = build_dinov3_head(self.hidden_size, num_classes)
        if head_state is not None:
            self.head.load_state_dict(head_state)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)

    def train(self, mode=True):
        """Input: bool. Output: self; the frozen backbone always stays in eval mode."""
        super().train(mode)
        self.backbone.eval()
        return self

    def features(self, images):
        """Input: Tensor[N,3,H,W] raw [0,1] pixels. Output: Tensor[N,hidden] pooled features."""
        return self.backbone((images - self.mean) / self.std).float()

    def forward(self, images):
        """Input: Tensor[N,3,H,W] raw [0,1] pixels. Output: Tensor[N,num_classes] logits."""
        return self.head(self.features(images))
