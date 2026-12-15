"""ImageNet-pretrained ResNet-18 adapted to 32x32 CIFAKE images.
Outputs a single logit; P(FAKE) = sigmoid(logit)."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18Detector(nn.Module):
    """ResNet-18 fine-tuned from ImageNet weights.

    ImageNet ResNets downsample 4x in the stem (stride-2 conv + max-pool), which
    would shrink a 32x32 image to 8x8 before the first residual stage and throw
    away exactly the high-frequency detail that tends to reveal generated
    images. We therefore keep the pretrained 7x7 stem weights but use stride 1
    and drop the max-pool, giving a 4x4 map at layer4 (as in CIFAR ResNets)."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        # Load the standard torchvision ResNet-18. With pretrained=True its
        # weights come from ImageNet classification (transfer learning);
        # evaluate.py passes False because it loads our own fine-tuned weights.
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        # Stem change 1: first conv no longer halves the resolution
        # (the 7x7 kernel weights are unchanged, only how far it steps).
        net.conv1.stride = (1, 1)
        # Stem change 2: remove the max-pool that would halve it again.
        net.maxpool = nn.Identity()
        # Replace the 1000-way ImageNet classifier with a single output:
        # one logit for "how FAKE is this image" (binary classification).
        net.fc = nn.Linear(net.fc.in_features, 1)
        self.net = net

    def forward(self, x):
        # net(x) has shape [N, 1]; squeeze to [N] so it lines up with labels.
        return self.net(x).squeeze(1)


def get_device() -> torch.device:
    """Pick the fastest available hardware: NVIDIA GPU, Apple GPU (MPS), or CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_params(model: nn.Module) -> int:
    """Total number of trainable + frozen parameters (for logging)."""
    return sum(p.numel() for p in model.parameters())
