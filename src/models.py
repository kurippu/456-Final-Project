"""The two REAL-vs-FAKE detectors compared in this project.

    resnet18  ImageNet-pretrained ResNet-18 adapted to 32x32 input, fine-tuned
    cnn       custom VGG-style CNN designed for 32x32 input, trained from scratch

Both output a single logit; P(FAKE) = sigmoid(logit)."""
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


def conv_bn_relu(c_in: int, c_out: int) -> nn.Sequential:
    """3x3 convolution (padding 1 keeps the spatial size) -> BatchNorm -> ReLU.
    bias=False because BatchNorm adds its own learned shift right after."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class CustomCNN(nn.Module):
    """Small VGG-style CNN designed for 32x32 CIFAKE images, trained from scratch.

    Three stages of two 3x3 conv blocks each, followed by 2x2 max-pooling:

        32x32x3 -> [64, 64]  -> pool -> 16x16
                -> [128,128] -> pool -> 8x8
                -> [256,256] -> pool -> 4x4x256
                -> global average pool -> dropout -> linear -> 1 logit

    Design choices:
      * The first two convolutions run at full 32x32 resolution before any
        downsampling, so the network can pick up pixel-level texture (the cue
        that separates generated images) rather than only object shape.
      * Only 3x3 kernels: two stacked 3x3 convs see a 5x5 window with fewer
        parameters and an extra non-linearity.
      * BatchNorm after every conv makes training from random init stable at
        a fairly high learning rate.
      * Global average pooling instead of a large fully-connected layer keeps
        the head tiny (257 weights), which limits overfitting.

    About 1.15M parameters, ~10x fewer than ResNet-18, and no pretraining."""

    def __init__(self, widths=(64, 128, 256), dropout: float = 0.3):
        super().__init__()
        layers, c_in = [], 3
        for w in widths:
            layers += [conv_bn_relu(c_in, w), conv_bn_relu(w, w), nn.MaxPool2d(2)]
            c_in = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(c_in, 1))
        # He (Kaiming) initialisation suits ReLU networks trained from scratch.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


# ---- registry: name used on the command line / in output folders -> model -------
DISPLAY_NAMES = {"resnet18": "ResNet-18 (fine-tuned)", "cnn": "Custom CNN (from scratch)"}


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Construct a detector by name. `pretrained` only affects resnet18."""
    if name == "resnet18":
        return ResNet18Detector(pretrained=pretrained)
    if name == "cnn":
        return CustomCNN()
    raise ValueError(f"unknown model {name!r}; choose from {list(DISPLAY_NAMES)}")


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
