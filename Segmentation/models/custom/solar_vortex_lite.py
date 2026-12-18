from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as functional


class SeparableBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride=stride, padding=1, groups=in_channels, bias=False),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.GroupNorm(math.gcd(8, out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


class SolarVortexLite(nn.Module):
    """Scratch-initialized lightweight encoder-decoder for grayscale EL images."""

    def __init__(self, classes: int = 29):
        super().__init__()
        self.encoder = nn.ModuleList([
            SeparableBlock(1, 32, stride=2),
            SeparableBlock(32, 64, stride=2),
            SeparableBlock(64, 128, stride=2),
            SeparableBlock(128, 192, stride=2),
        ])
        self.decoder = nn.ModuleList([
            SeparableBlock(192 + 128, 128),
            SeparableBlock(128 + 64, 64),
            SeparableBlock(64 + 32, 32),
        ])
        self.head = nn.Conv2d(32, classes, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 1 or min(images.shape[-2:]) < 1:
            raise ValueError("SolarVortexLite expects [batch, 1, height, width] grayscale images")
        features = []
        decoded = images
        for block in self.encoder:
            decoded = block(decoded)
            features.append(decoded)
        for block, skip in zip(self.decoder, reversed(features[:-1])):
            decoded = functional.interpolate(decoded, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            decoded = block(torch.cat((decoded, skip), dim=1))
        logits = self.head(decoded)
        return functional.interpolate(logits, size=images.shape[-2:], mode="bilinear", align_corners=False)
