from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as functional

from models.custom.solar_unet import AxisContext, ELEdgeFeatures, normalization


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

    def __init__(self, classes: int = 29, variant: str = "plain"):
        super().__init__()
        if variant not in ("plain", "detail", "detail-context"):
            raise ValueError(f"Unknown SolarVortexLite variant: {variant}")
        self.variant = variant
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
        if variant in ("detail", "detail-context"):
            self.edge_features = ELEdgeFeatures()
            self.detail_stem = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1, bias=False),
                normalization(16),
                nn.SiLU(inplace=True),
            )
            self.detail_fusion = SeparableBlock(32 + 16, 16)
            self.detail_head = nn.Conv2d(16, classes, 1)
        if variant == "detail-context":
            self.context = AxisContext(192, hidden_channels=32)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 1 or min(images.shape[-2:]) < 1:
            raise ValueError("SolarVortexLite expects [batch, 1, height, width] grayscale images")
        features = []
        decoded = images
        for block in self.encoder:
            decoded = block(decoded)
            features.append(decoded)
        if self.variant == "detail-context":
            decoded = self.context(decoded)
        for block, skip in zip(self.decoder, reversed(features[:-1])):
            decoded = functional.interpolate(decoded, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            decoded = block(torch.cat((decoded, skip), dim=1))
        logits = self.head(decoded)
        logits = functional.interpolate(logits, size=images.shape[-2:], mode="bilinear", align_corners=False)
        if self.variant == "plain":
            return logits
        semantic = functional.interpolate(decoded, size=images.shape[-2:], mode="bilinear", align_corners=False)
        detail = self.detail_stem(self.edge_features(images))
        residual = self.detail_head(self.detail_fusion(torch.cat((semantic, detail), dim=1)))
        return logits + 0.5 * residual
