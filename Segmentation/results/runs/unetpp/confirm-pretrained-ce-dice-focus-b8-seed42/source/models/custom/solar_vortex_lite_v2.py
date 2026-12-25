"""Larger SolarVortex Lite candidates sharing one decoder, detail branch and context module.

The original ``SolarVortexLite`` is unchanged so its checkpoints and seeded runs remain reproducible.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as functional

from models.custom.solar_unet import AxisContext, ELEdgeFeatures, normalization
from models.custom.solar_vortex_lite import SeparableBlock

LITE_VARIANTS = ("plain", "detail", "detail-context")
FEATURE_REDUCTIONS = (2, 4, 8, 16, 32)


class InvertedResidual(nn.Module):
    """MobileNetV2-style 1x1 expansion, depthwise 3x3 and linear 1x1 projection with GroupNorm."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, expansion: int = 4):
        super().__init__()
        hidden = in_channels * expansion
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            normalization(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, stride=stride, padding=1, groups=hidden, bias=False),
            normalization(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, out_channels, 1, bias=False),
            normalization(out_channels),
        )
        self.residual = stride == 1 and in_channels == out_channels

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        output = self.layers(features)
        return features + output if self.residual else output


class LiteMEncoder(nn.Module):
    """Scratch-initialized grayscale encoder with five feature levels (strides 2 to 32)."""

    # (input channels, output channels, stride, blocks, expansion) for each feature level.
    STAGES = ((24, 24, 1, 1, 2), (24, 32, 2, 2, 4), (32, 64, 2, 3, 4), (64, 128, 2, 3, 4), (128, 192, 2, 2, 4))

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 3, stride=2, padding=1, bias=False),
            normalization(24),
            nn.SiLU(inplace=True),
        )
        self.stages = nn.ModuleList()
        for in_channels, out_channels, stride, blocks, expansion in self.STAGES:
            layers = [InvertedResidual(in_channels, out_channels, stride, expansion)]
            layers.extend(InvertedResidual(out_channels, out_channels, 1, expansion) for _ in range(blocks - 1))
            self.stages.append(nn.Sequential(*layers))
        self.channels = tuple(out_channels for _, out_channels, *_ in self.STAGES)

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        features = []
        encoded = self.stem(images)
        for stage in self.stages:
            encoded = stage(encoded)
            features.append(encoded)
        return features


class MobileNetEncoder(nn.Module):
    """A timm MobileNetV3 feature extractor with a single grayscale input channel."""

    def __init__(self, checkpoint: str, pretrained: bool):
        super().__init__()
        import timm

        self.network = timm.create_model(checkpoint, pretrained=pretrained, in_chans=1, features_only=True)
        if tuple(self.network.feature_info.reduction()) != FEATURE_REDUCTIONS:
            raise ValueError(f"{checkpoint} must expose features at strides {FEATURE_REDUCTIONS}")
        self.channels = tuple(self.network.feature_info.channels())

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        return self.network(images)


class FuseBlock(nn.Module):
    """Upsample, concatenate the skip, project with 1x1 and refine with a depthwise residual block."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 1, bias=False),
            normalization(out_channels),
            nn.SiLU(inplace=True),
        )
        self.refine = InvertedResidual(out_channels, out_channels, expansion=2)

    def forward(self, features: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        features = functional.interpolate(features, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(self.project(torch.cat((features, skip), dim=1)))


class SolarVortexLiteV2(nn.Module):
    """Five-level encoder, depthwise decoder, optional native detail branch and stride-32 strip context."""

    def __init__(
        self,
        encoder: nn.Module,
        classes: int = 29,
        variant: str = "plain",
        bottleneck_channels: int = 192,
        decoder_channels: tuple[int, int, int, int] = (128, 64, 48, 32),
        normalize_encoder: bool = False,
    ):
        super().__init__()
        if variant not in LITE_VARIANTS:
            raise ValueError(f"Unknown SolarVortexLiteV2 variant: {variant}")
        channels = tuple(encoder.channels)
        if len(channels) != len(decoder_channels) + 1:
            raise ValueError("SolarVortexLiteV2 expects five encoder feature levels")
        self.variant = variant
        self.normalize_encoder = normalize_encoder
        self.encoder = encoder
        if channels[-1] == bottleneck_channels:
            self.bottleneck = nn.Identity()
        else:
            self.bottleneck = nn.Sequential(
                nn.Conv2d(channels[-1], bottleneck_channels, 1, bias=False),
                normalization(bottleneck_channels),
                nn.SiLU(inplace=True),
            )
        if variant == "detail-context":
            self.context = AxisContext(bottleneck_channels, hidden_channels=32)
        self.decoder = nn.ModuleList()
        in_channels = bottleneck_channels
        for skip_channels, out_channels in zip(reversed(channels[:-1]), decoder_channels):
            self.decoder.append(FuseBlock(in_channels, skip_channels, out_channels))
            in_channels = out_channels
        self.head = nn.Conv2d(in_channels, classes, 1)
        if variant in ("detail", "detail-context"):
            self.edge_features = ELEdgeFeatures()
            self.detail_stem = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1, bias=False),
                normalization(16),
                nn.SiLU(inplace=True),
            )
            self.detail_fusion = SeparableBlock(in_channels + 16, 16)
            self.detail_head = nn.Conv2d(16, classes, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 1 or min(images.shape[-2:]) < 32:
            raise ValueError("SolarVortexLiteV2 expects [batch, 1, height, width] grayscale images of size >=32")
        encoder_input = (images - 0.449) / 0.226 if self.normalize_encoder else images
        features = self.encoder(encoder_input)
        decoded = self.bottleneck(features[-1])
        if self.variant == "detail-context":
            decoded = self.context(decoded)
        for block, skip in zip(self.decoder, reversed(features[:-1])):
            decoded = block(decoded, skip)
        logits = functional.interpolate(self.head(decoded), size=images.shape[-2:], mode="bilinear", align_corners=False)
        if self.variant == "plain":
            return logits
        semantic = functional.interpolate(decoded, size=images.shape[-2:], mode="bilinear", align_corners=False)
        detail = self.detail_stem(self.edge_features(images))
        residual = self.detail_head(self.detail_fusion(torch.cat((semantic, detail), dim=1)))
        return logits + 0.5 * residual
