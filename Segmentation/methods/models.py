"""Networks for the TopoEL-Seg and Adaptive EL-Seg experiments."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as functional

from datasets.el_classes import NUM_CLASSES
from models.custom.solar_unet import SolarUNet, normalization


class LatticeFeatures(nn.Module):
    """Deterministic row/column structure of a rectified cell, computed from the image alone.

    Channels: column profile, row profile, image minus column profile, image minus row profile, distance to
    the nearest image edge. Busbars and gridlines appear in the profiles; cracks remain in the residuals.
    """

    channels = 5

    def forward(self, images):
        height, width = images.shape[-2:]
        column = images.mean(dim=2, keepdim=True).expand_as(images)
        row = images.mean(dim=3, keepdim=True).expand_as(images)
        y = torch.linspace(0, 1, height, device=images.device, dtype=images.dtype)
        x = torch.linspace(0, 1, width, device=images.device, dtype=images.dtype)
        edge = 2 * torch.minimum(torch.minimum(y, 1 - y)[:, None], torch.minimum(x, 1 - x)[None])
        return torch.cat((column, row, images - column, images - row, edge.expand_as(images)), dim=1)


class TopoELSeg(SolarUNet):
    """SolarUNet with a class/pixel detail gate that can also see a predicted lattice.

    With ``lattice=False`` the lattice channels are replaced by copies of the image and the auxiliary loss is
    off, giving a control with exactly the same parameters and operations.
    """

    LATTICE_CLASSES = ((4, 9), (5, 21))  # ribbons + busbars; border + frame edge

    def __init__(self, lattice, classes=NUM_CLASSES, pretrained=False):
        super().__init__(classes, "fixed", pretrained, normalize_encoder=True)
        self.lattice = lattice
        self.lattice_features = LatticeFeatures()
        self.lattice_stem = nn.Sequential(
            nn.Conv2d(LatticeFeatures.channels, 16, 3, padding=1, bias=False), normalization(16), nn.SiLU(inplace=True))
        self.lattice_head = nn.Conv2d(16 + 32, len(self.LATTICE_CLASSES), 1)
        self.gate = nn.Sequential(
            nn.Conv2d(32 + 32 + 16 + len(self.LATTICE_CLASSES), 32, 1, bias=False), normalization(32),
            nn.SiLU(inplace=True), nn.Conv2d(32, classes, 1))
        nn.init.normal_(self.gate[-1].weight, std=0.01)
        nn.init.constant_(self.gate[-1].bias, -2.0)

    def forward(self, images):
        features = self.encoder((images - 0.449) / 0.226)[::-1]
        decoded = self.context(features[0])
        for block, skip in zip(self.decoder, features[1:]):
            decoded = block(decoded, skip)
        semantic = self.semantic_refine(functional.interpolate(decoded, size=images.shape[-2:], mode="bilinear", align_corners=False))
        detail = self.detail_refine(torch.cat((semantic, self.detail_stem(self.edge_features(images))), dim=1))
        structure = self.lattice_features(images) if self.lattice else images.expand(-1, LatticeFeatures.channels, -1, -1)
        structure = self.lattice_stem(structure)
        lattice_logits = self.lattice_head(torch.cat((structure, semantic), dim=1))
        gate = self.gate(torch.cat((semantic, detail, structure, lattice_logits.sigmoid()), dim=1)).sigmoid()
        logits = self.semantic_head(semantic) + gate * self.detail_head(detail)
        return {"logits": logits, "lattice": lattice_logits} if self.training and self.lattice else logits


class DeepSupervisedUNet(SolarUNet):
    """The plain SolarUNet plus training-only heads at the decoder strides chosen by the plan."""

    def __init__(self, strides, classes=NUM_CLASSES, pretrained=False):
        super().__init__(classes, "plain", pretrained, normalize_encoder=True)
        channels = {16: 256, 8: 128, 4: 64, 2: 32}
        self.strides = tuple(strides)
        self.auxiliary = nn.ModuleDict({str(stride): nn.Conv2d(channels[stride], classes, 1) for stride in self.strides})

    def forward(self, images):
        features = self.encoder((images - 0.449) / 0.226)[::-1]
        decoded, auxiliary = features[0], {}
        for stride, block, skip in zip((16, 8, 4, 2), self.decoder, features[1:]):
            decoded = block(decoded, skip)
            if self.training and stride in self.strides:
                auxiliary[stride] = self.auxiliary[str(stride)](decoded)
        semantic = self.semantic_refine(functional.interpolate(decoded, size=images.shape[-2:], mode="bilinear", align_corners=False))
        logits = self.semantic_head(semantic)
        return {"logits": logits, "auxiliary": auxiliary} if self.training else logits
