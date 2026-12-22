from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as functional

from datasets.el_classes import CLASS_NAMES


FOCUS_LABELS = tuple(CLASS_NAMES.index(name) for name in ("crack_rbn_edge", "crack", "gridline"))


class SegmentationObjective(nn.Module):
    """Optional CE + batch soft Dice over GT-present foreground classes."""

    def __init__(self, name: str = "ce", ignore_index: int = 255, *, focus_extra: float = 3.0, dice_weight: float = 1.0):
        super().__init__()
        if name not in ("ce", "ce-dice", "ce-dice-focus"):
            raise ValueError(f"Unknown segmentation objective: {name}")
        self.name = name
        self.ignore_index = ignore_index
        if not math.isfinite(focus_extra) or focus_extra < 0 or not math.isfinite(dice_weight) or dice_weight < 0:
            raise ValueError("Loss weights must be finite and nonnegative")
        self.focus_extra = focus_extra
        self.dice_weight = dice_weight

    def components(self, logits: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        valid = target != self.ignore_index
        zero = logits.sum() * 0
        if not bool(valid.any()):
            return {"total": zero, "cross_entropy": zero, "soft_dice": zero, "focus_ce": zero}
        cross_entropy = functional.cross_entropy(logits, target, ignore_index=self.ignore_index)
        dice_loss = zero
        focus_ce = zero
        if self.name == "ce-dice-focus":
            if logits.shape[1] != len(CLASS_NAMES):
                raise ValueError("ce-dice-focus requires EL-29 logits")
            pixel_ce = functional.cross_entropy(logits, target, ignore_index=self.ignore_index, reduction="none")
            focused = torch.zeros_like(valid)
            for label in FOCUS_LABELS:
                focused |= target == label
            focus_ce = self.focus_extra * pixel_ce[focused].sum() / valid.sum()
        if self.name in ("ce-dice", "ce-dice-focus"):
            labels = target.masked_fill(~valid, 0)
            truth = functional.one_hot(labels, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
            truth = truth * valid.unsqueeze(1)
            probabilities = logits.float().softmax(dim=1) * valid.unsqueeze(1)
            dimensions = (0, 2, 3)
            support = truth.sum(dim=dimensions)
            included = support > 0
            included[0] = False
            if bool(included.any()):
                intersection = (probabilities * truth).sum(dim=dimensions)
                denominator = probabilities.sum(dim=dimensions) + support
                dice_loss = 1 - ((2 * intersection[included] + 1e-5) / (denominator[included] + 1e-5)).mean()
        return {"total": cross_entropy + self.dice_weight * dice_loss + focus_ce, "cross_entropy": cross_entropy, "soft_dice": dice_loss, "focus_ce": focus_ce}

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.components(logits, target)["total"]