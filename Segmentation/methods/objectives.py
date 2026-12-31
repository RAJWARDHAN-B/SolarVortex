from __future__ import annotations

import torch
import torch.nn.functional as functional

from methods.models import TopoELSeg
from training.losses import FOCUS_LABELS, SegmentationObjective

TEMPERATURE = 2.0
DISTILL_WEIGHT = 1.0
THIN_EXTRA = 4.0
LATTICE_WEIGHT = 0.2


def distillation(student, teacher, valid, thin=False):
    """Pixel-wise KL(teacher || student); ``thin`` gives more weight where the teacher sees cracks or gridlines.

    Weights are normalized, so both versions have the same overall loss scale.
    """
    student = functional.log_softmax(student.float() / TEMPERATURE, dim=1)
    teacher_log = functional.log_softmax(teacher.float() / TEMPERATURE, dim=1)
    divergence = (teacher_log.exp() * (teacher_log - student)).sum(1) * TEMPERATURE**2
    weight = valid.float()
    if thin:
        weight = weight * (1 + THIN_EXTRA * teacher.float().softmax(1)[:, list(FOCUS_LABELS)].sum(1))
    return (divergence * weight).sum() / weight.sum().clamp_min(1)


def lattice_loss(logits, target):
    valid = (target != 255).float()
    truth = torch.stack([torch.isin(target, torch.tensor(labels, device=target.device)) for labels in TopoELSeg.LATTICE_CLASSES], 1).float()
    loss = functional.binary_cross_entropy_with_logits(logits.float(), truth, reduction="none").mean(1)
    return (loss * valid).sum() / valid.sum().clamp_min(1)


class PlannedObjective:
    """Class-weighted CE + soft Dice, with the same loss on the planned coarser decoder outputs."""

    def __init__(self, plan, device):
        self.weights = torch.tensor(plan["class_weights"], device=device)
        self.dice = SegmentationObjective("ce-dice")

    def _single(self, logits, target):
        logits = logits.float()
        parts = self.dice.components(logits, target)
        pixel = functional.cross_entropy(logits, target, ignore_index=255, reduction="none")
        weight = self.weights[target.masked_fill(target == 255, 0)] * (target != 255)
        # Divide by the valid pixels, not the weights, so rare-class batches keep their extra emphasis.
        return (pixel * weight).sum() / (target != 255).sum().clamp_min(1) + parts["soft_dice"]

    def __call__(self, logits, target, auxiliary=None):
        total, scale = self._single(logits, target), 1.0
        for stride, output in sorted((auxiliary or {}).items()):
            weight = 1 / (2 * stride)
            total = total + weight * self._single(output, target[:, ::stride, ::stride])
            scale += weight
        return total / scale


