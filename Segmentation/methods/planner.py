"""Adaptive EL-Seg: measure the training cells, then derive the training recipe by fixed rules.

Only training cells are read. The thresholds are constants chosen before any run was scored.
"""

from __future__ import annotations

import numpy as np

from datasets.el_classes import CLASS_NAMES, DEFECT_LABELS, EL10_GROUPS, NUM_CLASSES

THIN_WIDTH = 8.0       # pixels; defect classes narrower than this count as thin
MAX_CLASS_WEIGHT = 5.0
MAX_IMAGE_WEIGHT = 4.0
THIN_WEIGHT_FLOOR = 4.0


def with_thin_weight_floor(plan):
    weights = plan["class_weights"].copy()
    for name in ("crack", "gridline"):
        for label in EL10_GROUPS[name]:
            weights[label] = max(weights[label], THIN_WEIGHT_FLOOR)
    return {**plan, "class_weights": weights}


def _width(mask):
    """Approximate mean width: twice the area over the number of boundary pixels."""
    padded = np.pad(mask, 1)
    interior = padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return 2 * mask.sum() / max(1, (mask & ~interior).sum())


def fingerprint(images, masks):
    """images: float arrays in [0, 1]; masks: EL-29 labels with 255 ignored."""
    pixels, cells = np.zeros(NUM_CLASSES), np.zeros(NUM_CLASSES, int)
    widths = [[] for _ in range(NUM_CLASSES)]
    means, contrasts, noise, vertical = [], [], [], []
    ignored = total = 0
    for image, mask in zip(images, masks):
        counts = np.bincount(mask[mask != 255], minlength=NUM_CLASSES)
        pixels += counts
        cells += counts > 0
        ignored += int((mask == 255).sum())
        total += mask.size
        for label in np.flatnonzero(counts):
            widths[label].append(_width(mask == label))
        means.append(image.mean())
        contrasts.append(image.std())
        # Robust noise estimate: the median absolute diagonal second difference is insensitive to edges.
        second = image[1:, 1:] - image[1:, :-1] - image[:-1, 1:] + image[:-1, :-1]
        noise.append(np.median(np.abs(second)) / (0.6745 * 2))
        # Long straight lines survive averaging along their own direction.
        across, down = np.abs(np.diff(image.mean(0))).mean(), np.abs(np.diff(image.mean(1))).mean()
        vertical.append(across > down)
    share = float(np.mean(vertical))
    return {
        "cells": len(means), "shape": list(masks[0].shape), "ignored_fraction": ignored / total,
        "class_pixels": pixels.astype(int).tolist(), "class_cells": cells.tolist(),
        "class_width": [float(np.median(values)) if values else None for values in widths],
        "intensity_mean": float(np.mean(means)), "intensity_mean_sd": float(np.std(means)),
        "contrast_mean": float(np.mean(contrasts)), "contrast_sd": float(np.std(contrasts)),
        "noise_sd": float(np.median(noise)), "dominant_orientation_share": max(share, 1 - share),
    }


def make_plan(stats):
    pixels, cells = np.array(stats["class_pixels"], float), np.array(stats["class_cells"], float)
    seen = pixels > 0
    frequency = pixels / pixels.sum()
    weights = np.ones(NUM_CLASSES)
    weights[seen] = np.maximum((np.median(frequency[seen]) / frequency[seen]) ** 0.5, 1.0)
    width = [value if value is not None else np.inf for value in stats["class_width"]]
    thin = [label for label in DEFECT_LABELS if seen[label] and width[label] < THIN_WIDTH]
    for label in thin:  # A one-pixel error costs a narrow class more of its area.
        weights[label] *= THIN_WIDTH / width[label]
    weights = np.minimum(weights, MAX_CLASS_WEIGHT)
    image_weight = np.ones(NUM_CLASSES)
    image_weight[seen] = np.clip((stats["cells"] / 10 / cells[seen]) ** 0.5, 1.0, MAX_IMAGE_WEIGHT)
    narrowest = min((width[label] for label in thin), default=THIN_WIDTH)
    return {
        "class_weights": weights.round(4).tolist(),
        "thin_classes": [CLASS_NAMES[label] for label in thin],
        "image_class_weights": image_weight.round(4).tolist(),
        # Below this resolution the narrowest class is less than half a pixel wide and mostly disappears.
        "supervision_strides": [stride for stride in (2, 4, 8) if stride <= 2 * narrowest],
        "rotate_90": stats["dominant_orientation_share"] < 0.9,
        "brightness": round(min(0.2, stats["intensity_mean_sd"] / 2), 4),
        "contrast": round(min(0.4, stats["contrast_sd"] / stats["contrast_mean"] / 2), 4),
        "noise": round(min(0.05, stats["noise_sd"]), 4),
    }


def image_weights(masks, plan):
    """Sampling weight of each training cell: the largest weight among the classes it contains."""
    table = np.array(plan["image_class_weights"])
    return np.array([table[np.unique(mask[mask != 255])].max() for mask in masks])
