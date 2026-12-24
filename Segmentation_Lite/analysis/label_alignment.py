"""Find training/validation label masks that do not line up with their images, and their effect on scores.

The blank border of an image should match the "padding" class of its mask. Images without
padding cannot be checked this way. The held-out test split is deliberately not inspected.
Run from Segmentation/ without changing the project environment:

uv run --no-project --python 3.11 --with numpy,pillow,matplotlib \\
    python ../Segmentation_Lite/analysis/label_alignment.py
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import matplotlib
import numpy as np
from PIL import Image

sys.path.insert(0, ".")
from datasets.el_classes import EL10_LUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("data/BenchmarkELimages/dataset_20221008")
SPLITS = Path("results/runs/solar-vortex-lite-mnv3l/capacity-pretrained-focus-b8-seed42/splits.json")
OUTPUT = Path(__file__).resolve().parent / "label_alignment"
AUGMENTED = re.compile(r"^(flip_180_|mirror_180_|rotate_180_)")
PADDING, THRESHOLD = 7, 3
# Flagged by the padding check, then confirmed by viewing mask outlines over the image.
CONFIRMED = {
    "CSIR_00092_r12_c5.png", "CSIR_00094_r16_c5.png", "ARTS_00023_r8_c1.png", "ARTS_00008_r4_c1.png",
    "ARTS_00059_r1_c1.png", "CSIR_00057_r8_c6.png", "CSIR_00117_r8_c1.png", "ARTS_00040_r10_c6.png",
}
RUNS = {
    "DeepLabV3+/R34 pretrained": "deeplabv3plus/capacity-pretrained-focus-b8-seed42",
    "Lite-MNV3-S pretrained": "solar-vortex-lite-mnv3s/capacity-pretrained-focus-b8-seed42",
    "Lite-MNV3-L pretrained": "solar-vortex-lite-mnv3l/capacity-pretrained-focus-b8-seed42",
    "DeepLabV3+/MNV3-L pretrained": "deeplabv3plus-mnv3l/capacity-pretrained-focus-b8-seed42",
    "DeepLabV3+/R34 scratch CE+Dice": "deeplabv3plus/lite-explore-cedice-b8-seed42",
    "U-Net++ scratch CE+Dice": "unetpp/ce-dice-seed42",
}


def borders(mask):
    """Number of fully padded rows/columns at the top, bottom, left and right."""
    rows, columns = mask.mean(1) > 0.98, mask.mean(0) > 0.98
    return [next((i for i, value in enumerate(line) if not value), len(line))
            for line in (rows, rows[::-1], columns, columns[::-1])]


def scores(confusion):
    union = confusion.sum(1)
    iou = confusion[:, 0] / np.maximum(union, 1)
    f1 = 2 * confusion[:, 0] / np.maximum(2 * confusion[:, 0] + confusion[:, 1] + confusion[:, 2], 1)
    return {"defect_miou": round(float(iou[4:10][union[4:10] > 0].mean()), 4),
            "thin_f1": round(float((f1[4] + f1[6]) / 2), 4), "crack_f1": round(float(f1[4]), 4),
            "inactive_iou": round(float(iou[5]), 4)}


def main():
    samples = json.loads(SPLITS.read_text())["samples"]
    flagged, paths, checked, padded, copies = [], {}, 0, 0, 0
    for split in ("train", "val"):
        for row in samples[split]:
            image_path, mask_path = (Path(value) for value in (row if isinstance(row, list) else row.values()))
            image_path = DATA / image_path.parent.name / image_path.name
            mask_path = DATA / mask_path.parent.name / mask_path.name
            original = AUGMENTED.sub("", image_path.name)
            if image_path.name != original:
                copies += original in CONFIRMED
                continue
            paths[original] = (split, image_path, mask_path)
            image, mask = np.array(Image.open(image_path).convert("L")), np.array(Image.open(mask_path))
            seen, labelled = borders(image >= 254), borders(mask == PADDING)
            checked += 1
            padded += max(*seen, *labelled) > THRESHOLD
            difference = max(abs(a - b) for a, b in zip(seen, labelled))
            if difference > THRESHOLD:
                flagged.append({"image": original, "split": split, "difference_px": difference,
                                "confirmed_misaligned": original in CONFIRMED,
                                "crack_pixels": int(np.isin(mask, (10, 14)).sum())})
    flagged.sort(key=lambda item: -item["difference_px"])
    if not CONFIRMED <= {item["image"] for item in flagged}:
        raise SystemExit("A confirmed image is no longer flagged")

    lookup = np.full(256, 255, np.uint8)
    lookup[:29] = EL10_LUT
    validation = sorted(name for name, (split, *_) in paths.items() if split == "val")
    truths = {name: lookup[np.array(Image.open(paths[name][2]))] for name in validation}
    effect = {}
    for label, run in RUNS.items():
        report = sorted(Path("results/runs", run, "evaluation").glob("val-*/predictions"))[-1]
        saved = {path.name: path for path in report.rglob("*.png")}
        counts = {}
        for name, truth in truths.items():
            prediction, valid = lookup[np.array(Image.open(saved[name]))], truth != 255
            counts[name] = np.array([[((prediction == c) & (truth == c)).sum(),
                                      ((prediction == c) & (truth != c) & valid).sum(),
                                      ((prediction != c) & (truth == c)).sum()] for c in range(10)])
        effect[label] = {"all_74": scores(sum(counts.values())),
                         "without_2_misaligned": scores(sum(v for k, v in counts.items() if k not in CONFIRMED))}
    affected = [name for name in validation if name in CONFIRMED]
    share = {group: round(float(sum((truths[n] == c).sum() for n in affected) / sum((t == c).sum() for t in truths.values())), 3)
             for group, c in (("crack", 4), ("inactive", 5), ("gridline", 6))}
    result = {"originals_checked": checked, "originals_with_padding": padded, "flagged": flagged,
              "confirmed": {s: sum(paths[n][0] == s for n in CONFIRMED) for s in ("train", "val")},
              "augmented_training_copies_of_confirmed": copies, "validation_pixel_share_of_misaligned": share,
              "score_note": "Native argmax masks mapped to EL-10; differs slightly from reported summed-probability scores",
              "effect_on_validation_scores": effect}
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "flagged"}, indent=2))

    figure, axes = plt.subplots(2, 4, figsize=(16, 8))
    for axis, name in zip(axes.flat, sorted(CONFIRMED)):
        split, image_path, mask_path = paths[name]
        mask = np.array(Image.open(mask_path))
        axis.imshow(Image.open(image_path).convert("L"), cmap="gray")
        for classes, colour in (((1, 2, 3), "orange"), ((4,), "lime"), ((10, 14), "red"), ((PADDING,), "cyan")):
            chosen = np.isin(mask, classes)
            if chosen.any():
                axis.contour(chosen, levels=[0.5], colors=colour, linewidths=1)
        axis.set_title(f"{name} ({split})", fontsize=9)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(OUTPUT / "misaligned.png", dpi=90)


if __name__ == "__main__":
    main()
