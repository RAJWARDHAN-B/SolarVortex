"""Show modules photographed repeatedly under different filename numbers, and count the hidden overlap this causes.

Candidates came from matching texture at the same row/column position, then viewing each pair. Some merged ranges
in datasets/folds.py are wider than the confirmed repeats, so the counts below are upper bounds.
Run from Segmentation/: uv run --no-project --python 3.11 --with numpy,pillow,matplotlib \\
    python ../Segmentation_Lite/analysis/repeated_modules.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
from PIL import Image

sys.path.insert(0, ".")
from datasets.folds import MISALIGNED_MASKS, module_group
from datasets.module_split import _base_name, _module_id, module_grouped_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("data/BenchmarkELimages/dataset_20221008")
OUTPUT = Path(__file__).resolve().parent / "repeated_modules"
CONFIRMED = {
    "CFVS r7_c4": ("CFVS_00010_r7_c4", "CFVS_00012_r7_c4", "CFVS_00013_r7_c4", "CFVS_00015_r7_c4", "CFVS_00016_r7_c4"),
    "CFVS r4_c4": ("CFVS_00018_r4_c4", "CFVS_00020_r4_c4", "CFVS_00022_r4_c4", "CFVS_00027_r4_c4", "CFVS_00031_r4_c4"),
    "CFVS r8_c4": ("CFVS_00032_r8_c4", "CFVS_00033_r8_c4", "CFVS_00035_r8_c4", "CFVS_00037_r8_c4", "CFVS_00046_r8_c4"),
    "CFVS pairs": ("CFVS_00003_r5_c5", "CFVS_00006_r5_c5", "CFVS_00024_r3_c3", "CFVS_00030_r3_c3"),
    "CFVS more pairs": ("CFVS_00102_r6_c6", "CFVS_00103_r6_c6", "CFVS_00119_r1_c2", "CFVS_00128_r1_c2"),
    "ARTS pairs": ("ARTS_00005_r4_c5", "ARTS_00097_r4_c5", "ARTS_00020_r5_c1", "ARTS_00081_r5_c1"),
}


def main():
    originals = {split: {path.name: path for path in (DATA / f"el_images_{split}").glob("*.png")
                         if _base_name(path.name) == path.name} for split in ("train", "val", "test")}
    paths = {name: path for group in originals.values() for name, path in group.items()}
    grouped = {split: {image.name for image, _ in rows if _base_name(image.name) == image.name}
               for split, rows in module_grouped_split(DATA, 42).items()}
    result = {"cells": len(paths), "filename_modules": len({_module_id(name) for name in paths}),
              "merged_groups": len({module_group(name) for name in paths}), "misaligned_masks": len(MISALIGNED_MASKS),
              "cells_possibly_sharing_a_module_with_training": {}}
    for label, splits in (("official", originals), ("module_grouped_seed42", grouped)):
        for held_out in ("val", "test"):
            entry = {"cells": len(splits[held_out])}
            for key, rule in (("by_filename_number", _module_id), ("by_merged_group", module_group)):
                training = {rule(name) for name in splits["train"]}
                shared = [name for name in splits[held_out] if rule(name) in training]
                entry[key] = len(shared)
            entry["by_merged_group_without_BMRK"] = sum(not name.startswith("BMRK") for name in shared)
            result["cells_possibly_sharing_a_module_with_training"][f"{label}_{held_out}"] = entry
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

    figure, axes = plt.subplots(len(CONFIRMED), 5, figsize=(12.5, 15))
    for axis in axes.flat:
        axis.axis("off")
    for row, names in zip(axes, CONFIRMED.values()):
        for axis, name in zip(row, names):
            axis.imshow(Image.open(paths[f"{name}.png"]).convert("L"), cmap="gray")
            axis.set_title(name, fontsize=9)
    figure.tight_layout()
    figure.savefig(OUTPUT / "examples.png", dpi=90)


if __name__ == "__main__":
    main()
