"""Five leakage-safe folds for BenchmarkELimages ``dataset_20221008``.

``_module_id`` treats every filename number as a separate module. A review on 2026-12-25 found that this misses
repeated photographs and panels named elsewhere in the filename, so ``module_group`` merges them. The committed
``folds_v1.json`` is the frozen assignment; it was balanced on labels only, before any fold was trained.

Rebuild and compare with: python -m datasets.folds --check
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image

from datasets.el_classes import EL10_LUT, EL10_NAMES
from datasets.module_split import SplitSamples, _base_name, _module_id

FOLD_COUNT = 5
FOLDS_PATH = Path(__file__).with_name("folds_v1.json")
_NUMBERED = re.compile(r"^([A-Z]+)_(\d+)")
# Filename-number ranges merged because the same cells reappear within them. Ranges are deliberately wider than
# the confirmed repeats: numbers from different modules interleave in the early CFVS series.
_REPEATED_RANGES = {"CFVS": ((1, 46), (102, 103), (119, 128))}
_REPEATED_PAIRS = {"ARTS_00097": "ARTS_00005", "ARTS_00081": "ARTS_00020"}
# Label masks visibly shifted or stretched against their image. Never used for training; kept in the test folds
# so results can be reported with and without them.
MISALIGNED_MASKS = frozenset({
    "ARTS_00008_r4_c1.png", "ARTS_00009_r4_c1.png", "ARTS_00023_r8_c1.png", "ARTS_00040_r10_c6.png",
    "ARTS_00059_r1_c1.png", "CSIR_00057_r8_c6.png", "CSIR_00069_r7_c1.png", "CSIR_00070_r7_c2.png",
    "CSIR_00070_r8_c4.png", "CSIR_00071_r2_c2.png", "CSIR_00092_r12_c5.png", "CSIR_00094_r16_c5.png",
    "CSIR_00117_r8_c1.png",
})


def module_group(filename: str) -> str:
    """Return the group that must stay in one fold."""
    base = _base_name(filename)
    module = _module_id(base)
    match = _NUMBERED.match(base)
    if match is None:
        return module
    source, number = match.group(1), int(match.group(2))
    if source == "BMRK":  # Single cells without a module name; keep them together to be safe.
        return "BMRK"
    if source == "SDLE":  # SDLE_00224_A1-DH3000-... is a cell from panel A1.
        return f"SDLE_{base.split('_')[2].split('-')[0]}"
    for first, last in _REPEATED_RANGES.get(source, ()):
        if first <= number <= last:
            return f"{source}_{first:05d}-{last:05d}"
    return _REPEATED_PAIRS.get(module, module)


def _pairs(root: Path):
    originals, augmented = {}, defaultdict(list)
    for split in ("train", "val", "test"):
        for image in sorted((root / f"el_images_{split}").glob("*.png")):
            mask = root / f"el_masks_{split}" / image.name
            if not mask.is_file():
                raise FileNotFoundError(f"Missing mask for {image}")
            base = _base_name(image.name)
            if base != image.name:
                augmented[base].append((image, mask))
            elif base in originals:
                raise ValueError(f"Duplicate original cell image: {base}")
            else:
                originals[base] = (image, mask)
    if set(augmented) - set(originals):
        raise ValueError("Augmented images have no original counterpart")
    return originals, augmented


def fold_split(dataset_root: str | Path, fold: int) -> SplitSamples:
    """Train on four folds, test on the fifth. There is no validation split: runs use the final epoch."""
    if fold not in range(FOLD_COUNT):
        raise ValueError(f"Fold must be between 0 and {FOLD_COUNT - 1}")
    assignment = json.loads(FOLDS_PATH.read_text())["group_to_fold"]
    originals, augmented = _pairs(Path(dataset_root))
    unknown = {module_group(name) for name in originals} ^ set(assignment)
    if unknown:
        raise ValueError(f"Dataset groups differ from {FOLDS_PATH.name}: {sorted(unknown)[:5]}")
    samples: SplitSamples = {"train": [], "test": []}
    for name, pair in originals.items():
        if assignment[module_group(name)] == fold:
            samples["test"].append(pair)
        elif name not in MISALIGNED_MASKS:
            samples["train"] += [pair, *augmented.get(name, ())]
    for rows in samples.values():
        rows.sort(key=lambda pair: pair[0].name)
    return samples


def build_assignment(dataset_root: str | Path, restarts: int = 3000, seed: int = 0) -> dict:
    """Balance cells, sources and defect groups across folds, using labels only."""
    originals, _ = _pairs(Path(dataset_root))
    lookup = np.full(256, 255, np.uint8)
    lookup[: len(EL10_LUT)] = EL10_LUT
    sources = sorted({name.split("_")[0] for name in originals})
    features = ["cells", *(f"{name} images" for name in EL10_NAMES[4:]), *(f"{name} cells" for name in sources)]
    totals: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(features)))
    for name, (_, mask_path) in originals.items():
        present = np.bincount(lookup[np.asarray(Image.open(mask_path))].ravel(), minlength=256) > 0
        totals[module_group(name)] += np.concatenate(
            ([1], present[4:10], [name.split("_")[0] == source for source in sources])).astype(float)
    groups = sorted(totals)
    values = np.array([totals[group] for group in groups])
    scaled = values / values.sum(0)
    weights = np.array([4.0] + [2.0] * 6 + [0.5] * len(sources))
    rng, best_cost, best = random.Random(seed), float("inf"), None
    for _ in range(restarts):
        order = sorted(range(len(groups)), key=lambda i: -scaled[i].max() * rng.uniform(0.5, 1.5))
        load, chosen = np.zeros((FOLD_COUNT, len(features))), [0] * len(groups)
        for index in order:
            costs = ((((load + scaled[index]) ** 2) - load**2) * weights).sum(1)
            chosen[index] = int(costs.argmin())
            load[chosen[index]] += scaled[index]
        cost = float((((load - 1 / FOLD_COUNT) ** 2) * weights).sum())
        if cost < best_cost:
            best_cost, best = cost, chosen
    folds = [{"fold": fold, "groups": sum(value == fold for value in best),
              **{name: int(count) for name, count in zip(features, values[np.array(best) == fold].sum(0))}}
             for fold in range(FOLD_COUNT)]
    return {"version": 1, "dataset": "dataset_20221008", "seed": seed, "restarts": restarts, "balance": folds,
            "group_to_fold": dict(zip(groups, best))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).parents[1] / "data/BenchmarkELimages/dataset_20221008")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="Rebuild and compare with the frozen file")
    action.add_argument("--write", action="store_true", help="Create the file; refuses to overwrite")
    args = parser.parse_args()
    built = build_assignment(args.data_root)
    if args.write:
        with FOLDS_PATH.open("x") as stream:
            stream.write(json.dumps(built, indent=2) + "\n")
    elif built != json.loads(FOLDS_PATH.read_text()):
        raise SystemExit(f"ERROR: Rebuilt folds differ from {FOLDS_PATH.name}")
    print(json.dumps(built["balance"], indent=2))


if __name__ == "__main__":
    main()
