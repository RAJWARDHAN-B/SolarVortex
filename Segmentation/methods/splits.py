"""Fresh module-grouped folds (v2) with separate train, validation and test cells.

Fold k is tested, fold k+1 is validation and the other three train. Every cell is tested once.
Build or verify with: python -m methods.splits {--write,--check}
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from datasets.folds import FOLD_COUNT, MISALIGNED_MASKS, _pairs, build_assignment, module_group

FOLDS_PATH = Path(__file__).with_name("folds_v2.json")
DATA_ROOT = Path(__file__).parents[1] / "data/BenchmarkELimages/dataset_20221008"
SPLIT_SEED = 2027


def build(root=DATA_ROOT):
    return {**build_assignment(root, seed=SPLIT_SEED), "version": 2}


def split(root, fold):
    """Return original cells only; training augmentation happens online."""
    if fold not in range(FOLD_COUNT):
        raise ValueError(f"Fold must be between 0 and {FOLD_COUNT - 1}")
    assignment = json.loads(FOLDS_PATH.read_text())["group_to_fold"]
    originals, _ = _pairs(Path(root))
    if {module_group(name) for name in originals} != set(assignment):
        raise ValueError(f"Dataset groups differ from {FOLDS_PATH.name}")
    result = {"train": [], "val": [], "test": []}
    for name in sorted(originals):
        group_fold = assignment[module_group(name)]
        part = "test" if group_fold == fold else "val" if group_fold == (fold + 1) % FOLD_COUNT else "train"
        # Known misaligned masks stay in test so scores can be reported with and without them.
        if part == "test" or name not in MISALIGNED_MASKS:
            result[part].append(originals[name])
    return result


def digest(samples):
    """Hash file names and contents so a changed dataset cannot be resumed or scored silently."""
    value = hashlib.sha256()
    for part in ("train", "val", "test"):
        for pair in samples[part]:
            value.update(f"{part}/{pair[0].name}".encode())
            for path in pair:
                value.update(hashlib.sha256(path.read_bytes()).digest())
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    built = build(args.data_root)
    if args.write:
        with FOLDS_PATH.open("x") as stream:
            stream.write(json.dumps(built, indent=2) + "\n")
    elif built != json.loads(FOLDS_PATH.read_text()):
        raise SystemExit(f"ERROR: Rebuilt folds differ from {FOLDS_PATH.name}")
    print(json.dumps(built["balance"], indent=2))


if __name__ == "__main__":
    main()
