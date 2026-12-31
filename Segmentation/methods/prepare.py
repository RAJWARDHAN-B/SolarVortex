"""Materialize a separate, originals-only BenchmarkELimages copy for an experiment."""

import argparse
import filecmp
from pathlib import Path
import shutil
import tempfile

from datasets.folds import _pairs
from methods.splits import DATA_ROOT


def prepare(source: Path, destination: Path) -> int:
    if destination.is_symlink() or source.resolve() == destination.resolve():
        raise ValueError(f"Dataset destination must be a separate directory: {destination}")
    originals, _ = _pairs(source)
    if not originals:
        raise ValueError(f"No labelled BenchmarkELimages cells found at {source}")
    if destination.exists():
        existing, augmented = _pairs(destination)
        if augmented or existing.keys() != originals.keys() or any(
            not filecmp.cmp(original, copied, shallow=False)
            for name, pair in originals.items()
            for original, copied in zip(pair, existing[name])
        ):
            raise ValueError(f"Existing dataset differs from the original labelled cells: {destination}")
        return len(originals)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=destination.parent) as temp:
        staging = Path(temp) / destination.name
        for pair in originals.values():
            for original in pair:
                target = staging / original.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, target)
        staging.rename(destination)
    return len(originals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--source", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    count = prepare(args.source, args.destination)
    print(f"Dataset ready: {count} original image/mask pairs in {args.destination}")


if __name__ == "__main__":
    main()
