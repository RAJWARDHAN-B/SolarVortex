"""Fixed splits for the controlled leakage and unseen-source experiments."""

from collections import defaultdict
from pathlib import Path
import random
import re

from datasets.folds import FOLD_COUNT, MISALIGNED_MASKS, _pairs, fold_split, module_group
from datasets.module_split import SplitSamples, _base_name, _module_id

LEAKAGE_SPLITS = ("leakage_clean", "leakage_related")
SOURCE_SPLIT = "source_holdout"
MATCHED_SOURCE_SPLIT = "source_matched"
HOLDOUT_SOURCES = ("CSIR", "ARTS", "CFVS")
SHIFT_SPLITS = (*LEAKAGE_SPLITS, SOURCE_SPLIT, MATCHED_SOURCE_SPLIT)
_POSITION = re.compile(r"(?:ARTS|CSIR|CFVS)_\d+_r(\d+)_c(\d+)\.png")


def source(name: str) -> str:
    return name.split("_", 1)[0]


def leakage_pair(root: Path, fold: int) -> tuple[SplitSamples, SplitSamples]:
    fixed = fold_split(root, fold)
    clean = {p.name: (p, q) for p, q in fixed["train"] if p.name == _base_name(p.name)}
    test = {p.name: (p, q) for p, q in fixed["test"]}
    by_group: dict[str, list[str]] = defaultdict(list)
    for name in test:
        by_group[module_group(name)].append(name)
    rng = random.Random(42 + fold)
    donors = []
    for group, members in sorted(by_group.items()):
        # Don't intervene on known repeats, uncertain module IDs, or repeated cell positions.
        positions = [_POSITION.fullmatch(name) for name in members]
        if any(_module_id(name) != group for name in members) or any(match is None for match in positions):
            continue
        if len({tuple(map(int, match.groups())) for match in positions if match is not None}) != len(members):
            continue
        aligned = sorted(set(members) - MISALIGNED_MASKS)
        if len(aligned) >= 2:
            donors.append(rng.choice(aligned))
    if not donors:
        raise ValueError(f"Fold {fold} has no eligible same-module donors")

    related = clean.copy()
    for prefix in sorted({source(name) for name in donors}):
        added = [name for name in donors if source(name) == prefix]
        pool = sorted(name for name in clean if source(name) == prefix)
        if len(pool) < len(added):
            raise ValueError(f"Fold {fold} lacks {prefix} controls for {len(added)} donors")
        for name in rng.sample(pool, len(added)):
            del related[name]
        for name in added:
            related[name] = test.pop(name)
    held_out = sorted(test.items())
    return (
        {"train": [pair for _, pair in sorted(clean.items())], "test": [pair for _, pair in held_out]},
        {"train": [pair for _, pair in sorted(related.items())], "test": [pair for _, pair in held_out]},
    )


def source_holdout(root: Path, index: int) -> SplitSamples:
    if index not in range(len(HOLDOUT_SOURCES)):
        raise ValueError(f"Source index must be between 0 and {len(HOLDOUT_SOURCES) - 1}")
    held_out = HOLDOUT_SOURCES[index]
    originals, _ = _pairs(root)
    samples: SplitSamples = {"train": [], "test": []}
    for name, pair in sorted(originals.items()):
        if source(name) == held_out:
            samples["test"].append(pair)
        elif name not in MISALIGNED_MASKS:
            samples["train"].append(pair)
    if not all(samples.values()):
        raise ValueError(f"Source holdout for {held_out} requires nonempty training and test sets")
    return samples


def source_matched(root: Path, index: int) -> SplitSamples:
    """Replace other-source originals with target-source originals from training folds only."""
    source_index, fold = divmod(index, FOLD_COUNT)
    unseen = source_holdout(root, source_index)
    prefix = HOLDOUT_SOURCES[source_index]
    fixed = fold_split(root, fold)
    added = [(p, q) for p, q in fixed["train"] if source(p.name) == prefix and p.name == _base_name(p.name)]
    test = [(p, q) for p, q in fixed["test"] if source(p.name) == prefix]
    if not added or not test or len(added) >= len(unseen["train"]):
        raise ValueError(f"Cannot construct matched training sets for {prefix} fold {fold}")
    removed = set(random.Random(42 + index).sample(unseen["train"], len(added)))
    core = [pair for pair in unseen["train"] if pair not in removed]
    return {"train": sorted(core + added, key=lambda pair: pair[0].name), "test": test}
