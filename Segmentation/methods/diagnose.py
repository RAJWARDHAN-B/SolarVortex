"""Audit the two fixed controls and diagnose Adaptive using saved predictions, without training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from datasets.el_classes import CLASS_NAMES, EL10_DEFECT_NAMES, EL10_NAMES
from datasets.folds import FOLD_COUNT, MISALIGNED_MASKS
from methods.run import SETTINGS, directory_for
from methods.score import fold_scores
from methods.splits import digest, split

REPO = Path(__file__).resolve().parents[2]
ARMS = ("unet-fixed", "adaptive")
RUNS = Path("results/methods-v2")
DATA = Path("dataset/dataset_20221008")


def read_json(path):
    return json.loads(path.read_text())


def differences(first, second):
    return {key: [first.get(key), second.get(key)] for key in sorted(first.keys() | second.keys())
            if key not in first or key not in second or first[key] != second[key]}


def source_diff(first, second):
    if not first.is_dir() or not second.is_dir():
        raise FileNotFoundError(f"Expected source snapshots at {first} and {second}")
    left, right = ({p.relative_to(root) for p in root.rglob("*") if p.is_file()} for root in (first, second))
    if not left or not right:
        raise ValueError("Empty source snapshot in a fixed control")
    return sorted(str(path) for path in left ^ right) + [
        str(path) for path in sorted(left & right) if (first / path).read_bytes() != (second / path).read_bytes()
    ]


def compare_controls(topo, adaptive):
    topo_splits, adaptive_splits = (read_json(root / "split.json") for root in (topo, adaptive))
    environments = [read_json(root / "environment.json") for root in (topo, adaptive)]
    for environment in environments:
        for key in ("command", "created_utc"):
            environment.pop(key, None)
    return {
        "config_differences": differences(read_json(topo / "config.json"), read_json(adaptive / "config.json")),
        "different_partitions": sorted(differences(topo_splits, adaptive_splits)),
        "different_environment_fields": sorted(differences(*environments)),
        "different_source_files": source_diff(topo / "source", adaptive / "source"),
    }


def ratio(numerator, denominator):
    return round(int(numerator) / int(denominator), 4) if denominator else None


def defect_scores(counts):
    rows = {}
    for label in EL10_DEFECT_NAMES:
        index = EL10_NAMES.index(label)
        tp, fp, fn = counts[3 * index:3 * index + 3]
        rows[label] = {"labelled_pixels": int(tp + fn), "precision": ratio(tp, tp + fp),
                       "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn)}
    near_hit, predicted, near_found, labelled = counts[30:]
    rows["crack"].update(precision_2px=ratio(near_hit, predicted), recall_2px=ratio(near_found, labelled))
    return rows


def record_counts(shared, directory, samples, expected_digest):
    config = read_json(directory / "config.json")
    if config["data_sha256"] != expected_digest or any(config[key] != value for key, value in SETTINGS.items()):
        raise ValueError(f"Dataset or full-run settings do not match: {directory}")
    if read_json(directory / "test_metrics.json")["epoch"] != config["epochs"]:
        raise ValueError(f"Missing final-epoch evaluation: {directory}")
    prediction_root = directory / "predictions"
    if {p.name for p in prediction_root.glob("*.png")} != {image.name for image, _ in samples}:
        raise ValueError(f"Predictions do not match the test split: {directory}")
    for image, mask in samples:
        with Image.open(mask) as truth_file, Image.open(prediction_root / image.name) as pred_file:
            truth, pred = np.asarray(truth_file), np.asarray(pred_file)
            if truth.ndim != 2 or truth.shape != pred.shape:
                raise ValueError(f"Mask shapes do not match for {image.name}: {directory}")
            yield shared.count(shared.LOOKUP[truth], shared.LOOKUP[pred])


def analyze(topo, adaptive, seed):
    shared = fold_scores()
    audit, plans, records, names, folds = [], [], {arm: [] for arm in ARMS}, [], []
    for fold in range(FOLD_COUNT):
        controls = [directory_for(project / RUNS, ARMS[0], fold, seed) for project in (topo, adaptive)]
        audit.append({"fold": fold, **compare_controls(*controls)})
        samples = split(adaptive / DATA, fold)
        expected = digest(samples)
        for arm in ARMS:
            directory = directory_for(adaptive / RUNS, arm, fold, seed)
            records[arm].extend(record_counts(shared, directory, samples["test"], expected))
            if arm == "adaptive":
                plan = read_json(directory / "plan.json")["plan"]
                plans.append({"fold": fold, **plan, "class_names": CLASS_NAMES})
        names.extend(image.name for image, _ in samples["test"])
        folds.extend([fold] * len(samples["test"]))
    counts = {arm: np.stack(values) for arm, values in records.items()}

    def report(keep):
        return {"cells": int(keep.sum()), **{arm: defect_scores(values[keep].sum(0)) for arm, values in counts.items()}}

    sources = np.array([name.split("_", 1)[0] for name in names])
    fold_ids = np.array(folds)
    aligned = ~np.isin(names, list(MISALIGNED_MASKS))
    return {
        "seed": seed,
        "control_audit": {"comparison_order": ["topo", "adaptive"], "by_fold": audit},
        "adaptive_diagnostics": {
            "plans": plans,
            "all_cells": report(np.ones(len(names), dtype=bool)),
            "without_misaligned": report(aligned),
            "by_fold_without_misaligned": {str(fold): report(aligned & (fold_ids == fold))
                                           for fold in range(FOLD_COUNT)},
            "by_source_without_misaligned": {source: report(aligned & (sources == source))
                                             for source in sorted(set(sources))},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topo", type=Path, default=REPO / "TopoEL-Seg")
    parser.add_argument("--adaptive", type=Path, default=REPO / "Adaptive EL-Seg")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(analyze(args.topo, args.adaptive, args.seed), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
