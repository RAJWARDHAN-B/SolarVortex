"""Score the five-fold runs. The rules here were fixed on 2026-12-25, before any fold was trained.

Main measure: thin F1 (mean of crack and gridline F1) pooled over all 695 cells, from the saved native masks mapped
to EL-10. Differences use a paired bootstrap over module groups. Everything else is secondary. Scores computed by
summing class probabilities are in the launcher's pooled.csv and can differ slightly.

Run from Segmentation/ with the project environment: python ../Segmentation_Lite/analysis/fold_scores.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as functional

sys.path.insert(0, ".")
from datasets.el_classes import EL10_LUT, EL10_NAMES
from datasets.folds import FOLD_COUNT, MISALIGNED_MASKS, fold_split, module_group

DATA = Path("data/BenchmarkELimages/dataset_20221008")
RUNS = Path("results/runs")
RUN_NAME = "folds-v1-pretrained-focus-b8-seed42-fold{fold}"
OUTPUT = Path(__file__).resolve().parent / "fold_scores"
MODELS = {"U-Net++": "unetpp", "Lite-MNV3-L": "solar-vortex-lite-mnv3l",
          "DeepLabV3+/R34": "deeplabv3plus", "DeepLabV3+/MNV3-L": "deeplabv3plus-mnv3l"}
# The first comparison isolates the decoder: same encoder and starting weights.
PAIRS = (("Lite-MNV3-L", "DeepLabV3+/MNV3-L"), ("Lite-MNV3-L", "U-Net++"), ("Lite-MNV3-L", "DeepLabV3+/R34"),
         ("U-Net++", "DeepLabV3+/R34"))
CRACK, GRIDLINE, DEFECTS = EL10_NAMES.index("crack"), EL10_NAMES.index("gridline"), slice(4, 10)
TOLERANCE, DRAWS = 2, 5000
METRICS = ("thin_f1", "crack_f1", "gridline_f1", "crack_f1_2px", "defect_miou")
LOOKUP = np.full(256, 255, np.uint8)
LOOKUP[: len(EL10_LUT)] = EL10_LUT


def grow(mask):
    size = 2 * TOLERANCE + 1
    return functional.max_pool2d(torch.from_numpy(mask.astype(np.float32))[None, None], size, 1, TOLERANCE)[0, 0].numpy() > 0


def count(truth, prediction):
    """Per-class [true positive, false positive, false negative], then crack tolerance counts, as one vector."""
    valid = truth != 255
    # Predicted meas_artifact maps to 255; row/column 10 keeps it as an error without giving it a score.
    pairs = np.bincount(truth[valid].astype(np.int64) * 11 + np.minimum(prediction[valid], 10), minlength=121).reshape(11, 11)
    hit = np.diag(pairs)[:10]
    classes = np.stack([hit, pairs.sum(0)[:10] - hit, pairs.sum(1)[:10] - hit], 1)
    p, t = (prediction == CRACK) & valid, truth == CRACK
    return np.concatenate([classes.ravel(), [(p & grow(t)).sum(), p.sum(), (t & grow(p)).sum(), t.sum()]]).astype(float)


def scores(counts):
    """Scores from count vectors summed over cells; works on any leading dimensions."""
    classes, near = counts[..., :30].reshape(*counts.shape[:-1], 10, 3), counts[..., 30:]
    hit, union, both = classes[..., 0], classes.sum(-1), 2 * classes[..., 0] + classes[..., 1] + classes[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        iou, f1 = hit / union, 2 * hit / both
        precision, recall = near[..., 0] / near[..., 1], near[..., 2] / near[..., 3]
        tolerant = np.nan_to_num(2 * precision * recall / (precision + recall))
    present = union[..., DEFECTS] > 0
    defect = np.where(present, np.nan_to_num(iou[..., DEFECTS]), 0).sum(-1) / np.maximum(present.sum(-1), 1)
    return {"thin_f1": (f1[..., CRACK] + f1[..., GRIDLINE]) / 2, "crack_f1": f1[..., CRACK],
            "gridline_f1": f1[..., GRIDLINE], "crack_f1_2px": tolerant, "defect_miou": defect}


def rounded(value):
    return None if not np.isfinite(value) else round(float(value), 4)


def main():
    cells = []
    for fold in range(FOLD_COUNT):
        cells += [(fold, image.name, mask) for image, mask in fold_split(DATA, fold)["test"]]
    assert len(cells) == len({name for _, name, _ in cells}) == 695
    predictions = {}
    for label, model in MODELS.items():
        for fold in range(FOLD_COUNT):
            directory = RUNS / model / RUN_NAME.format(fold=fold)
            config = json.loads((directory / "config.json").read_text())
            reports = sorted((directory / "evaluation").glob("test-*/palette.json"))
            if len(reports) != 1:
                raise SystemExit(f"ERROR: Expected one complete test report in {directory}; found {len(reports)}")
            metrics = json.loads((reports[0].parent / "metrics.json").read_text())
            if (config["split"], config["split_seed"], metrics["checkpoint"], metrics["epoch"]) != ("module_folds", fold, "checkpoints/last.pt", 50):
                raise SystemExit(f"ERROR: {directory} does not follow the fixed protocol")
            saved = {path.name: path for path in (reports[0].parent / "predictions").rglob("*.png")}
            if set(saved) != {name for number, name, _ in cells if number == fold}:
                raise SystemExit(f"ERROR: Predictions in {directory} do not match fold {fold}")
            predictions |= {(label, name): path for name, path in saved.items()}

    counts = {label: np.zeros((len(cells), 34)) for label in MODELS}
    for index, (_, name, mask_path) in enumerate(cells):
        truth = LOOKUP[np.asarray(Image.open(mask_path))]
        for label in MODELS:
            counts[label][index] = count(truth, LOOKUP[np.asarray(Image.open(predictions[label, name]))])

    names = np.array([name for _, name, _ in cells])
    folds = np.array([fold for fold, _, _ in cells])
    sources = np.array([name.split("_")[0] for name in names])
    groups = np.array([module_group(name) for name in names])
    aligned = ~np.isin(names, list(MISALIGNED_MASKS))
    subsets = {"all_695": np.ones(len(names), bool), "without_13_misaligned": aligned}
    result = {"rules_fixed": "2026-12-25, before training", "main_measure": "thin_f1 on all_695",
              "cells": len(names), "module_groups": len(set(groups)), "models": {}, "differences": {}, "by_fold": {}, "by_source": {}}
    order = sorted(set(groups))
    index = np.searchsorted(order, groups)
    draws = np.random.default_rng(0).multinomial(len(order), np.full(len(order), 1 / len(order)), size=DRAWS).astype(float)
    for subset, chosen in subsets.items():
        sampled = {}
        for label in MODELS:
            grouped = np.zeros((len(order), 34))
            np.add.at(grouped, index[chosen], counts[label][chosen])
            sampled[label] = scores(draws @ grouped)
            point = scores(counts[label][chosen].sum(0))
            result["models"].setdefault(label, {})[subset] = {
                metric: {"score": rounded(point[metric]), "ci95": [rounded(v) for v in np.nanpercentile(sampled[label][metric], (2.5, 97.5))]}
                for metric in METRICS}
        for first, second in PAIRS:
            a, b = scores(counts[first][chosen].sum(0)), scores(counts[second][chosen].sum(0))
            entry = {}
            for metric in METRICS:
                won = sum(scores(counts[first][chosen & (folds == f)].sum(0))[metric] > scores(counts[second][chosen & (folds == f)].sum(0))[metric]
                          for f in range(FOLD_COUNT))
                entry[metric] = {"difference": rounded(a[metric] - b[metric]), "folds_won": int(won),
                                 "ci95": [rounded(v) for v in np.nanpercentile(sampled[first][metric] - sampled[second][metric], (2.5, 97.5))]}
            result["differences"].setdefault(f"{first} minus {second}", {})[subset] = entry
    for key, labels in (("by_fold", folds), ("by_source", sources)):
        for value in sorted(set(labels.tolist())):
            chosen = labels == value
            result[key][str(value)] = {"cells": int(chosen.sum()), **{
                label: {metric: rounded(score) for metric, score in scores(counts[label][chosen].sum(0)).items()} for label in MODELS}}

    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with (OUTPUT / "per_cell_counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "fold", "cell", "group", "misaligned",
                         *(f"{name}_{kind}" for name in EL10_NAMES for kind in ("tp", "fp", "fn")),
                         "crack_2px_hit", "crack_predicted", "crack_2px_found", "crack_labelled"])
        for label in MODELS:
            for i, name in enumerate(names):
                writer.writerow([label, folds[i], name, groups[i], int(not aligned[i]), *counts[label][i].astype(int)])

    for subset in subsets:
        print(f"\n{subset} (95% interval over module groups)")
        for label, values in result["models"].items():
            print(f"  {label:18s}", "  ".join(f"{m} {v['score']:.4f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]" for m, v in values[subset].items()))
        for pair, values in result["differences"].items():
            print(f"  {pair:38s}", "  ".join(f"{m} {v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] {v['folds_won']}/5" for m, v in values[subset].items()))
    for key in ("by_fold", "by_source"):
        print(f"\nThin F1 {key.replace('_', ' ')} (BMRK is an unseen source: it is never in training when tested)")
        for value, row in result[key].items():
            print(f"  {value:5s} {row['cells']:4d} cells ", "  ".join(f"{label} {row[label]['thin_f1'] if row[label]['thin_f1'] is not None else 'n/a'}" for label in MODELS))
    print(f"\nSaved: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
