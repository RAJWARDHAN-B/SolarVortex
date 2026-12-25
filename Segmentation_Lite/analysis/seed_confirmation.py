"""Rescore the three-seed pretrained runs: misaligned masks, crack tolerance, module bootstrap, late epochs.

Validation only. Run from Segmentation/ without changing the project environment:

uv run --no-project --python 3.11 --with numpy,scipy,pillow \
    python ../Segmentation_Lite/analysis/seed_confirmation.py
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import statistics
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

sys.path.insert(0, ".")
from datasets.el_classes import EL10_LUT

DATA = Path("data/BenchmarkELimages/dataset_20221008")
RUNS, SEEDS = Path("results/runs"), (7, 42, 123)
OUTPUT = Path(__file__).resolve().parent / "seed_confirmation"
MISALIGNED = {"CSIR_00092_r12_c5.png", "CSIR_00094_r16_c5.png"}  # see label_alignment.py
MODELS = {
    "Lite-MNV3-L": ("solar-vortex-lite-mnv3l", "ce-dice-focus"),
    "Lite-MNV3-S": ("solar-vortex-lite-mnv3s", "ce-dice-focus"),
    "DeepLabV3+/MNV3-L": ("deeplabv3plus-mnv3l", "ce-dice-focus"),
    "DeepLabV3+/R34 focus": ("deeplabv3plus", "ce-dice-focus"),
    "DeepLabV3+/R34 CE+Dice": ("deeplabv3plus", "ce-dice"),
    "U-Net++ focus": ("unetpp", "ce-dice-focus"),
    "U-Net++ CE+Dice": ("unetpp", "ce-dice"),
}
PAIRS = [("Lite-MNV3-L", other) for other in MODELS if other != "Lite-MNV3-L"]
PAIRS += [("Lite-MNV3-S", "DeepLabV3+/R34 focus"), ("Lite-MNV3-S", "DeepLabV3+/MNV3-L")]
METRICS = ("defect_miou", "thin_f1", "crack_f1", "crack_f1_2px")


def run_directory(model, loss, seed):
    if seed == 42 and loss == "ce-dice-focus" and model != "unetpp":
        return RUNS / model / "capacity-pretrained-focus-b8-seed42"
    return RUNS / model / f"confirm-pretrained-{loss}-b8-seed{seed}"


def scores(counts, tolerant):
    """counts: (..., 10, [tp, fp, fn]); tolerant: (..., [hit, predicted, found, labelled])."""
    union = counts.sum(-1)
    iou = np.where(union > 0, counts[..., 0] / np.maximum(union, 1), np.nan)
    f1 = 2 * counts[..., 0] / np.maximum(2 * counts[..., 0] + counts[..., 1] + counts[..., 2], 1)
    precision = tolerant[..., 0] / np.maximum(tolerant[..., 1], 1)
    recall = tolerant[..., 2] / np.maximum(tolerant[..., 3], 1)
    return {"defect_miou": np.nanmean(iou[..., 4:10], -1), "thin_f1": (f1[..., 4] + f1[..., 6]) / 2,
            "crack_f1": f1[..., 4], "crack_f1_2px": 2 * precision * recall / np.maximum(precision + recall, 1e-9)}


def main():
    lookup = np.full(256, 255, np.uint8)
    lookup[:29] = EL10_LUT
    window = np.ones((5, 5), bool)
    masks = {path.name: path for split in ("train", "val", "test") for path in (DATA / f"el_masks_{split}").glob("*.png")}
    reference = next(iter((run_directory("unetpp", "ce-dice", 7) / "evaluation").glob("val-*/predictions")))
    names = sorted(path.name for path in reference.rglob("*.png"))
    assert len(names) == 74
    truths = {name: lookup[np.array(Image.open(masks[name]))] for name in names}
    grown = {name: binary_dilation(truth == 4, window) for name, truth in truths.items()}
    # Same module rule as datasets/module_split.py: everything before the cell position.
    from datasets.module_split import _module_id
    modules = [_module_id(name) for name in names]
    order = sorted(set(modules))
    index = np.array([order.index(module) for module in modules])
    keep = np.array([name not in MISALIGNED for name in names])

    counts = {label: np.zeros((3, len(names), 10, 3)) for label in MODELS}
    tolerant = {label: np.zeros((3, len(names), 4)) for label in MODELS}
    late = {}
    for label, (model, loss) in MODELS.items():
        selected, final, peak = [], [], []
        for s, seed in enumerate(SEEDS):
            directory = run_directory(model, loss, seed)
            config = json.loads((directory / "config.json").read_text())
            assert (config["loss"], config["seed"], config["initialization"]) == (loss, seed, "pretrained")
            reports = sorted((directory / "evaluation").glob("val-*/predictions"))
            saved = {path.name: path for path in reports[-1].rglob("*.png")}
            assert sorted(saved) == names
            for i, name in enumerate(names):
                truth, prediction = truths[name], lookup[np.array(Image.open(saved[name]))]
                valid = truth != 255
                for c in range(10):
                    p, t = prediction == c, truth == c
                    counts[label][s, i, c] = (p & t).sum(), (p & ~t & valid).sum(), (~p & t).sum()
                p, t = (prediction == 4) & valid, truth == 4
                near = binary_dilation(p, window) if p.any() else p
                tolerant[label][s, i] = (p & grown[name]).sum(), p.sum(), (t & near).sum(), t.sum()
            history = json.loads((directory / "history.json").read_text())
            best = json.loads((directory / "best_validation.json").read_text())["epoch"]

            def epoch_scores(entry):
                groups = entry["val"]["el10"]
                rows = groups["per_class"]
                rows = {row["name"]: row for row in (rows if isinstance(rows, list) else rows.values())}
                return groups["defect_macro_iou"], (rows["crack"]["dice"] + rows["gridline"]["dice"]) / 2

            selected.append(epoch_scores(history[best - 1]))
            final.append(np.mean([epoch_scores(entry) for entry in history[-10:]], 0))
            peak.append(max(map(epoch_scores, history), key=lambda values: values[1]))
        late[label] = {rule: {metric: {"mean": round(float(np.mean(values)), 4), "per_seed": np.round(values, 4).tolist()}
                              for metric, values in zip(("defect_miou", "thin_f1"), np.transpose(rows))}
                       for rule, rows in (("lowest_val_ce", selected), ("last_10_epochs", final), ("best_thin_f1", peak))}

    result = {"note": "Native argmax masks mapped to EL-10; differs slightly from reported summed-probability scores",
              "seeds": SEEDS, "models": {}, "checkpoint_rules_from_history_all_74": late, "paired_module_bootstrap": {}}
    rng = np.random.default_rng(0)
    draws = rng.multinomial(len(order), np.full(len(order), 1 / len(order)), size=5000)
    for subset, chosen in (("all_74", np.ones(len(names), bool)), ("without_2_misaligned", keep)):
        sampled, points = {}, {}
        for label in MODELS:
            points[label] = scores(counts[label][:, chosen].sum(1), tolerant[label][:, chosen].sum(1))
            result["models"].setdefault(label, {})[subset] = {
                metric: {"mean": round(float(points[label][metric].mean()), 4),
                         "sd": round(statistics.stdev(points[label][metric].tolist()), 4)} for metric in METRICS}
            by_module, tolerant_module = np.zeros((3, len(order), 10, 3)), np.zeros((3, len(order), 4))
            for s in range(3):
                np.add.at(by_module[s], index[chosen], counts[label][s, chosen])
                np.add.at(tolerant_module[s], index[chosen], tolerant[label][s, chosen])
            sampled[label] = scores(np.einsum("bm,smct->sbct", draws, by_module),
                                    np.einsum("bm,smt->sbt", draws, tolerant_module))
        for first, second in PAIRS:
            entry = {}
            for metric in METRICS:
                difference = (sampled[first][metric] - sampled[second][metric]).mean(0)
                seeds = points[first][metric] - points[second][metric]
                entry[metric] = {"difference": round(float(seeds.mean()), 4), "seeds_won": int((seeds > 0).sum()),
                                 "ci95": np.percentile(difference, (2.5, 97.5)).round(4).tolist()}
            result["paired_module_bootstrap"].setdefault(f"{first} minus {second}", {})[subset] = entry
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")

    for subset in ("all_74", "without_2_misaligned"):
        print(f"\n{subset}")
        for label, values in result["models"].items():
            print(f"{label:24s}", *(f"{m} {values[subset][m]['mean']:.4f}+-{values[subset][m]['sd']:.4f}" for m in METRICS))
        for pair, values in result["paired_module_bootstrap"].items():
            print(f"{pair:46s}", *(f"{m} {v['difference']:+.3f} {v['ci95']} {v['seeds_won']}/3" for m, v in values[subset].items()))
    print("\nthin F1 and defect mIoU by checkpoint rule (seeds 7, 42, 123)")
    for label, rules in late.items():
        for rule, values in rules.items():
            print(f"{label:24s} {rule:15s}", *(f"{m} {v['mean']:.4f} {v['per_seed']}" for m, v in values.items()))


if __name__ == "__main__":
    main()
