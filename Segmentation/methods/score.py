"""Pool the test folds and compare arms with a paired bootstrap over module groups.

Main measure: thin F1 (mean of crack and gridline F1). Rules fixed before any run.
Usage from Segmentation/: python -m methods.score {teacher,topo,adaptive}
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

from datasets.folds import FOLD_COUNT, MISALIGNED_MASKS, module_group
from evaluation.reporting import write_json
from methods.run import ARMS, OUTPUT, SETTINGS, directory_for
from methods.splits import DATA_ROOT, digest, split

GROUPS = {
    "teacher": (("teacher", "student", "student-kd", "student-kd-thin"),
                (("student-kd", "student"), ("student-kd-thin", "student"), ("student-kd-thin", "student-kd"), ("student-kd", "teacher"))),
    "topo": (("unet-fixed", "topo-gate", "topo-lattice"),
             (("topo-lattice", "topo-gate"), ("topo-gate", "unet-fixed"), ("topo-lattice", "unet-fixed"))),
    "adaptive": (("unet-fixed", "adaptive"), (("adaptive", "unet-fixed"),)),
}
METALLISATION, THIN = (4, 5, 9, 21), (10, 14, 15)
METRICS = ("thin_f1", "crack_f1", "gridline_f1", "crack_f1_2px", "defect_miou", "false_thin_on_metal")


def fold_scores():
    path = Path(__file__).resolve().parents[2] / "Segmentation_Lite/analysis/fold_scores.py"
    spec = importlib.util.spec_from_file_location("fold_scores", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-smoke", action="store_true", help="Score shortened runs; never use for results")
    args = parser.parse_args(argv)
    shared = fold_scores()
    arms, pairs = GROUPS[args.group]
    cells, counts = [], {arm: [] for arm in arms}
    for fold in range(FOLD_COUNT):
        samples = split(args.data_root, fold)
        expected = digest(samples)
        for arm in arms:
            directory = directory_for(args.output, arm, fold, args.seed)
            if not (directory / "test_metrics.json").is_file():
                raise SystemExit(f"ERROR: No finished test for {arm}, fold {fold}")
            config = json.loads((directory / "config.json").read_text())
            if config["data_sha256"] != expected or (not args.allow_smoke and any(config[k] != v for k, v in SETTINGS.items())):
                raise SystemExit(f"ERROR: {directory} does not follow the fixed protocol")
            for image, mask in samples["test"]:
                truth = np.asarray(Image.open(mask))
                prediction = np.asarray(Image.open(directory / "predictions" / image.name))
                metal = np.isin(truth, METALLISATION)
                counts[arm].append(np.concatenate([shared.count(shared.LOOKUP[truth], shared.LOOKUP[prediction]),
                                                   [(metal & np.isin(prediction, THIN)).sum(), metal.sum()]]))
        cells += [(fold, image.name) for image, _ in samples["test"]]

    def scores(values):
        result = shared.scores(values[..., :34])
        # False crack/gridline pixels per 10,000 pixels labelled as busbar, ribbon, border or frame edge.
        result["false_thin_on_metal"] = 1e4 * values[..., 34] / np.maximum(values[..., 35], 1)
        return result

    counts = {arm: np.array(values) for arm, values in counts.items()}
    folds, names = np.array([fold for fold, _ in cells]), np.array([name for _, name in cells])
    order, index = np.unique([module_group(name) for name in names], return_inverse=True)
    draws = np.random.default_rng(0).multinomial(len(order), np.full(len(order), 1 / len(order)), size=5000).astype(float)
    result = {"main_measure": "thin_f1 on all_cells", "cells": len(names), "module_groups": len(order), "seed": args.seed,
              "smoke": args.allow_smoke, "arms": {arm: ARMS[arm] for arm in arms}, "scores": {}, "differences": {}}
    for subset, chosen in (("all_cells", np.ones(len(names), bool)), ("without_misaligned", ~np.isin(names, list(MISALIGNED_MASKS)))):
        points, sampled = {}, {}
        for arm in arms:
            grouped = np.zeros((len(order), 36))
            np.add.at(grouped, index[chosen], counts[arm][chosen])
            points[arm], sampled[arm] = scores(grouped.sum(0)), scores(draws @ grouped)
        interval = lambda values: [round(float(v), 4) for v in np.nanpercentile(values, (2.5, 97.5))]
        result["scores"][subset] = {arm: {m: {"score": round(float(points[arm][m]), 4), "ci95": interval(sampled[arm][m])} for m in METRICS} for arm in arms}
        result["differences"][subset] = {}
        for first, second in pairs:
            by_fold = [[scores(counts[arm][chosen & (folds == fold)].sum(0)) for arm in (first, second)] for fold in range(FOLD_COUNT)]
            result["differences"][subset][f"{first} minus {second}"] = {
                m: {"difference": round(float(points[first][m] - points[second][m]), 4), "ci95": interval(sampled[first][m] - sampled[second][m]),
                    "folds_higher": sum(bool(a[m] > b[m]) for a, b in by_fold)} for m in METRICS}
    write_json(args.output / f"{args.group}_summary.json", result)
    for arm, values in result["scores"]["all_cells"].items():
        print(f"{arm:18s}", "  ".join(f"{m}={v['score']}" for m, v in values.items()))
    for pair, values in result["differences"]["all_cells"].items():
        print(f"{pair:34s} thin_f1 {values['thin_f1']['difference']:+.4f} {values['thin_f1']['ci95']} higher in {values['thin_f1']['folds_higher']}/5 folds")
    print(f"Saved: {args.output / (args.group + '_summary.json')}")


if __name__ == "__main__":
    main()
