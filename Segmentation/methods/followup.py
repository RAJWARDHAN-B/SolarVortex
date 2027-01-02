"""Adaptive weight ablation on the existing aligned validation folds; never score test predictions."""

from __future__ import annotations

import argparse
from math import isclose
from pathlib import Path

import numpy as np
import torch

from datasets.el_classes import CLASS_NAMES
from datasets.folds import FOLD_COUNT
from evaluation.reporting import write_json
from methods import planner, run
from methods.diagnose import read_json
from methods.score import fold_scores
from methods.splits import digest, split

SEEDS = (42, 43, 44)
ARMS = ("unet-fixed", "adaptive", run.WEIGHT_FLOOR_ARM)
MIN_RECALL_GAIN = 0.01
SUMMARY = "adaptive_followup.json"


def run_specs():
    for fold in range(FOLD_COUNT):
        for seed in SEEDS:
            for arm in ARMS:
                yield arm, fold, seed, seed == SEEDS[0] and arm != run.WEIGHT_FLOOR_ARM


def check_run(directory, arm, fold, seed, expected):
    config = read_json(directory / "config.json")
    required = {**run.SETTINGS, "arm": arm, "fold": fold, "seed": seed,
                "data_sha256": expected, "checkpoint_rule": "final epoch",
                "loss": "planned" if arm in run.PLANNED_ARMS else "CE + Dice + 3x focus CE"}
    if arm == run.WEIGHT_FLOOR_ARM:
        required["thin_weight_floor"] = planner.THIN_WEIGHT_FLOOR
    if any(config.get(key) != value for key, value in required.items()):
        raise ValueError(f"Run does not match the follow-up protocol: {directory}")
    status = read_json(directory / "status.json")
    if status != {"state": "completed", "epoch": config["epochs"]} or not (directory / "last.pt").is_file():
        raise ValueError(f"Missing completed checkpoint: {directory}")
    return config


def validate_run(directory, config, plan, images, masks, device, shared):
    checkpoint = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
    if checkpoint["epoch"] != config["epochs"]:
        raise ValueError(f"Checkpoint is not from the final epoch: {directory}")
    model = run.network(config["arm"], plan, pretrained=False)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    predictions = run.predict(model.to(device), images, device, config["batch_size"])
    return sum(shared.count(truth, shared.LOOKUP[prediction])
               for truth, prediction in zip(shared.LOOKUP[masks], predictions, strict=True))


def validation_scores(shared, counts):
    scores = {name: float(value) for name, value in shared.scores(counts).items()}
    tp, fp, fn = counts[:30].reshape(10, 3)[shared.CRACK]
    if tp + fn == 0 or not all(np.isfinite(value) for value in scores.values()):
        raise ValueError("Validation does not support the required crack/gridline scores")
    scores["crack_recall"] = float(tp / (tp + fn))
    scores["crack_precision"] = float(tp / (tp + fp)) if tp + fp else None
    scores["crack_recall_2px"] = float(counts[-2] / counts[-1])
    return scores


def compare(scores_by_seed):
    contrasts = {}
    for first, second in ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[1]), (ARMS[2], ARMS[0])):
        by_seed = {}
        for seed, scores in scores_by_seed.items():
            by_seed[seed] = {
                metric: scores[first][metric] - reference
                if scores[first][metric] is not None and reference is not None else None
                for metric, reference in scores[second].items()
            }
        mean = {}
        for metric in next(iter(by_seed.values())):
            values = [row[metric] for row in by_seed.values()]
            mean[metric] = None if None in values else float(np.mean(values))
        contrasts[f"{first} minus {second}"] = {"by_seed": by_seed, "mean": mean}
    ablation = contrasts[f"{ARMS[2]} minus {ARMS[1]}"]
    replication = contrasts[f"{ARMS[1]} minus {ARMS[0]}"]["by_seed"]
    recall_gain = ablation["mean"]["crack_recall"]
    thin_change = ablation["mean"]["thin_f1"]
    return {
        "contrasts": contrasts,
        "tradeoff_repeated_in_all_seeds": all(row["crack_f1"] < 0 < row["gridline_f1"] for row in replication.values()),
        "weight_floor_passed": (
            (recall_gain >= MIN_RECALL_GAIN or isclose(recall_gain, MIN_RECALL_GAIN, abs_tol=1e-12, rel_tol=0))
            and all(row["crack_recall"] > 0 for row in ablation["by_seed"].values())
            and (thin_change >= 0 or isclose(thin_change, 0, abs_tol=1e-12, rel_tol=0))
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "score"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    samples = [split(args.data_root, fold) for fold in range(FOLD_COUNT)]
    digests = [digest(parts) for parts in samples]
    specs = list(run_specs())

    for arm, fold, seed, reuse in specs:
        if reuse:
            directory = run.directory_for(args.original, arm, fold, seed)
            check_run(directory, arm, fold, seed, digests[fold])
    if args.action == "check":
        print("Verified the ten original seed-42 run records and checkpoint paths.")
        return
    if args.action == "train":
        for arm, fold, seed, reuse in specs:
            if not reuse:
                print(f"===== {arm} | fold {fold} | seed {seed} =====", flush=True)
                run.main(["train", "--arm", arm, "--fold", str(fold), "--seed", str(seed),
                          "--data-root", str(args.data_root), "--output", str(args.output)])
        return

    shared, device = fold_scores(), torch.device("cuda")
    by_seed = {seed: {} for seed in SEEDS}
    plans, fold_rows = {}, []
    for fold, parts in enumerate(samples):
        images, masks = run.load(parts["val"])
        for arm, _, seed, reuse in (spec for spec in specs if spec[1] == fold):
            directory = run.directory_for(args.original if reuse else args.output, arm, fold, seed)
            config = check_run(directory, arm, fold, seed, digests[fold])
            plan = read_json(directory / "plan.json")["plan"] if arm in run.PLANNED_ARMS else None
            if arm == "adaptive":
                plans[seed] = plan
            if arm == run.WEIGHT_FLOOR_ARM and plan != planner.with_thin_weight_floor(plans[seed]):
                raise ValueError(f"Weight-floor plan changes more than the specified CE weights: {directory}")
            counts = validate_run(directory, config, plan, images, masks, device, shared)
            by_seed[seed].setdefault(arm, []).append(counts)
            fold_rows.append({"fold": fold, "seed": seed, "arm": arm, "reused": reuse,
                              "counts": counts.astype(np.int64).tolist(),
                              "thin_class_weights": {name: plan["class_weights"][CLASS_NAMES.index(name)]
                                                     for name in ("crack", "crack_rbn_edge", "gridline")} if plan else None})
            print(f"Scored validation: {arm} fold {fold} seed {seed}", flush=True)
    scores = {seed: {arm: validation_scores(shared, np.sum(counts, axis=0)) for arm, counts in rows.items()}
              for seed, rows in by_seed.items()}
    result = {
        "code_revision": args.revision,
        "split": "validation only; exploratory on previously studied benchmark",
        "cells_per_fold": [len(parts["val"]) for parts in samples],
        "fold_data_sha256": digests,
        "seeds": SEEDS,
        "weight_floor_rule": {"min_mean_crack_recall_gain": MIN_RECALL_GAIN, "crack_recall_higher_in_every_seed": True,
                              "min_mean_thin_f1_change": 0.0, "reference": "adaptive"},
        "scores_by_seed": scores,
        "fold_counts_layout": "EL-10 (TP, FP, FN) per label, then 2px crack (predicted hits, predicted, truth hits, truth)",
        "folds": fold_rows,
        **compare(scores),
    }
    write_json(args.output / SUMMARY, result)
    print(f"Saved: {args.output / SUMMARY}")
    print(f"Trade-off repeated: {result['tradeoff_repeated_in_all_seeds']}; weight floor passed: {result['weight_floor_passed']}")


if __name__ == "__main__":
    main()
