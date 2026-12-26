"""Preflight and score the controlled experiments from Segmentation/."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image

from fold_scores import DATA, DRAWS, LOOKUP, MODELS, RUNS, count, rounded, scores
from datasets.folds import FOLD_COUNT, MISALIGNED_MASKS, module_group
from datasets.shift_splits import HOLDOUT_SOURCES, LEAKAGE_SPLITS, MATCHED_SOURCE_SPLIT, SOURCE_SPLIT, source
from training.data import prepare_manifest

MATCHED_MODELS = ("U-Net++", "Lite-MNV3-L")


def cells(manifest, split):
    return {Path(row["image"]).name: row for row in manifest["samples"][split]}


def protocols(mode):
    if mode == "source":
        for index, prefix in enumerate(HOLDOUT_SOURCES):
            manifest = prepare_manifest(DATA, SOURCE_SPLIT, index)
            train, test = (cells(manifest, s) for s in ("train", "test"))
            if prefix in {source(name) for name in train} or {source(name) for name in test} != {prefix}:
                raise ValueError(f"Unexpected sources in {prefix} holdout")
            print(f"{prefix}: {len(train)} training cells; {len(test)} test cells")
            yield prefix, [manifest], sorted(test)
    else:
        for fold in range(FOLD_COUNT):
            manifests = [prepare_manifest(DATA, arm, fold) for arm in LEAKAGE_SPLITS]
            clean, related = [set(cells(m, "train")) for m in manifests]
            test = set(cells(manifests[0], "test"))
            if cells(manifests[0], "test") != cells(manifests[1], "test") or test & (clean | related):
                raise ValueError(f"Test membership mismatch or cell leakage in fold {fold}")
            if Counter(map(source, clean)) != Counter(map(source, related)):
                raise ValueError(f"Training size or source mix differs in fold {fold}")
            exposed_groups = set(map(module_group, related - clean))
            test_groups = set(map(module_group, test))
            if set(map(module_group, clean)) & test_groups or set(map(module_group, related)) & test_groups != exposed_groups:
                raise ValueError(f"Unexpected overlap in fold {fold}")
            exposed = sorted(name for name in test - MISALIGNED_MASKS if module_group(name) in exposed_groups)
            if not exposed or len(related - clean) != len(exposed_groups):
                raise ValueError(f"Missing or repeated donors in fold {fold}")
            print(f"Fold {fold}: {len(clean)} training cells per arm; {len(test)} test cells, "
                  f"{len(related - clean)} swaps, {len(exposed)} aligned exposed test cells")
            yield str(fold), manifests, exposed


def matched_protocols():
    for prefix, manifests, primary in protocols("source"):
        unseen, = manifests
        unseen_train, unseen_test = (cells(unseen, split) for split in ("train", "test"))
        folds = []
        tested = set()
        for fold in range(FOLD_COUNT):
            matched = prepare_manifest(DATA, MATCHED_SOURCE_SPLIT, unseen["seed"] * FOLD_COUNT + fold)
            train, test = (cells(matched, split) for split in ("train", "test"))
            if len(train) != len(unseen_train) or not test or tested & test.keys() or any(
                unseen_test.get(name) != row for name, row in test.items()
            ):
                raise ValueError(f"Incorrect matched sample counts or test membership: {prefix} fold {fold}")
            added = train.keys() - unseen_train.keys()
            if (not added or not all(source(name) == prefix for name in added)
                or train.keys() & MISALIGNED_MASKS or set(map(module_group, train)) & set(map(module_group, test))):
                raise ValueError(f"Incorrect source exposure or overlapping modules: {prefix} fold {fold}")
            folds.append((fold, matched, len(added)))
            tested.update(test)
            print(f"  {prefix} fold {fold}: {len(test)} test cells, {len(train)} training cells per arm, {len(added)} swaps")
        if tested != unseen_test.keys():
            raise ValueError(f"Matched folds do not cover all {prefix} test cells exactly once")
        yield prefix, unseen, primary, folds


def run_counts(model, manifest, case):
    scheme = manifest["scheme"]
    suffix = case if scheme in (SOURCE_SPLIT, MATCHED_SOURCE_SPLIT) else f"fold{case}"
    directory = RUNS / model / f"{scheme}-v1-pretrained-focus-b8-seed42-{suffix}"
    config = json.loads((directory / "config.json").read_text())
    status = json.loads((directory / "status.json").read_text())
    expected = dict(model=model, variant="detail-context" if model == MODELS["Lite-MNV3-L"] else "dynamic",
                    initialization="pretrained", split=scheme, split_seed=manifest["seed"],
                    seed=42, epochs=50, batch_size=8, learning_rate=0.0001, loss="ce-dice-focus",
                    focus_extra=3.0, dice_weight=1.0, checkpoint_selection="final epoch",
                    split_sample_list_sha256=manifest["sample_list_sha256"])
    reports = sorted((directory / "evaluation").glob("test-*/palette.json"))
    if (any(config[key] != value for key, value in expected.items()) or len(reports) != 1
        or json.loads((directory / "splits.json").read_text()) != manifest
        or (status["state"], status["completed_epoch"]) != ("completed", 50)):
        raise ValueError(f"Incomplete run or protocol mismatch: {directory}")
    report = json.loads((reports[0].parent / "metrics.json").read_text())
    if (report["split"], report["checkpoint"], report["epoch"], report["sample_list_sha256"]) != (
        "test", "checkpoints/last.pt", 50, manifest["sample_list_sha256"]
    ):
        raise ValueError(f"Wrong checkpoint or test set: {directory}")
    paths = list((reports[0].parent / "predictions").rglob("*.png"))
    predictions = {p.name: p for p in paths}
    test = cells(manifest, "test")
    if set(test) != set(predictions) or len(paths) != len(test):
        raise ValueError(f"Unexpected prediction files: {directory}")
    result = {}
    for name, row in test.items():
        with Image.open(DATA / row["mask"]) as truth, Image.open(predictions[name]) as prediction:
            result[name] = count(LOOKUP[np.asarray(truth)], LOOKUP[np.asarray(prediction)])
    return result


def compare(clean, related, names, labels=("clean", "related")):
    arrays = [np.stack([arm[name] for name in names]) for arm in (clean, related)]
    points = [{key: rounded(value) for key, value in scores(a.sum(0)).items()} for a in arrays]
    return {"cells": len(names), labels[0]: points[0], labels[1]: points[1],
            "thin_f1_delta": rounded(scores(arrays[1].sum(0))["thin_f1"] - scores(arrays[0].sum(0))["thin_f1"])}


def interval(clean, related, names):
    groups, index = np.unique([module_group(name) for name in names], return_inverse=True)
    draws = np.random.default_rng(0).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=DRAWS)
    sampled = []
    for arm in (clean, related):
        totals = np.zeros((len(groups), len(arm[names[0]])))
        np.add.at(totals, index, np.stack([arm[name] for name in names]))
        sampled.append(scores(draws @ totals)["thin_f1"])
    return [rounded(value) for value in np.nanpercentile(sampled[1] - sampled[0], (2.5, 97.5))]


def score_shifts(cases, mode):
    result = {}
    for label, model in MODELS.items():
        if mode == "leakage" and label not in ("Lite-MNV3-L", "DeepLabV3+/MNV3-L"):
            continue
        by_case = {}
        clean, related, exposed = {}, {}, []
        for case, manifests, primary in cases:
            counts = [run_counts(model, manifest, case) for manifest in manifests]
            if mode == "source":
                by_case[case] = {"cells": len(primary), **{
                    key: rounded(value) for key, value in scores(np.stack(list(counts[0].values())).sum(0)).items()}}
                continue
            by_case[case] = compare(*counts, primary)
            clean.update(counts[0])
            related.update(counts[1])
            exposed.extend(primary)
        result[label] = {"by_case": by_case}
        if mode == "leakage":
            result[label].update(exposed_aligned=compare(clean, related, exposed),
                                 all_test=compare(clean, related, sorted(clean)))
            result[label]["exposed_aligned"]["thin_f1_delta_ci95"] = interval(clean, related, exposed)
    return result


def score_matched(cases):
    result = {}
    for label in MATCHED_MODELS:
        model = MODELS[label]
        by_source = {}
        for prefix, manifest, names, folds in cases:
            unseen = run_counts(model, manifest, prefix)
            seen = {}
            for fold, matched, _ in folds:
                seen.update(run_counts(model, matched, f"{prefix}-fold{fold}"))
            row = compare(unseen, seen, names, labels=("unseen", "seen_matched"))
            row["thin_f1_delta_ci95"] = interval(unseen, seen, names)
            row["training_cells_per_arm"] = len(cells(manifest, "train"))
            row["target_source_swaps_by_fold"] = {str(fold): added for fold, _, added in folds}
            by_source[prefix] = row
        result[label] = {"by_case": by_source}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("leakage", "source", "source-matched"))
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check", action="store_true", help="Validate split design without requiring any runs")
    checks.add_argument("--check-anchors", action="store_true",
                        help="Validate matched splits and existing unseen-source runs before training")
    args = parser.parse_args()
    if args.check_anchors and args.mode != "source-matched":
        parser.error("--check-anchors requires source-matched")
    if args.mode == "source-matched":
        matched_cases = list(matched_protocols())
        if args.check:
            return
        if args.check_anchors:
            for prefix, manifest, _, _ in matched_cases:
                for label in MATCHED_MODELS:
                    run_counts(MODELS[label], manifest, prefix)
            print("Verified all six unseen-source runs and their epoch-50 predictions.", flush=True)
            return
        result = score_matched(matched_cases)
    else:
        cases = list(protocols(args.mode))
        if args.check:
            return
        result = score_shifts(cases, args.mode)
    text = json.dumps(result, indent=2) + "\n"
    output = Path(__file__).with_name(f"{args.mode.replace('-', '_')}_v1_summary.json")
    if output.exists():
        if json.loads(output.read_text()) != result:
            raise ValueError(f"Refusing to overwrite different results: {output}")
    else:
        with output.open("x") as stream:
            stream.write(text)
    print(text, end="")
    print(f"Saved: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
