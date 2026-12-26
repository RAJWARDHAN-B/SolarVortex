"""Single-worker, validation-only Optuna search for SolarVortex Lite."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil

import optuna
import torch

from evaluation.reporting import write_json
from training.data import audit_datasets, load_datasets, prepare_manifest
from training.run import ROOT, TrainingPruned, choose_device, environment, main as run_training


def balanced_score(report):
    rows = {row["name"]: row for row in report["el10"]["per_class"]}
    scores = []
    for name in ("crack", "gridline"):
        row = rows[name]
        if row["support_pixels"] <= 0 or row["dice"] is None:
            raise ValueError(f"Validation {name} has no ground-truth support")
        scores.append(row["dice"])
    return sum(scores) / len(scores)


def source_hashes():
    files = []
    for folder in ("datasets", "training", "evaluation", "models/baselines", "models/custom"):
        files.extend((ROOT / folder).rglob("*.py"))
    files.append(ROOT / "requirements.txt")
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(files)}


def export_results(study, protocol, destination, status="running", stop_reason=None):
    rows = []
    for trial in study.trials:
        rows.append({
            "number": trial.number, "state": trial.state.name, "score": trial.value,
            "parameters": trial.params, "details": trial.user_attrs,
            "intermediate_scores": trial.intermediate_values,
        })
    complete = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    best = study.best_trial if complete else None
    write_json(destination / "summary.json", {
        "protocol": protocol,
        "status": status, "stop_reason": stop_reason,
        "best_trial": best.number if best else None,
        "best_score": best.value if best else None,
        "trials": rows,
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=ROOT / "results/optuna/lite-balanced-v1")
    parser.add_argument("--export-dir", type=Path, default=ROOT.parent / "Segmentation_Lite/SolarVortex_Lite/results/lite-optuna-balanced-v1")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/BenchmarkELimages/dataset_20221008")
    parser.add_argument("--hours", type=float, default=48)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="cuda")
    parser.add_argument("--max-trials", type=int, default=10000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.hours) or args.hours <= 0 or args.epochs <= 0 or args.batch_size <= 0 or args.workers < 0 or args.max_trials <= 0:
        parser.error("hours, epochs, batch size and max trials must be positive; workers must be nonnegative")
    study_dir, export_dir, data_root = args.study_dir.resolve(), args.export_dir.resolve(), args.data_root.resolve()
    protocol_path = study_dir / "protocol.json"
    if not args.resume and (study_dir.exists() or export_dir.exists()):
        raise FileExistsError("Study or export directory already exists; use --resume only after verifying no other study process is running")
    if args.resume and not protocol_path.is_file():
        raise FileNotFoundError(f"Cannot resume without {protocol_path}")
    device = choose_device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    manifest = prepare_manifest(data_root, "module_grouped", 42)
    audit = audit_datasets(load_datasets(data_root, manifest))
    if any(audit["module_overlap"].values()):
        raise ValueError("Dataset split has overlapping modules")
    for index in (4, 6):
        if audit["splits"]["val"]["el10_pixel_counts"][index] <= 0:
            raise ValueError("Validation must contain both crack and gridline labels")
    env = environment(device)
    invariant = {
        "data_root": str(data_root), "dataset_audit": audit, "split_hash": manifest["sample_list_sha256"],
        "source_sha256": source_hashes(), "packages": env["packages"],
        "optuna_version": importlib.metadata.version("optuna"), "python": env["python"],
        "device": str(device), "gpu": env["gpu"], "cuda_runtime": env["cuda_runtime"],
        "hours": args.hours, "epochs": args.epochs, "batch_size": args.batch_size, "workers": args.workers,
        "max_trials": args.max_trials,
        "objective": "Mean of validation EL-10 crack and gridline pixel F1 (Dice); each gives equal weight to precision and recall.",
        "checkpoint_selection": "Minimum unweighted validation cross-entropy, not maximum F1.",
        "search": {"learning_rate": [3e-5, 3e-4, "log"], "focus_extra": [0.0, 7.0], "dice_weight": [0.5, 2.0]},
        "model": "solar-vortex-lite detail-context scratch", "training_seed": 42, "split_seed": 42,
        "pruner": "MedianPruner: 10 completed startup trials, 20 warmup epochs, check every 5 epochs.",
        "budget": "Wall-clock deadline from first start; no new trials after deadline, running trial may finish later.",
        "disk_reserve_bytes": 1073741824,
    }
    if args.resume:
        protocol = json.loads(protocol_path.read_text())
        if protocol["invariant"] != invariant:
            raise ValueError("Study inputs, source, environment or settings differ from the saved protocol; refusing resume")
    else:
        now = datetime.now(timezone.utc)
        protocol = {"invariant": invariant, "started_utc": now.isoformat(), "deadline_utc": (now + timedelta(hours=args.hours)).isoformat()}
        study_dir.mkdir(parents=True, exist_ok=False)
        export_dir.mkdir(parents=True, exist_ok=False)
        write_json(protocol_path, protocol)
        write_json(study_dir / "splits.json", manifest)
    deadline = datetime.fromisoformat(protocol["deadline_utc"])
    storage = f"sqlite:///{study_dir / 'study.sqlite3'}"
    study = optuna.create_study(
        study_name="lite-balanced-v1", storage=storage, direction="maximize", load_if_exists=args.resume,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=20, interval_steps=5),
    )
    if args.resume:
        for trial in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
            study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
            print(f"Marked interrupted trial {trial.number} as failed; existing files retained.", flush=True)
    export_results(study, protocol, export_dir)

    def objective(trial):
        learning_rate = trial.suggest_float("learning_rate", 3e-5, 3e-4, log=True)
        focus_extra = trial.suggest_float("focus_extra", 0.0, 7.0)
        dice_weight = trial.suggest_float("dice_weight", 0.5, 2.0)
        name = f"trial-{trial.number:05d}"
        trial_dir = study_dir / "runs/solar-vortex-lite" / name
        trial.set_user_attr("run_name", name)
        checked = False

        def on_epoch(epoch, best):
            nonlocal checked
            if not checked:
                trial_audit = json.loads((trial_dir / "dataset_audit.json").read_text())
                if trial_audit["splits"] != audit["splits"]:
                    raise ValueError("Dataset changed during the study")
                checked = True
            trial.report(balanced_score(best["val"]), step=epoch)
            return epoch < args.epochs and trial.should_prune()

        try:
            run_training([
                "train", "--model", "solar-vortex-lite", "--variant", "detail-context",
                "--init", "scratch", "--loss", "ce-dice-focus",
                "--focus-extra", str(focus_extra), "--dice-weight", str(dice_weight),
                "--learning-rate", str(learning_rate), "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size), "--seed", "42", "--split", "module_grouped",
                "--split-seed", "42", "--workers", str(args.workers), "--device", str(device),
                "--data-root", str(data_root), "--output-root", str(study_dir / "runs"), "--run-name", name,
            ], epoch_callback=on_epoch)
        except TrainingPruned as error:
            raise optuna.TrialPruned(str(error)) from error
        finally:
            best_path = trial_dir / "best_validation.json"
            if best_path.is_file():
                best = json.loads(best_path.read_text())
                trial.set_user_attr("best_epoch", best["epoch"])
                trial.set_user_attr("validation_ce", best["val"]["cross_entropy"])
                trial.set_user_attr("defect_miou", best["val"]["el10"]["defect_macro_iou"])
                trial.set_user_attr("el29_macro_iou", best["val"]["el29"]["macro_iou"])
                trial.set_user_attr("el10", best["val"]["el10"])
        return balanced_score(best["val"])

    stop_reason = None
    try:
        while len(study.trials) < args.max_trials and datetime.now(timezone.utc) < deadline:
            if shutil.disk_usage(study_dir).free < invariant["disk_reserve_bytes"]:
                stop_reason = "low_disk_space"
                print("Stopping before the next trial: less than 1 GiB remains on the study filesystem.", flush=True)
                break
            # Derive a deterministic per-trial sampler seed, including across restarts.
            study.sampler = optuna.samplers.TPESampler(seed=42 + len(study.trials))
            study.optimize(objective, n_trials=1, gc_after_trial=True)
            export_results(study, protocol, export_dir)
    except BaseException:
        export_results(study, protocol, export_dir, status="interrupted")
        raise
    if stop_reason is None:
        stop_reason = "deadline" if datetime.now(timezone.utc) >= deadline else "trial_limit"
    export_results(study, protocol, export_dir, status="stopped", stop_reason=stop_reason)
    if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        raise RuntimeError(f"Study stopped ({stop_reason}) without a completed trial; inspect the saved summary")
    print(f"Study stopped ({stop_reason}). Summary: {export_dir / 'summary.json'}", flush=True)
    print(f"Preserve and back up the full study, SQLite database and checkpoints: {study_dir}", flush=True)


if __name__ == "__main__":
    main()
