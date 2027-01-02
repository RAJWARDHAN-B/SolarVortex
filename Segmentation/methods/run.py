"""Train and test the teacher-student, TopoEL-Seg and Adaptive EL-Seg arms under one protocol.

Every arm uses the v2 folds, ImageNet encoders, the same number of steps, cosine learning-rate decay and the
final checkpoint. Validation is only monitored; the test fold is read only by ``evaluate``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import shutil
import time

import numpy as np
from PIL import Image
import torch

from datasets.el_classes import CLASS_NAMES, DEFECT_LABELS, EL10_LUT, EL10_NAMES
from datasets.folds import FOLD_COUNT
from evaluation.metrics import confusion_matrix, summarize_confusion
from evaluation.reporting import write_csv, write_json
from methods import objectives, planner
from methods.models import DeepSupervisedUNet, TopoELSeg
from methods.splits import DATA_ROOT, FOLDS_PATH, digest, split
from training.losses import SegmentationObjective
from training.models import build_model
from training.run import environment, seed_everything

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/methods-v2"
TEACHER = "teacher"
WEIGHT_FLOOR_ARM = "adaptive-weight-floor"
PLANNED_ARMS = ("adaptive", WEIGHT_FLOOR_ARM)
ARMS = {
    TEACHER: "U-Net++/ResNet-34",
    "student": "Lite-MNV3-L without a teacher",
    "student-kd": "Lite-MNV3-L + plain distillation",
    "student-kd-thin": "Lite-MNV3-L + thin-defect-weighted distillation",
    "unet-fixed": "Plain SolarUNet, fixed recipe: baseline for both groups below",
    "topo-gate": "TopoEL-Seg network with a learned gate, no lattice information",
    "topo-lattice": "TopoEL-Seg network with a lattice-aware gate and lattice loss",
    "adaptive": "Plain SolarUNet with the planned recipe",
    WEIGHT_FLOOR_ARM: "Planned recipe with a 4x minimum CE weight on crack and gridline labels",
}
SETTINGS = {"epochs": 50, "repeats": 4, "batch_size": 8, "learning_rate": 1e-4, "weight_decay": 0.01}
VALIDATE_EVERY = 5


def load(pairs):
    images = [np.asarray(Image.open(image).convert("L")) for image, _ in pairs]
    masks = [np.asarray(Image.open(mask)) for _, mask in pairs]
    if any(image.shape != mask.shape or mask.ndim != 2 for image, mask in zip(images, masks)):
        raise ValueError("Every mask must be single-channel and match its image")
    if len({mask.shape for mask in masks}) != 1:
        raise ValueError("Expected one image size")
    return np.stack(images), np.stack(masks)


def network(arm, plan=None, pretrained=True):
    if arm == TEACHER:
        return build_model("unetpp", "pretrained", load_pretrained=pretrained)
    if arm.startswith("student"):
        return build_model("solar-vortex-lite-mnv3l", "pretrained", "detail-context", load_pretrained=pretrained)
    if arm == "unet-fixed":
        return build_model("solar-unet", "pretrained", "plain", load_pretrained=pretrained)
    if arm in PLANNED_ARMS:
        return DeepSupervisedUNet(plan["supervision_strides"], pretrained=pretrained)
    return TopoELSeg(arm == "topo-lattice", pretrained=pretrained)


def augment(images, masks, plan=None):
    """Flips and right-angle rotations for every arm; the plan may forbid rotation and add intensity changes."""
    images, masks = images.clone(), masks.clone()
    for index in range(len(images)):
        turns = random.randrange(4) if plan is None or plan["rotate_90"] else random.choice((0, 2))
        image, mask = torch.rot90(images[index], turns, (1, 2)), torch.rot90(masks[index], turns, (0, 1))
        if random.random() < 0.5:
            image, mask = image.flip(2), mask.flip(1)
        if plan is not None:
            mean = image.mean()
            image = (image - mean) * (1 + random.uniform(-1, 1) * plan["contrast"]) + mean + random.uniform(-1, 1) * plan["brightness"]
            if random.random() < 0.5:
                image = image + torch.randn_like(image) * plan["noise"] * random.random()
            image = image.clamp(0, 1)
        images[index], masks[index] = image, mask
    return images, masks


def epoch_order(count, repeats, weights, rng):
    """Every arm takes the same number of steps; weights only change which cells are repeated."""
    if weights is None:
        return np.concatenate([rng.permutation(count) for _ in range(repeats)])
    return rng.choice(count, count * repeats, p=weights / weights.sum())


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


def batch(images, masks, indices, device):
    pixels = torch.from_numpy(images[indices]).to(device).float().unsqueeze(1) / 255
    return pixels, torch.from_numpy(masks[indices]).to(device).long()


@torch.no_grad()
def predict(model, images, device, batch_size):
    model.eval()
    for start in range(0, len(images), batch_size):
        pixels = torch.from_numpy(images[start:start + batch_size]).to(device).float().unsqueeze(1) / 255
        with autocast(device):
            logits = model(pixels)
        yield from logits.argmax(1).cpu().numpy().astype(np.uint8)


def report(predictions, masks):
    lookup = np.full(256, 255, np.uint8)
    lookup[: len(EL10_LUT)] = EL10_LUT
    fine = sum(confusion_matrix(p.astype(np.int64), m.astype(np.int64), len(CLASS_NAMES)) for p, m in zip(predictions, masks))
    coarse = np.zeros((len(EL10_NAMES), len(EL10_NAMES)), np.int64)
    for prediction, mask in zip(predictions, masks):
        # A predicted meas_artifact has no EL-10 class; it is dropped here and counted as an error by score.py.
        keep = lookup[prediction] != 255
        coarse += confusion_matrix(lookup[prediction][keep].astype(np.int64), lookup[mask][keep].astype(np.int64), len(EL10_NAMES))
    el10 = summarize_confusion(coarse, EL10_NAMES, range(4, 10))
    values = {row["name"]: row["dice"] for row in el10["per_class"]}
    thin = [values["crack"], values["gridline"]]
    return {"thin_f1": None if None in thin else sum(thin) / 2, "el10": el10,
            "el29": summarize_confusion(fine, CLASS_NAMES, DEFECT_LABELS)}


def directory_for(output, arm, fold, seed):
    return Path(output).resolve() / arm / f"fold{fold}-seed{seed}"


def load_teacher(output, config, device):
    directory = directory_for(output, TEACHER, config["fold"], config["seed"])
    status = directory / "status.json"
    if not status.is_file() or json.loads(status.read_text())["state"] != "completed":
        raise SystemExit(f"ERROR: Train the teacher for this fold first: {directory}")
    recorded = json.loads((directory / "config.json").read_text())
    if recorded["data_sha256"] != config["data_sha256"]:
        raise SystemExit("ERROR: The teacher used different data or splits")
    model = network(TEACHER, pretrained=False)
    model.load_state_dict(torch.load(directory / "last.pt", map_location="cpu", weights_only=False)["model"])
    return model.to(device).eval().requires_grad_(False)


def training_loss(arm, model, teacher, objective, pixels, target, device):
    with autocast(device):
        output = model(pixels)
        soft = teacher(pixels) if teacher is not None else None
    parts = output if isinstance(output, dict) else {"logits": output}
    logits = parts["logits"].float()
    if arm in PLANNED_ARMS:
        return objective(logits, target, parts["auxiliary"])
    loss = objective(logits, target)
    if soft is not None:
        loss = loss + objectives.DISTILL_WEIGHT * objectives.distillation(logits, soft, target != 255, arm == "student-kd-thin")
    if "lattice" in parts:
        loss = loss + objectives.LATTICE_WEIGHT * objectives.lattice_loss(parts["lattice"], target)
    return loss


def snapshot(directory):
    for folder in ("methods", "training", "datasets", "evaluation", "models"):
        for source in (ROOT / folder).rglob("*.py"):
            target = directory / "source" / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    shutil.copy2(FOLDS_PATH, directory / "source/methods" / FOLDS_PATH.name)


def save(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def train(args):
    device = torch.device(args.device)
    directory = directory_for(args.output, args.arm, args.fold, args.seed)
    samples = split(args.data_root, args.fold)
    config = {"arm": args.arm, "description": ARMS[args.arm], "fold": args.fold, "seed": args.seed, **SETTINGS,
              "data_sha256": digest(samples), "checkpoint_rule": "final epoch",
              "loss": "planned" if args.arm in PLANNED_ARMS else "CE + Dice + 3x focus CE",
              "objective_constants": {name: getattr(objectives, name) for name in ("TEMPERATURE", "DISTILL_WEIGHT", "THIN_EXTRA", "LATTICE_WEIGHT")}}
    if args.arm == WEIGHT_FLOOR_ARM:
        config["thin_weight_floor"] = planner.THIN_WEIGHT_FLOOR
    for name in ("epochs", "repeats", "batch_size"):
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    checkpoint = None
    if (directory / "last.pt").is_file():
        recorded = json.loads((directory / "config.json").read_text())
        if recorded != json.loads(json.dumps(config)):
            raise SystemExit(f"ERROR: Settings differ from the saved run: {directory}")
        checkpoint = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
        if checkpoint["epoch"] == config["epochs"]:
            write_json(directory / "status.json", {"state": "completed", "epoch": checkpoint["epoch"]})
            print(f"Already trained: {directory}")
            return
    train_images, train_masks = load(samples["train"])
    val_images, val_masks = load(samples["val"])
    plan = weights = None
    if args.arm in PLANNED_ARMS:
        stats = planner.fingerprint((image.astype(np.float32) / 255 for image in train_images), train_masks)
        plan = planner.make_plan(stats)
        if args.arm == WEIGHT_FLOOR_ARM:
            plan = planner.with_thin_weight_floor(plan)
        weights = planner.image_weights(train_masks, plan)
    seed_everything(config["seed"])
    model = network(args.arm, plan, pretrained=checkpoint is None).to(device)
    teacher = load_teacher(args.output, config, device) if args.arm.startswith("student-kd") else None
    objective = objectives.PlannedObjective(plan, device) if args.arm in PLANNED_ARMS else SegmentationObjective("ce-dice-focus")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    steps_per_epoch = len(train_images) * config["repeats"] // config["batch_size"]
    if steps_per_epoch < 1:
        raise ValueError("Batch size exceeds the training epoch")
    total_steps = config["epochs"] * steps_per_epoch
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.5 * (1 + math.cos(math.pi * min(step, total_steps) / total_steps)))
    history, first = [], 1
    if checkpoint is None:
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "config.json", config)
        write_json(directory / "environment.json", environment(device))
        write_json(directory / "split.json", {part: [image.name for image, _ in rows] for part, rows in samples.items()})
        write_json(directory / "model_stats.json", {"parameters": sum(p.numel() for p in model.parameters())})
        if plan is not None:
            write_json(directory / "plan.json", {"fingerprint": stats, "plan": plan})
        snapshot(directory)
    else:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        schedule.load_state_dict(checkpoint["schedule"])
        history, first = checkpoint["history"], checkpoint["epoch"] + 1
        print(f"Resuming at epoch {first}", flush=True)
    print(f"{args.arm} | fold {args.fold} | {len(train_images)} train, {len(val_images)} val cells | {directory}", flush=True)
    for epoch in range(first, config["epochs"] + 1):
        # Seeding by epoch makes a resumed run follow the same sequence as an uninterrupted one.
        seed_everything(config["seed"] * 1000 + epoch)
        order = epoch_order(len(train_images), config["repeats"], weights, np.random.default_rng([config["seed"], epoch]))
        model.train()
        total, started = 0.0, time.perf_counter()
        for step in range(steps_per_epoch):
            indices = order[step * config["batch_size"]:(step + 1) * config["batch_size"]]
            pixels, target = augment(*batch(train_images, train_masks, indices, device), plan)
            loss = training_loss(args.arm, model, teacher, objective, pixels, target, device)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += float(loss.detach())
        row = {"epoch": epoch, "train_loss": total / steps_per_epoch, "seconds": time.perf_counter() - started,
               "val_thin_f1": None, "val_defect_miou": None}
        if epoch % VALIDATE_EVERY == 0 or epoch == config["epochs"]:
            scores = report(list(predict(model, val_images, device, config["batch_size"])), val_masks)
            row.update(val_thin_f1=scores["thin_f1"], val_defect_miou=scores["el10"]["defect_macro_iou"])
            write_json(directory / "validation.json", {"epoch": epoch, **scores})
        history.append(row)
        save(directory / "last.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                                     "epoch": epoch, "history": history})
        write_csv(directory / "history.csv", history)
        write_json(directory / "status.json", {"state": "training", "epoch": epoch})
        print(f"epoch={epoch}/{config['epochs']} loss={row['train_loss']:.4f} seconds={row['seconds']:.0f}"
              + (f" val_thin_f1={row['val_thin_f1']} val_defect_miou={row['val_defect_miou']}" if row["val_defect_miou"] is not None else ""), flush=True)
    write_json(directory / "status.json", {"state": "completed", "epoch": config["epochs"]})


def evaluate(args):
    device = torch.device(args.device)
    directory = directory_for(args.output, args.arm, args.fold, args.seed)
    config = json.loads((directory / "config.json").read_text())
    if (directory / "test_metrics.json").is_file():
        print(f"Already tested: {directory}")
        return
    checkpoint = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
    if checkpoint["epoch"] != config["epochs"]:
        raise SystemExit(f"ERROR: Training stopped at epoch {checkpoint['epoch']}; resume it first")
    samples = split(args.data_root, args.fold)
    if digest(samples) != config["data_sha256"]:
        raise SystemExit("ERROR: Dataset or splits changed since training")
    plan = json.loads((directory / "plan.json").read_text())["plan"] if args.arm in PLANNED_ARMS else None
    model = network(args.arm, plan, pretrained=False)
    model.load_state_dict(checkpoint["model"])
    images, masks = load(samples["test"])
    predictions = list(predict(model.to(device), images, device, config["batch_size"]))
    (directory / "predictions").mkdir(exist_ok=True)
    for (path, _), prediction in zip(samples["test"], predictions):
        Image.fromarray(prediction).save(directory / "predictions" / path.name)
    scores = report(predictions, masks)
    write_json(directory / "test_metrics.json", {"epoch": checkpoint["epoch"], **scores})
    print(f"test {args.arm} fold {args.fold}: thin_f1={scores['thin_f1']} defect_miou={scores['el10']['defect_macro_iou']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--fold", type=int, choices=range(FOLD_COUNT), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu", "mps"))
    for name in ("--epochs", "--repeats", "--batch-size"):
        parser.add_argument(name, type=int, help="Smoke tests only; the fixed protocol is the default")
    args = parser.parse_args(argv)
    (train if args.action == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
