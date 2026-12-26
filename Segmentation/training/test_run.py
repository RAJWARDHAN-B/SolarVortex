import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from datasets.el_classes import EL_CLASSES
from datasets.folds import FOLDS_PATH, MISALIGNED_MASKS, module_group
from training.data import audit_datasets, load_datasets, prepare_manifest
from training.losses import SegmentationObjective
from training.run import TrainingPruned, coarse_predictions, main, make_loader


def tiny_model(*args, **kwargs):
    return torch.nn.Conv2d(1, 29, kernel_size=1)


class PipelineTests(unittest.TestCase):
    def test_ce_dice_ignores_pixels_and_has_finite_gradients(self):
        logits = torch.randn(1, 3, 1, 2, requires_grad=True)
        target = torch.tensor([[[1, 255]]])
        objective = SegmentationObjective("ce-dice")
        parts = objective.components(logits, target)
        expected = objective(logits[:, :, :, :1], target[:, :, :1])
        torch.testing.assert_close(parts["total"], expected)
        self.assertGreater(float(parts["soft_dice"]), 0)
        parts["total"].backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        torch.testing.assert_close(logits.grad[:, :, :, 1:], torch.zeros(1, 3, 1, 1))

    def test_ce_dice_background_and_all_ignored_cases(self):
        logits = torch.randn(1, 3, 2, 2, requires_grad=True)
        objective = SegmentationObjective("ce-dice")
        background = torch.zeros(1, 2, 2, dtype=torch.long)
        parts = objective.components(logits, background)
        self.assertEqual(float(parts["soft_dice"]), 0)
        torch.testing.assert_close(parts["total"], torch.nn.functional.cross_entropy(logits, background))
        ignored = torch.full_like(background, 255)
        loss = objective(logits, ignored)
        self.assertEqual(float(loss), 0)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_focus_loss_weights_only_target_classes_and_ignores_masked_pixels(self):
        torch.manual_seed(7)
        logits = torch.randn(1, 29, 1, 5, requires_grad=True)
        target = torch.tensor([[[0, 10, 14, 15, 255]]])
        parts = SegmentationObjective("ce-dice-focus").components(logits, target)
        base = SegmentationObjective("ce-dice").components(logits, target)
        per_pixel = torch.nn.functional.cross_entropy(logits, target, ignore_index=255, reduction="none")
        torch.testing.assert_close(parts["focus_ce"], 3 * per_pixel[0, 0, 1:4].sum() / 4)
        torch.testing.assert_close(parts["total"], base["total"] + parts["focus_ce"])
        torch.testing.assert_close(parts["cross_entropy"], base["cross_entropy"])
        parts["total"].backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        torch.testing.assert_close(logits.grad[:, :, :, 4], torch.zeros(1, 29, 1))
        with self.assertRaisesRegex(ValueError, "requires EL-29"):
            SegmentationObjective("ce-dice-focus")(torch.randn(1, 3, 1, 1), torch.zeros(1, 1, 1, dtype=torch.long))

    def test_custom_focus_weights_change_only_objective(self):
        torch.manual_seed(8)
        logits = torch.randn(1, 29, 1, 3)
        target = torch.tensor([[[0, 14, 15]]])
        base = SegmentationObjective("ce-dice-focus").components(logits, target)
        custom = SegmentationObjective("ce-dice-focus", focus_extra=6, dice_weight=0.5).components(logits, target)
        torch.testing.assert_close(custom["cross_entropy"], base["cross_entropy"])
        torch.testing.assert_close(custom["focus_ce"], 2 * base["focus_ce"])
        torch.testing.assert_close(custom["total"], custom["cross_entropy"] + 0.5 * custom["soft_dice"] + custom["focus_ce"])
        with self.assertRaises(ValueError):
            SegmentationObjective("ce-dice-focus", focus_extra=float("nan"))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "data"
        for index, split in enumerate(("train", "val", "test")):
            for kind in ("images", "masks"):
                directory = self.data / f"el_{kind}_{split}"
                directory.mkdir(parents=True)
                pixels = np.full((32, 32), 110 if kind == "images" else index, dtype=np.uint8)
                Image.fromarray(pixels).save(directory / f"ARTS_{index:05d}_r1_c1.png")
        with (self.data / "ListOfClassesAndColorCodes_test.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["Label", "Desc", "Class", "Red", "Green", "Blue"])
            writer.writeheader()
            for entry in EL_CLASSES:
                writer.writerow(dict(zip(writer.fieldnames, (entry.label, entry.name, entry.kind, *entry.rgb))))

    def arguments(self, name):
        return ["train", "--model", "unet", "--data-root", str(self.data), "--output-root", str(self.root / "runs"), "--run-name", name, "--epochs", "1", "--batch-size", "1", "--workers", "0", "--device", "cpu"]

    @patch("training.run.build_model", side_effect=tiny_model)
    def test_training_evaluation_resume_and_no_overwrite(self, factory):
        run_dir = main(self.arguments("integration"))
        self.assertTrue((run_dir / "checkpoints/best.pt").is_file())
        self.assertTrue((run_dir / "source/training/run.py").is_file())
        history = json.loads((run_dir / "history.json").read_text())
        self.assertEqual(len(history), 1)
        json.dumps(history, allow_nan=False)
        with Image.open(run_dir / "plots/training_curves.png") as figure:
            self.assertGreater(np.asarray(figure).std(), 0)
        evaluation = main(["evaluate", "--run-dir", str(run_dir), "--workers", "0", "--device", "cpu", "--figures", "1"])
        metrics = json.loads((evaluation / "metrics.json").read_text())
        self.assertEqual(metrics["split"], "test")
        self.assertEqual(metrics["el29"]["valid_pixels"], 32 * 32)
        prediction = next((evaluation / "predictions").glob("*.png"))
        with Image.open(prediction) as image:
            self.assertEqual(image.size, (32, 32))
            self.assertEqual(image.mode, "L")
        self.assertEqual(len(list((evaluation / "qualitative").glob("*.png"))), 1)
        self.assertEqual(np.load(evaluation / "el29_confusion_counts.npy").shape, (29, 29))
        with self.assertRaises(FileExistsError):
            main(self.arguments("integration"))
        main(["train", "--resume", str(run_dir / "checkpoints/last.pt"), "--epochs", "2", "--workers", "0", "--device", "cpu"])
        self.assertEqual(len(json.loads((run_dir / "history.json").read_text())), 2)
        resumed = torch.load(run_dir / "checkpoints/last.pt", weights_only=False)
        direct_args = self.arguments("uninterrupted")
        direct_args[direct_args.index("--epochs") + 1] = "2"
        direct_dir = main(direct_args)
        direct = torch.load(direct_dir / "checkpoints/last.pt", weights_only=False)
        for name in direct["model"]:
            torch.testing.assert_close(resumed["model"][name], direct["model"][name], rtol=0, atol=0)
        mask = next((self.data / "el_masks_test").glob("*.png"))
        Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(mask)
        with self.assertRaisesRegex(ValueError, "Dataset content differs"):
            main(["evaluate", "--run-dir", str(run_dir), "--workers", "0", "--device", "cpu"])

    def test_manifest_checksum(self):
        manifest = prepare_manifest(self.data, "module_grouped", 42)
        manifest["samples"]["test"][0]["image"] = "wrong.png"
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            load_datasets(self.data, manifest)

    def test_orphan_mask_is_rejected(self):
        Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(self.data / "el_masks_train/orphan.png")
        with self.assertRaisesRegex(ValueError, "Unpaired files"):
            prepare_manifest(self.data, "module_grouped", 42)

    @patch("training.run.build_model", side_effect=tiny_model)
    def test_smoke_is_separate_from_benchmark_runs(self, factory):
        directory = main(["smoke", "--model", "unet", "--data-root", str(self.data), "--output-root", str(self.root / "runs"), "--workers", "0", "--device", "cpu"])
        self.assertTrue((directory / "smoke.json").is_file())
        self.assertFalse((directory / "checkpoints").exists())

    @patch("training.run.build_model", side_effect=tiny_model)
    def test_solar_recipe_preserves_source_loss_and_checkpoint_contract(self, factory):
        arguments = self.arguments("solar-recipe")
        arguments[arguments.index("--model") + 1] = "solar-unet"
        run_dir = main([*arguments, "--variant", "detail", "--loss", "ce-dice"])
        config = json.loads((run_dir / "config.json").read_text())
        self.assertEqual(config["architecture_version"], "solar-unet-v1")
        self.assertEqual(config["loss"], "ce-dice")
        self.assertTrue((run_dir / "source/models/custom/solar_unet.py").is_file())
        self.assertTrue((run_dir / "source/training/losses.py").is_file())
        self.assertTrue((run_dir / "plots/loss_components.png").is_file())
        checkpoint = torch.load(run_dir / "checkpoints/best.pt", weights_only=False)
        self.assertEqual(checkpoint["best_val_loss"], checkpoint["history"][-1]["val"]["cross_entropy"])
        self.assertEqual(checkpoint["history"][-1]["val"]["objective"], "ce-dice")
        evaluation = main(["evaluate", "--run-dir", str(run_dir), "--workers", "0", "--device", "cpu", "--figures", "0"])
        report = json.loads((evaluation / "metrics.json").read_text())
        self.assertEqual(report["objective"], "ce-dice")

    def test_lite_training_and_validation_reload(self):
        arguments = self.arguments("lite-integration")
        arguments[arguments.index("--model") + 1] = "solar-vortex-lite"
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            run_dir = main([*arguments, "--loss", "ce-dice"])
            config = json.loads((run_dir / "config.json").read_text())
            self.assertEqual(config["variant"], "plain")
            self.assertTrue((run_dir / "source/models/custom/solar_vortex_lite.py").is_file())
            evaluation = main(["evaluate", "--run-dir", str(run_dir), "--eval-split", "val", "--workers", "0", "--device", "cpu", "--figures", "0"])
            metrics = json.loads((evaluation / "metrics.json").read_text())
            self.assertEqual(metrics["split"], "val")
            self.assertEqual(metrics["objective"], "ce-dice")
            self.assertEqual(metrics["epoch"], 1)
        finally:
            torch.set_num_threads(previous_threads)

    def test_lite_detail_training_and_validation_reload(self):
        arguments = self.arguments("lite-detail-integration")
        arguments[arguments.index("--model") + 1] = "solar-vortex-lite"
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            run_dir = main([*arguments, "--variant", "detail", "--loss", "ce-dice"])
            config = json.loads((run_dir / "config.json").read_text())
            self.assertEqual(config["variant"], "detail")
            evaluation = main(["evaluate", "--run-dir", str(run_dir), "--eval-split", "val", "--workers", "0", "--device", "cpu", "--figures", "0"])
            self.assertEqual(json.loads((evaluation / "metrics.json").read_text())["epoch"], 1)
        finally:
            torch.set_num_threads(previous_threads)

    def test_lite_detail_context_training_and_validation_reload(self):
        arguments = self.arguments("lite-detail-context-integration")
        arguments[arguments.index("--model") + 1] = "solar-vortex-lite"
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            run_dir = main([*arguments, "--variant", "detail-context", "--loss", "ce-dice"])
            config = json.loads((run_dir / "config.json").read_text())
            self.assertEqual(config["variant"], "detail-context")
            evaluation = main(["evaluate", "--run-dir", str(run_dir), "--eval-split", "val", "--workers", "0", "--device", "cpu", "--figures", "0"])
            self.assertEqual(json.loads((evaluation / "metrics.json").read_text())["epoch"], 1)
        finally:
            torch.set_num_threads(previous_threads)

    def test_lite_m_focus_training_and_validation_reload(self):
        arguments = self.arguments("lite-m-integration")
        arguments[arguments.index("--model") + 1] = "solar-vortex-lite-m"
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            run_dir = main([*arguments, "--variant", "detail-context", "--loss", "ce-dice-focus"])
            config = json.loads((run_dir / "config.json").read_text())
            self.assertEqual((config["architecture_version"], config["initialization_source"]), ("solar-vortex-lite-m", "random"))
            self.assertTrue((run_dir / "source/models/custom/solar_vortex_lite_v2.py").is_file())
            evaluation = main(["evaluate", "--run-dir", str(run_dir), "--eval-split", "val", "--workers", "0", "--device", "cpu", "--figures", "0"])
            self.assertEqual(json.loads((evaluation / "metrics.json").read_text())["epoch"], 1)
        finally:
            torch.set_num_threads(previous_threads)
        rejected = self.arguments("lite-m-pretrained")
        rejected[rejected.index("--model") + 1] = "solar-vortex-lite-m"
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            main([*rejected, "--init", "pretrained"])

    @patch("training.run.build_model", side_effect=tiny_model)
    def test_mobilenet_lite_pretrained_cli_records_weight_source(self, factory):
        arguments = self.arguments("mnv3l-pretrained")
        arguments[arguments.index("--model") + 1] = "solar-vortex-lite-mnv3l"
        run_dir = main([*arguments, "--init", "pretrained", "--variant", "detail-context", "--loss", "ce-dice-focus"])
        config = json.loads((run_dir / "config.json").read_text())
        self.assertEqual(config["initialization_source"], "ImageNet-1k timm mobilenetv3_large_100.ra_in1k")
        self.assertEqual(factory.call_args.args, ("solar-vortex-lite-mnv3l", "pretrained", "detail-context"))
        self.assertTrue(factory.call_args.kwargs["load_pretrained"])
        main(["evaluate", "--run-dir", str(run_dir), "--eval-split", "val", "--workers", "0", "--device", "cpu", "--figures", "0"])
        self.assertFalse(factory.call_args.kwargs["load_pretrained"])

    @patch("training.run.build_model", side_effect=tiny_model)
    def test_focus_loss_training_resume_and_validation(self, factory):
        for split in ("train", "val", "test"):
            mask = next((self.data / f"el_masks_{split}").glob("*.png"))
            pixels = np.zeros((32, 32), dtype=np.uint8)
            pixels[:8, :] = 14
            pixels[8:16, :] = 15
            Image.fromarray(pixels).save(mask)
        arguments = self.arguments("focus-integration")
        run_dir = main([*arguments, "--loss", "ce-dice-focus", "--focus-extra", "6", "--dice-weight", "0.5"])
        config = json.loads((run_dir / "config.json").read_text())
        self.assertEqual(config["loss"], "ce-dice-focus")
        self.assertEqual((config["focus_extra"], config["dice_weight"]), (6, 0.5))
        checkpoint = torch.load(run_dir / "checkpoints/best.pt", weights_only=False)
        self.assertEqual(checkpoint["best_val_loss"], checkpoint["history"][-1]["val"]["cross_entropy"])
        self.assertGreater(checkpoint["history"][-1]["train"]["focus_ce"], 0)
        evaluation = main(["evaluate", "--run-dir", str(run_dir), "--eval-split", "val", "--workers", "0", "--device", "cpu", "--figures", "0"])
        metrics = json.loads((evaluation / "metrics.json").read_text())
        self.assertEqual(metrics["objective"], "ce-dice-focus")
        self.assertGreater(metrics["focus_ce"], 0)
        self.assertAlmostEqual(metrics["focus_ce"], checkpoint["history"][-1]["val"]["focus_ce"], places=5)
        main(["train", "--resume", str(run_dir / "checkpoints/last.pt"), "--epochs", "2", "--workers", "0", "--device", "cpu"])
        self.assertEqual(len(json.loads((run_dir / "history.json").read_text())), 2)
        resumed = torch.load(run_dir / "checkpoints/last.pt", weights_only=False)
        self.assertEqual((resumed["config"]["focus_extra"], resumed["config"]["dice_weight"]), (6, 0.5))

    @patch("training.run.build_model", side_effect=tiny_model)
    def test_search_prunes_only_after_saving_selected_checkpoint(self, factory):
        arguments = self.arguments("prune")
        observed = []
        def prune(epoch, best):
            observed.append((epoch, best["epoch"]))
            return True
        with self.assertRaises(TrainingPruned):
            main([*arguments, "--loss", "ce-dice-focus", "--focus-extra", "6", "--dice-weight", "0.5"], epoch_callback=prune)
        run_dir = self.root / "runs/unet/prune"
        self.assertEqual(observed, [(1, 1)])
        self.assertEqual(json.loads((run_dir / "status.json").read_text())["state"], "pruned")
        config = json.loads((run_dir / "config.json").read_text())
        self.assertEqual((config["focus_extra"], config["dice_weight"]), (6, 0.5))
        checkpoint = torch.load(run_dir / "checkpoints/best.pt", weights_only=False)
        self.assertEqual(checkpoint["best_val_loss"], checkpoint["history"][0]["val"]["cross_entropy"])

    def test_module_groups_merge_repeated_modules(self):
        self.assertEqual(module_group("rotate_180_SDLE_00224_A1-DH3000-3000h-PT-cell52.png"), module_group("SDLE_00189_A1-DH3000-3000h-PT-cell19.png"))
        self.assertNotEqual(module_group("SDLE_00224_A1-DH3000-3000h-PT-cell52.png"), module_group("SDLE_00513_A10-DH3000-3000h-PT-cell45.png"))
        self.assertEqual(module_group("CFVS_00001_r1_c1.png"), module_group("CFVS_00046_r8_c4.png"))
        self.assertNotEqual(module_group("CFVS_00046_r8_c4.png"), module_group("CFVS_00047_r8_c1.png"))
        self.assertEqual(module_group("ARTS_00097_r4_c5.png"), module_group("ARTS_00005_r4_c5.png"))
        self.assertEqual(module_group("BMRK_00018_cell0078.png"), module_group("BMRK_02546_cell2246.png"))
        self.assertEqual(module_group("CSIR_00092_r12_c5.png"), "CSIR_00092")
        assignment = json.loads(FOLDS_PATH.read_text())["group_to_fold"]
        self.assertEqual(set(assignment.values()), set(range(5)))
        self.assertLessEqual({module_group(name) for name in MISALIGNED_MASKS}, set(assignment))

    @patch("training.run.build_model", side_effect=tiny_model)
    def test_fold_run_uses_final_epoch_and_skips_misaligned_masks(self, factory):
        folds = self.root / "folds.json"
        folds.write_text(json.dumps({"group_to_fold": {"ARTS_00000": 0, "ARTS_00001": 1, "ARTS_00002": 2}}))
        arguments = self.arguments("fold2") + ["--split", "module_folds", "--fold", "2"]
        with patch("datasets.folds.FOLDS_PATH", folds), patch("datasets.folds.MISALIGNED_MASKS", {"ARTS_00001_r1_c1.png", "ARTS_00002_r1_c1.png"}):
            run_dir = main(arguments)
        splits = json.loads((run_dir / "splits.json").read_text())["samples"]
        self.assertEqual({name: [Path(row["image"]).name for row in rows] for name, rows in splits.items()},
                         {"train": ["ARTS_00000_r1_c1.png"], "test": ["ARTS_00002_r1_c1.png"]})
        self.assertFalse((run_dir / "checkpoints/best.pt").exists())
        self.assertNotIn("val", json.loads((run_dir / "history.json").read_text())[0])
        command = ["evaluate", "--run-dir", str(run_dir), "--workers", "0", "--device", "cpu"]
        metrics = json.loads((main(command) / "metrics.json").read_text())
        self.assertEqual((metrics["split"], metrics["checkpoint"], metrics["epoch"]), ("test", "checkpoints/last.pt", 1))
        with self.assertRaisesRegex(ValueError, "no val split"):
            main([*command, "--eval-split", "val"])
        config = json.loads((run_dir / "config.json").read_text())
        (run_dir / "config.json").write_text(json.dumps({**config, "epochs": 2}))
        with self.assertRaisesRegex(ValueError, "stopped at epoch 1 of 2"):
            main(command)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            main(self.arguments("no-fold") + ["--split", "module_folds"])

    @patch("training.run.build_model", side_effect=tiny_model)
    def test_leakage_arms_swap_distinct_cells_and_score_final_epoch(self, factory):
        folds = self.root / "folds.json"
        folds.write_text(json.dumps({"group_to_fold": {"ARTS_00000": 0, "ARTS_00001": 1, "ARTS_00002": 2}}))
        for kind in ("images", "masks"):
            directory = self.data / f"el_{kind}_test"
            original = (directory / "ARTS_00002_r1_c1.png").read_bytes()
            for name in ("ARTS_00002_r1_c2.png", "flip_180_ARTS_00002_r1_c2.png"):
                (directory / name).write_bytes(original)
        with patch("datasets.folds.FOLDS_PATH", folds):
            clean = prepare_manifest(self.data, "leakage_clean", 2)
            run = main(self.arguments("related") + ["--split", "leakage_related", "--fold", "2"])
        related = json.loads((run / "splits.json").read_text())
        self.assertEqual(clean["samples"]["test"], related["samples"]["test"])
        clean_train, related_train, test = [
            {Path(row["image"]).name for row in rows}
            for rows in (clean["samples"]["train"], related["samples"]["train"], related["samples"]["test"])
        ]
        self.assertEqual(len(clean_train), 2)
        self.assertEqual(len(related_train), 2)
        self.assertEqual(len(related_train - clean_train), 1)
        self.assertEqual((related_train - clean_train) | test, {"ARTS_00002_r1_c1.png", "ARTS_00002_r1_c2.png"})
        self.assertFalse(related_train & test)
        self.assertEqual(audit_datasets(load_datasets(self.data, clean), "leakage_clean")["module_overlap"]["train_test"], [])
        self.assertEqual(json.loads((run / "dataset_audit.json").read_text())["module_overlap"]["train_test"], ["ARTS_00002"])
        evaluated = main(["evaluate", "--run-dir", str(run), "--workers", "0", "--device", "cpu", "--figures", "0"])
        metrics = json.loads((evaluated / "metrics.json").read_text())
        self.assertEqual((metrics["checkpoint"], metrics["epoch"]), ("checkpoints/last.pt", 1))

    def test_source_holdout_excludes_source_augments_and_misaligned_training_masks(self):
        for kind in ("images", "masks"):
            directory = self.data / f"el_{kind}_train"
            original = (directory / "ARTS_00000_r1_c1.png").read_bytes()
            for name in ("CSIR_00001_r1_c1.png", "flip_180_CSIR_00001_r1_c1.png", "ARTS_00008_r4_c1.png"):
                (directory / name).write_bytes(original)
        manifest = prepare_manifest(self.data, "source_holdout", 0)
        self.assertEqual({split: {Path(row["image"]).name for row in rows}
                          for split, rows in manifest["samples"].items()},
                         {"train": {f"ARTS_{i:05d}_r1_c1.png" for i in range(3)}, "test": {"CSIR_00001_r1_c1.png"}})

    @patch("training.run.build_model", side_effect=tiny_model)
    def test_source_matched_swaps_only_other_module_originals_at_fixed_size(self, factory):
        folds = self.root / "folds.json"
        folds.write_text(json.dumps({"group_to_fold": {
            "ARTS_00000": 0, "ARTS_00001": 1, "ARTS_00002": 2,
            "CSIR_00001": 2, "CSIR_00002": 0, "CSIR_00057": 0,
        }}))
        for kind in ("images", "masks"):
            directory = self.data / f"el_{kind}_train"
            original = (directory / "ARTS_00000_r1_c1.png").read_bytes()
            for name in ("CSIR_00001_r1_c1.png", "CSIR_00001_r2_c1.png", "CSIR_00002_r1_c1.png",
                         "flip_180_CSIR_00002_r1_c1.png", "CSIR_00057_r8_c6.png"):
                (directory / name).write_bytes(original)
        unseen = prepare_manifest(self.data, "source_holdout", 0)
        with patch("datasets.folds.FOLDS_PATH", folds):
            run = main(self.arguments("source-matched") + ["--split", "source_matched", "--holdout-source", "CSIR",
                                                            "--fold", "2"])
        matched = json.loads((run / "splits.json").read_text())
        train, test = [{Path(row["image"]).name for row in matched["samples"][split]} for split in ("train", "test")]
        self.assertEqual(len(train), len(unseen["samples"]["train"]))
        self.assertEqual({n for n in train if n.startswith("CSIR")}, {"CSIR_00002_r1_c1.png"})
        self.assertNotIn("flip_180_CSIR_00002_r1_c1.png", train)
        self.assertEqual(test, {"CSIR_00001_r1_c1.png", "CSIR_00001_r2_c1.png"})
        self.assertTrue(all(row in unseen["samples"]["test"] for row in matched["samples"]["test"]))
        self.assertEqual(json.loads((run / "dataset_audit.json").read_text())["module_overlap"]["train_test"], [])
        evaluated = main(["evaluate", "--run-dir", str(run), "--workers", "0", "--device", "cpu", "--figures", "0"])
        metrics = json.loads((evaluated / "metrics.json").read_text())
        self.assertEqual((metrics["checkpoint"], metrics["epoch"]), ("checkpoints/last.pt", 1))

    def test_training_loader_never_yields_single_image_batch(self):
        dataset = torch.utils.data.TensorDataset(torch.zeros(9, 1))
        sizes = [len(batch[0]) for batch in make_loader(dataset, 4, 0, torch.device("cpu"), shuffle=True)]
        self.assertEqual(sizes, [4, 4])
        self.assertEqual(sum(len(batch[0]) for batch in make_loader(dataset, 4, 0, torch.device("cpu"))), 9)

    def test_legacy_cleanup_preserves_weights(self):
        legacy = self.root / "results/U-Net"
        legacy.mkdir(parents=True)
        (legacy / "best_unet.pth").write_bytes(b"preserve")
        main(["cleanup", "--output-root", str(self.root / "results/runs")])
        archived = list((self.root / "results/legacy").rglob("best_unet.pth"))
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived[0].read_bytes(), b"preserve")
        self.assertFalse(legacy.exists())

    def test_coarse_probability_aggregation(self):
        logits = torch.full((1, 29, 1, 1), -20.0)
        logits[:, 14] = 2.0
        logits[:, 1] = 1.6
        logits[:, 2] = 1.6
        self.assertEqual(int(logits.argmax(1).item()), 14)
        self.assertEqual(int(coarse_predictions(logits).item()), 1)


if __name__ == "__main__":
    unittest.main()