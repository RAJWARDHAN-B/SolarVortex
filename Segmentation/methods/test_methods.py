import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from datasets.folds import FOLD_COUNT, MISALIGNED_MASKS, module_group
from methods import diagnose, followup, objectives, planner, run, score, splits
from methods.models import LatticeFeatures, TopoELSeg
from methods.prepare import prepare


class SplitTests(unittest.TestCase):
    def test_prepare_copies_only_original_pairs_and_refuses_changed_copies(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, first, second = (root / name / "dataset_20221008" for name in ("source", "first", "second"))
            name = "ARTS_00200_r1_c1.png"
            for kind in ("images", "masks"):
                directory = source / f"el_{kind}_train"
                directory.mkdir(parents=True)
                for filename in (name, f"flip_1_{name}"):
                    Image.fromarray(np.zeros((8, 8), np.uint8)).save(directory / filename)
            mask = Path("el_masks_train") / name
            for destination in (first, second):
                self.assertEqual(prepare(source, destination), 1)
                self.assertFalse((destination / "el_images_train" / f"flip_1_{name}").exists())
            self.assertEqual(prepare(source, first), 1)
            Image.fromarray(np.ones((8, 8), np.uint8)).save(first / mask)
            with self.assertRaisesRegex(ValueError, "Existing dataset differs"):
                prepare(source, first)
            self.assertEqual((second / mask).read_bytes(), (source / mask).read_bytes())

    @unittest.skipUnless(splits.DATA_ROOT.is_dir(), "dataset not downloaded")
    def test_folds_are_disjoint_and_test_every_cell_once(self):
        tested = []
        for fold in range(FOLD_COUNT):
            parts = splits.split(splits.DATA_ROOT, fold)
            groups = {part: {module_group(image.name) for image, _ in rows} for part, rows in parts.items()}
            self.assertFalse(groups["train"] & groups["val"] or groups["train"] & groups["test"] or groups["val"] & groups["test"])
            self.assertFalse(MISALIGNED_MASKS & {image.name for part in ("train", "val") for image, _ in parts[part]})
            tested += [image.name for image, _ in parts["test"]]
        self.assertEqual((len(tested), len(set(tested))), (695, 695))


class ObjectiveTests(unittest.TestCase):
    def test_distillation_is_zero_for_equal_logits_and_skips_ignored_pixels(self):
        torch.manual_seed(1)
        teacher, student = torch.randn(1, 29, 1, 3), torch.randn(1, 29, 1, 3, requires_grad=True)
        valid = torch.tensor([[[True, True, False]]])
        for thin in (False, True):
            self.assertAlmostEqual(float(objectives.distillation(teacher, teacher, valid, thin)), 0, places=5)
            loss = objectives.distillation(student, teacher, valid, thin)
            self.assertGreater(float(loss), 0)
            gradient, = torch.autograd.grad(loss, student)
            self.assertEqual(float(gradient[..., 2].abs().sum()), 0)

    def test_thin_distillation_emphasises_teacher_crack_pixels(self):
        teacher = torch.zeros(1, 29, 1, 2)
        teacher[0, 14, 0, 0] = teacher[0, 0, 0, 1] = 20
        wrong_on_crack, wrong_on_background = teacher.clone(), teacher.clone()
        wrong_on_crack[..., 0], wrong_on_background[..., 1] = 0, 0
        valid = torch.ones(1, 1, 2, dtype=torch.bool)
        self.assertGreater(float(objectives.distillation(wrong_on_crack, teacher, valid, True)),
                           2 * float(objectives.distillation(wrong_on_background, teacher, valid, True)))


class ModelTests(unittest.TestCase):
    def test_gate_control_matches_lattice_model_size(self):
        size = lambda model: sum(p.numel() for p in model.parameters())
        self.assertEqual(size(TopoELSeg(True)), size(TopoELSeg(False)))

    def test_lattice_profile_finds_busbar_but_residual_removes_it(self):
        image = torch.zeros(1, 1, 32, 32)
        image[..., 10] = 1
        features = LatticeFeatures()(image)[0]
        self.assertTrue(bool((features[0, :, 10] == 1).all()))
        self.assertEqual(float(features[2].abs().max()), 0)


class PlannerTests(unittest.TestCase):
    def test_weight_floor_only_raises_crack_and_gridline_ce_weights(self):
        weights = [1.0] * len(run.CLASS_NAMES)
        weights[10], weights[14], weights[15] = 5.0, 3.0, 2.4
        original = {"class_weights": weights, "image_class_weights": weights.copy(), "rotate_90": False}
        raised = planner.with_thin_weight_floor(original)
        expected = weights.copy()
        expected[14:16] = [4.0, 4.0]
        self.assertEqual(raised, {**original, "class_weights": expected})
        self.assertEqual(original["class_weights"][14:16], [3.0, 2.4])

    def test_plan_reacts_to_thin_rare_and_oriented_data(self):
        image = np.full((64, 64), 0.5, np.float32)
        image[:, 20] = 1
        mask = np.zeros((64, 64), np.uint8)
        mask[:, 20], mask[40:60, 40:60] = 14, 11
        plain = np.zeros_like(mask)
        images, masks = [image] * 20, np.stack([mask] + [plain] * 19)
        plan = planner.make_plan(planner.fingerprint(images, masks))
        self.assertEqual(plan["thin_classes"], ["crack"])
        self.assertGreater(plan["class_weights"][14], plan["class_weights"][11])
        self.assertFalse(plan["rotate_90"])
        self.assertGreater(planner.image_weights(masks, plan)[0], planner.image_weights(masks, plan)[1])
        mixed = planner.make_plan(planner.fingerprint([image, image.T] * 10, masks))
        self.assertTrue(mixed["rotate_90"])


class FollowupTests(unittest.TestCase):
    def test_matrix_reuses_only_existing_seed_42_models(self):
        specs = list(followup.run_specs())
        self.assertEqual(len({(arm, fold, seed) for arm, fold, seed, _ in specs}), 45)
        reused = {(arm, seed) for arm, _, seed, reuse in specs if reuse}
        self.assertEqual(reused, {("unet-fixed", 42), ("adaptive", 42)})
        self.assertEqual(sum(not reuse for _, _, _, reuse in specs), 35)

    def test_decision_uses_paired_seed_recall_and_thin_f1(self):
        def metrics(crack_f1, gridline_f1, recall):
            return {"crack_f1": crack_f1, "gridline_f1": gridline_f1,
                    "thin_f1": (crack_f1 + gridline_f1) / 2, "crack_recall": recall}

        fixed, adaptive = metrics(0.5, 0.5, 0.59), metrics(0.49, 0.51, 0.57)
        for recalls, gridline, passed in (
            ((0.58, 0.58, 0.58), 0.50, True),
            ((0.579, 0.579, 0.579), 0.50, False),
            ((0.60, 0.60, 0.57), 0.50, False),
            ((0.59, 0.59, 0.59), 0.49, False),
        ):
            with self.subTest(recalls=recalls, gridline=gridline):
                scores = {seed: dict(zip(followup.ARMS, (fixed, adaptive, metrics(0.50, gridline, recall))))
                          for seed, recall in zip(followup.SEEDS, recalls)}
                result = followup.compare(scores)
                self.assertIs(result["weight_floor_passed"], passed)
                self.assertTrue(result["tradeoff_repeated_in_all_seeds"])


class DiagnosticTests(unittest.TestCase):
    def test_control_audit_distinguishes_recipe_changes_from_run_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            topo, adaptive = [Path(temp) / project for project in ("topo", "adaptive")]
            for root in (topo, adaptive):
                (root / "source").mkdir(parents=True)
                (root / "environment.json").write_text(json.dumps({"command": [root.name], "device": root.name}))
                (root / "config.json").write_text(json.dumps({"data_sha256": root.name}))
                (root / "split.json").write_text(json.dumps({"train": ["same"], "val": [root.name]}))
                (root / "source/example.py").write_text(root.name)
            self.assertEqual(diagnose.compare_controls(topo, adaptive), {
                "config_differences": {"data_sha256": ["topo", "adaptive"]},
                "different_partitions": ["val"],
                "different_environment_fields": ["device"],
                "different_source_files": ["example.py"],
            })

    def test_diagnostics_use_exact_and_tolerant_matches_and_preserve_undefined_rates(self):
        truth = np.array([[4, 0, 0, 0, 4, 0, 255]])
        pred = np.array([[4, 4, 0, 0, 0, 0, 4]])
        rows = diagnose.defect_scores(score.fold_scores().count(truth, pred))
        self.assertEqual(rows["crack"], {
            "labelled_pixels": 2, "precision": 0.5, "recall": 0.5, "f1": 0.5,
            "precision_2px": 1.0, "recall_2px": 0.5,
        })
        self.assertIsNone(rows["corrosion"]["f1"])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for part in ("train", "val", "test"):
            for kind in ("images", "masks"):
                (self.root / f"data/el_{kind}_{part}").mkdir(parents=True)
        rng, assignment = np.random.default_rng(0), {}
        for index in range(10):
            name = f"ARTS_{index + 200:05d}_r1_c1.png"
            mask = np.zeros((64, 64), np.uint8)
            mask[:, 8], mask[20], mask[30:34, 10:50], mask[45:60, 45:60] = 9, 15, 14, 11
            Image.fromarray(mask).save(self.root / "data/el_masks_train" / name)
            Image.fromarray(rng.integers(0, 255, (64, 64), dtype=np.uint8)).save(self.root / "data/el_images_train" / name)
            assignment[module_group(name)] = index % FOLD_COUNT
        folds = self.root / "folds.json"
        folds.write_text(json.dumps({"group_to_fold": assignment}))
        original = run.network
        for target in (patch.object(splits, "FOLDS_PATH", folds), patch.object(run, "FOLDS_PATH", folds),
                       patch.object(run, "network", lambda arm, plan=None, pretrained=True: original(arm, plan, False))):
            target.start()
            self.addCleanup(target.stop)

    def call(self, action, arm, fold=0, epochs=1, output="runs"):
        run.main([action, "--arm", arm, "--fold", str(fold), "--data-root", str(self.root / "data"), "--output", str(self.root / output),
                  "--device", "cpu", "--epochs", str(epochs), "--repeats", "1", "--batch-size", "2"])
        return self.root / output / arm / f"fold{fold}-seed42"

    def test_diagnostics_pool_saved_predictions_against_their_own_control(self):
        topo, adaptive = [self.root / project for project in ("topo", "adaptive")]
        data = self.root / "data"
        (adaptive / diagnose.DATA.parent).mkdir(parents=True)
        (adaptive / diagnose.DATA).symlink_to(data, target_is_directory=True)
        for fold in range(FOLD_COUNT):
            samples = splits.split(data, fold)
            config = {**run.SETTINGS, "data_sha256": splits.digest(samples)}
            for project, arm in ((topo, "unet-fixed"), (adaptive, "unet-fixed"), (adaptive, "adaptive")):
                directory = run.directory_for(project / diagnose.RUNS, arm, fold, 42)
                (directory / "source").mkdir(parents=True)
                (directory / "source/example.py").touch()
                for name, value in (
                    ("config", config),
                    ("split", {part: [image.name for image, _ in rows] for part, rows in samples.items()}),
                    ("environment", {"device": "cuda"}),
                    ("test_metrics", {"epoch": config["epochs"]}),
                    ("plan", {"plan": {"rotate_90": False}}),
                ):
                    (directory / f"{name}.json").write_text(json.dumps(value))
                if project == adaptive:
                    (directory / "predictions").mkdir()
                    for image, mask in samples["test"]:
                        with Image.open(mask) as original:
                            prediction = original.copy() if arm == "unet-fixed" else Image.new("L", original.size)
                            prediction.save(directory / "predictions" / image.name)
        result = diagnose.analyze(topo, adaptive, 42)
        pooled = result["adaptive_diagnostics"]["all_cells"]
        self.assertEqual(pooled["cells"], 10)
        self.assertEqual(pooled["unet-fixed"]["crack"]["recall"], 1)
        self.assertEqual(pooled["adaptive"]["crack"]["recall"], 0)

    def test_every_arm_trains_and_tests(self):
        with self.assertRaisesRegex(SystemExit, "Train the teacher"):
            self.call("train", "student-kd")
        for arm in run.ARMS:
            with self.subTest(arm=arm):
                self.call("train", arm)
                directory = self.call("evaluate", arm)
                self.assertEqual(len(list((directory / "predictions").glob("*.png"))), 2)
                self.assertTrue(np.isfinite(float(next(csv.DictReader((directory / "history.csv").open()))["train_loss"])))

    def test_weight_floor_checkpoint_scores_aligned_validation(self):
        directory = self.call("train", run.WEIGHT_FLOOR_ARM)
        config = followup.read_json(directory / "config.json")
        plan = followup.read_json(directory / "plan.json")["plan"]
        shared = score.fold_scores()
        images, masks = run.load(splits.split(self.root / "data", 0)["val"])
        counts = followup.validate_run(directory, config, plan, images, masks, torch.device("cpu"), shared)
        self.assertEqual(counts[-1], np.isin(masks, (10, 14)).sum())
        metrics = followup.validation_scores(shared, counts)
        self.assertLessEqual(metrics["crack_recall"], metrics["crack_recall_2px"])
        self.assertFalse((directory / "predictions").exists())
        with self.assertRaisesRegex(ValueError, "final epoch"):
            followup.validate_run(directory, {**config, "epochs": 50}, plan, images, masks, torch.device("cpu"), shared)

    def test_resumed_run_matches_uninterrupted_run(self):
        self.call("train", "adaptive", epochs=2, output="direct")
        original, calls = run.save, []

        def stop_after_first(path, value):
            original(path, value)
            calls.append(path)
            if len(calls) == 1:
                raise KeyboardInterrupt

        with patch.object(run, "save", stop_after_first):
            with self.assertRaises(KeyboardInterrupt):
                self.call("train", "adaptive", epochs=2, output="resumed")
            self.call("train", "adaptive", epochs=2, output="resumed")
        weights = [torch.load(self.root / name / "adaptive/fold0-seed42/last.pt", weights_only=False)["model"] for name in ("direct", "resumed")]
        for name in weights[0]:
            torch.testing.assert_close(weights[0][name], weights[1][name], rtol=0, atol=0)

    def test_scoring_pools_all_folds_and_rejects_shortened_runs(self):
        for fold in range(FOLD_COUNT):
            for arm in ("unet-fixed", "adaptive"):
                self.call("train", arm, fold)
                self.call("evaluate", arm, fold)
        arguments = ["adaptive", "--data-root", str(self.root / "data"), "--output", str(self.root / "runs")]
        with self.assertRaisesRegex(SystemExit, "fixed protocol"):
            score.main(arguments)
        score.main([*arguments, "--allow-smoke"])
        summary = json.loads((self.root / "runs/adaptive_summary.json").read_text())
        self.assertEqual(summary["cells"], 10)
        self.assertIn("adaptive minus unet-fixed", summary["differences"]["all_cells"])


if __name__ == "__main__":
    unittest.main()
