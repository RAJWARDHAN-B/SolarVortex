import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import optuna
from PIL import Image
import torch

from datasets.el_classes import EL_CLASSES
from training.optuna_lite import balanced_score, main


class OptunaLiteTests(unittest.TestCase):
    def test_balanced_score_counts_false_positives_and_rejects_missing_support(self):
        def row(name, tp, fp, fn):
            return {"name": name, "support_pixels": tp + fn, "dice": 2 * tp / (2 * tp + fp + fn)}
        report = {"el10": {"per_class": [row("crack", 5, 5, 5), row("gridline", 4, 0, 4)]}}
        self.assertAlmostEqual(balanced_score(report), (0.5 + 2 / 3) / 2)
        report["el10"]["per_class"][0]["support_pixels"] = 0
        with self.assertRaisesRegex(ValueError, "ground-truth support"):
            balanced_score(report)

    @patch("training.run.plot_history")
    def test_interrupted_study_resumes_without_overwriting_trials(self, plot):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            for index, split in enumerate(("train", "val", "test")):
                images = data / f"el_images_{split}"
                masks = data / f"el_masks_{split}"
                images.mkdir(parents=True)
                masks.mkdir(parents=True)
                name = f"ARTS_{index:05d}_r1_c1.png"
                Image.fromarray(np.full((32, 32), 110, np.uint8)).save(images / name)
                labels = np.zeros((32, 32), np.uint8)
                labels[:8] = 14
                labels[8:16] = 15
                Image.fromarray(labels).save(masks / name)
            with (data / "ListOfClassesAndColorCodes_test.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["Label", "Desc", "Class", "Red", "Green", "Blue"])
                writer.writeheader()
                for entry in EL_CLASSES:
                    writer.writerow(dict(zip(writer.fieldnames, (entry.label, entry.name, entry.kind, *entry.rgb))))
            study_dir, export_dir = root / "study", root / "export"
            arguments = [
                "--study-dir", str(study_dir), "--export-dir", str(export_dir), "--data-root", str(data),
                "--device", "cpu", "--workers", "0", "--batch-size", "1", "--epochs", "1",
                "--max-trials", "3", "--hours", "1",
            ]
            original = optuna.study.Study.optimize
            calls = 0

            def interrupted(study, *args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise KeyboardInterrupt()
                return original(study, *args, **kwargs)

            threads = torch.get_num_threads()
            torch.set_num_threads(2)
            try:
                with patch.object(optuna.study.Study, "optimize", interrupted):
                    with self.assertRaises(KeyboardInterrupt):
                        main(arguments)
                first = json.loads((export_dir / "summary.json").read_text())
                self.assertEqual(len(first["trials"]), 1)
                self.assertEqual(first["trials"][0]["state"], "COMPLETE")
                with self.assertRaises(FileExistsError):
                    main(arguments)
                interrupted_study = optuna.load_study(study_name="lite-balanced-v1", storage=f"sqlite:///{study_dir / 'study.sqlite3'}")
                interrupted_study.ask()
                main([*arguments, "--resume"])
                summary = json.loads((export_dir / "summary.json").read_text())
                self.assertEqual([t["state"] for t in summary["trials"]], ["COMPLETE", "FAIL", "COMPLETE"])
                self.assertEqual(summary["trials"][0], first["trials"][0])
                self.assertEqual(summary["protocol"]["deadline_utc"], first["protocol"]["deadline_utc"])
                for trial in summary["trials"]:
                    if trial["state"] != "COMPLETE":
                        continue
                    run = study_dir / "runs/solar-vortex-lite" / trial["details"]["run_name"]
                    best = json.loads((run / "best_validation.json").read_text())
                    self.assertAlmostEqual(trial["score"], balanced_score(best["val"]))
                    config = json.loads((run / "config.json").read_text())
                    self.assertEqual(config["focus_extra"], trial["parameters"]["focus_extra"])
                    self.assertTrue((run / "checkpoints/best.pt").is_file())
                    self.assertEqual(config["variant"], "detail-context")
            finally:
                torch.set_num_threads(threads)


if __name__ == "__main__":
    unittest.main()
