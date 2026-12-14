import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_pitch_detector import fixture
from videoanalyst.pitch_dataset import export_dataset, load_split
from videoanalyst.pitch_diagnostic import run, select_samples


class DiagnosticTests(unittest.TestCase):
    def test_selection_rejects_duplicates_holdouts_and_empty_supervision(self):
        samples = [{"sample_id": str(i), "labels": [{"supervised": True}]} for i in range(4)]
        for ids in (["0"] * 4, ["0", "1", "2", "holdout"], ["0"]):
            with self.assertRaises(ValueError):
                select_samples(samples, ids)
        samples[0]["labels"][0]["supervised"] = False
        with self.assertRaisesRegex(ValueError, "supervised"):
            select_samples(samples, [str(i) for i in range(4)])

    def test_only_training_loaded_and_artifacts_match_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, _ = fixture(root)
            exported = export_dataset(config)
            manifest, original = load_split(exported["manifest"], "train")
            samples = []
            ids = [f"video:{i}" for i in range(4)]
            for sample_id in ids:
                item = copy.deepcopy(original[0])
                item["sample_id"] = sample_id
                samples.append(item)
            # Any attempted holdout load must fail, not silently succeed.
            for split in ("validation", "test"):
                (Path(exported["manifest"]).parent / f"{split}.json").write_text("invalid")

            def train_only(path, split):
                self.assertEqual(split, "train")
                return manifest, samples

            with patch("videoanalyst.pitch_diagnostic.load_split", side_effect=train_only) as loads, \
                    contextlib.redirect_stdout(io.StringIO()):
                report = run(exported["manifest"], root / "diagnostic", ids,
                             epochs=1, size=(96, 64), threads=1)
            loads.assert_called_once()
            self.assertFalse(report["validation_split_used"])
            self.assertFalse(report["test_split_used"])
            self.assertEqual(report["best_at_1920_width"]["eligible_manual_points"], 8)
            self.assertEqual(report["best_at_1920_width"], report["last_at_1920_width"])
            output = root / "diagnostic"
            self.assertEqual(len(list(output.glob("*.png"))), 4)
            self.assertTrue((output / "index.html").exists())
            self.assertTrue((output / "error-curve.svg").exists())
            predictions = json.loads((output / "best.predictions.json").read_text())
            self.assertEqual(predictions["model_at_1920_width"], report["best_at_1920_width"])
            with self.assertRaisesRegex(ValueError, "Output exists"):
                run(exported["manifest"], output, ids, epochs=1)


if __name__ == "__main__":
    unittest.main()
