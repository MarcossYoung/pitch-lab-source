import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from videoanalyst.pitch_dataset import assign_splits, digest, export_dataset, load_split
from videoanalyst.pitch_detector import (PitchKeypointNet, SparsePitchDataset, decode,
    evaluate_checkpoint, masked_location_loss, predict, train, training_location_prior)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def fixture(root):
    frames = root / "benchmark/anchors/frames"
    frames.mkdir(parents=True)
    anchors, images = [], []
    for index, time in enumerate((0., 200., 400.)):
        image = np.full((64, 96, 3), (30, 110, 30), dtype=np.uint8)
        cv2.circle(image, (30, 20), 3, (255, 255, 255), -1)
        path = frames / f"{index}.png"
        cv2.imwrite(str(path), image)
        images.append({"frame_index": index, "frame_time_seconds": time, "path": path.name,
                       "sha256": digest(path), "contains_overlays": False, "width": 96, "height": 64})
        points = [{"name": f"p{i}", "pitch": {"x": i, "y": 0}, "pixel": {"x": 30 + i, "y": 20},
                   "training_labels": {"manually_clicked": True, "in_usable_frame": True,
                                       "player_obstructed": (False if i < 2 else True if i == 2 else None)}}
                  for i in range(4)]
        anchors.append({"frame_index": index, "frame_time_seconds": time, "intersections": points,
                        "homography": {"pitch_to_pixel": "must never be used"}})
    corpus_path = root / "benchmark/anchors/manual.json"
    write_json(corpus_path, {"source_video": "source.mp4", "training_policy": {"manual_anchors_only": True},
                             "anchors": anchors})
    write_json(frames / "manifest.json", {"source_video": str(root / "source.mp4"), "frames": images})
    config = root / "benchmark/configs/training.json"
    write_json(config, {"project_root": "../..", "anchor_corpus": "benchmark/anchors/manual.json",
                       "frames_manifest": "benchmark/anchors/frames/manifest.json",
                       "dataset_dir": "output/dataset", "minimum_split_gap_seconds": 120,
                       "splits": {"train": [0], "validation": [1], "test": [2]}})
    return config, corpus_path


class PitchDatasetTests(unittest.TestCase):
    def test_split_exclusivity_and_temporal_leakage(self):
        anchors = [{"frame_index": i, "frame_time_seconds": float(i)} for i in range(3)]
        for splits, gap in (({"train": [0, 1], "validation": [1], "test": [2]}, .1),
                            ({"train": [0], "validation": [1], "test": [2]}, 120),
                            ({"train": [0], "validation": [1], "test": [3]}, .1)):
            with self.subTest(splits=splits, gap=gap), self.assertRaises(ValueError):
                assign_splits(anchors, splits, gap)

    def test_export_only_manual_visible_labels_and_preserves_review_work(self):
        with tempfile.TemporaryDirectory() as directory:
            config, _ = fixture(Path(directory))
            result = export_dataset(config)
            self.assertEqual(result["summary"]["train"]["supervised_points"], 2)
            manifest, samples = load_split(result["manifest"], "train")
            self.assertFalse(manifest["policy"]["homography_labels_used"])
            self.assertNotIn("homography", samples[0])
            self.assertEqual([l["ignore_reason"] for l in samples[0]["labels"]],
                             [None, None, "player_obstructed", "obstruction_unreviewed"])
            review = Path(result["manifest"]).parent / "line-review-tasks.json"
            review.write_text('"human work"')
            export_dataset(config)
            self.assertEqual(review.read_text(), '"human work"')

    def test_rejects_unverified_clicks_and_bad_image_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            config, corpus = fixture(Path(directory))
            data = json.loads(corpus.read_text())
            data["anchors"][0]["intersections"][0]["training_labels"]["manually_clicked"] = False
            write_json(corpus, data)
            with self.assertRaisesRegex(ValueError, "manual provenance"):
                export_dataset(config)
            data["anchors"][0]["intersections"][0]["training_labels"]["manually_clicked"] = True
            write_json(corpus, data)
            (Path(directory) / "benchmark/anchors/frames/0.png").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                export_dataset(config)

    def test_disallows_annotation_source(self):
        with tempfile.TemporaryDirectory() as directory:
            config, _ = fixture(Path(directory))
            data = json.loads(config.read_text())
            data["anchor_corpus"] = "benchmark/annotations/anything.json"
            write_json(config, data)
            with self.assertRaisesRegex(ValueError, "benchmark/anchors"):
                export_dataset(config)

    def test_modified_export_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            config, _ = fixture(Path(directory))
            result = export_dataset(config)
            (Path(result["manifest"]).parent / "train.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "hash/path mismatch"):
                load_split(result["manifest"], "train")


class PitchDetectorTests(unittest.TestCase):
    def test_missing_and_obstructed_channels_have_zero_gradient(self):
        logits = torch.randn(1, 3, 8, 12, requires_grad=True)
        xy = torch.tensor([[[.5, .5], [.4, .4], [.7, .7]]])
        mask = torch.tensor([[True, False, False]])
        loss = masked_location_loss(logits, xy, mask)
        loss.backward()
        self.assertGreater(float(logits.grad[0, 0].abs().sum()), 0)
        self.assertEqual(float(logits.grad[0, 1:].abs().sum()), 0)
        with self.assertRaises(ValueError):
            masked_location_loss(logits, xy, torch.zeros_like(mask))

    def test_pixel_center_decode_and_arbitrary_source_resolution(self):
        logits = torch.full((1, 4, 6), -50.)
        logits[0, 1, 2] = 50
        xy, _ = decode(logits, 120, 80)
        np.testing.assert_allclose(xy.numpy(), [[49.5, 29.5]])

    def test_sparse_dataset_never_treats_missing_as_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            config, _ = fixture(Path(directory))
            result = export_dataset(config)
            _, samples = load_split(result["manifest"], "train")
            _, _, mask = SparsePitchDataset(samples, 5, (96, 64))[0]
            self.assertEqual(mask.tolist(), [True, True, False, False, False])
            self.assertIsNone(training_location_prior(samples, list(range(5)))[4])

    def test_small_model_can_learn_and_has_expected_output_shape(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = PitchKeypointNet(2)
        image = torch.zeros(1, 3, 32, 48)
        image[:, :, 10:14, 20:24] = 1
        xy = torch.tensor([[[.45, .38], [.6, .6]]])
        mask = torch.tensor([[True, False]])
        optimizer = torch.optim.Adam(model.parameters(), lr=.005)
        before = float(masked_location_loss(model(image), xy, mask).detach())
        for _ in range(12):
            optimizer.zero_grad()
            loss = masked_location_loss(model(image), xy, mask)
            loss.backward()
            optimizer.step()
        self.assertEqual(tuple(model(image).shape), (1, 2, 16, 24))
        self.assertLess(float(masked_location_loss(model(image), xy, mask).detach()), before)

    def test_train_predict_roundtrip_and_test_labels_never_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, _ = fixture(root)
            result = export_dataset(config)
            # Deliberately invalid test file: training must not open it.
            (Path(result["manifest"]).parent / "test.json").write_text("not JSON")
            with patch("videoanalyst.pitch_detector.load_split", wraps=load_split) as loads, \
                 contextlib.redirect_stdout(io.StringIO()):
                report = train(result["manifest"], root / "run", epochs=1, size=(96, 64), threads=1)
            self.assertEqual([c.args[1] for c in loads.call_args_list], ["train", "validation"])
            self.assertFalse(report["test_split_used"])
            prediction = predict(report["checkpoint"], root / "benchmark/anchors/frames/1.png", root / "prediction")
            self.assertEqual(prediction["candidate_count"], 2)
            candidates = json.loads((root / "prediction/candidates.json").read_text())
            self.assertFalse(candidates["manual_anchor_used_at_inference"])
            self.assertFalse(candidates["globally_validated"])
            evaluation = evaluate_checkpoint(report["checkpoint"], result["manifest"], "validation", root / "eval.json")
            self.assertEqual(evaluation["model"]["eligible_manual_points"], 2)
            with self.assertRaisesRegex(ValueError, "already exists"):
                evaluate_checkpoint(report["checkpoint"], result["manifest"], "validation", root / "eval.json")
            changed_manifest = root / "changed-manifest.json"
            changed_manifest.write_text("{}")
            with self.assertRaisesRegex(ValueError, "different dataset manifest"):
                evaluate_checkpoint(report["checkpoint"], changed_manifest, "validation", root / "other-eval.json")
            with self.assertRaisesRegex(ValueError, "already exists"):
                train(result["manifest"], root / "run")


if __name__ == "__main__":
    unittest.main()
