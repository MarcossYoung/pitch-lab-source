"""Manual player-review safety, native-frame selection and immutable export tests."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from videoanalyst.positioning_review import (annotation_template, file_hash, import_review,
    prepare, reference_inventory, select_frames, validate_review)


ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture():
    manifest = {"schema_version": 1, "benchmark_id": "test", "source": {"sha256": "source"},
                "setup_frame_indices": [1], "teams": ["unknown", "blue", "white"],
                "frames": [{"frame_index": 30, "timestamp_seconds": 1., "image_sha256": "image",
                            "width": 1920, "height": 1080, "first_pass": True}]}
    review = annotation_template(manifest, "manifest")
    review["reviewer"] = "tester"
    return manifest, review


def player():
    return {"observation_id": "f30-p1", "bbox_xyxy": [10., 20., 100., 200.],
            "ground_pixel": {"x": 55., "y": 198.}, "ground_status": "visible",
            "identity_id": "blue-01", "identity_status": "confirmed", "team_id": "blue", "role": "player",
            "notes": "", "provenance": "manual_review"}


class PositioningReviewTests(unittest.TestCase):
    def test_actual_selection_has_no_setup_or_holdout_leakage(self):
        config = json.loads((ROOT / "benchmark/configs/player-positioning/seg1_9m04-9m34.review.json").read_text())
        camera = json.loads((ROOT / config["camera_config"]).read_text())
        splits = json.loads((ROOT / camera["detector_split_config"]).read_text())
        frames = select_frames(config, camera["setup_frame_indices"], splits["splits"], 30., 120.)
        self.assertEqual(len(frames), 38)
        self.assertEqual(sum(f["first_pass"] for f in frames), 6)
        self.assertNotIn(16860, [f["frame_index"] for f in frames])
        self.assertEqual(frames[0]["frame_index"], 16320)
        self.assertEqual(frames[-1]["timestamp_seconds"], 574.)
        for group in config["consecutive_frame_bursts"]:
            self.assertTrue(set(group) <= {f["frame_index"] for f in frames})
        bad = copy.deepcopy(config)
        bad["additional_frame_indices"].append(16860)
        with self.assertRaisesRegex(ValueError, "overlap"):
            select_frames(bad, camera["setup_frame_indices"], splits["splits"], 30., 120.)
        bad_splits = copy.deepcopy(splits["splits"])
        bad_splits["test"].append(17300)  # nearby, not an exact selected frame
        with self.assertRaisesRegex(ValueError, "holdout"):
            select_frames(config, camera["setup_frame_indices"], bad_splits, 30., 120.)

    def test_invalid_bursts_and_intervals_rejected(self):
        config = {"start_frame_index": 30, "end_frame_index_inclusive": 60, "regular_step_frames": 30,
                  "additional_frame_indices": [], "consecutive_frame_bursts": [], "first_pass_frame_indices": [30]}
        splits = {"train": [1], "validation": [1000], "test": [2000]}
        for field, value in (("regular_step_frames", 0), ("additional_frame_indices", [29]),
                             ("consecutive_frame_bursts", [[35, 37]]), ("first_pass_frame_indices", [45])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                select_frames({**config, field: value}, [1], splits, 30., 1.)

    def test_template_contains_no_invented_players(self):
        manifest, review = fixture()
        self.assertEqual(review["frames"][0]["players"], [])
        report = validate_review(review, manifest, "manifest")
        self.assertEqual(report["completed_frames"], 0)
        self.assertFalse(report["ready_for_metric_scoring"])
        self.assertEqual(report["status"], "partial_player_review")

    def test_completed_labels_still_do_not_approve_calibration(self):
        manifest, review = fixture()
        review["frames"][0].update(frame_status="usable", inventory_complete=True, players=[player()])
        report = validate_review(review, manifest, "manifest")
        self.assertEqual(report["completed_frames"], 1)
        self.assertEqual(report["observable_player_ground_points"], 1)
        self.assertEqual(report["confirmed_identity_observations"], 1)
        self.assertFalse(report["ready_for_metric_scoring"])

    def test_wrong_source_changed_frame_or_missing_reviewer_rejected(self):
        manifest, review = fixture()
        for key, value in (("manifest_sha256", "wrong"), ("source_video_sha256", "wrong"), ("reviewer", "")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_review({**review, key: value}, manifest, "manifest")
        for key, value in (("frame_index", 1), ("image_sha256", "wrong"), ("timestamp_seconds", 1.1)):
            bad = copy.deepcopy(review)
            bad["frames"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_review(bad, manifest, "manifest")

    def test_hidden_ground_invalid_boxes_and_automatic_provenance_rejected(self):
        manifest, review = fixture()
        changes = ({"ground_status": "occluded"}, {"ground_pixel": {"x": float("nan"), "y": 20}},
                   {"ground_pixel": {"x": 1920, "y": 20}}, {"ground_pixel": None},
                   {"bbox_xyxy": [100, 0, 50, 200]}, {"bbox_xyxy": [0, 0, 2000, 200]},
                   {"provenance": "detector"}, {"team_id": "invented"}, {"identity_status": "unknown"})
        for change in changes:
            review["frames"][0]["players"] = [{**player(), **change}]
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_review(review, manifest, "manifest")

    def test_unknown_and_unusable_labels_are_not_ground_truth_positions(self):
        manifest, review = fixture()
        p = {**player(), "ground_pixel": None, "ground_status": "occluded", "identity_id": None,
             "identity_status": "unknown", "team_id": "unknown"}
        review["frames"][0].update(frame_status="usable", inventory_complete=True, players=[p])
        report = validate_review(review, manifest, "manifest")
        self.assertEqual(report["completed_frames"], 1)
        self.assertEqual(report["observable_player_ground_points"], 0)
        review["frames"][0].update(frame_status="unusable", frame_reason="")
        with self.assertRaisesRegex(ValueError, "reason"):
            validate_review(review, manifest, "manifest")
        review["frames"][0]["frame_reason"] = "feet not distinguishable"
        self.assertEqual(validate_review(review, manifest, "manifest")["observable_player_ground_points"], 0)

    def test_duplicate_identities_and_unexplained_groups_rejected(self):
        manifest, review = fixture()
        review["frames"][0]["players"] = [player(), {**player(), "observation_id": "f30-p2"}]
        with self.assertRaisesRegex(ValueError, "Same identity"):
            validate_review(review, manifest, "manifest")
        review["frames"][0].update(players=[], unresolved_groups=True)
        with self.assertRaisesRegex(ValueError, "notes"):
            validate_review(review, manifest, "manifest")

    def test_reference_inventory_is_not_an_accepted_mapping(self):
        corpus = {"anchors": [{"frame_index": 30, "intersections": [{"training_labels": {"player_obstructed": False}}],
                               "homography": "must not copy"}]}
        refs = {"calibrations": [{"frame_index": 30, "landmarks_used": [{}, {}]}]}
        records = reference_inventory(corpus, refs, ["corpus", "annotations"])[30]
        self.assertEqual([r["point_count"] for r in records], [1, 2])
        for record in records:
            self.assertFalse(record["stored_homography_used"])
            self.assertNotIn("homography", record)
            self.assertEqual(record["status"], "candidate_requires_refit_and_validation")

    def test_import_fresh_only_destination_integrity_and_partial_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            bundle.mkdir()
            image = bundle / "image.png"
            image.write_bytes(b"fixture")
            manifest, _ = fixture()
            manifest["project_root"] = ".."
            manifest["frames"][0].update(image="image.png", image_sha256=file_hash(image))
            manifest_path = bundle / "manifest.json"
            write(manifest_path, manifest)
            review = annotation_template(manifest, file_hash(manifest_path))
            review["reviewer"] = "tester"
            review_path = root / "draft.json"
            write(review_path, review)
            output = root / "benchmark/annotations/player-positioning/first.json"
            with self.assertRaisesRegex(ValueError, "incomplete"):
                import_review(manifest_path, review_path, output, require_complete=True)
            with self.assertRaisesRegex(ValueError, "destination"):
                import_review(manifest_path, review_path, root / "benchmark/anchors/not-allowed.json")
            result = import_review(manifest_path, review_path, output)
            self.assertEqual(result["status"], "partial_player_review")
            with self.assertRaisesRegex(ValueError, "never overwritten"):
                import_review(manifest_path, review_path, output)
            image.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "image changed"):
                import_review(manifest_path, review_path, output.with_name("second.json"))

    def test_prepare_decodes_exact_frames_and_never_runs_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "source.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30., (64, 48))
            self.assertTrue(writer.isOpened())
            for i in range(12):
                writer.write(np.full((48, 64, 3), 20+i*10, dtype=np.uint8))
            writer.release()
            capture = cv2.VideoCapture(str(video))
            ok, first = capture.read()
            capture.release()
            self.assertTrue(ok)
            cv2.imwrite(str(root / "known.png"), first)
            config = {"schema_version": 1, "benchmark_id": "fixture", "project_root": ".", "camera_config": "camera.json",
                      "reference_annotations": "refs.json", "start_frame_index": 0, "end_frame_index_inclusive": 9,
                      "regular_step_frames": 3, "additional_frame_indices": [], "consecutive_frame_bursts": [],
                      "first_pass_frame_indices": [0, 9], "teams": ["unknown"], "protocol": {}}
            write(root / "config.json", config)
            write(root / "camera.json", {"project_root": ".", "anchor_corpus": "corpus.json", "frames_manifest": "clean.json",
                                         "detector_split_config": "split.json", "setup_frame_indices": [10, 11]})
            write(root / "corpus.json", {"source_video": "source.avi", "corpus_id": "fixture", "anchors": [],
                                         "coordinate_system": {}, "video_metadata": {"fps": 30., "width": 64, "height": 48, "frame_count": 12}})
            write(root / "refs.json", {"video_path": "source.avi", "calibrations": []})
            write(root / "split.json", {"project_root": ".", "anchor_corpus": "corpus.json", "minimum_split_gap_seconds": 1.,
                                        "splits": {"train": [10, 11], "validation": [900], "test": [1200]}})
            write(root / "clean.json", {"source_video": "source.avi", "frames": [
                {"frame_index": 0, "path": "known.png", "sha256": file_hash(root / "known.png"), "contains_overlays": False}]})
            with patch("videoanalyst.positioning_review.validate_corpus"), patch(
                    "videoanalyst.positioning_review.subprocess.run", return_value=SimpleNamespace(stdout="checkpoint\n")):
                result = prepare(root / "config.json", root / "bundle")
            self.assertEqual(result["frames"], 4)
            manifest = json.loads((root / "bundle/manifest.json").read_text())
            self.assertEqual([f["frame_index"] for f in manifest["frames"]], [0, 3, 6, 9])
            self.assertTrue(manifest["frames"][0]["matched_existing_clean_image"])
            self.assertEqual(manifest["component_execution"]["detection"], "not_run")
            self.assertIn('"players": []', (root / "bundle/review-template.json").read_text())
            self.assertNotIn("__REVIEW_PAYLOAD__", (root / "bundle/index.html").read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ValueError, "fresh output"):
                prepare(root / "config.json", root / "bundle")


if __name__ == "__main__":
    unittest.main()
