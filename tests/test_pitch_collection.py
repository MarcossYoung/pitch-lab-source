import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_pitch_detector import fixture, write_json
from videoanalyst.pitch_collection import apply_review, dashboard, review_payload, select_lowest_rms, intersection_catalog
from videoanalyst.pitch_dataset import digest, export_dataset, load_split
from videoanalyst.pitch_learning_curve import build_plan, run_curve, temporal_groups


def collection_fixture(root):
    configs = []
    for video in ("a", "b"):
        folder = root / video
        cfg, corpus_path = fixture(folder)
        corpus = json.loads(corpus_path.read_text())
        corpus["source_video"] = video + ".mp4"
        write_json(corpus_path, corpus)
        path = folder / "benchmark/anchors/frames/manifest.json"
        manifest = json.loads(path.read_text())
        manifest["source_video"] = str(folder / (video + ".mp4"))
        write_json(path, manifest)
        configs.append({"video_id": video, "config": str(cfg.relative_to(root))})
    path = root / "benchmark/configs/collection.json"
    write_json(path, {"project_root": "../..", "sources": configs, "dataset_dir": "output/combined",
                      "expected_frames": 6, "minimum_split_gap_seconds": 120,
                      "learning_curve": {"fractions": [.5, 1.], "seeds": [42], "epochs": 1,
                                         "group_gap_seconds": 120, "purpose": "unit_test"}})
    export_dataset(path)
    return path


class CollectionTests(unittest.TestCase):
    def test_dashboard_exposes_stored_projection_without_refitting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = collection_fixture(root)
            path = root / "a/benchmark/anchors/manual.json"
            corpus = json.loads(path.read_text())
            matrix = [[10., 0., 50.], [0., 10., 150.], [0., 0., 1.]]
            corpus["anchors"][0]["homography"] = {"pitch_to_pixel": matrix}
            corpus["anchors"][1]["homography"] = None
            write_json(path, corpus)
            before = path.read_bytes()
            frames = review_payload(config, root)["frames"]
            self.assertEqual(frames[0]["stored_pitch_to_pixel"], matrix)
            self.assertIsNone(frames[1]["stored_pitch_to_pixel"])
            self.assertEqual({p["name"] for p in frames[0]["point_landmark_catalog"]},
                             {"goal_post_a", "goal_post_b", "goal_post_c", "goal_post_d"})
            frames[0]["stored_pitch_to_pixel"][0][0] = 999
            self.assertEqual(path.read_bytes(), before)

    def test_add_named_intersection_uses_canonical_coordinates_and_is_exported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = collection_fixture(root)
            review = review_payload(config, root)
            frame = review["frames"][0]
            frame["alignment_reviewed"] = True
            frame["landmarks"].append({"name": "halfway_x_fifteen_m_touch_a", "pixel": {"x": 50.25, "y": 30.75},
                                       "obstructed": False, "pitch": {"x": 999, "y": 999}})
            path = root / "review.json"
            write_json(path, review)
            result = apply_review(config, path)
            self.assertEqual(result["intersections_added"], 1)
            corpus = json.loads((root / "a/benchmark/anchors/manual.json").read_text())
            point = corpus["anchors"][0]["intersections"][-1]
            self.assertEqual(point["pitch"], {"x": 50., "y": 15.})
            self.assertEqual(point["pixel"], {"x": 50.25, "y": 30.75})
            self.assertTrue(point["training_labels"]["manually_clicked"])
            self.assertEqual(point["training_labels"]["manual_provenance"], "interactive_intersection_review")
            self.assertFalse(corpus["anchors"][0]["stored_homography_refit_after_review"])
            export_dataset(config)
            _, samples = load_split(root / "output/combined/manifest.json", "train")
            label = next(p for p in samples[0]["labels"] if p["name"] == point["name"])
            self.assertTrue(label["supervised"])

    def test_rejects_unknown_duplicate_and_outside_intersection_clicks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = collection_fixture(root)
            original = review_payload(config, root)
            corpus = root / "a/benchmark/anchors/manual.json"
            original_bytes = corpus.read_bytes()
            for name, pixel, aligned, obstruction in (
                ("wrong_name", {"x": 5, "y": 5}, True, False),
                ("goal_post_a", {"x": 5, "y": 5}, True, False),
                ("p0", {"x": 5, "y": 5}, True, False),
                ("halfway_x_touchline_a", {"x": 96, "y": 5}, True, False),
                ("halfway_x_touchline_a", {"x": float("nan"), "y": 5}, True, False),
                ("halfway_x_touchline_a", {"x": 5, "y": 5}, False, False),
                ("halfway_x_touchline_a", {"x": 5, "y": 5}, True, "unknown")):
                review = copy.deepcopy(original)
                review["frames"][0]["alignment_reviewed"] = aligned
                review["frames"][0]["landmarks"].append({"name": name, "pixel": pixel, "obstructed": obstruction})
                write_json(root / "review.json", review)
                with self.subTest(name=name, pixel=pixel, aligned=aligned), self.assertRaises(ValueError):
                    apply_review(config, root / "review.json")
                self.assertEqual(corpus.read_bytes(), original_bytes)

    def test_deadball_dropdown_requires_known_depth(self):
        self.assertEqual(len(intersection_catalog({})), 54)
        catalog = intersection_catalog({"coordinate_system": {"in_goal_depth_a_m": 6}})
        self.assertEqual(catalog["dead_ball_line_a_x_touchline_a"]["pitch"], {"x": -6., "y": 0.})
        self.assertNotIn("dead_ball_line_b_x_touchline_a", catalog)

    def test_review_migration_only_offered_for_exact_post_removal_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = collection_fixture(root)
            corpus = root / "a/benchmark/anchors/manual.json"
            data = json.loads(config.read_text())
            data["review_migrations"] = [{"video_id": "a", "from_corpus_sha256": "old-hash",
                "to_corpus_sha256": digest(corpus), "excluded_frame_indices": [8340]}]
            write_json(config, data)
            payload = review_payload(config, root)
            migration = payload["compatible_reviews"][0]
            self.assertEqual(migration["excluded_sample_ids"], ["a:8340"])
            self.assertEqual(migration["sources"][0]["corpus_sha256"], "old-hash")
            corpus.write_text(corpus.read_text() + "\n")
            self.assertEqual(review_payload(config, root)["compatible_reviews"], [])

    def test_lowest_rms_selects_whole_record_and_stable_tie(self):
        records = [{"source_file": source, "record_index": index,
                    "record": {"rms_reprojection_error": rms, "landmarks_used": [index]}}
                   for source, index, rms in (("b", 0, .5), ("a", 1, .2), ("a", 2, .2))]
        winner = select_lowest_rms(records)
        self.assertEqual(winner["record_index"], 1)
        self.assertEqual(winner["record"]["landmarks_used"], [1])
        records[0]["record"]["rms_reprojection_error"] = None
        with self.assertRaises(ValueError):
            select_lowest_rms(records)

    def test_multivideo_frame_ids_and_class_remapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = collection_fixture(root)
            manifest, samples = load_split(root / "output/combined/manifest.json", "train")
            self.assertEqual({s["sample_id"] for s in samples}, {"a:0", "b:0"})
            self.assertEqual(manifest["summary"]["train"]["frames"], 2)
            self.assertEqual([s["labels"][0]["class_id"] for s in samples], [0, 0])
            cfg = json.loads(config.read_text())
            cfg["sources"][1]["video_id"] = "a"
            write_json(config, cfg)
            with self.assertRaisesRegex(ValueError, "Duplicate video_id"):
                export_dataset(config)

    def test_review_draft_applies_clicks_and_keeps_recoverable_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = collection_fixture(root)
            review = review_payload(config, root)
            for frame in review["frames"]:
                frame["alignment_reviewed"] = True
                for p in frame["landmarks"]:
                    p["obstructed"] = False
                for g in frame["goals"].values():
                    g.update(status="not_in_view", pixel=None)
            review["frames"][0]["goals"]["goal_post_a"] = {"status": "visible", "pixel": {"x": 40., "y": 32.}}
            path = root / "review.json"
            write_json(path, review)
            result = apply_review(config, path)
            self.assertEqual(result["goal_posts_added"], 1)
            self.assertEqual(result["frames_complete"], 6)
            self.assertEqual(len(list((root / "output/pitch_detector/review-backups").glob("*.json"))), 2)
            with self.assertRaisesRegex(ValueError, "Stale review"):
                apply_review(config, path)
            with self.assertRaisesRegex(ValueError, "changed since export"):
                build_plan(config)
            export_dataset(config)
            self.assertEqual(build_plan(config)["status"], "ready")
            corpus = json.loads((root / "a/benchmark/anchors/manual.json").read_text())
            added = corpus["anchors"][0]["intersections"][-1]
            self.assertEqual(added["name"], "goal_post_a")
            self.assertEqual(added["pixel"], {"x": 40., "y": 32.})

    def test_invalid_review_does_not_write_any_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = collection_fixture(root)
            review = review_payload(config, root)
            path = root / "review.json"
            corpus = root / "a/benchmark/anchors/manual.json"
            original = corpus.read_bytes()
            review["frames"][0]["landmarks"][0]["pixel"]["x"] = 999
            write_json(path, review)
            with self.assertRaisesRegex(ValueError, "coordinates were changed"):
                apply_review(config, path)
            self.assertEqual(corpus.read_bytes(), original)

    def test_pending_review_blocks_training_and_dashboard_has_real_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = collection_fixture(root)
            plan = build_plan(config)
            self.assertEqual(plan["status"], "pending_review")
            with self.assertRaisesRegex(ValueError, "Review incomplete"):
                run_curve(config, root / "run")
            self.assertFalse((root / "run").exists())
            result = dashboard(config, root / "dashboard")
            html = Path(result["path"]).read_text(encoding="utf-8")
            self.assertNotIn("__COLLECTION_DATA__", html)
            self.assertIn('"a:0"', html)
            self.assertIn('"results": []', html)

    def test_temporal_groups_do_not_split_near_duplicates_or_combine_videos(self):
        samples = [{"video_id": video, "frame_time_seconds": time, "sample_id": str(i)}
                   for i, (video, time) in enumerate((("a", 562), ("a", 562.5), ("a", 567.3), ("a", 568),
                                                     ("a", 2000), ("b", 562))) ]
        groups = temporal_groups(samples, 120)
        self.assertEqual([len(g) for g in groups], [4, 1, 1])

    def test_curve_uses_nested_train_only_subsets_and_fixed_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = collection_fixture(root)
            plan = build_plan(config)
            sizes = [set(t["training_sample_ids"]) for t in plan["trials"]]
            self.assertTrue(sizes[0] <= sizes[-1])
            self.assertTrue(set(plan["fixed_validation_ids"]).isdisjoint(sizes[-1]))
            # A mocked ready plan tests orchestration without inventing real measurements.
            plan["status"] = "ready"
            report = {"training_at_best_epoch_1920_width": {"median_error_px": 1},
                      "best_validation_at_1920_width": {"median_error_px": 2},
                      "best_epoch": 1, "points_without_training_support": 0}
            with patch("videoanalyst.pitch_learning_curve.build_plan", return_value=plan), \
                 patch("videoanalyst.pitch_detector.train", return_value=report) as train:
                result = run_curve(config, root / "run")
                self.assertEqual(train.call_count, len(plan["trials"]))
            saved = json.loads(Path(result["report"]).read_text())
            self.assertEqual(saved["status"], "completed_not_quality_approved")
            self.assertFalse(saved["test_split_used"])


if __name__ == "__main__":
    unittest.main()
