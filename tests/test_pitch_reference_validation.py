"""Reference diagnostics must not select convenient truth or hide failed checks."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from videoanalyst.camera_model import legacy_homography, pitch_to_image
from videoanalyst.pitch_reference_validation import (choose_reference, compare_records,
    eligible_points, evaluate_reference, run, stats)


def point(name, x, y, pixel=None, obstructed=False):
    return {"name": name, "pitch": {"x": x, "y": y}, "pixel": pixel or {"x": x+10., "y": y+10.},
            "training_labels": {"manually_clicked": True, "in_usable_frame": True, "player_obstructed": obstructed}}


class PitchReferenceValidationTests(unittest.TestCase):
    def test_compare_exact_shared_clicks_and_extension(self):
        points = [point("one", 0, 0), point("two", 20, 0)]
        compared = compare_records(points, points + [point("extra", 50, 70)])
        self.assertEqual(compared["shared_names"], 2)
        self.assertEqual(compared["conflicting_names"], [])
        self.assertEqual(compared["only_second"], ["extra"])
        changed = copy.deepcopy(points)
        changed[0]["pixel"]["x"] += 1
        self.assertEqual(compare_records(points, changed)["conflicting_names"], ["one"])

    def test_source_priority_is_provenance_not_residual(self):
        historical = {"source": "annotations", "kind": "historical_manual_annotation", "points": [point("one", 0, 0)]}
        corpus = {"source": "anchors", "kind": "reviewed_corpus", "points": historical["points"] + [point("extra", 10, 20)]}
        selected, comparisons = choose_reference([historical, corpus])
        self.assertIs(selected, corpus)
        self.assertEqual(comparisons[0]["shared_names"], 1)
        bad = copy.deepcopy(corpus)
        bad["points"][0]["pitch"]["x"] = 100
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            choose_reference([historical, bad])
        with self.assertRaises(ValueError):
            choose_reference([])

    def test_obstruction_and_unknown_visibility_are_not_silently_promoted(self):
        points = [point("clear", 0, 0), point("blocked", 10, 0, obstructed=True),
                  point("unknown", 20, 0, obstructed=None)]
        original = copy.deepcopy(points)
        included, excluded = eligible_points({"kind": "reviewed_corpus", "points": points})
        self.assertEqual([p["name"] for p in included], ["clear"])
        self.assertEqual(len(excluded), 2)
        provisional, _ = eligible_points({"kind": "historical_manual_annotation", "points": points})
        self.assertEqual([p["name"] for p in provisional], ["clear", "unknown"])
        self.assertIsNone(provisional[1]["training_labels"]["player_obstructed"])
        self.assertEqual(points, original)

    def test_leave_one_out_exact_geometry_and_no_input_mutation(self):
        xy = np.array([[0., 0], [50., 0], [100., 0], [0., 70], [50., 70], [100., 70], [22., 15], [78., 55]])
        model = legacy_homography([[8., .2, 100], [.1, 5., 200], [.001, .0003, 1.]],
                                  frame_index=10, timestamp_seconds=1., image_size=[1920, 1080])
        uv = pitch_to_image(model, xy)
        frame = {"frame_index": 10, "frame_time_seconds": 1., "intersections": [
            point(str(i), x, y, {"x": u, "y": v}) for i, ((x, y), (u, v)) in enumerate(zip(xy, uv))]}
        before = copy.deepcopy(frame)
        result = evaluate_reference(frame, "legacy_homography", {"image_size": [1920, 1080]})
        self.assertLess(result["metrics"]["leave_one_out"]["metres"]["max"], 1e-4)
        self.assertEqual(result["metrics"]["leave_one_out"]["failed_points"], 0)
        self.assertEqual(result["model"]["status"], "estimated")
        self.assertTrue(result["model"]["provenance"]["target_manual_clicks_used"])
        self.assertEqual(frame, before)
        frame["intersections"][6]["pixel"]["x"] += 80
        bad = evaluate_reference(frame, "legacy_homography", {"image_size": [1920, 1080]})
        self.assertGreater(bad["points"][6]["leave_one_out"]["pixel_error"], 79.)
        self.assertEqual(len(bad["points"]), 8, "No automatic outlier removal")

    def test_too_few_leave_out_points_count_as_failures(self):
        frame = {"frame_index": 1, "frame_time_seconds": 1., "intersections":
                 [point(str(i), x, y) for i, (x, y) in enumerate(((0, 0), (100, 0), (0, 70), (100, 70)))]}
        result = evaluate_reference(frame, "legacy_homography", {"image_size": [1920, 1080]})
        self.assertEqual(result["metrics"]["leave_one_out"]["failed_points"], 4)
        self.assertIsNone(result["metrics"]["leave_one_out"]["metres"]["median"])
        self.assertTrue(all("leave_one_out_failure" in p for p in result["points"]))
        self.assertIsNone(stats([])["rms"])

    def test_existing_outputs_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "fresh"):
                run(Path(folder) / "nonexistent.json", folder)


if __name__ == "__main__":
    unittest.main()
