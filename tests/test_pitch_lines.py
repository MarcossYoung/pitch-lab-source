import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from videoanalyst.auto_calibration import detect_lines, validation_settings, BenchmarkInputError
from videoanalyst.pitch_lines import group_painted_segments, associate_pitch_lines, refine_grid_from_lines
from videoanalyst.transfer_validation import DEFAULTS, validate_pitch_grid


def fixture():
    catalog = [{"name": f"x{x}_y{y}", "x_line": f"x{x}", "y_line": f"y{y}",
                "pitch": {"x": x, "y": y}}
               for x in (0, 50, 100) for y in (0, 70)]
    segments = [[x, 40, x, 320] for x in (40, 240, 440)] + [[40, y, 440, y] for y in (40, 320)]
    matrix = np.array([[4., 0, 40], [0, 4, 40], [0, 0, 1]])
    return catalog, segments, matrix


class PitchLineTests(unittest.TestCase):
    def test_interrupted_support_is_grouped_but_gaps_are_not_paint(self):
        groups = group_painted_segments([[0, 20, 40, 20], [80, 20, 120, 20]])
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["covered_length_px"], 80)
        self.assertEqual(groups[0]["span_px"], 120)
        self.assertEqual(groups[0]["appearance"], "interrupted")
        self.assertIsNone(groups[0]["pitch_line_name"])

    def test_crossing_and_parallel_lines_remain_separate(self):
        groups = group_painted_segments([[0, 20, 100, 20], [0, 35, 100, 35], [50, 0, 50, 100]])
        self.assertEqual(len(groups), 3)

    def test_order_and_endpoint_reversal_do_not_change_grouping(self):
        segments = [[0, 20, 100, 20], [110, 20, 150, 20], [20, 50, 100, 50]]
        reverse = [s[2:] + s[:2] for s in reversed(segments)]
        self.assertEqual(group_painted_segments(segments), group_painted_segments(reverse))

    def test_duplicate_support_is_not_counted_twice(self):
        group = group_painted_segments([[0, 20, 100, 20], [0, 20, 100, 20]])[0]
        self.assertEqual(group["covered_length_px"], 100)
        self.assertEqual(group["occupancy_fraction"], 1)
        self.assertEqual(group_painted_segments([]), [])

    def test_ambiguous_line_identity_stays_unresolved(self):
        groups = group_painted_segments([[40, 35, 440, 35], [40, 45, 440, 45]])
        grid = {"lines": [{"name": "touchline_a", "axis": "y", "coordinate": 0,
                           "start": [40, 40], "end": [440, 40]}]}
        associations = associate_pitch_lines(grid, groups, DEFAULTS)
        self.assertEqual(associations[0]["status"], "ambiguous")
        self.assertIsNone(associations[0]["group_id"])

    def test_competing_identities_cannot_reuse_one_group(self):
        groups = group_painted_segments([[40, 40, 440, 40]])
        grid = {"lines": [{"name": name, "axis": "y", "coordinate": coordinate,
                           "start": [40, y], "end": [440, y]}
                          for name, coordinate, y in (("a", 0, 40), ("b", 5, 43))]}
        associations = associate_pitch_lines(grid, groups, DEFAULTS)
        self.assertEqual(sum(a["status"] == "matched" for a in associations), 1)

    def test_joint_fit_corrects_a_shift_using_only_observed_lines(self):
        catalog, segments, truth = fixture()
        prior = truth.copy()
        prior[:2, 2] += 12
        grid = validate_pitch_grid(prior, catalog, (400, 500, 3), segments, DEFAULTS)
        groups = group_painted_segments(segments)
        assignments = associate_pitch_lines(grid, groups, DEFAULTS)
        fitted, diagnostics = refine_grid_from_lines(prior, assignments, groups, catalog, (400, 500, 3), DEFAULTS)
        self.assertTrue(diagnostics["applied"], diagnostics)
        np.testing.assert_allclose(fitted / fitted[2, 2], truth, atol=1e-6)
        self.assertLess(diagnostics["after_line_rms_px"], 1e-6)
        self.assertTrue(validate_pitch_grid(fitted, catalog, (400, 500, 3), segments, DEFAULTS)["passed"])

    def test_large_joint_correction_is_rejected(self):
        catalog, segments, truth = fixture()
        prior = truth.copy()
        prior[:2, 2] += 23
        groups = group_painted_segments(segments)
        grid = validate_pitch_grid(prior, catalog, (400, 500, 3), segments, DEFAULTS)
        fitted, diagnostics = refine_grid_from_lines(prior, associate_pitch_lines(grid, groups, DEFAULTS),
                                                    groups, catalog, (400, 500, 3), DEFAULTS)
        self.assertIsNone(fitted)
        self.assertEqual(diagnostics["stop_reason"], "joint_fit_exceeds_motion_bound")

    def test_one_axis_cannot_refine_a_grid(self):
        catalog, segments, matrix = fixture()
        groups = group_painted_segments(segments[:3])
        grid = validate_pitch_grid(matrix, catalog, (400, 500, 3), segments[:3], DEFAULTS)
        fitted, diagnostics = refine_grid_from_lines(matrix, associate_pitch_lines(grid, groups, DEFAULTS),
                                                    groups, catalog, (400, 500, 3), DEFAULTS)
        self.assertIsNone(fitted)
        self.assertEqual(diagnostics["stop_reason"], "insufficient_independent_line_constraints")

    def test_all_visible_lines_contribute_to_candidate_score(self):
        catalog, segments, matrix = fixture()
        full = validate_pitch_grid(matrix, catalog, (400, 500, 3), segments, DEFAULTS)
        partial = validate_pitch_grid(matrix, catalog, (400, 500, 3), segments[1:], DEFAULTS)
        self.assertTrue(partial["passed"])
        self.assertLess(partial["visual_support_score"], full["visual_support_score"])
        self.assertEqual(partial["best_per_axis_support_score"], full["best_per_axis_support_score"])

    def test_settings_reject_underdetermined_fit_and_unbounded_angles(self):
        for settings in ({"joint_fit_minimum_lines": 4}, {"line_group_angle_degrees": 90},
                         {"line_association_distance_px": -1}, {"candidate_support_ranking": "invalid"}):
            with self.subTest(settings=settings), self.assertRaises(BenchmarkInputError):
                validation_settings(settings)
        self.assertEqual(validation_settings({})["candidate_support_ranking"], "best_per_axis")

    def test_anchor_free_export_has_no_named_landmarks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            frame = np.full((200, 300, 3), (40, 130, 40), dtype=np.uint8)
            cv2.line(frame, (20, 80), (280, 80), (255, 255, 255), 3)
            image = path / "input.png"
            cv2.imwrite(str(image), frame)
            code, result = detect_lines(image, path / "out")
            self.assertEqual(code, 0)
            data = json.loads(Path(result["lines"]).read_text())
            self.assertFalse(data["calibration_used"])
            self.assertFalse(data["pitch_identities_assigned"])
            self.assertGreater(len(data["detected_lines"]), 0)
            self.assertTrue(all(g["pitch_line_name"] is None for g in data["detected_lines"]))
            self.assertTrue(Path(result["overlay"]).is_file())


if __name__ == "__main__":
    unittest.main()
