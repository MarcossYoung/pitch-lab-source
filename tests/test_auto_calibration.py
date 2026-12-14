import unittest
from unittest.mock import patch

import cv2
import numpy as np

from videoanalyst.auto_calibration import (
    BenchmarkInputError, evaluate_gates, predict_frame, score_predictions,
    select_reference_anchor, select_reference_anchor_candidates, validation_settings,
)
from videoanalyst.transfer_validation import (
    DEFAULTS, _clip_projected_line, detect_painted_segments, spatial_support, validate_pitch_grid,
)


def _point(name, x, y, *, obstructed=False):
    return {
        "name": name,
        "pitch": {"x": 1.0, "y": 2.0},
        "pixel": {"x": x, "y": y},
        "training_labels": {"player_obstructed": obstructed},
    }


class AutoCalibrationTests(unittest.TestCase):
    def test_reference_is_nearest_different_anchor_with_earlier_tie_break(self):
        anchors = [{"frame_index": 10}, {"frame_index": 20}, {"frame_index": 30}]
        self.assertEqual(select_reference_anchor(20, anchors)["frame_index"], 10)
        self.assertEqual(select_reference_anchor(10, anchors)["frame_index"], 20)

    def test_scoring_separates_player_obstructed_landmarks(self):
        anchors = [
            {
                "frame_index": 10,
                "frame_time_seconds": 1.0,
                "intersections": [_point("clean", 10, 10), _point("blocked", 20, 20, obstructed=True)],
            }
        ]
        predictions = {
            "frames": [
                {
                    "frame_index": 10,
                    "intersections": [_point("clean", 13, 14), _point("blocked", 120, 20)],
                }
            ]
        }
        aggregate = score_predictions(predictions, anchors)["aggregate"]
        self.assertEqual(aggregate["reviewed_unobstructed_median_pvsclm_px"], 5.0)
        self.assertEqual(aggregate["median_pvsclm_px"], 52.5)
        self.assertEqual(aggregate["reviewed_unobstructed_coverage"], 1.0)

    def test_quality_gates_have_deterministic_pass_result(self):
        metrics = {
            "aggregate": {
                "reviewed_unobstructed_coverage": 0.9,
                "reviewed_unobstructed_median_pvsclm_px": 4.0,
                "reviewed_unobstructed_p95_pvsclm_px": 11.0,
            }
        }
        self.assertTrue(evaluate_gates(metrics, {})["passed"])
        metrics["aggregate"]["reviewed_unobstructed_p95_pvsclm_px"] = 13.0
        self.assertFalse(evaluate_gates(metrics, {})["passed"])


def _grid_fixture():
    catalog = [{"name": f"{xname}_x_{yname}", "pitch": {"x": x, "y": y},
                "x_line": xname, "y_line": yname}
               for xname, x in (("goal_line_a", 0), ("halfway", 50), ("goal_line_b", 100))
               for yname, y in (("touchline_a", 0), ("touchline_b", 70))]
    matrix = np.array([[4., 0, 40], [0, 4, 40], [0, 0, 1]])
    frame = np.full((400, 500, 3), (40, 130, 40), dtype=np.uint8)
    for x in (40, 240, 440):
        cv2.line(frame, (x, 40), (x, 320), (255, 255, 255), 3)
    for y in (40, 320):
        cv2.line(frame, (40, y), (440, y), (255, 255, 255), 3)
    return catalog, matrix, frame


class TransferValidationTests(unittest.TestCase):
    def test_horizon_outside_visible_region_is_clipped_without_bridging_the_pole(self):
        matrix = np.array([[1., 0, 0], [0, 1, 0], [-.01, 0, 1]])
        endpoints = np.array([[0., 20, 1], [200, 20, 1]])
        clipped = _clip_projected_line(endpoints, matrix, 1, 500, 400)
        self.assertIsNotNone(clipped)
        self.assertTrue(np.isfinite(clipped).all())
        self.assertTrue(np.all(clipped >= 0))
        self.assertLessEqual(clipped[:, 0].max(), 499.00001)
        self.assertLessEqual(clipped[:, 1].max(), 399.00001)

    def test_diagonal_extent_cannot_replace_area_support(self):
        points = [(i, i) for i in range(0, 400, 20)]
        result = spatial_support(points, (400, 500, 3), DEFAULTS)
        self.assertGreater(result["width_fraction"], .2)
        self.assertFalse(result["passed"])

    def test_distributed_points_pass_and_clustered_points_fail(self):
        points = [(20, 20), (480, 20), (480, 380), (20, 380)]
        self.assertTrue(spatial_support(points, (400, 500, 3), DEFAULTS)["passed"])
        self.assertFalse(spatial_support(np.asarray(points) * .01, (400, 500, 3), DEFAULTS)["passed"])

    def test_true_grid_passes_and_collinear_but_shifted_grid_fails(self):
        catalog, matrix, frame = _grid_fixture()
        segments = detect_painted_segments(frame)
        self.assertTrue(validate_pitch_grid(matrix, catalog, frame.shape, segments, DEFAULTS)["passed"])
        shifted = matrix.copy()
        shifted[0, 2] += 30
        result = validate_pitch_grid(shifted, catalog, frame.shape, segments, DEFAULTS)
        self.assertEqual(result["stop_reason"], "insufficient_visible_pitch_line_support")

    def test_blank_turf_and_one_axis_are_not_grid_confirmation(self):
        catalog, matrix, frame = _grid_fixture()
        self.assertFalse(validate_pitch_grid(matrix, catalog, frame.shape, [], DEFAULTS)["passed"])
        horizontal = [[40, 40, 440, 40], [40, 320, 440, 320]]
        self.assertFalse(validate_pitch_grid(matrix, catalog, frame.shape, horizontal, DEFAULTS)["passed"])

    def test_singular_nonfinite_and_horizon_crossing_fail(self):
        catalog, matrix, frame = _grid_fixture()
        matrices = [np.zeros((3, 3)), np.full((3, 3), np.nan),
                    np.array([[4., 0, 40], [0, 4, 40], [0, -.02, 1]])]
        for invalid in matrices:
            with self.subTest(matrix=invalid):
                self.assertFalse(validate_pitch_grid(invalid, catalog, frame.shape, [], DEFAULTS)["passed"])

    def test_bad_settings_are_input_errors(self):
        for settings in ({"minimum_inliers": 3}, {"maximum_reference_candidates": 1.5},
                         {"minimum_line_support_fraction": 2}, {"line_distance_threshold_px": float('nan')}):
            with self.subTest(settings=settings), self.assertRaises(BenchmarkInputError):
                validation_settings(settings)

    def test_candidate_order_excludes_target_and_breaks_ties_by_frame(self):
        anchors = [{"frame_index": i} for i in (30, 20, 10, 40)]
        self.assertEqual([a["frame_index"] for a in select_reference_anchor_candidates(20, anchors)], [10, 30, 40])

    def _predict(self, *, transforms, anchors=None):
        catalog, matrix, frame = _grid_fixture()
        anchors = anchors or [{"frame_index": i, "frame_time_seconds": i / 30,
                              "homography": {"pitch_to_pixel": matrix.tolist()}}
                             for i in (10, 30)]
        diagnostic = {"stop_reason": None, "inliers": 40, "inlier_ratio": .8}
        responses = [(h, dict(diagnostic, stop_reason="insufficient_ransac_inliers" if h is None else None))
                     for h in transforms]
        with patch("videoanalyst.auto_calibration.estimate_image_transform", side_effect=responses), \
             patch("videoanalyst.auto_calibration.redetect_landmark_pixel", return_value=None) as refine:
            result = predict_frame(target_frame_index=20, target_time_seconds=20/30,
                target_frame=frame, reference_candidates=anchors, load_reference_frame=lambda a: frame,
                catalog=catalog, settings={})
            return result, refine.call_count

    def test_all_candidates_rejected_never_refine_or_claim_a_source(self):
        result, calls = self._predict(transforms=[None, None])
        self.assertEqual(calls, 0)
        self.assertEqual(result["intersections"], [])
        self.assertIsNone(result["provenance"]["source_frame_index"])
        self.assertEqual(len(result["provenance"]["reference_candidates_attempted"]), 2)

    def test_visual_failure_falls_through_before_refinement(self):
        wrong = np.eye(3)
        wrong[0, 2] = 30
        result, calls = self._predict(transforms=[wrong, np.eye(3)])
        self.assertEqual(result["provenance"]["source_frame_index"], 30)
        self.assertEqual(calls, 6)
        first = result["provenance"]["reference_candidates_attempted"][0]
        self.assertEqual(first["stop_reason"], "insufficient_visible_pitch_line_support")

    def test_stronger_later_candidate_wins_over_first_passing_candidate(self):
        base = {"passed": True, "stop_reason": None, "projection_denominator_sign": 1}
        with patch("videoanalyst.auto_calibration.validate_pitch_grid", side_effect=[
                dict(base, visual_support_score=.4), dict(base, visual_support_score=.9)]):
            result, calls = self._predict(transforms=[np.eye(3), np.eye(3)])
        self.assertEqual(result["provenance"]["source_frame_index"], 30)
        self.assertEqual(calls, 6)
        attempts = result["provenance"]["reference_candidates_attempted"]
        self.assertFalse(attempts[0]["selected"])
        self.assertTrue(attempts[1]["selected"])

    def test_joint_line_fit_can_recover_a_feature_valid_shifted_grid(self):
        shifted = np.eye(3)
        shifted[:2, 2] = 12
        result, calls = self._predict(transforms=[shifted, None])
        source = result["provenance"]
        self.assertTrue(source["globally_validated"])
        self.assertTrue(source["joint_grid_refinement"]["applied"])
        self.assertFalse(source["reference_candidates_attempted"][0]["initial_grid_validation"]["passed"])
        self.assertTrue(source["grid_validation"]["passed"])
        self.assertEqual(calls, 6)

    def test_failed_joint_fit_does_not_replace_a_valid_original_grid(self):
        with patch("videoanalyst.auto_calibration.refine_grid_from_lines", return_value=(None,
                {"applied": False, "stop_reason": "inconsistent_observed_lines"})):
            result, calls = self._predict(transforms=[np.eye(3), None])
        self.assertTrue(result["provenance"]["globally_validated"])
        self.assertFalse(result["provenance"]["joint_grid_refinement"]["applied"])
        self.assertEqual(calls, 6)

    def test_fitted_grid_must_pass_post_fit_validation(self):
        _, matrix, _ = _grid_fixture()
        matrix[0, 2] += 60
        with patch("videoanalyst.auto_calibration.refine_grid_from_lines", return_value=(matrix,
                {"applied": True, "stop_reason": None})):
            result, _ = self._predict(transforms=[np.eye(3), None])
        source = result["provenance"]
        self.assertTrue(source["globally_validated"])
        self.assertFalse(source["joint_grid_refinement"]["applied"])
        self.assertEqual(source["joint_grid_refinement"]["stop_reason"],
                         "joint_fit_failed_grid_validation_or_support_regressed")

    def test_target_reference_is_rejected(self):
        with self.assertRaises(BenchmarkInputError):
            self._predict(transforms=[], anchors=[{"frame_index": 20}])


if __name__ == "__main__":
    unittest.main()
