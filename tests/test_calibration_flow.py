import os
import tempfile
import unittest
from unittest.mock import patch

from videoanalyst.calibration import Landmark, build_calibration_entry, lookup_calibration_entry
from videoanalyst.calibration_flow import (
    calculate_klt_candidate_diagnostics,
    propagate_calibration_via_optical_flow,
    redetect_landmark_pixel,
)


def _require_cv2_and_numpy():
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except ImportError:
        return None, None
    return cv2, np


_LANDMARK_NAMES = ("p0", "p1", "p2", "p3")
# Must stay within the viewport (200x150) for the whole pan range used in tests (up to
# ~40px of rightward pan), i.e. canvas x roughly in [40, 195), y in [0, 150).
_CANVAS_LANDMARKS_PX = ((70.0, 50.0), (130.0, 50.0), (70.0, 100.0), (130.0, 100.0))
_PITCH_SCALE = 0.1  # pitch coordinate = canvas pixel coordinate * scale
_VIEWPORT_SIZE = (200, 150)  # width, height
_PAN_PX_PER_FRAME = 1.0
_FPS = 30.0


def _make_landmarks():
    return [Landmark(name=name, pitch_x=px * _PITCH_SCALE, pitch_y=py * _PITCH_SCALE) for name, (px, py) in zip(_LANDMARK_NAMES, _CANVAS_LANDMARKS_PX)]


def _pixel_points_at_frame(frame_index: int):
    dx = _PAN_PX_PER_FRAME * frame_index
    return [(px - dx, py) for px, py in _CANVAS_LANDMARKS_PX]


def _write_synthetic_pan_video(path: str, cv2, np, frame_count: int):
    """A camera panning right at a constant 1px/frame across a noisy canvas with four
    bright circular markers at fixed *canvas* (real-world) positions -- so each marker's
    *pixel* position shifts left by one pixel per frame, exactly like a panning camera
    tracking fixed pitch landmarks."""

    canvas_w, canvas_h = 400, 300
    rng = np.random.default_rng(0)
    canvas = rng.integers(60, 196, (canvas_h, canvas_w, 3), dtype=np.uint8)
    for px, py in _CANVAS_LANDMARKS_PX:
        cv2.circle(canvas, (int(px), int(py)), 6, (0, 0, 255), -1)
        cv2.circle(canvas, (int(px), int(py)), 6, (255, 255, 255), 1)

    view_w, view_h = _VIEWPORT_SIZE
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), _FPS, (view_w, view_h))
    for i in range(frame_count):
        dx = int(round(_PAN_PX_PER_FRAME * i))
        frame = canvas[0:view_h, dx : dx + view_w]
        writer.write(frame)
    writer.release()


def _anchor_entry(landmarks, frame_index, start_time_seconds, end_time_seconds):
    pixel_points = _pixel_points_at_frame(frame_index)
    return build_calibration_entry(
        pixel_points,
        landmarks,
        frame_index=frame_index,
        frame_time_seconds=frame_index / _FPS,
        start_time_seconds=start_time_seconds,
        end_time_seconds=end_time_seconds,
    )


class CalibrationFlowTests(unittest.TestCase):
    def setUp(self):
        cv2, np = _require_cv2_and_numpy()
        if cv2 is None:
            self.skipTest("OpenCV/numpy not available")
        self.cv2 = cv2
        self.np = np
        self._tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tempdir.cleanup)

    def _build_pan_video_and_anchors(self, frame_count=40, end_frame=None):
        if end_frame is None:
            end_frame = frame_count - 1
        video_path = os.path.join(self._tempdir.name, "pan.avi")
        _write_synthetic_pan_video(video_path, self.cv2, self.np, frame_count)
        landmarks = _make_landmarks()
        anchor_a = _anchor_entry(landmarks, 0, 0.0, end_frame / _FPS)
        anchor_b = _anchor_entry(landmarks, end_frame, 0.0, 1000.0)
        calibration_set = {
            "video_metadata": {"fps": _FPS},
            "calibrations": [anchor_a, anchor_b],
        }
        return video_path, calibration_set, anchor_a, anchor_b

    def test_returns_unchanged_copy_when_fewer_than_two_anchors(self):
        video_path, calibration_set, anchor_a, _anchor_b = self._build_pan_video_and_anchors()
        calibration_set["calibrations"] = [anchor_a]

        result = propagate_calibration_via_optical_flow(calibration_set, video_path)

        self.assertEqual(result["calibrations"], [anchor_a])
        self.assertIsNot(result, calibration_set)

    def test_skips_when_min_tracked_points_exceeds_anchor_landmark_count(self):
        video_path, calibration_set, anchor_a, anchor_b = self._build_pan_video_and_anchors()

        result = propagate_calibration_via_optical_flow(calibration_set, video_path, min_tracked_points=5)

        self.assertEqual(len(result["calibrations"]), 2)
        self.assertEqual(result["calibrations"][0]["homography"], anchor_a["homography"])
        self.assertEqual(result["calibrations"][1]["homography"], anchor_b["homography"])

    def test_phase0_diagnostics_expose_motion_and_grid_outlier_without_rejecting_it(self):
        x_lines = ("goal_line_a", "halfway", "goal_line_b")
        y_lines = ("touchline_a", "fifteen_m_touch_a", "touchline_b")
        landmarks = [
            Landmark(name=f"{x_line}_x_{y_line}", pitch_x=float(x), pitch_y=float(y))
            for x, x_line in enumerate(x_lines)
            for y, y_line in enumerate(y_lines)
        ]
        previous = self.np.array(
            [[(landmark.pitch_x * 100.0, landmark.pitch_y * 100.0)] for landmark in landmarks],
            dtype=self.np.float32,
        )
        current = previous.copy()
        current[:, 0, 0] += 2.0
        current[:, 0, 1] += 1.0
        outlier_index = next(index for index, landmark in enumerate(landmarks) if landmark.name == "halfway_x_fifteen_m_touch_a")
        current[outlier_index, 0] += (140.0, 130.0)
        status = self.np.ones((len(landmarks), 1), dtype=self.np.uint8)
        back_points = previous.copy()

        diagnostics, summary = calculate_klt_candidate_diagnostics(
            self.cv2,
            self.np,
            landmarks,
            previous,
            current,
            status,
            back_points,
            status,
            fb_error_threshold_px=2.0,
            source_anchor_points=previous,
        )

        outlier = diagnostics[outlier_index]
        self.assertEqual(outlier["track_status"], "active", "Phase 0 must not apply its new signals")
        self.assertFalse(outlier["ransac_inlier"])
        self.assertGreater(outlier["interframe_motion_residual_px"], 20.0)
        self.assertGreater(outlier["x_line_residual_px"], 20.0)
        self.assertGreater(outlier["y_line_residual_px"], 20.0)
        self.assertFalse(outlier["order_valid"])
        self.assertGreater(outlier["symmetric_pixel_reprojection_error_px"], 20.0)
        self.assertFalse(outlier["source_anchor_ransac_inlier"])
        self.assertGreater(outlier["source_anchor_motion_residual_px"], 20.0)
        self.assertFalse(outlier["pitch_grid_ransac_inlier"])
        self.assertGreater(outlier["pitch_grid_residual_px"], 20.0)
        self.assertEqual(summary["candidate_count"], 9)
        self.assertEqual(summary["existing_klt_gate_retained_count"], 9)
        self.assertEqual(summary["interframe_ransac_inlier_count"], 8)
        self.assertTrue(summary["pitch_grid_ransac_spatially_valid"])

    def test_propagation_records_candidate_diagnostics_separately_from_calibrations(self):
        video_path, calibration_set, _anchor_a, _anchor_b = self._build_pan_video_and_anchors()

        result = propagate_calibration_via_optical_flow(calibration_set, video_path, frame_stride=5)

        first = result["propagation_diagnostics"][0]
        self.assertEqual(first["frame_index"], 1)
        self.assertEqual(first["candidate_count"], 4)
        self.assertEqual(len(first["landmarks"]), 4)
        self.assertIn("forward_backward_error_px", first["landmarks"][0])
        self.assertIn("interframe_motion_residual_px", first["landmarks"][0])
        self.assertEqual(
            first["bidirectional_selection"]["status"],
            "not_evaluated_at_stride",
        )
        selected = next(
            item
            for item in result["propagation_diagnostics"]
            if item["frame_index"] == 5
        )
        self.assertEqual(selected["bidirectional_selection"]["status"], "single_direction")
        self.assertIn(
            selected["bidirectional_selection"]["selected_direction"],
            {"forward", "backward"},
        )
        self.assertIsNotNone(selected["directional_diagnostics"]["forward"])
        self.assertIsNotNone(selected["directional_diagnostics"]["backward"])
        self.assertNotIn("diagnostics", result["calibrations"][0])

    def test_bidirectional_selector_uses_stronger_complete_solution_when_agreed(self):
        from videoanalyst import calibration_flow

        landmarks = _make_landmarks()
        forward = calibration_flow._PropagatedFrame(
            10,
            10 / _FPS,
            _pixel_points_at_frame(10),
            landmarks,
            direction="forward",
            source_anchor_frame_index=0,
            quality={
                "interframe_ransac_inlier_count": 4,
                "represented_x_line_count": 2,
                "represented_y_line_count": 2,
                "median_pitch_grid_residual_px": 1.0,
                "median_symmetric_reprojection_error_px": 1.0,
                "internal_fit_rms_metres": 0.1,
                "source_delta_frames": 10,
                "accepted_landmark_count": 4,
            },
        )
        backward = calibration_flow._PropagatedFrame(
            10,
            10 / _FPS,
            [(x + 0.5, y - 0.5) for x, y in _pixel_points_at_frame(10)],
            landmarks,
            direction="backward",
            source_anchor_frame_index=20,
            quality={
                **forward.quality,
                "interframe_ransac_inlier_count": 5,
            },
        )

        selected, provenance = calibration_flow._select_bidirectional_frame(
            self.np,
            forward,
            backward,
            median_agreement_threshold_px=6.0,
            p95_agreement_threshold_px=12.0,
            minimum_common_landmarks=4,
        )

        self.assertIs(selected, backward)
        self.assertEqual(provenance["status"], "agreed_selected")
        self.assertEqual(provenance["selected_direction"], "backward")
        self.assertAlmostEqual(provenance["agreement"]["median_pixel_error"], 2**-0.5)

    def test_bidirectional_selector_marks_disagreement_ambiguous(self):
        from videoanalyst import calibration_flow

        landmarks = _make_landmarks()
        quality = {
            "interframe_ransac_inlier_count": 4,
            "represented_x_line_count": 2,
            "represented_y_line_count": 2,
            "median_pitch_grid_residual_px": 1.0,
            "median_symmetric_reprojection_error_px": 1.0,
            "internal_fit_rms_metres": 0.1,
            "source_delta_frames": 10,
            "accepted_landmark_count": 4,
        }
        forward = calibration_flow._PropagatedFrame(
            10,
            10 / _FPS,
            _pixel_points_at_frame(10),
            landmarks,
            direction="forward",
            quality=quality,
        )
        backward = calibration_flow._PropagatedFrame(
            10,
            10 / _FPS,
            [(x + 30.0, y) for x, y in _pixel_points_at_frame(10)],
            landmarks,
            direction="backward",
            quality=quality,
        )

        selected, provenance = calibration_flow._select_bidirectional_frame(
            self.np,
            forward,
            backward,
            median_agreement_threshold_px=6.0,
            p95_agreement_threshold_px=12.0,
            minimum_common_landmarks=4,
        )

        self.assertIsNone(selected)
        self.assertEqual(provenance["status"], "ambiguous")
        self.assertEqual(provenance["ambiguity_reason"], "disagreed")
        self.assertEqual(provenance["agreement"]["status"], "disagreed")
        self.assertEqual(provenance["agreement"]["median_pixel_error"], 30.0)

    def test_bidirectional_agreement_requires_shared_observed_pitch_region(self):
        from videoanalyst import calibration_flow

        all_landmarks = _make_landmarks()
        quality = {
            "interframe_ransac_inlier_count": 4,
            "represented_x_line_count": 2,
            "represented_y_line_count": 2,
            "median_pitch_grid_residual_px": 1.0,
            "median_symmetric_reprojection_error_px": 1.0,
            "internal_fit_rms_metres": 0.1,
            "source_delta_frames": 10,
            "accepted_landmark_count": 2,
        }
        forward = calibration_flow._PropagatedFrame(
            10,
            10 / _FPS,
            _pixel_points_at_frame(10)[:2],
            all_landmarks[:2],
            direction="forward",
            quality=quality,
            pitch_to_pixel=self.np.array(
                [[10.0, 0.0, 5.0], [0.0, 10.0, 7.0], [0.0, 0.0, 1.0]]
            ),
        )
        backward = calibration_flow._PropagatedFrame(
            10,
            10 / _FPS,
            _pixel_points_at_frame(10)[2:],
            all_landmarks[2:],
            direction="backward",
            quality={**quality, "interframe_ransac_inlier_count": 5},
            pitch_to_pixel=self.np.array(
                [[10.0, 0.0, 6.0], [0.0, 10.0, 7.0], [0.0, 0.0, 1.0]]
            ),
        )

        selected, provenance = calibration_flow._select_bidirectional_frame(
            self.np,
            forward,
            backward,
            median_agreement_threshold_px=6.0,
            p95_agreement_threshold_px=12.0,
            minimum_common_landmarks=4,
        )

        self.assertIsNone(selected)
        self.assertEqual(provenance["status"], "ambiguous")
        self.assertEqual(provenance["ambiguity_reason"], "insufficient_overlap")
        self.assertEqual(provenance["agreement"]["status"], "insufficient_overlap")
        self.assertEqual(
            provenance["agreement"]["comparison_method"],
            "common_observed_landmarks",
        )
        self.assertEqual(provenance["agreement"]["common_landmark_count"], 0)
        self.assertEqual(provenance["agreement"]["projected_pitch_point_count"], 0)

    def test_source_anchor_ransac_cannot_overrule_evidence_majority(self):
        from videoanalyst import calibration_flow

        landmark = Landmark(name="ten_m_b_x_fifteen_m_touch_b", pitch_x=60.0, pitch_y=55.0)
        states = calibration_flow._new_landmark_states([landmark])
        diagnostics = [
            {
                "name": landmark.name,
                "track_status": "active",
                "interframe_motion_residual_px": 0.23,
                "source_anchor_motion_residual_px": 12.22,
                "x_line_residual_px": 1.24,
                "y_line_residual_px": None,
                "x_order_valid": True,
                "y_order_valid": None,
                "order_valid": True,
            }
        ]
        summary = {
            "interframe_ransac_spatially_valid": True,
            "source_anchor_ransac_spatially_valid": True,
            "interframe_ransac_threshold_px": 3.0,
            "source_anchor_ransac_threshold_px": 5.0,
        }

        calibration_flow._apply_evidence_state_transitions(
            diagnostics,
            summary,
            states,
            frame_index=1,
            outlier_confirmation_frames=3,
            pitch_line_residual_threshold_px=3.0,
            pitch_grid_residual_threshold_px=6.0,
            minimum_evidence_votes=3,
            minimum_evidence_families=2,
        )

        result = diagnostics[0]
        self.assertEqual(result["evidence"]["pass_count"], 4)
        self.assertEqual(result["evidence"]["fail_count"], 1)
        self.assertEqual(result["evidence"]["decision"], "accepted")
        self.assertEqual(result["track_status"], "active")
        self.assertEqual(result["outlier_streak"], 0)
        self.assertTrue(result["used_to_fit_homography"])

    def test_persistent_evidence_non_majority_becomes_sticky_suspect(self):
        from videoanalyst import calibration_flow

        landmarks = [
            Landmark(name="goal_line_a_x_touchline_a", pitch_x=0.0, pitch_y=0.0),
            Landmark(name="goal_line_a_x_touchline_b", pitch_x=0.0, pitch_y=70.0),
            Landmark(name="goal_line_b_x_touchline_a", pitch_x=100.0, pitch_y=0.0),
            Landmark(name="goal_line_b_x_touchline_b", pitch_x=100.0, pitch_y=70.0),
            Landmark(name="halfway_x_fifteen_m_touch_a", pitch_x=50.0, pitch_y=15.0),
        ]
        states = calibration_flow._new_landmark_states(landmarks)
        target_name = "halfway_x_fifteen_m_touch_a"

        for frame_index in (1, 2, 3):
            diagnostics = []
            for landmark in landmarks:
                is_target = landmark.name == target_name
                diagnostics.append(
                    {
                        "name": landmark.name,
                        "track_status": "active",
                        "used_to_fit_interframe_ransac": True,
                        "used_to_fit_source_anchor_ransac": True,
                        "ransac_inlier": not is_target,
                        "source_anchor_ransac_inlier": not is_target,
                        "interframe_motion_residual_px": 10.0 if is_target else 0.1,
                        "source_anchor_motion_residual_px": 10.0 if is_target else 0.1,
                        "x_line_residual_px": 10.0 if is_target else 0.1,
                        "y_line_residual_px": 10.0 if is_target else 0.1,
                        "x_order_valid": True,
                        "y_order_valid": True,
                        "pitch_grid_residual_px": 10.0 if is_target else 0.1,
                        "order_valid": None,
                    }
                )
            summary = {
                "interframe_ransac_spatially_valid": True,
                "source_anchor_ransac_spatially_valid": True,
                "pitch_grid_ransac_spatially_valid": True,
                "interframe_ransac_threshold_px": 3.0,
                "source_anchor_ransac_threshold_px": 5.0,
            }

            calibration_flow._apply_evidence_state_transitions(
                diagnostics,
                summary,
                states,
                frame_index=frame_index,
                outlier_confirmation_frames=3,
                pitch_line_residual_threshold_px=3.0,
                pitch_grid_residual_threshold_px=6.0,
                minimum_evidence_votes=3,
                minimum_evidence_families=2,
            )

            target = next(item for item in diagnostics if item["name"] == target_name)
            expected_status = "suspect" if frame_index == 3 else "active"
            self.assertEqual(target["track_status"], expected_status)
            self.assertEqual(target["outlier_streak"], frame_index)

        self.assertEqual(states[target_name]["track_status"], "suspect")
        self.assertEqual(summary["newly_suspect_landmarks"], [target_name])
        self.assertFalse(target["used_to_fit_homography"])

        # A later raw inlier cannot silently promote the identity back to active.
        later = [
            {
                "name": landmark.name,
                "track_status": "active",
                "used_to_fit_interframe_ransac": landmark.name != target_name,
                "used_to_fit_source_anchor_ransac": landmark.name != target_name,
                "ransac_inlier": True if landmark.name != target_name else None,
                "source_anchor_ransac_inlier": True if landmark.name != target_name else None,
                "interframe_motion_residual_px": 0.1,
                "source_anchor_motion_residual_px": 0.1,
                "x_line_residual_px": None,
                "y_line_residual_px": None,
                "order_valid": None,
            }
            for landmark in landmarks
        ]
        calibration_flow._apply_evidence_state_transitions(
            later,
            {
                "interframe_ransac_spatially_valid": True,
                "source_anchor_ransac_spatially_valid": True,
                "interframe_ransac_threshold_px": 3.0,
                "source_anchor_ransac_threshold_px": 5.0,
            },
            states,
            frame_index=4,
            outlier_confirmation_frames=3,
            pitch_line_residual_threshold_px=3.0,
            pitch_grid_residual_threshold_px=6.0,
            minimum_evidence_votes=3,
            minimum_evidence_families=2,
        )
        later_target = next(item for item in later if item["name"] == target_name)
        self.assertEqual(later_target["track_status"], "suspect")
        self.assertFalse(later_target["used_to_fit_homography"])

    def test_correlated_family_tie_does_not_create_false_suspect_transition(self):
        from videoanalyst import calibration_flow

        landmark = Landmark(name="ten_m_b_x_five_m_touch_b", pitch_x=60.0, pitch_y=65.0)
        states = calibration_flow._new_landmark_states([landmark])
        for frame_index in (1, 2, 3):
            diagnostics = [
                {
                    "name": landmark.name,
                    "track_status": "active",
                    "interframe_motion_residual_px": 6.48,
                    "source_anchor_motion_residual_px": 87.76,
                    "x_line_residual_px": 8.47,
                    "y_line_residual_px": None,
                    "x_order_valid": True,
                    "y_order_valid": None,
                    "pitch_grid_residual_px": 2.0,
                }
            ]
            summary = {
                "interframe_ransac_spatially_valid": True,
                "source_anchor_ransac_spatially_valid": True,
                "pitch_grid_ransac_spatially_valid": True,
                "interframe_ransac_threshold_px": 3.0,
                "source_anchor_ransac_threshold_px": 5.0,
            }
            calibration_flow._apply_evidence_state_transitions(
                diagnostics,
                summary,
                states,
                frame_index=frame_index,
                outlier_confirmation_frames=3,
                pitch_line_residual_threshold_px=3.0,
                pitch_grid_residual_threshold_px=6.0,
                minimum_evidence_votes=3,
                minimum_evidence_families=2,
            )
            result = diagnostics[0]
            self.assertEqual(result["evidence"]["decision"], "inconclusive")
            self.assertEqual(result["evidence"]["family_pass_count"], 1)
            self.assertEqual(result["evidence"]["family_fail_count"], 1)
            self.assertEqual(result["track_status"], "active")
            self.assertEqual(result["outlier_streak"], 0)
            self.assertFalse(result["used_to_fit_homography"])

    def test_single_axis_lock_with_global_motion_failure_becomes_suspect(self):
        from videoanalyst import calibration_flow

        landmark = Landmark(name="ten_m_b_x_five_m_touch_a", pitch_x=60.0, pitch_y=5.0)
        states = calibration_flow._new_landmark_states([landmark])
        for frame_index in (1, 2, 3):
            diagnostics = [
                {
                    "name": landmark.name,
                    "track_status": "active",
                    "interframe_motion_residual_px": 10.66,
                    "source_anchor_motion_residual_px": 70.51,
                    "x_line_residual_px": None,
                    "y_line_residual_px": 1.01,
                    "x_order_valid": None,
                    "y_order_valid": True,
                    "pitch_grid_residual_px": 35.53,
                }
            ]
            summary = {
                "interframe_ransac_spatially_valid": True,
                "source_anchor_ransac_spatially_valid": True,
                "pitch_grid_ransac_spatially_valid": True,
                "interframe_ransac_threshold_px": 3.0,
                "source_anchor_ransac_threshold_px": 5.0,
            }
            calibration_flow._apply_evidence_state_transitions(
                diagnostics,
                summary,
                states,
                frame_index=frame_index,
                outlier_confirmation_frames=3,
                pitch_line_residual_threshold_px=3.0,
                pitch_grid_residual_threshold_px=6.0,
                minimum_evidence_votes=3,
                minimum_evidence_families=2,
            )
            result = diagnostics[0]
            self.assertEqual(result["evidence"]["decision"], "rejected")
            self.assertEqual(result["evidence"]["families"]["geometry"]["decision"], "fail")
            self.assertEqual(
                result["evidence"]["families"]["geometry"]["decision_reason"],
                "single_axis_lock_with_global_motion_failure",
            )
            self.assertEqual(result["outlier_streak"], frame_index)

        self.assertEqual(result["track_status"], "suspect")
        self.assertFalse(result["used_to_fit_homography"])

    def test_suspect_ages_to_dormant_without_becoming_active_again(self):
        from videoanalyst import calibration_flow

        landmark = Landmark(name="halfway_x_touchline_a", pitch_x=50.0, pitch_y=0.0)
        states = calibration_flow._new_landmark_states(
            [landmark],
            frame_index=10,
            pixels=self.np.array([[[100.0, 80.0]]], dtype=self.np.float32),
        )
        state = states[landmark.name]
        calibration_flow._transition_landmark_state(
            state,
            "suspect",
            frame_index=11,
            reason="persistent_evidence_non_majority",
        )

        for frame_index in (12, 13, 14):
            diagnostics = [{"name": landmark.name, "track_status": "active"}]
            summary = {
                "interframe_ransac_spatially_valid": False,
                "source_anchor_ransac_spatially_valid": False,
                "pitch_grid_ransac_spatially_valid": False,
                "interframe_ransac_threshold_px": 3.0,
                "source_anchor_ransac_threshold_px": 5.0,
            }
            calibration_flow._apply_evidence_state_transitions(
                diagnostics,
                summary,
                states,
                frame_index=frame_index,
                outlier_confirmation_frames=3,
                pitch_line_residual_threshold_px=3.0,
                pitch_grid_residual_threshold_px=6.0,
                minimum_evidence_votes=3,
                minimum_evidence_families=2,
                suspect_to_dormant_frames=3,
            )

        self.assertEqual(state["track_status"], "dormant")
        self.assertEqual(state["last_valid_frame_index"], 10)
        self.assertEqual(
            [transition["to"] for transition in state["transition_history"]],
            ["suspect", "dormant"],
        )
        self.assertEqual(diagnostics[0]["state_transition"]["reason"], "suspect_timeout_without_recovery")
        self.assertFalse(diagnostics[0]["model_eligible_next_frame"])

        with self.assertRaisesRegex(ValueError, "illegal landmark state transition"):
            calibration_flow._transition_landmark_state(
                state,
                "active",
                frame_index=15,
                reason="raw_klt_inlier",
            )

    def test_recovery_requires_confirmation_and_probation_before_stable(self):
        from videoanalyst import calibration_flow

        landmark = Landmark(name="halfway_x_touchline_b", pitch_x=50.0, pitch_y=70.0)
        state = calibration_flow._new_landmark_states([landmark])[landmark.name]
        calibration_flow._transition_landmark_state(
            state,
            "suspect",
            frame_index=1,
            reason="persistent_evidence_non_majority",
        )
        calibration_flow._transition_landmark_state(
            state,
            "dormant",
            frame_index=2,
            reason="suspect_timeout_without_recovery",
        )

        for frame_index in (3, 4, 5):
            calibration_flow.apply_landmark_recovery_observation(
                state,
                frame_index=frame_index,
                pixel=(120.0 + frame_index, 90.0),
                prediction_method="grid_and_homography",
                geometric_validated=True,
                visual_validated=True,
                recovery_confirmation_frames=3,
                stable_confirmation_frames=2,
            )

        self.assertEqual(state["track_status"], "recovered")
        self.assertFalse(state["eligible_for_models"])

        for frame_index in (6, 7):
            calibration_flow.apply_landmark_recovery_observation(
                state,
                frame_index=frame_index,
                pixel=(120.0 + frame_index, 90.0),
                prediction_method="grid_and_homography",
                geometric_validated=True,
                visual_validated=True,
                recovery_confirmation_frames=3,
                stable_confirmation_frames=2,
            )

        self.assertEqual(state["track_status"], "stable")
        self.assertTrue(state["eligible_for_models"])
        self.assertEqual(state["observation_provenance"], "recovered_stable")
        self.assertEqual(
            [transition["to"] for transition in state["transition_history"]],
            ["suspect", "dormant", "recovery_candidate", "recovered", "stable"],
        )

    def test_failed_recovery_probation_returns_to_dormant(self):
        from videoanalyst import calibration_flow

        landmark = Landmark(name="halfway_x_five_m_touch_a", pitch_x=50.0, pitch_y=5.0)
        state = calibration_flow._new_landmark_states([landmark])[landmark.name]
        calibration_flow._transition_landmark_state(
            state,
            "suspect",
            frame_index=1,
            reason="persistent_evidence_non_majority",
        )
        calibration_flow._transition_landmark_state(
            state,
            "dormant",
            frame_index=2,
            reason="suspect_timeout_without_recovery",
        )
        calibration_flow.apply_landmark_recovery_observation(
            state,
            frame_index=3,
            pixel=(110.0, 75.0),
            prediction_method="grid_and_homography",
            geometric_validated=True,
            visual_validated=True,
            recovery_confirmation_frames=1,
            stable_confirmation_frames=2,
        )
        self.assertEqual(state["track_status"], "recovered")

        transition = calibration_flow.apply_landmark_recovery_observation(
            state,
            frame_index=4,
            pixel=(150.0, 110.0),
            prediction_method="grid_and_homography",
            geometric_validated=False,
            visual_validated=True,
            recovery_confirmation_frames=1,
            stable_confirmation_frames=2,
        )

        self.assertEqual(state["track_status"], "dormant")
        self.assertEqual(transition["reason"], "recovery_probation_failed")
        self.assertFalse(state["eligible_for_models"])

    def test_phase5_predicts_dormant_intersection_without_trusting_it(self):
        from videoanalyst import calibration_flow

        landmarks = [
            Landmark(name="halfway_x_touchline_a", pitch_x=50.0, pitch_y=0.0),
            Landmark(name="halfway_x_fifteen_m_touch_a", pitch_x=50.0, pitch_y=15.0),
            Landmark(name="goal_line_a_x_five_m_touch_a", pitch_x=0.0, pitch_y=5.0),
            Landmark(name="goal_line_b_x_five_m_touch_a", pitch_x=100.0, pitch_y=5.0),
            Landmark(name="halfway_x_five_m_touch_a", pitch_x=50.0, pitch_y=5.0),
        ]
        states = calibration_flow._new_landmark_states(landmarks)
        target = states["halfway_x_five_m_touch_a"]
        calibration_flow._transition_landmark_state(
            target,
            "suspect",
            frame_index=1,
            reason="persistent_evidence_non_majority",
        )
        calibration_flow._transition_landmark_state(
            target,
            "dormant",
            frame_index=2,
            reason="suspect_timeout_without_recovery",
        )
        observations = {
            "halfway_x_touchline_a": (600.0, 100.0),
            "halfway_x_fifteen_m_touch_a": (600.0, 250.0),
            "goal_line_a_x_five_m_touch_a": (100.0, 150.0),
            "goal_line_b_x_five_m_touch_a": (1100.0, 150.0),
        }
        pitch_to_pixel = self.np.array(
            [[10.0, 0.0, 100.0], [0.0, 10.0, 100.0], [0.0, 0.0, 1.0]]
        )

        proposals = calibration_flow._predict_dormant_landmarks(
            self.np,
            landmarks,
            states,
            observations,
            pitch_to_pixel,
            frame_index=3,
            frame_size=(1200, 800),
            line_ransac_threshold_px=3.0,
            agreement_threshold_px=8.0,
            minimum_line_support=2,
        )

        self.assertEqual(len(proposals), 1)
        proposal = proposals[0]
        self.assertEqual(proposal["name"], "halfway_x_five_m_touch_a")
        self.assertAlmostEqual(proposal["pixel"]["x"], 600.0)
        self.assertAlmostEqual(proposal["pixel"]["y"], 150.0)
        self.assertAlmostEqual(proposal["agreement_error_px"], 0.0)
        self.assertFalse(proposal["used_to_fit_homography"])
        self.assertEqual(proposal["recovery_candidate_origin_frame_index"], 3)
        self.assertEqual(proposal["geometric_prediction_frame_index"], 3)
        self.assertEqual(
            proposal["state_transition"]["to"],
            "recovery_candidate",
        )
        self.assertEqual(target["track_status"], "recovery_candidate")
        self.assertFalse(target["eligible_for_models"])
        self.assertEqual(target["recovery_confirmation_streak"], 0)

        disagreeing_homography = pitch_to_pixel.copy()
        disagreeing_homography[0, 2] += 20.0
        proposals = calibration_flow._predict_dormant_landmarks(
            self.np,
            landmarks,
            states,
            observations,
            disagreeing_homography,
            frame_index=4,
            frame_size=(1200, 800),
            line_ransac_threshold_px=3.0,
            agreement_threshold_px=8.0,
            minimum_line_support=2,
        )

        self.assertEqual(proposals, [])
        self.assertEqual(target["track_status"], "dormant")
        self.assertEqual(target["status_reason"], "geometric_recovery_prediction_failed")

    def test_phase6_visual_confirmation_promotes_and_reseeds_stable_landmark(self):
        from videoanalyst import calibration_flow

        landmarks = [
            Landmark(name="halfway_x_touchline_a", pitch_x=50.0, pitch_y=0.0),
            Landmark(name="halfway_x_fifteen_m_touch_a", pitch_x=50.0, pitch_y=15.0),
            Landmark(name="goal_line_a_x_five_m_touch_a", pitch_x=0.0, pitch_y=5.0),
            Landmark(name="goal_line_b_x_five_m_touch_a", pitch_x=100.0, pitch_y=5.0),
            Landmark(name="halfway_x_five_m_touch_a", pitch_x=50.0, pitch_y=5.0),
        ]
        states = calibration_flow._new_landmark_states(landmarks)
        target = states["halfway_x_five_m_touch_a"]
        calibration_flow._transition_landmark_state(
            target,
            "suspect",
            frame_index=1,
            reason="persistent_evidence_non_majority",
        )
        calibration_flow._transition_landmark_state(
            target,
            "dormant",
            frame_index=2,
            reason="suspect_timeout_without_recovery",
        )
        observations = {
            "halfway_x_touchline_a": (600.0, 100.0),
            "halfway_x_fifteen_m_touch_a": (600.0, 250.0),
            "goal_line_a_x_five_m_touch_a": (100.0, 150.0),
            "goal_line_b_x_five_m_touch_a": (1100.0, 150.0),
        }
        pitch_to_pixel = self.np.array(
            [[10.0, 0.0, 100.0], [0.0, 10.0, 100.0], [0.0, 0.0, 1.0]]
        )
        gray = self.np.zeros((800, 1200), dtype=self.np.uint8)
        pattern = self.np.array(
            [
                [0, 20, 60, 20, 0],
                [20, 80, 180, 80, 20],
                [60, 180, 255, 180, 60],
                [20, 80, 180, 80, 20],
                [0, 20, 60, 20, 0],
            ],
            dtype=self.np.uint8,
        )
        gray[148:153, 598:603] = pattern
        reference = calibration_flow._extract_gray_patch(
            gray,
            (600.0, 150.0),
            radius=2,
        )
        latest_proposals = []
        for frame_index in (3, 4, 5, 6, 7):
            candidate_diagnostics = [
                {"name": landmark.name, "track_status": states[landmark.name]["track_status"]}
                for landmark in landmarks
            ]
            frame_summary = {}
            frame_diagnostic = {"landmarks": candidate_diagnostics}
            latest_proposals = calibration_flow._record_dormant_predictions(
                self.cv2,
                self.np,
                gray,
                landmarks,
                states,
                {"halfway_x_five_m_touch_a": reference},
                candidate_diagnostics,
                frame_summary,
                frame_diagnostic,
                observations,
                pitch_to_pixel,
                frame_index=frame_index,
                frame_size=(1200, 800),
                line_ransac_threshold_px=3.0,
                agreement_threshold_px=8.0,
                minimum_line_support=2,
                template_search_radius_px=1,
                template_minimum_correlation=0.9,
                recovery_confirmation_frames=3,
                stable_confirmation_frames=2,
                frame_step=1,
            )

        self.assertEqual(target["track_status"], "stable")
        self.assertTrue(target["eligible_for_models"])
        self.assertEqual(latest_proposals[0]["provenance"], "visually_confirmed_recovered")
        self.assertTrue(latest_proposals[0]["ready_for_tracking"])
        self.assertTrue(latest_proposals[0]["visual_validation"]["validated"])
        self.assertEqual(
            [transition["to"] for transition in target["transition_history"]],
            ["suspect", "dormant", "recovery_candidate", "recovered", "stable"],
        )

        tracked = landmarks[:4]
        points = self.np.array(list(observations.values()), dtype=self.np.float32).reshape(-1, 1, 2)
        source_points = points.copy()
        tracked, points, source_points = calibration_flow._reseed_newly_stable_landmarks(
            self.np,
            latest_proposals,
            landmarks,
            list(observations.values()) + [(600.0, 150.0)],
            tracked,
            points,
            source_points,
        )
        self.assertEqual(tracked[-1].name, "halfway_x_five_m_touch_a")
        self.assertEqual(len(points), 5)
        self.assertAlmostEqual(float(points[-1][0][0]), 600.0)
        self.assertAlmostEqual(float(points[-1][0][1]), 150.0)

    def test_phase6_rejects_visual_mismatch(self):
        from videoanalyst import calibration_flow

        reference = self.np.array(
            [
                [0, 20, 60, 20, 0],
                [20, 80, 180, 80, 20],
                [60, 180, 255, 180, 60],
                [20, 80, 180, 80, 20],
                [0, 20, 60, 20, 0],
            ],
            dtype=self.np.uint8,
        )
        gray = self.np.zeros((80, 80), dtype=self.np.uint8)
        gray[38:43, 38:43] = self.np.array(
            [
                [255, 0, 255, 0, 255],
                [0, 255, 0, 255, 0],
                [255, 0, 255, 0, 255],
                [0, 255, 0, 255, 0],
                [255, 0, 255, 0, 255],
            ],
            dtype=self.np.uint8,
        )

        result = calibration_flow._validate_recovery_template(
            self.cv2,
            self.np,
            gray,
            (40.0, 40.0),
            reference,
            search_radius_px=1,
            minimum_correlation=0.9,
        )

        self.assertFalse(result["validated"])
        self.assertEqual(result["reason"], "template_correlation_failed")
        self.assertLess(result["correlation"], 0.9)

    def test_rejects_each_rms_failure_without_hiding_the_reason(self):
        video_path, calibration_set, _anchor_a, _anchor_b = self._build_pan_video_and_anchors()

        # RMS reprojection error is always >= 0, so a negative ceiling deterministically
        # rejects every propagated frame regardless of how accurately KLT tracks this
        # clean synthetic video -- proving the threshold-rejection path is wired
        # correctly without depending on inducing real tracking noise.
        result = propagate_calibration_via_optical_flow(
            calibration_set, video_path, frame_stride=5, rms_error_threshold_m=-1.0
        )

        self.assertEqual(len(result["calibrations"]), 2)
        self.assertGreater(len(result["propagation_failures"]), 1)
        self.assertTrue(
            all(failure["stop_reason"] == "rms_threshold_exceeded" for failure in result["propagation_failures"])
        )
        self.assertTrue(all(failure["terminal"] is False for failure in result["propagation_failures"]))

    def test_rms_failure_rejects_only_that_frame_and_tracking_recovers(self):
        video_path, calibration_set, _anchor_a, _anchor_b = self._build_pan_video_and_anchors()
        from videoanalyst import calibration_flow

        real_compute_homographies = calibration_flow.compute_homographies
        calls = 0

        def fail_second_fit(pixel_points, pitch_points):
            nonlocal calls
            calls += 1
            pixel_to_pitch, pitch_to_pixel, rms = real_compute_homographies(pixel_points, pitch_points)
            if calls == 2:
                return pixel_to_pitch, pitch_to_pixel, 2.0
            return pixel_to_pitch, pitch_to_pixel, rms

        with patch("videoanalyst.calibration_flow.compute_homographies", side_effect=fail_second_fit):
            result = propagate_calibration_via_optical_flow(
                calibration_set, video_path, frame_stride=5, rms_error_threshold_m=1.0
            )

        propagated_frames = {
            entry["frame_index"] for entry in result["calibrations"] if entry["frame_index"] not in (0, 39)
        }
        self.assertIn(5, propagated_frames)
        self.assertNotIn(10, propagated_frames)
        self.assertIn(15, propagated_frames)
        self.assertEqual(
            [failure["frame_index"] for failure in result["propagation_failures"]],
            [10],
        )
        self.assertEqual(result["propagation_failures"][0]["stop_reason"], "rms_threshold_exceeded")

    def test_propagate_produces_gap_free_covering_entries_and_trims_anchor_windows(self):
        video_path, calibration_set, anchor_a, anchor_b = self._build_pan_video_and_anchors(
            frame_count=40, end_frame=39
        )

        result = propagate_calibration_via_optical_flow(calibration_set, video_path, frame_stride=5)

        self.assertGreater(len(result["calibrations"]), 2, "propagation should add new entries between the anchors")

        entries = sorted(result["calibrations"], key=lambda e: e["start_time_seconds"])
        for prev_entry, next_entry in zip(entries, entries[1:]):
            self.assertAlmostEqual(
                prev_entry["end_time_seconds"], next_entry["start_time_seconds"], places=6,
                msg="propagated + anchor windows must tile with no gap or overlap",
            )

        # The original anchors' own calibration content (homography, landmarks, rms)
        # must be untouched -- only their validity windows may have shrunk.
        result_anchor_a = next(e for e in entries if e["frame_index"] == 0)
        result_anchor_b = next(e for e in entries if e["frame_index"] == 39)
        self.assertEqual(result_anchor_a["homography"], anchor_a["homography"])
        self.assertEqual(result_anchor_a["landmarks_used"], anchor_a["landmarks_used"])
        self.assertEqual(result_anchor_a["rms_reprojection_error"], anchor_a["rms_reprojection_error"])
        self.assertEqual(result_anchor_b["homography"], anchor_b["homography"])
        self.assertLessEqual(result_anchor_a["end_time_seconds"], anchor_a["end_time_seconds"])
        self.assertGreaterEqual(result_anchor_b["start_time_seconds"], anchor_b["start_time_seconds"])

        # A midpoint timestamp should resolve to a genuinely new propagated entry, not
        # silently fall back to one of the wide original anchors.
        midpoint_seconds = 20 / _FPS
        lookup = lookup_calibration_entry(result, midpoint_seconds)
        self.assertFalse(lookup["is_stale"])
        self.assertNotIn(lookup["entry"]["frame_index"], (0, 39))

        # The propagated homography at the midpoint should closely match a landmark
        # that was manually clicked at that same instant (ground truth from the pan
        # formula), proving propagation tracked the real pixel motion, not just
        # interpolated blindly.
        expected_pixel_points = _pixel_points_at_frame(lookup["entry"]["frame_index"])
        tracked_pixel_points = [(rec["pixel"]["x"], rec["pixel"]["y"]) for rec in lookup["entry"]["landmarks_used"]]
        for (ex, ey), (tx, ty) in zip(expected_pixel_points, tracked_pixel_points):
            self.assertLess(abs(ex - tx), 1.5, "tracked pixel position drifted too far from ground truth")
            self.assertLess(abs(ey - ty), 1.5, "tracked pixel position drifted too far from ground truth")

    def test_redetect_landmark_pixel_finds_line_crossing_near_prediction(self):
        # Identity-ish affine homography: pixel = pitch*4 + offset. "halfway" (constant
        # pitch_x=50) becomes a vertical line at pixel_x=250; "touchline_a" (constant
        # pitch_y=0) becomes a horizontal line at pixel_y=20 -- crossing at (250, 20).
        pitch_to_pixel = [[4.0, 0.0, 50.0], [0.0, 4.0, 20.0], [0.0, 0.0, 1.0]]
        frame = self.np.full((350, 500, 3), (60, 160, 60), dtype=self.np.uint8)  # green pitch
        self.cv2.line(frame, (250, 0), (250, 349), (255, 255, 255), 3)
        self.cv2.line(frame, (0, 20), (499, 20), (255, 255, 255), 3)

        # Predicted position is deliberately off, as it would be for a genuinely lost
        # KLT point -- redetection should still find the real crossing nearby.
        result = redetect_landmark_pixel(
            self.cv2, self.np, frame, (245.0, 15.0), "halfway", "touchline_a", pitch_to_pixel, search_radius=30
        )

        self.assertIsNotNone(result)
        px, py = result
        self.assertLess(abs(px - 250.0), 5.0)
        self.assertLess(abs(py - 20.0), 5.0)

    def test_redetect_landmark_pixel_returns_none_with_no_lines_in_roi(self):
        pitch_to_pixel = [[4.0, 0.0, 50.0], [0.0, 4.0, 20.0], [0.0, 0.0, 1.0]]
        frame = self.np.full((350, 500, 3), (60, 160, 60), dtype=self.np.uint8)  # plain grass, no lines at all

        result = redetect_landmark_pixel(
            self.cv2, self.np, frame, (250.0, 20.0), "halfway", "touchline_a", pitch_to_pixel, search_radius=30
        )

        self.assertIsNone(result)

    def test_propagate_extends_past_last_anchor_and_before_first_when_opted_in(self):
        video_path, calibration_set, anchor_a, anchor_b = self._build_pan_video_and_anchors(
            frame_count=45, end_frame=30
        )
        calibration_set["calibrations"][0] = _anchor_entry(_make_landmarks(), 10, 0.0, 20.0)
        calibration_set["calibrations"][1] = anchor_b  # frame 30, per end_frame above

        # Disabled by default: no entries past the two anchors.
        default_result = propagate_calibration_via_optical_flow(calibration_set, video_path, frame_stride=5)
        self.assertTrue(all(0 <= e["frame_index"] <= 30 for e in default_result["calibrations"]))
        self.assertEqual(max(e["frame_index"] for e in default_result["calibrations"]), 30)

        # Opted in: should extend forward past frame 30 and backward before frame 10.
        extended_result = propagate_calibration_via_optical_flow(
            calibration_set, video_path, frame_stride=5, extend_beyond_anchors_seconds=0.2
        )
        frame_indices = [e["frame_index"] for e in extended_result["calibrations"]]
        self.assertGreater(max(frame_indices), 30, "should have propagated forward past the last anchor")
        self.assertLess(min(frame_indices), 10, "should have propagated backward before the first anchor")

        entries = sorted(extended_result["calibrations"], key=lambda e: e["start_time_seconds"])
        for prev_entry, next_entry in zip(entries, entries[1:]):
            self.assertAlmostEqual(
                prev_entry["end_time_seconds"], next_entry["start_time_seconds"], places=6,
                msg="extended entries must still tile with no gap or overlap",
            )


if __name__ == "__main__":
    unittest.main()
