import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from videoanalyst.calibration import (
    DEFAULT_LANDMARKS,
    DeferredLandmark,
    OVERLAY_VISIBLE_MARGIN_FRAME_FRACTION,
    _homography_vanishing_point,
    _fit_overlay_line,
    _fit_overlay_mobius_map,
    _group_overlay_landmarks,
    _mobius_point_at,
    _overlay_clip_box,
    _overlay_grid_lines,
    _resolve_overlay_vanishing_point,
    _visible_overlay_spans,
    apply_homography,
    append_calibration_entry,
    annotate_tracks_with_pitch_mask,
    bbox_foot_point,
    build_calibration_entry,
    build_dead_ball_measurements,
    compute_homographies,
    default_test_pixel_points,
    filter_tracks_by_pitch_mask,
    lookup_calibration_entry,
    load_calibration,
    parse_intersection_names,
    parse_landmark_names,
    pixel_in_pitch_bounds,
    refresh_dead_ball_depth_metadata,
    selected_calibration_targets,
    selected_landmarks,
)
from videoanalyst.pitch_geometry import LINE_CATALOG


class HomographyTests(unittest.TestCase):
    def test_load_calibration_accepts_utf8_bom_without_restoring_legacy_root_keys(self):
        calibration_set = {
            "schema_version": 2,
            "video_path": "data/video.mp4",
            "video_metadata": {},
            "coordinate_system": {},
            "calibrations": [
                {
                    "start_time_seconds": 9.0,
                    "end_time_seconds": 9.0,
                    "frame_index": 270,
                    "frame_time_seconds": 9.0,
                    "homography": {
                        "pixel_to_pitch": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        "pitch_to_pixel": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    },
                    "landmarks_used": [],
                    "rms_reprojection_error": 0.0,
                }
            ],
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "anchors.json"
            path.write_text("\ufeff" + json.dumps(calibration_set), encoding="utf-8")

            loaded = load_calibration(path)

        self.assertEqual(len(loaded["calibrations"]), 1)
        self.assertNotIn("landmarks", loaded)
        self.assertNotIn("pixel_to_pitch_homography", loaded)
        self.assertNotIn("pitch_to_pixel_homography", loaded)
        self.assertNotIn("rms_reprojection_error_metres", loaded)

    def test_append_calibration_entry_preserves_clean_calibration_set_schema(self):
        calibration_set = {
            "schema_version": 2,
            "video_path": "data/video.mp4",
            "video_metadata": {},
            "coordinate_system": {},
            "calibrations": [],
        }
        entry = {
            "start_time_seconds": 12.0,
            "end_time_seconds": 12.0,
            "frame_index": 360,
            "frame_time_seconds": 12.0,
            "homography": {
                "pixel_to_pitch": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "pitch_to_pixel": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            },
            "landmarks_used": [],
            "rms_reprojection_error": 0.0,
        }

        append_calibration_entry(calibration_set, entry)

        self.assertEqual(calibration_set["calibrations"], [entry])
        self.assertEqual(
            set(calibration_set),
            {"schema_version", "video_path", "video_metadata", "coordinate_system", "calibrations"},
        )

    def test_default_test_points_round_trip_to_pitch(self):
        pixels = default_test_pixel_points(1280, 720)
        pitch = [(landmark.pitch_x, landmark.pitch_y) for landmark in DEFAULT_LANDMARKS]
        pixel_to_pitch, pitch_to_pixel, error = compute_homographies(pixels, pitch)

        # OpenCV's findHomography does not produce exact-zero reprojection error
        # for these synthetic points like the closed-form fallback can.
        tolerance = 1e-4
        self.assertLess(error, tolerance)
        projected_pitch = apply_homography(pixels, pixel_to_pitch)
        projected_pixels = apply_homography(pitch, pitch_to_pixel)

        for actual, expected in zip(projected_pitch, pitch, strict=True):
            self.assertAlmostEqual(actual[0], expected[0], delta=tolerance)
            self.assertAlmostEqual(actual[1], expected[1], delta=tolerance)
        for actual, expected in zip(projected_pixels, pixels, strict=True):
            self.assertAlmostEqual(actual[0], expected[0], delta=tolerance)
            self.assertAlmostEqual(actual[1], expected[1], delta=tolerance)

    def test_selected_landmarks_uses_variable_intersection_count(self):
        landmarks = selected_landmarks(["goal_line_a", "halfway"], ["touchline_a", "touchline_b"])

        self.assertEqual(len(landmarks), 4)
        self.assertEqual(landmarks[0].name, "goal_line_a_x_touchline_a")
        self.assertEqual((landmarks[-1].pitch_x, landmarks[-1].pitch_y), (50.0, 70.0))

    def test_selected_landmarks_adds_explicit_extra_points_after_cross_product(self):
        landmarks = selected_landmarks(
            ["halfway", "ten_m_b"],
            ["touchline_a", "five_m_touch_a"],
            ["halfway_x_touchline_b", "ten_m_b_x_touchline_b"],
        )

        self.assertEqual(
            [landmark.name for landmark in landmarks],
            [
                "halfway_x_touchline_a",
                "halfway_x_five_m_touch_a",
                "ten_m_b_x_touchline_a",
                "ten_m_b_x_five_m_touch_a",
                "halfway_x_touchline_b",
                "ten_m_b_x_touchline_b",
            ],
        )

    def test_selected_landmarks_dedupes_extra_points_by_name(self):
        landmarks = selected_landmarks(
            ["halfway", "ten_m_b"],
            ["touchline_a", "five_m_touch_a"],
            ["halfway_x_touchline_a", "halfway_x_touchline_b"],
        )

        self.assertEqual(len(landmarks), 5)
        self.assertEqual(
            [landmark.name for landmark in landmarks].count("halfway_x_touchline_a"),
            1,
        )
        self.assertEqual(landmarks[-1].name, "halfway_x_touchline_b")

    def test_selected_landmarks_rejects_too_few_points(self):
        with self.assertRaisesRegex(ValueError, "fewer than 4"):
            selected_landmarks(["halfway"], ["touchline_a", "touchline_b"])

    def test_selected_landmarks_counts_extra_points_toward_minimum(self):
        landmarks = selected_landmarks(
            ["halfway"],
            ["touchline_a", "five_m_touch_a"],
            ["halfway_x_fifteen_m_touch_a", "halfway_x_touchline_b"],
        )

        self.assertEqual(len(landmarks), 4)

    def test_selected_landmarks_surfaces_invalid_extra_point_names(self):
        with self.assertRaisesRegex(ValueError, "unknown y-line.*halfway_x_far_touchline"):
            selected_landmarks(
                ["halfway", "ten_m_b"],
                ["touchline_a", "touchline_b"],
                ["halfway_x_far_touchline"],
            )

    def test_selected_landmarks_adds_goalpost_base_points(self):
        landmarks = selected_landmarks(
            ["goal_line_a", "halfway"],
            ["touchline_a", "touchline_b"],
            ["goal_post_a", "goal_post_b"],
        )

        self.assertEqual(
            [(landmark.name, landmark.pitch_x, landmark.pitch_y) for landmark in landmarks[-2:]],
            [
                ("goal_post_a", 0.0, 32.2),
                ("goal_post_b", 0.0, 37.8),
            ],
        )

    def test_selected_landmarks_adds_configured_dead_ball_line(self):
        landmarks = selected_landmarks(
            ["dead_ball_line_a", "goal_line_a"],
            ["touchline_a", "touchline_b"],
            in_goal_depth_a_m=9.0,
        )

        self.assertEqual(
            [(landmark.name, landmark.pitch_x) for landmark in landmarks[:2]],
            [
                ("dead_ball_line_a_x_touchline_a", -9.0),
                ("dead_ball_line_a_x_touchline_b", -9.0),
            ],
        )

    def test_unresolved_dead_ball_endpoints_are_deferred_until_after_homography(self):
        targets = selected_calibration_targets(
            ["goal_line_a", "halfway", "dead_ball_line_a"],
            ["touchline_a", "touchline_b"],
        )

        self.assertEqual(len(targets), 6)
        self.assertTrue(all(isinstance(target, DeferredLandmark) for target in targets[-2:]))
        self.assertEqual(
            [target.name for target in targets[-2:]],
            [
                "dead_ball_line_a_x_touchline_a",
                "dead_ball_line_a_x_touchline_b",
            ],
        )

    def test_dead_ball_depth_is_derived_after_known_landmark_homography(self):
        pitch_corners = [(0.0, 0.0), (100.0, 0.0), (0.0, 70.0), (100.0, 70.0)]
        pixel_corners = [(120.0, 140.0), (1120.0, 210.0), (310.0, 660.0), (790.0, 560.0)]
        pixel_to_pitch, pitch_to_pixel, _error = compute_homographies(
            pixel_corners,
            pitch_corners,
        )
        deferred = [
            DeferredLandmark(
                "dead_ball_line_a_x_touchline_a",
                "dead_ball_line_a",
                "touchline_a",
                0.0,
            ),
            DeferredLandmark(
                "dead_ball_line_a_x_touchline_b",
                "dead_ball_line_a",
                "touchline_b",
                70.0,
            ),
        ]
        dead_ball_pixels = [
            (float(point[0]), float(point[1]))
            for point in apply_homography([(-9.0, 0.0), (-9.0, 70.0)], pitch_to_pixel)
        ]

        measurements = build_dead_ball_measurements(
            deferred,
            dead_ball_pixels,
            pixel_to_pitch,
        )
        calibration_set = {
            "coordinate_system": {},
            "calibrations": [{"dead_ball_measurements": measurements}],
        }
        refresh_dead_ball_depth_metadata(calibration_set)

        for measurement in measurements:
            self.assertIsNone(measurement["pitch"])
            self.assertAlmostEqual(measurement["in_goal_depth_estimate_m"], 9.0, places=6)
            self.assertTrue(measurement["valid_depth_estimate"])
        self.assertAlmostEqual(
            calibration_set["coordinate_system"]["in_goal_depth_a_m"],
            9.0,
            places=6,
        )
        self.assertEqual(
            calibration_set["coordinate_system"]["in_goal_depth_a_source"],
            "derived_from_dead_ball_observations",
        )

    def test_parse_intersection_names_surfaces_invalid_cli_values(self):
        with self.assertRaisesRegex(argparse.ArgumentTypeError, "malformed.*halfway-touchline_a"):
            parse_intersection_names("halfway-touchline_a")

    def test_parse_landmark_names_accepts_goalpost_bases(self):
        self.assertEqual(
            parse_landmark_names("goal_post_a,goal_post_b"),
            ("goal_post_a", "goal_post_b"),
        )

    def test_parse_landmark_names_accepts_dead_ball_intersections_before_depth_resolution(self):
        self.assertEqual(
            parse_landmark_names("dead_ball_line_a_x_touchline_a"),
            ("dead_ball_line_a_x_touchline_a",),
        )

    def test_combined_landmarks_build_synthetic_calibration_entry(self):
        landmarks = selected_landmarks(
            ["halfway", "ten_m_b"],
            ["touchline_a", "five_m_touch_a"],
            ["halfway_x_touchline_b", "ten_m_b_x_touchline_b"],
        )
        pixels = default_test_pixel_points(1280, 720, landmarks)
        entry = build_calibration_entry(
            pixels,
            landmarks,
            frame_index=10,
            frame_time_seconds=0.4,
            start_time_seconds=0.0,
            end_time_seconds=1.0,
        )

        self.assertEqual(len(entry["landmarks_used"]), 6)
        self.assertEqual(entry["landmarks_used"][-2]["name"], "halfway_x_touchline_b")
        self.assertLess(entry["rms_reprojection_error"], 1e-4)

    def test_lookup_uses_covering_entry_or_nearest_stale_entry(self):
        calibration_set = {
            "calibrations": [
                {"start_time_seconds": 10.0, "end_time_seconds": 20.0, "name": "a"},
                {"start_time_seconds": 40.0, "end_time_seconds": 50.0, "name": "b"},
            ]
        }

        covered = lookup_calibration_entry(calibration_set, 15.0)
        stale = lookup_calibration_entry(calibration_set, 30.0)

        self.assertFalse(covered["is_stale"])
        self.assertEqual(covered["entry"]["name"], "a")
        self.assertTrue(stale["is_stale"])
        self.assertEqual(stale["entry"]["name"], "a")
        self.assertEqual(stale["staleness_seconds"], 10.0)

    def test_lookup_prefers_more_landmarks_before_lower_rms_covering_entry(self):
        calibration_set = {
            "calibrations": [
                {
                    "start_time_seconds": 10.0,
                    "end_time_seconds": 20.0,
                    "name": "more_landmarks_higher_rms",
                    "landmarks_used": [{}, {}, {}],
                    "rms_reprojection_error": 0.8,
                },
                {
                    "start_time_seconds": 10.0,
                    "end_time_seconds": 20.0,
                    "name": "fewer_landmarks_lower_rms",
                    "landmarks_used": [{}, {}],
                    "rms_reprojection_error": 0.5,
                },
            ]
        }

        result = lookup_calibration_entry(calibration_set, 15.0)

        self.assertFalse(result["is_stale"])
        self.assertEqual(result["entry"]["name"], "more_landmarks_higher_rms")

    def test_lookup_prefers_more_landmarks_before_lower_rms_when_stale_distance_ties(self):
        calibration_set = {
            "calibrations": [
                {
                    "start_time_seconds": 10.0,
                    "end_time_seconds": 20.0,
                    "name": "more_landmarks_higher_rms",
                    "landmarks_used": [{}, {}, {}],
                    "rms_reprojection_error": 0.8,
                },
                {
                    "start_time_seconds": 10.0,
                    "end_time_seconds": 20.0,
                    "name": "fewer_landmarks_lower_rms",
                    "landmarks_used": [{}, {}],
                    "rms_reprojection_error": 0.5,
                },
            ]
        }

        result = lookup_calibration_entry(calibration_set, 30.0)

        self.assertTrue(result["is_stale"])
        self.assertEqual(result["entry"]["name"], "more_landmarks_higher_rms")
        self.assertEqual(result["staleness_seconds"], 10.0)

    def test_lookup_uses_lowest_rms_when_landmark_counts_tie(self):
        calibration_set = {
            "calibrations": [
                {
                    "start_time_seconds": 10.0,
                    "end_time_seconds": 20.0,
                    "name": "missing_rms",
                    "landmarks_used": [{}, {}],
                    "rms_reprojection_error": None,
                },
                {
                    "start_time_seconds": 10.0,
                    "end_time_seconds": 20.0,
                    "name": "finite_rms",
                    "landmarks_used": [{}, {}],
                    "rms_reprojection_error": 0.5,
                },
            ]
        }

        result = lookup_calibration_entry(calibration_set, 15.0)

        self.assertFalse(result["is_stale"])
        self.assertEqual(result["entry"]["name"], "finite_rms")

    def test_bbox_foot_point_uses_bottom_center(self):
        self.assertEqual(bbox_foot_point((10.0, 20.0, 30.0, 80.0)), (20.0, 80.0))

    def test_pixel_in_pitch_bounds_uses_margin_boundary(self):
        pixel_to_pitch = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

        # Default margin is 2.0m (tightened from 5.0m so sideline personnel a few
        # metres past the touchline no longer register as "on pitch").
        self.assertTrue(pixel_in_pitch_bounds((50.0, 35.0), pixel_to_pitch))
        self.assertFalse(pixel_in_pitch_bounds((103.0, 35.0), pixel_to_pitch))
        self.assertTrue(pixel_in_pitch_bounds((102.0, 72.0), pixel_to_pitch))
        self.assertFalse(pixel_in_pitch_bounds((-2.1, 35.0), pixel_to_pitch))

        # An explicit margin still overrides the default, e.g. the old 5.0m boundary.
        self.assertTrue(pixel_in_pitch_bounds((105.0, 75.0), pixel_to_pitch, margin_metres=5.0))
        self.assertFalse(pixel_in_pitch_bounds((106.0, 35.0), pixel_to_pitch, margin_metres=5.0))

    def test_filter_tracks_by_pitch_mask_filters_off_pitch_and_handles_stale(self):
        pixel_to_pitch = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        calibration_set = {
            "calibrations": [
                {
                    "start_time_seconds": 0.0,
                    "end_time_seconds": 10.0,
                    "homography": {"pixel_to_pitch": pixel_to_pitch},
                    "rms_reprojection_error": 0.1,
                }
            ]
        }
        tracks = [
            _track(0, 5.0, (48.0, 10.0, 52.0, 70.0)),
            _track(1, 5.0, (120.0, 10.0, 130.0, 70.0)),
            _track(2, 15.0, (104.0, 10.0, 108.0, 74.0)),
            _track(3, 100.0, (220.0, 20.0, 230.0, 200.0)),
        ]

        filtered, diagnostics = filter_tracks_by_pitch_mask(
            tracks,
            calibration_set,
            margin_metres=5.0,
            stale_margin_metres=8.0,
            stale_seconds_limit=60.0,
            min_bbox_height_px=55.0,
        )

        self.assertEqual([track["track_id"] for track in filtered], [0, 2, 3])
        self.assertEqual(diagnostics["total_observations"], 4)
        self.assertEqual(diagnostics["kept_observations"], 3)
        self.assertEqual(diagnostics["passed_pitch_mask"], 1)
        self.assertEqual(diagnostics["passed_stale_pitch_mask"], 1)
        self.assertEqual(diagnostics["passed_unfiltered_stale_too_old"], 1)
        self.assertEqual(diagnostics["dropped_observations"], 1)
        self.assertEqual(diagnostics["dropped_off_pitch_position"], 1)
        self.assertEqual(diagnostics["dropped_too_small"], 0)
        self.assertEqual(diagnostics["kept_bbox_height_px"]["count"], 3)
        self.assertEqual(diagnostics["dropped_bbox_height_px"]["count"], 1)

    def test_filter_tracks_by_pitch_mask_applies_min_bbox_height(self):
        pixel_to_pitch = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        calibration_set = {
            "calibrations": [
                {
                    "start_time_seconds": 0.0,
                    "end_time_seconds": 10.0,
                    "homography": {"pixel_to_pitch": pixel_to_pitch},
                    "landmarks_used": [{}, {}, {}, {}],
                    "rms_reprojection_error": 0.1,
                }
            ]
        }
        tracks = [
            _track(0, 5.0, (48.0, 10.0, 52.0, 70.0)),
            _track(1, 5.0, (48.0, 35.0, 52.0, 70.0)),
            _track(2, 5.0, (120.0, 10.0, 130.0, 70.0)),
        ]

        filtered, diagnostics = filter_tracks_by_pitch_mask(
            tracks,
            calibration_set,
            margin_metres=5.0,
            min_bbox_height_px=55.0,
        )

        self.assertEqual([track["track_id"] for track in filtered], [0])
        self.assertEqual(diagnostics["total_observations"], 3)
        self.assertEqual(diagnostics["kept_observations"], 1)
        self.assertEqual(diagnostics["dropped_observations"], 2)
        self.assertEqual(diagnostics["dropped_off_pitch_position"], 1)
        self.assertEqual(diagnostics["dropped_too_small"], 1)
        self.assertEqual(diagnostics["kept_bbox_height_px"], {"count": 1, "min": 60.0, "max": 60.0, "mean": 60.0})
        self.assertEqual(diagnostics["dropped_bbox_height_px"], {"count": 2, "min": 35.0, "max": 60.0, "mean": 47.5})

    def test_filter_tracks_by_pitch_mask_default_margin_excludes_sideline_personnel(self):
        """Default margin tightened from 5m to 2m: a person 3m past the touchline
        (e.g. sideline coach/staff) was previously counted as "on pitch" and fed into
        downstream jersey-color team clustering. It should now be dropped by default."""

        pixel_to_pitch = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        calibration_set = {
            "calibrations": [
                {
                    "start_time_seconds": 0.0,
                    "end_time_seconds": 10.0,
                    "homography": {"pixel_to_pitch": pixel_to_pitch},
                    "rms_reprojection_error": 0.1,
                }
            ]
        }
        tracks = [
            _track(0, 5.0, (48.0, 10.0, 52.0, 70.0)),  # foot point (50, 70): on the touchline, in bounds
            _track(1, 5.0, (48.0, 10.0, 52.0, 73.0)),  # foot point (50, 73): 3m past touchline B
        ]

        filtered, diagnostics = filter_tracks_by_pitch_mask(tracks, calibration_set)

        self.assertEqual(diagnostics["margin_metres"], 2.0)
        self.assertEqual(diagnostics["stale_margin_metres"], 5.0)
        self.assertEqual([track["track_id"] for track in filtered], [0])
        self.assertEqual(diagnostics["dropped_off_pitch_position"], 1)

    def test_annotate_tracks_with_pitch_mask_tags_all_tracks_and_matches_filter(self):
        pixel_to_pitch = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        calibration_set = {
            "calibrations": [
                {
                    "start_time_seconds": 0.0,
                    "end_time_seconds": 10.0,
                    "homography": {"pixel_to_pitch": pixel_to_pitch},
                    "landmarks_used": [{}, {}, {}, {}],
                    "rms_reprojection_error": 0.1,
                }
            ]
        }
        tracks = [
            _track(0, 5.0, (48.0, 10.0, 52.0, 70.0)),
            _track(1, 5.0, (48.0, 35.0, 52.0, 70.0)),
            _track(2, 5.0, (120.0, 10.0, 130.0, 70.0)),
            _track(3, 100.0, (220.0, 20.0, 230.0, 200.0)),
        ]

        filtered, filter_diagnostics = filter_tracks_by_pitch_mask(
            tracks,
            calibration_set,
            margin_metres=5.0,
            stale_margin_metres=8.0,
            stale_seconds_limit=60.0,
            min_bbox_height_px=55.0,
        )
        annotated, annotate_diagnostics = annotate_tracks_with_pitch_mask(
            tracks,
            calibration_set,
            margin_metres=5.0,
            stale_margin_metres=8.0,
            stale_seconds_limit=60.0,
            min_bbox_height_px=55.0,
        )

        self.assertEqual(len(annotated), len(tracks))
        self.assertEqual([track["track_id"] for track in filtered], [0, 3])
        self.assertEqual(
            [track["pitch_mask_status"] for track in annotated],
            [
                "kept",
                "dropped_too_small",
                "dropped_off_pitch_position",
                "passed_unfiltered_stale_too_old",
            ],
        )
        self.assertEqual(filter_diagnostics, annotate_diagnostics)
        self.assertNotIn("pitch_mask_status", tracks[0])

    def test_homography_vanishing_point_matches_numerical_limit(self):
        pitch_corners = [(0.0, 0.0), (100.0, 0.0), (0.0, 70.0), (100.0, 70.0)]
        pixel_corners = [(120.0, 140.0), (1120.0, 210.0), (310.0, 660.0), (790.0, 560.0)]
        _pixel_to_pitch, pitch_to_pixel, _error = compute_homographies(pixel_corners, pitch_corners)

        x_vp = _homography_vanishing_point("x", pitch_to_pixel)
        y_vp = _homography_vanishing_point("y", pitch_to_pixel)
        x_limit = apply_homography([(50.0, 1e9)], pitch_to_pixel)[0]
        y_limit = apply_homography([(1e9, 35.0)], pitch_to_pixel)[0]

        self.assertAlmostEqual(x_limit[0], x_vp[0] / x_vp[2], delta=1e-3)
        self.assertAlmostEqual(x_limit[1], x_vp[1] / x_vp[2], delta=1e-3)
        self.assertAlmostEqual(y_limit[0], y_vp[0] / y_vp[2], delta=1e-3)
        self.assertAlmostEqual(y_limit[1], y_vp[1] / y_vp[2], delta=1e-3)

    def test_mobius_fit_reproduces_projective_held_out_point(self):
        pitch_to_pixel = _synthetic_pitch_to_pixel(
            [(120.0, 140.0), (1120.0, 210.0), (310.0, 660.0), (790.0, 560.0)]
        )
        landmarks = _tagged_landmarks_from_pitch(
            pitch_to_pixel,
            [
                ("halfway_x_touchline_a", "halfway", "touchline_a", 50.0, 0.0),
                ("halfway_x_fifteen_m_touch_a", "halfway", "fifteen_m_touch_a", 50.0, 15.0),
                ("goal_line_a_x_touchline_a", "goal_line_a", "touchline_a", 0.0, 0.0),
                ("goal_line_a_x_fifteen_m_touch_a", "goal_line_a", "fifteen_m_touch_a", 0.0, 15.0),
            ],
        )
        groups = _group_overlay_landmarks(landmarks, "x")
        fits = {name: _fit_overlay_line(name, anchors) for name, anchors in groups.items()}
        vanishing_point, _source, _separation = _resolve_overlay_vanishing_point(
            "x",
            fits.values(),
            pitch_to_pixel,
        )

        mobius_map = _fit_overlay_mobius_map(fits["halfway"], groups["halfway"], vanishing_point)
        actual = _mobius_point_at(fits["halfway"], mobius_map, 55.0)
        expected = apply_homography([(50.0, 55.0)], pitch_to_pixel)[0]

        self.assertEqual(mobius_map.method, "fit_mobius_vp")
        self.assertLess(_point_distance(actual, (float(expected[0]), float(expected[1]))), 1e-6)

    def test_visible_spans_split_at_projective_denominator_pole(self):
        pole_crossing_homography = [
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 1.0, -35.0],
        ]
        line = LINE_CATALOG["goal_line_a"]

        spans = _visible_overlay_spans(line, pole_crossing_homography, _overlay_clip_box(1280, 720))

        self.assertGreaterEqual(len(spans), 2)
        self.assertTrue(any(span.t_end < 35.0 for span in spans))
        self.assertTrue(any(span.t_start > 35.0 for span in spans))
        for span in spans:
            self.assertFalse(span.t_start < 35.0 < span.t_end)

    def test_untagged_overlay_uses_raw_projection_points(self):
        pitch_to_pixel = _synthetic_pitch_to_pixel(
            [(0.18 * 1280, 0.24 * 720), (0.82 * 1280, 0.26 * 720), (0.13 * 1280, 0.83 * 720), (0.88 * 1280, 0.79 * 720)]
        )
        landmarks = [
            {
                "name": landmark.name,
                "pitch": {"x": landmark.pitch_x, "y": landmark.pitch_y},
                "pixel": {"x": 0.0, "y": 0.0},
            }
            for landmark in DEFAULT_LANDMARKS
        ]

        lines, diagnostics = _overlay_grid_lines(1280, 720, pitch_to_pixel, landmarks)

        self.assertEqual(diagnostics["x"].vanishing_source, "raw")
        self.assertEqual(diagnostics["y"].vanishing_source, "raw")
        self.assertEqual(len({line.name for line in lines}), len(LINE_CATALOG))
        for line in lines:
            start, end = LINE_CATALOG[line.name].segment()
            p1, p2 = apply_homography([start, end], pitch_to_pixel)
            self.assertLess(_point_distance(line.start, (float(p1[0]), float(p1[1]))), 1e-6)
            self.assertLess(_point_distance(line.end, (float(p2[0]), float(p2[1]))), 1e-6)

    def test_overlay_includes_configured_dead_ball_line(self):
        pitch_to_pixel = _synthetic_pitch_to_pixel(
            [(120.0, 140.0), (1120.0, 210.0), (310.0, 660.0), (790.0, 560.0)]
        )
        landmarks = _tagged_landmarks_from_pitch(
            pitch_to_pixel,
            [
                (
                    "dead_ball_line_a_x_touchline_a",
                    "dead_ball_line_a",
                    "touchline_a",
                    -9.0,
                    0.0,
                ),
                (
                    "dead_ball_line_a_x_touchline_b",
                    "dead_ball_line_a",
                    "touchline_b",
                    -9.0,
                    70.0,
                ),
            ],
        )

        lines, _diagnostics = _overlay_grid_lines(1280, 720, pitch_to_pixel, landmarks)

        self.assertIn("dead_ball_line_a", {line.name for line in lines})

    def test_real_1632_visible_grid_lines_match_golden_set(self):
        calibration_path = Path("data/260718 PREA CUBA vs. Hindu.calibration-set.json")
        if not calibration_path.exists():
            self.skipTest("real calibration data is not available")
        data = json.loads(calibration_path.read_text(encoding="utf-8"))
        entry = _real_entry(data, 1632.0, 1632.0, 0.8948968543238116)
        lines, _diagnostics = _overlay_grid_lines(
            1280,
            720,
            entry["homography"]["pitch_to_pixel"],
            entry["landmarks_used"],
        )
        names = {line.name for line in lines}

        self.assertEqual(
            names,
            {
                "goal_line_a",
                "five_m_a",
                "twenty_two_a",
                "ten_m_a",
                "touchline_a",
                "five_m_touch_a",
                "fifteen_m_touch_a",
                "fifteen_m_touch_b",
                "five_m_touch_b",
            },
        )

    def test_real_1866_visible_grid_lines_match_golden_set(self):
        calibration_path = Path("data/260718 PREA CUBA vs. Hindu.calibration-set.json")
        if not calibration_path.exists():
            self.skipTest("real calibration data is not available")
        data = json.loads(calibration_path.read_text(encoding="utf-8"))
        entry = _real_entry(data, 1866.0, 1866.0, 0.7039077600679361)
        lines, _diagnostics = _overlay_grid_lines(
            1280,
            720,
            entry["homography"]["pitch_to_pixel"],
            entry["landmarks_used"],
        )
        names = {line.name for line in lines}

        self.assertEqual(
            names,
            {
                "ten_m_a",
                "halfway",
                "ten_m_b",
                "twenty_two_b",
                "five_m_b",
                "goal_line_b",
                "touchline_a",
                "five_m_touch_a",
                "fifteen_m_touch_a",
                "fifteen_m_touch_b",
                "five_m_touch_b",
                "touchline_b",
            },
        )

    def test_real_1866_mobius_endpoint_accuracy(self):
        calibration_path = Path("data/260718 PREA CUBA vs. Hindu.calibration-set.json")
        if not calibration_path.exists():
            self.skipTest("real calibration data is not available")
        data = json.loads(calibration_path.read_text(encoding="utf-8"))
        entry = _real_entry(data, 1866.0, 1866.0, 0.7039077600679361)
        groups = _group_overlay_landmarks(entry["landmarks_used"], "x")
        fits = {name: _fit_overlay_line(name, anchors) for name, anchors in groups.items() if len(anchors) >= 2}
        vanishing_point, _source, _separation = _resolve_overlay_vanishing_point(
            "x",
            fits.values(),
            entry["homography"]["pitch_to_pixel"],
        )

        for name, position, expected in (
            ("halfway", 70.0, (395.0, 692.0)),
            ("ten_m_b", 70.0, (897.0, 564.0)),
            ("twenty_two_b", 65.0, (1265.0, 367.0)),
        ):
            mobius_map = _fit_overlay_mobius_map(fits[name], groups[name], vanishing_point)
            actual = _mobius_point_at(fits[name], mobius_map, position)
            self.assertLess(_point_distance(actual, expected), 15.0)

    def test_real_611_overlay_remains_within_visibility_margin(self):
        calibration_path = Path("data/260718 PREA CUBA vs. Hindu.calibration-set.json")
        if not calibration_path.exists():
            self.skipTest("real calibration data is not available")
        data = json.loads(calibration_path.read_text(encoding="utf-8"))
        entry = _real_entry(data, 611.0, 611.0, 0.5895914125225539)
        lines, _diagnostics = _overlay_grid_lines(
            1280,
            720,
            entry["homography"]["pitch_to_pixel"],
            entry["landmarks_used"],
        )
        x_min, y_min, x_max, y_max = _overlay_clip_box(1280, 720)

        self.assertGreater(len(lines), 0)
        self.assertEqual(OVERLAY_VISIBLE_MARGIN_FRAME_FRACTION, 0.2)
        for line in lines:
            for point in (line.start, line.end):
                self.assertGreaterEqual(point[0], x_min - 1e-6)
                self.assertLessEqual(point[0], x_max + 1e-6)
                self.assertGreaterEqual(point[1], y_min - 1e-6)
                self.assertLessEqual(point[1], y_max + 1e-6)


def _synthetic_pitch_to_pixel(pixel_corners):
    pitch_corners = [(0.0, 0.0), (100.0, 0.0), (0.0, 70.0), (100.0, 70.0)]
    _pixel_to_pitch, pitch_to_pixel, _error = compute_homographies(pixel_corners, pitch_corners)
    return pitch_to_pixel


def _tagged_landmarks_from_pitch(pitch_to_pixel, records):
    pitch_points = [(record[3], record[4]) for record in records]
    pixels = apply_homography(pitch_points, pitch_to_pixel)
    return [
        {
            "name": name,
            "x_line": x_line,
            "y_line": y_line,
            "pitch": {"x": pitch_x, "y": pitch_y},
            "pixel": {"x": float(pixel[0]), "y": float(pixel[1])},
        }
        for (name, x_line, y_line, pitch_x, pitch_y), pixel in zip(records, pixels, strict=True)
    ]


def _real_entry(data, start_seconds, end_seconds, rms):
    return next(
        entry
        for entry in data["calibrations"]
        if float(entry["start_time_seconds"]) == start_seconds
        and float(entry["end_time_seconds"]) == end_seconds
        and abs(float(entry["rms_reprojection_error"]) - rms) < 1e-9
    )


def _track(track_id, timestamp_seconds, bbox_xyxy):
    return {
        "frame_index": int(track_id),
        "timestamp_seconds": float(timestamp_seconds),
        "track_id": int(track_id),
        "bbox_xyxy": bbox_xyxy,
        "confidence": 0.9,
        "class_id": 0,
        "class_name": "person",
    }


def _point_distance(first, second):
    return math.hypot(float(first[0]) - float(second[0]), float(first[1]) - float(second[1]))


def _distance_to_segment(point, start, end):
    px, py = point
    sx, sy = start
    ex, ey = end
    dx = ex - sx
    dy = ey - sy
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return _point_distance(point, start)
    t = max(0.0, min(1.0, ((px - sx) * dx + (py - sy) * dy) / length_squared))
    closest = (sx + t * dx, sy + t * dy)
    return _point_distance(point, closest)


def _homogeneous_point_distance(first, second):
    first = _normalize_test_homogeneous(first)
    second = _normalize_test_homogeneous(second)
    dot = sum(a * b for a, b in zip(first, second, strict=True))
    if dot < 0:
        second = tuple(-value for value in second)
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(first, second, strict=True)))


def _normalize_test_homogeneous(point):
    norm = math.sqrt(sum(float(value) ** 2 for value in point))
    return tuple(float(value) / norm for value in point)


if __name__ == "__main__":
    unittest.main()
