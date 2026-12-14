import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import unittest
from unittest.mock import patch

from videoanalyst.benchmark import (
    BenchmarkInputError,
    EXIT_BENCHMARK_FAILED,
    EXIT_INVALID_INPUT,
    EXIT_RUNTIME_FAILURE,
    EXIT_SUCCESS,
    evaluate_quality_gates,
    main,
    normalise_annotation_document,
    produce_predictions,
    score_predictions,
    select_anchor_corpus_inputs,
    validate_annotations,
    validate_segment_anchors,
)
from videoanalyst.calibration import coordinate_system_metadata


def _record(name, pitch_x, pitch_y, pixel_x, pixel_y, **extra):
    record = {
        "name": name,
        "pitch": {"x": pitch_x, "y": pitch_y},
        "pixel": {"x": pixel_x, "y": pixel_y},
    }
    if "_x_" in name:
        record["x_line"], record["y_line"] = name.split("_x_", maxsplit=1)
    record.update(extra)
    return record


def _corner_records(offset_x=0.0):
    return [
        _record("goal_line_a_x_touchline_a", 0.0, 0.0, 100.0 + offset_x, 100.0),
        _record("goal_line_a_x_touchline_b", 0.0, 70.0, 100.0 + offset_x, 700.0),
        _record("goal_line_b_x_touchline_a", 100.0, 0.0, 1100.0 + offset_x, 100.0),
        _record("goal_line_b_x_touchline_b", 100.0, 70.0, 1100.0 + offset_x, 700.0),
    ]


class BenchmarkScoringTests(unittest.TestCase):
    def test_scores_pixel_error_and_missing_landmark_coverage(self):
        predictions = {
            "frames": [
                {
                    "frame_index": 10,
                    "intersections": [
                        _record(
                            "halfway_x_touchline_a",
                            50.0,
                            0.0,
                            10.0,
                            10.0,
                            track_status="stable",
                            observation_provenance="recovered_stable",
                        ),
                        _record("halfway_x_touchline_b", 50.0, 70.0, 13.0, 14.0),
                    ],
                },
                {
                    "frame_index": 20,
                    "intersections": [],
                    "predicted_intersections": [
                        _record("ten_m_b_x_touchline_a", 60.0, 0.0, 50.0, 50.0)
                    ],
                },
            ]
        }
        annotations = [
            {
                "frame_index": 10,
                "frame_time_seconds": 1.0,
                "intersections": [
                    _record("halfway_x_touchline_a", 50.0, 0.0, 10.0, 10.0),
                    _record("halfway_x_touchline_b", 50.0, 70.0, 10.0, 10.0),
                ],
            },
            {
                "frame_index": 20,
                "frame_time_seconds": 2.0,
                "intersections": [
                    _record("ten_m_b_x_touchline_a", 60.0, 0.0, 50.0, 50.0),
                ],
            },
        ]

        metrics = score_predictions(predictions, annotations)

        self.assertEqual(metrics["aggregate"]["annotated_landmarks"], 3)
        self.assertEqual(metrics["aggregate"]["matched_landmarks"], 2)
        self.assertAlmostEqual(metrics["aggregate"]["coverage"], 2 / 3)
        self.assertEqual(metrics["aggregate"]["median_pixel_error"], 2.5)
        self.assertEqual(metrics["aggregate"]["p95_pixel_error"], 4.75)
        self.assertEqual(metrics["aggregate"]["maximum_pixel_error"], 5.0)
        self.assertEqual(metrics["frames"][1]["missing_landmarks"], ["ten_m_b_x_touchline_a"])
        self.assertEqual(metrics["predicted_only"]["matched_landmarks"], 1)
        self.assertAlmostEqual(metrics["predicted_only"]["coverage"], 1 / 3)
        self.assertEqual(metrics["predicted_only"]["maximum_pixel_error"], 0.0)
        self.assertEqual(metrics["combined_observed_and_predicted"]["coverage"], 1.0)
        self.assertEqual(metrics["active_observed"]["matched_landmarks"], 1)
        self.assertAlmostEqual(metrics["active_observed"]["coverage"], 1 / 3)
        self.assertEqual(metrics["active_observed"]["maximum_pixel_error"], 5.0)
        self.assertEqual(metrics["stable_recovered"]["matched_landmarks"], 1)
        self.assertAlmostEqual(metrics["stable_recovered"]["coverage"], 1 / 3)
        self.assertEqual(metrics["stable_recovered"]["maximum_pixel_error"], 0.0)
        self.assertEqual(metrics["frames"][0]["active_observed"]["matched_landmarks"], 1)
        self.assertEqual(metrics["frames"][0]["stable_recovered"]["matched_landmarks"], 1)

    def test_null_quality_gates_produce_ungraded_result(self):
        metrics = {
            "aggregate": {
                "coverage": 0.75,
                "median_pixel_error": 4.0,
                "p95_pixel_error": 8.0,
            }
        }

        result = evaluate_quality_gates(
            metrics,
            {
                "minimum_landmark_coverage": None,
                "maximum_median_pixel_error": None,
                "maximum_p95_pixel_error": None,
            },
        )

        self.assertEqual(result["status"], "not_configured")
        self.assertEqual(result["configured_gate_count"], 0)
        self.assertEqual(result["failures"], [])

    def test_quality_gates_return_machine_readable_failures(self):
        metrics = {
            "aggregate": {
                "coverage": 0.75,
                "median_pixel_error": 4.0,
                "p95_pixel_error": 18.0,
            }
        }

        result = evaluate_quality_gates(
            metrics,
            {
                "minimum_landmark_coverage": 0.9,
                "maximum_median_pixel_error": 5.0,
                "maximum_p95_pixel_error": 12.0,
            },
        )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(
            [failure["code"] for failure in result["failures"]],
            ["COVERAGE_GATE_FAILED", "P95_PIXEL_ERROR_GATE_FAILED"],
        )


class BenchmarkValidationTests(unittest.TestCase):
    def setUp(self):
        self.coordinate_system = coordinate_system_metadata(8.0, 8.0)
        self.dataset = {
            "clip_id": "clip",
            "start_seconds": 0.0,
            "end_seconds": 2.0,
            "source_fps": 1.0,
            "video_path": Path("unused.mp4"),
        }

    def test_segment_anchor_file_rejects_embedded_annotations(self):
        data = {
            "clip_id": "clip",
            "anchors": [
                {"frame_index": 0, "frame_time_seconds": 0.0, "intersections": _corner_records()},
                {"frame_index": 2, "frame_time_seconds": 2.0, "intersections": _corner_records(2.0)},
            ],
            "annotations": [{"frame_index": 1}],
        }

        with self.assertRaisesRegex(BenchmarkInputError, "move them to benchmark/annotations"):
            validate_segment_anchors(
                data,
                dataset=self.dataset,
                coordinate_system=self.coordinate_system,
            )

    def test_selects_full_and_segment_inputs_from_one_anchor_corpus(self):
        homography = {
            "pixel_to_pitch": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "pitch_to_pixel": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
        corpus = {
            "source_video": "match.mp4",
            "video_metadata": {"fps": 1.0},
            "coordinate_system": self.coordinate_system,
            "anchors": [
                {
                    "frame_index": 0,
                    "frame_time_seconds": 0.0,
                    "intersections": _corner_records(),
                    "homography": homography,
                    "internal_fit_rms_metres": 0.2,
                },
                {
                    "frame_index": 2,
                    "frame_time_seconds": 2.0,
                    "intersections": _corner_records(2.0),
                    "homography": None,
                    "internal_fit_rms_metres": None,
                    "selected_x_lines": ["goal_line_a", "goal_line_b"],
                },
            ],
        }

        full, segment = select_anchor_corpus_inputs(
            corpus,
            full_match_frame_indexes=[0],
            segment_frame_indexes=[0, 2],
            clip_id="clip",
        )

        self.assertEqual([entry["frame_index"] for entry in full["calibrations"]], [0])
        self.assertEqual(full["calibrations"][0]["landmarks_used"], _corner_records())
        self.assertEqual(segment["clip_id"], "clip")
        self.assertEqual([anchor["frame_index"] for anchor in segment["anchors"]], [0, 2])
        self.assertEqual(segment["anchors"][1]["selected_x_lines"], ["goal_line_a", "goal_line_b"])

        with self.assertRaisesRegex(BenchmarkInputError, "does not contain"):
            select_anchor_corpus_inputs(
                corpus,
                full_match_frame_indexes=[99],
                segment_frame_indexes=[0, 2],
                clip_id="clip",
            )

    def test_annotations_must_be_manual_blind_and_not_anchor_frames(self):
        base = {
            "clip_id": "clip",
            "frames": [
                {
                    "frame_index": 1,
                    "frame_time_seconds": 1.0,
                    "intersections": [_corner_records()[0]],
                    "provenance": {
                        "mode": "manual",
                        "prediction_visible_during_annotation": False,
                    },
                }
            ],
        }
        validated = validate_annotations(
            base,
            dataset=self.dataset,
            coordinate_system=self.coordinate_system,
            anchor_frame_indexes={0, 2},
        )
        self.assertEqual(validated[0]["frame_index"], 1)

        visible_prediction = json.loads(json.dumps(base))
        visible_prediction["frames"][0]["provenance"]["prediction_visible_during_annotation"] = True
        with self.assertRaisesRegex(BenchmarkInputError, "prediction_visible"):
            validate_annotations(
                visible_prediction,
                dataset=self.dataset,
                coordinate_system=self.coordinate_system,
                anchor_frame_indexes={0, 2},
            )

        overlap = json.loads(json.dumps(base))
        overlap["frames"][0]["frame_index"] = 2
        overlap["frames"][0]["frame_time_seconds"] = 2.0
        with self.assertRaisesRegex(BenchmarkInputError, "also a pipeline anchor"):
            validate_annotations(
                overlap,
                dataset=self.dataset,
                coordinate_system=self.coordinate_system,
                anchor_frame_indexes={0, 2},
            )

    def test_manual_calibration_document_is_adapted_without_homography(self):
        source = {
            "schema_version": 2,
            "calibrations": [
                {
                    "frame_index": 1,
                    "frame_time_seconds": 1.0,
                    "landmarks_used": [_corner_records()[0]],
                    "selected_x_lines": ["goal_line_a"],
                    "selected_y_lines": ["touchline_a"],
                    "homography": {"pixel_to_pitch": [[1]], "pitch_to_pixel": [[1]]},
                    "rms_reprojection_error": 0.4,
                }
            ],
        }

        adapted, source_format = normalise_annotation_document(source, expected_clip_id="clip")

        self.assertEqual(source_format, "calibration_set_adapter")
        self.assertEqual(adapted["clip_id"], "clip")
        self.assertEqual(adapted["frames"][0]["intersections"], [_corner_records()[0]])
        self.assertNotIn("homography", adapted["frames"][0])
        self.assertNotIn("rms_reprojection_error", adapted["frames"][0])
        self.assertEqual(adapted["frames"][0]["provenance"]["mode"], "manual")

    @patch("videoanalyst.benchmark.propagate_calibration_via_optical_flow")
    def test_prediction_emits_explicit_failure_for_unreached_native_frame(self, propagate):
        # Returning only the two manual anchors plus a diagnostic simulates an RMS
        # rejection at frame 1 without inventing a generic optical-flow failure.
        def rejected_frame(sparse, *_args, **_kwargs):
            sparse["propagation_failures"] = [
                {
                    "frame_index": 1,
                    "frame_time_seconds": 1.0,
                    "source_anchor_frame_index": 0,
                    "source_anchor_time_seconds": 0.0,
                    "source_frame_index": 0,
                    "source_frame_time_seconds": 0.0,
                    "stop_reason": "rms_threshold_exceeded",
                    "tracked_landmarks": 4,
                    "terminal": False,
                    "internal_fit_rms_metres": 1.25,
                    "rms_error_threshold_metres": 1.0,
                }
            ]
            sparse["propagation_diagnostics"] = [
                {
                    "frame_index": 1,
                    "frame_time_seconds": 1.0,
                    "landmarks": [
                        {
                            "name": "goal_line_a_x_touchline_a",
                            "track_status": "active",
                            "forward_backward_error_px": 0.2,
                            "interframe_motion_residual_px": 4.0,
                            "x_line_residual_px": None,
                            "y_line_residual_px": None,
                            "order_valid": True,
                            "symmetric_pixel_reprojection_error_px": 4.1,
                            "ransac_inlier": False,
                        }
                    ],
                }
            ]
            return sparse

        propagate.side_effect = rejected_frame
        segment_anchors = [
            {"frame_index": 0, "frame_time_seconds": 0.0, "landmarks": _corner_records()},
            {"frame_index": 2, "frame_time_seconds": 2.0, "landmarks": _corner_records(2.0)},
        ]
        full_data = {
            "coordinate_system": self.coordinate_system,
            "video_metadata": {"fps": 1.0},
        }

        result = produce_predictions(
            benchmark_id="clip.pipeline",
            pipeline_id="pipeline",
            full_anchor_data=full_data,
            segment_anchors=segment_anchors,
            dataset=self.dataset,
            prediction_config={
                "frame_stride": 1,
                "forward_backward_error_threshold_px": 2.0,
                "minimum_tracked_landmarks": 4,
                "maximum_internal_rms_metres": 1.0,
                "suspect_to_dormant_frames": 4,
            },
        )

        self.assertEqual([frame["frame_index"] for frame in result["frames"]], [0, 1, 2])
        failed = result["frames"][1]
        self.assertEqual(failed["provenance"]["mode"], "prediction_failed")
        self.assertEqual(failed["provenance"]["stop_reason"], "rms_threshold_exceeded")
        self.assertEqual(failed["provenance"]["tracked_landmarks"], 4)
        self.assertEqual(failed["provenance"]["source_frame_index"], 0)
        self.assertEqual(failed["quality"]["internal_fit_rms_metres"], 1.25)
        self.assertEqual(failed["intersections"], [])
        self.assertEqual(failed["diagnostics"]["landmarks"][0]["ransac_inlier"], False)
        self.assertEqual(propagate.call_args.kwargs["suspect_to_dormant_frames"], 4)

    @patch("videoanalyst.benchmark.propagate_calibration_via_optical_flow")
    def test_prediction_rejects_invalid_suspect_to_dormant_threshold(self, propagate):
        segment_anchors = [
            {"frame_index": 0, "frame_time_seconds": 0.0, "landmarks": _corner_records()},
            {"frame_index": 2, "frame_time_seconds": 2.0, "landmarks": _corner_records(2.0)},
        ]
        full_data = {
            "coordinate_system": self.coordinate_system,
            "video_metadata": {"fps": 1.0},
        }

        with self.assertRaisesRegex(BenchmarkInputError, "outside valid ranges"):
            produce_predictions(
                benchmark_id="clip.pipeline",
                pipeline_id="pipeline",
                full_anchor_data=full_data,
                segment_anchors=segment_anchors,
                dataset=self.dataset,
                prediction_config={
                    "frame_stride": 1,
                    "suspect_to_dormant_frames": 0,
                },
            )

        propagate.assert_not_called()

    @patch("videoanalyst.benchmark.propagate_calibration_via_optical_flow")
    def test_prediction_preserves_backward_selection_provenance(self, propagate):
        def backward_selected(sparse, *_args, **_kwargs):
            propagated = json.loads(json.dumps(sparse["calibrations"][0]))
            propagated["frame_index"] = 1
            propagated["frame_time_seconds"] = 1.0
            propagated["start_time_seconds"] = 0.5
            propagated["end_time_seconds"] = 1.5
            sparse["calibrations"].append(propagated)
            sparse["propagation_diagnostics"] = [
                {
                    "frame_index": 1,
                    "frame_time_seconds": 1.0,
                    "source_frame_index": 2,
                    "source_anchor_frame_index": 2,
                    "direction": "backward",
                    "landmarks": [],
                    "bidirectional_selection": {
                        "status": "agreed_selected",
                        "selected_direction": "backward",
                        "agreement": {
                            "status": "agreed",
                            "median_pixel_error": 1.0,
                            "p95_pixel_error": 2.0,
                        },
                    },
                }
            ]
            return sparse

        propagate.side_effect = backward_selected
        segment_anchors = [
            {"frame_index": 0, "frame_time_seconds": 0.0, "landmarks": _corner_records()},
            {"frame_index": 2, "frame_time_seconds": 2.0, "landmarks": _corner_records(2.0)},
        ]
        result = produce_predictions(
            benchmark_id="clip.pipeline",
            pipeline_id="pipeline",
            full_anchor_data={
                "coordinate_system": self.coordinate_system,
                "video_metadata": {"fps": 1.0},
            },
            segment_anchors=segment_anchors,
            dataset=self.dataset,
            prediction_config={"frame_stride": 1},
        )

        propagated = result["frames"][1]
        self.assertEqual(propagated["provenance"]["propagation_direction"], "backward")
        self.assertEqual(propagated["provenance"]["source_frame_index"], 2)
        self.assertEqual(propagated["provenance"]["source_anchor_frame_index"], 2)
        self.assertEqual(propagated["provenance"]["source_anchor_time_seconds"], 2.0)
        self.assertEqual(propagated["provenance"]["source_delta_seconds"], -1.0)
        self.assertEqual(
            propagated["provenance"]["bidirectional_selection"]["status"],
            "agreed_selected",
        )


class BenchmarkCliTests(unittest.TestCase):
    def _run_main(self, configured_result=None, configured_error=None):
        stdout = io.StringIO()
        with patch("videoanalyst.benchmark.run_benchmark") as run:
            if configured_error is not None:
                run.side_effect = configured_error
            else:
                run.return_value = configured_result
            with redirect_stdout(stdout):
                code = main(["run", "--config", "benchmark.json"])
        return code, json.loads(stdout.getvalue())

    def test_cli_returns_success_and_benchmark_failure_codes(self):
        code, payload = self._run_main(
            (EXIT_SUCCESS, {"status": "passed", "exit_code": EXIT_SUCCESS, "failures": []})
        )
        self.assertEqual(code, EXIT_SUCCESS)
        self.assertEqual(payload["status"], "passed")

        code, payload = self._run_main(
            (
                EXIT_BENCHMARK_FAILED,
                {"status": "benchmark_failed", "exit_code": EXIT_BENCHMARK_FAILED, "failures": []},
            )
        )
        self.assertEqual(code, EXIT_BENCHMARK_FAILED)
        self.assertEqual(payload["status"], "benchmark_failed")

    def test_cli_classifies_input_and_runtime_failures(self):
        code, payload = self._run_main(
            configured_error=BenchmarkInputError("BAD_INPUT", "bad input")
        )
        self.assertEqual(code, EXIT_INVALID_INPUT)
        self.assertEqual(payload["failures"][0]["code"], "BAD_INPUT")
        self.assertFalse(payload["failures"][0]["repairable"])

        code, payload = self._run_main(configured_error=RuntimeError("opencv failed"))
        self.assertEqual(code, EXIT_RUNTIME_FAILURE)
        self.assertEqual(payload["status"], "runtime_failure")
        self.assertTrue(payload["failures"][0]["repairable"])


if __name__ == "__main__":
    unittest.main()
