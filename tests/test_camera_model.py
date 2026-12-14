import copy
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from videoanalyst.camera_model import (camera_frame, pitch_to_image, image_to_pitch,
                                      legacy_homography, advisory_projections, _project_h)
from videoanalyst.camera_calibration import fit_setup, fit_frame
from videoanalyst.camera_benchmark import validate_split, score, predict_target, run
from videoanalyst.pitch_collection import review_projections


def session(direction="up", k1=.08):
    return {"session_id": "synthetic", "video_id": "synthetic", "pitch_model_id": "rugby-100x70",
            "schema_version": 1, "status": "estimated", "mode": "fixed_position", "image_size": [1920, 1080],
            "world_z_direction": direction, "camera_position_m": [50., -30., 15.] if direction == "up" else [50., 100., -15.],
            "roll_rad": .01, "lens": {"model": "radial_k1", "k1": k1, "principal_point_px": [959.5, 539.5],
                                      "zoom_dependence": "constant_assumption_v1"}}


def synthetic_frames():
    setup = session(k1=.025)
    xy = np.array([[x, y] for x in (15., 35., 55., 75.) for y in (10., 30., 55.)])
    frames = []
    for index, (pan, tilt, focal) in enumerate(((1.5, .3, 1050.), (1.7, .22, 1400.), (1.35, .35, 1150.), (1.55, .28, 1200.))):
        model = camera_frame(setup, frame_index=index, timestamp_seconds=float(index), pan_rad=pan, tilt_rad=tilt,
                             focal_length_px=focal, provenance={"mode": "synthetic"})
        uv = pitch_to_image(model, xy)
        frames.append({"frame_index": index, "frame_time_seconds": float(index), "intersections": [
            {"name": f"p{i}", "pitch": {"x": float(p[0]), "y": float(p[1])},
             "pixel": {"x": float(q[0]), "y": float(q[1])},
             "training_labels": {"manually_clicked": True, "in_usable_frame": True, "player_obstructed": False}}
            for i, (p, q) in enumerate(zip(xy, uv))]})
    return setup, frames, xy


class CameraModelTests(unittest.TestCase):
    def test_dashboard_uses_distortion_and_does_not_fallback_from_bad_camera(self):
        model = camera_frame(session(), frame_index=10, timestamp_seconds=1., pan_rad=1.5, tilt_rad=.3,
                             focal_length_px=1500., provenance={})
        anchor = {"frame_index": 10, "camera_calibration": model,
                  "homography": {"pitch_to_pixel": np.eye(3).tolist()}}
        catalog = [{"name": "point", "pitch": {"x": 15., "y": 20.}}]
        output = review_projections(anchor, {"width": 1920, "height": 1080}, catalog)
        expected = pitch_to_image(model, [[15., 20.]])[0]
        np.testing.assert_allclose(list(output["points"]["point"].values()), expected)
        model["status"] = "rejected"
        self.assertIsNone(review_projections(anchor, {"width": 1920, "height": 1080}, catalog)["points"]["point"])
        model["frame_index"] = 11
        self.assertEqual(review_projections(anchor, {"width": 1920, "height": 1080}, catalog)["points"], {})

    def test_distorted_roundtrip_and_homography_space_both_axis_conventions(self):
        for direction, pan in (("up", np.pi/2), ("down", -np.pi/2)):
            s = session(direction)
            model = camera_frame(s, frame_index=10, timestamp_seconds=1., pan_rad=pan, tilt_rad=.3,
                                 focal_length_px=1500., provenance={})
            points = np.array([[10., 20.], [50., 35.], [85., 50.]])
            raw = pitch_to_image(model, points)
            np.testing.assert_allclose(image_to_pitch(model, raw), points, atol=1e-6)
            undistorted = _project_h(points, model["derived_homography"]["pitch_to_image"])
            self.assertGreater(np.max(np.abs(raw-undistorted)), 1.)
            self.assertEqual(model["derived_homography"]["image_space"], "undistorted_native_pixels")
            self.assertEqual(pitch_to_image(model, []).shape, (0, 2))

    def test_legacy_has_no_invented_camera_and_invalid_models_fail_closed(self):
        old = legacy_homography([[2., 0., 10.], [0., 3., 20.], [0., 0., 1.]],
                                frame_index=0, timestamp_seconds=0., image_size=[1920, 1080])
        self.assertNotIn("camera_position_m", old)
        np.testing.assert_allclose(image_to_pitch(old, pitch_to_image(old, [[1., 2.]])), [[1., 2.]])
        for change in ({"mode": "free_camera"}, {"status": "rejected"}, {"schema_version": 999}):
            model = camera_frame(session(), frame_index=1, timestamp_seconds=1., pan_rad=1.5, tilt_rad=.3,
                                 focal_length_px=1500., provenance={})
            model.update(change)
            with self.assertRaises(ValueError):
                pitch_to_image(model, [[50., 30.]])
        with self.assertRaises(ValueError):
            legacy_homography(np.zeros((3, 3)), frame_index=0, timestamp_seconds=0., image_size=[1920, 1080])
        with self.assertRaises(ValueError):
            image_to_pitch(old, [[float("nan"), 0.]])

    def test_homography_scale_invariance_and_horizon(self):
        H = np.array([[2., 0., 10.], [0., 3., 20.], [0., 0., 1.]])
        for scale in (1e-200, -1e-200, 1e200):
            np.testing.assert_allclose(_project_h([[1., 2.]], H*scale), [[12., 26.]])
        with self.assertRaisesRegex(ValueError, "horizon"):
            _project_h([[1., 2.]], [[1., 0., 0.], [0., 0., 1.], [0., 1., -2.]])

    def test_existing_run_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "fresh output"):
                run(Path(directory)/"missing-config.json", directory)

    def test_rejected_transfer_tries_other_setup_frames_without_target_truth(self):
        s, frames, _ = synthetic_frames()
        s["setup_frame_indices"] = [0, 1, 2]
        with patch("videoanalyst.camera_benchmark.estimate_image_transform",
                   return_value=(None, {"reason": "not_enough_matches"})) as transfer:
            output = predict_target(s, frames[:3], {0: None, 1: None, 2: None}, 3, 3., None, {})
        self.assertEqual(transfer.call_count, 3)
        self.assertEqual([a["source_frame_index"] for a in output["attempts"]], [2, 1, 0])
        self.assertEqual(output["models"], {})
        self.assertIsNone(output["evidence"])

    def test_behind_camera_and_distortion_fold_rejected(self):
        model = camera_frame(session(k1=-.4), frame_index=0, timestamp_seconds=0.,
                             pan_rad=np.pi/2, tilt_rad=.3, focal_length_px=1500., provenance={})
        with self.assertRaises(ValueError):
            pitch_to_image(model, [[50., -100.]])
        with self.assertRaises(ValueError):
            pitch_to_image(model, [[500., 30.]])
        catalog = [{"name": "invalid", "pitch": {"x": 500., "y": 30.}}]
        self.assertIsNone(advisory_projections(model, catalog)["invalid"])

    def test_setup_and_reserved_split_guards(self):
        for setup, scored, reserved in (([1, 2], [2, 3], []), ([1, 1], [3], []), ([1, 2], [3], [3])):
            with self.assertRaises(ValueError):
                validate_split(setup, scored, reserved)
        validate_split([1, 2], [3, 4], [5])

    def test_shared_fit_recovers_synthetic_camera_and_ptz_does_not_mutate_setup(self):
        try:
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("optional camera-calibration dependency not installed")
        truth, frames, xy = synthetic_frames()
        fitted = fit_setup(frames[:3], [1920, 1080], session_id="synthetic", video_id="v", pitch_model_id="p")
        np.testing.assert_allclose(fitted["camera_position_m"], truth["camera_position_m"], atol=1e-3)
        self.assertAlmostEqual(fitted["lens"]["k1"], truth["lens"]["k1"], places=4)
        before = copy.deepcopy(fitted)
        target = fit_frame(fitted, frames[3], source_frame_index=0, provenance={"mode": "synthetic"})
        self.assertEqual(fitted, before)
        self.assertEqual(target["camera_position_m"], fitted["camera_position_m"])
        self.assertEqual(target["lens"], fitted["lens"])
        self.assertEqual(target["diagnostics"]["parameter_count"], 3)
        np.testing.assert_allclose(image_to_pitch(target, pitch_to_image(target, xy)), xy, atol=1e-6)
        self.assertLess(target["diagnostics"]["rms_px"], .001)
        with self.assertRaisesRegex(ValueError, "Setup frames"):
            fit_frame(fitted, frames[0], source_frame_index=0, provenance={"mode": "synthetic"})
        with self.assertRaisesRegex(ValueError, "Target/setup"):
            predict_target(fitted, frames[:3], {}, 0, 0., None, {})

    def test_missing_models_count_as_coverage_loss(self):
        _, frames, _ = synthetic_frames()
        result = score([{"frame_index": 3, "models": {}}], {3: frames[3]})
        for metrics in result["all_eligible"].values():
            self.assertEqual(metrics["eligible_points"], 12)
            self.assertEqual(metrics["coverage"], 0)
            self.assertIsNone(metrics["median_metres"])


if __name__ == "__main__":
    unittest.main()
