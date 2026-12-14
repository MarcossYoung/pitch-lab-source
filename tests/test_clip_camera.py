import unittest

import cv2
import numpy as np

from videoanalyst.clip_camera import compare_to_reference, normalise, pitch_grid, project, propagate, validate

SIZE = (1920, 1080)


def base_camera():
    pitch = np.float32([[0, 0], [100, 0], [100, 70], [0, 70]])
    pixel = np.float32([[500, 380], [1700, 380], [1900, 1000], [100, 1000]])
    return normalise(cv2.getPerspectiveTransform(pitch, pixel))


def pan(dx, scale=1.0):
    return np.array([[scale, 0, dx], [0, scale, 0], [0, 0, 1.0]])


def synthetic(n=21, drift=0.0, break_at=None):
    """Cameras P_i = pan_i @ P_0 and a chain whose links are exact (plus optional per-link drift in pixels)."""
    p0 = base_camera()
    cams = [normalise(pan(-8.0 * i, 1 + 0.002 * i) @ p0) for i in range(n)]
    links = []
    for i in range(n - 1):
        H = normalise(cams[i + 1] @ np.linalg.inv(cams[i]))
        H = normalise(pan(drift, 1.0) @ H)
        links.append({"H": H.tolist(), "inliers": 200, "matches": 220, "ok": i != break_at})
    return {"first_frame": 1000, "step": 3, "frames": [1000 + 3 * i for i in range(n)], "links": links}, cams


class PropagationTests(unittest.TestCase):
    def test_exact_chain_recovers_intermediate_cameras(self):
        chain, cams = synthetic()
        out = propagate(chain, {1000: cams[0], 1000 + 3 * 20: cams[20]}, SIZE)
        mid = out[1000 + 3 * 10]
        self.assertEqual(mid["status"], "propagated")
        err = compare_to_reference(mid["pitch_to_pixel"], cams[10], SIZE)
        self.assertLess(err["pixels"]["max"], 1e-3)
        self.assertLess(mid["disagreement"]["median_px"], 1e-3)
        self.assertLess(mid["disagreement"]["median_m"], 1e-3)

    def test_anchor_frames_are_returned_unchanged(self):
        chain, cams = synthetic()
        out = propagate(chain, {1000: cams[0], 1060: cams[20]}, SIZE)
        self.assertEqual(out[1000]["status"], "anchor")
        np.testing.assert_allclose(out[1060]["pitch_to_pixel"], cams[20], atol=1e-9)

    def test_drift_is_visible_as_disagreement_and_blending_beats_forward_only(self):
        chain, cams = synthetic(drift=0.4)
        anchors = {1000: cams[0], 1060: cams[20]}
        out = propagate(chain, anchors, SIZE)
        mid = out[1030]
        self.assertGreater(mid["disagreement"]["median_px"], 1.0)
        blended = compare_to_reference(mid["pitch_to_pixel"], cams[10], SIZE)["pixels"]["median"]
        forward_only = compare_to_reference(propagate({**chain, "frames": chain["frames"][:11], "links": chain["links"][:10]}, {1000: cams[0]}, SIZE)[1030]["pitch_to_pixel"], cams[10], SIZE)["pixels"]["median"]
        self.assertLess(blended, forward_only)

    def test_large_disagreement_is_rejected_not_used(self):
        chain, cams = synthetic(drift=3.0)
        out = propagate(chain, {1000: cams[0], 1060: cams[20]}, SIZE, median_gate=0.5, p95_gate=1.0)
        self.assertEqual(out[1030]["status"], "rejected_disagreement")
        self.assertIsNone(out[1030]["pitch_to_pixel"])

    def test_noisy_anchors_widen_the_gate_only_when_both_record_a_fit_error_and_are_flagged(self):
        chain, cams = synthetic(drift=3.0)
        strict = dict(median_gate=0.5, p95_gate=1.0)
        # with a tight fixed gate the middle frame is rejected (see the test above); recorded anchor noise widens it and flags the frame
        rejected = propagate(chain, {1000: cams[0], 1060: cams[20]}, SIZE, **strict)[1030]["status"]
        noisy = propagate(chain, {1000: cams[0], 1060: cams[20]}, SIZE, anchor_rms={1000: 5.0, 1060: 5.0}, **strict)[1030]
        one_sided = propagate(chain, {1000: cams[0], 1060: cams[20]}, SIZE, anchor_rms={1000: 5.0}, **strict)[1030]["status"]
        self.assertEqual(rejected, "rejected_disagreement")
        self.assertEqual(noisy["status"], "propagated_noisy_anchors")
        self.assertGreater(noisy["gate_scale"], 1.0)
        self.assertEqual(one_sided, "rejected_disagreement")

    def test_broken_link_leaves_one_direction_or_nothing_and_never_holds(self):
        chain, cams = synthetic(break_at=10)
        out = propagate(chain, {1000: cams[0], 1060: cams[20]}, SIZE)
        self.assertEqual(out[1000 + 3 * 5]["status"], "extrapolated_one_direction")
        self.assertEqual(out[1000 + 3 * 15]["status"], "extrapolated_one_direction")
        # with no anchor after the break and none before it, frames are unavailable
        out2 = propagate(chain, {1000 + 3 * 12: cams[12]}, SIZE)
        self.assertEqual(out2[1000 + 3 * 5]["status"], "unavailable")

    def test_validate_reports_left_out_anchors_and_holdouts(self):
        chain, cams = synthetic()
        anchors = {1000: cams[0], 1030: cams[10], 1060: cams[20]}
        report = validate(chain, anchors, {1015: cams[5]}, SIZE)
        kinds = {(r["frame"], r["kind"]) for r in report}
        self.assertEqual(kinds, {(1030, "left_out_anchor"), (1015, "independent_reference")})
        for r in report:
            self.assertLess(r["error_if_used"]["metres"]["max"], 1e-2)


class ReferenceComparisonTests(unittest.TestCase):
    def test_identical_cameras_have_zero_error(self):
        err = compare_to_reference(base_camera(), base_camera(), SIZE)
        self.assertAlmostEqual(err["pixels"]["max"], 0.0, places=6)
        self.assertAlmostEqual(err["metres"]["max"], 0.0, places=6)

    def test_a_pixel_shift_gives_a_metre_error(self):
        err = compare_to_reference(normalise(pan(10.0) @ base_camera()), base_camera(), SIZE)
        self.assertAlmostEqual(err["pixels"]["median"], 10.0, places=3)
        self.assertGreater(err["metres"]["median"], 0.1)

    def test_grid_covers_the_playing_area_and_in_goals(self):
        g = pitch_grid()
        self.assertEqual((g[:, 0].min(), g[:, 0].max(), g[:, 1].min(), g[:, 1].max()), (-5.0, 105.0, 0.0, 70.0))


if __name__ == "__main__":
    unittest.main()
