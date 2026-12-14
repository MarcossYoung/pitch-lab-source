import unittest

import cv2
import numpy as np

from videoanalyst.clip_camera import normalise, project
from videoanalyst.track_positions import classify_roles, native_frame, position_tracks, summarize

BOUNDS = (-6.0, 106.0, 0.0, 70.0)


def camera():
    pitch = np.float32([[0, 0], [100, 0], [100, 70], [0, 70]])
    pixel = np.float32([[500, 380], [1700, 380], [1900, 1000], [100, 1000]])
    return normalise(cv2.getPerspectiveTransform(pitch, pixel))


def row(frame_index, tid, x_m, y_m, cam, **extra):
    """An observation whose bottom-centre foot point projects exactly from the pitch point (x_m, y_m)."""
    px, py = project(cam, [[x_m, y_m]])[0]
    r = {"frame_index": frame_index, "timestamp_seconds": 544 + frame_index * 0.2, "track_id": tid, "bbox_xyxy": [px - 20, py - 100, px + 20, py], "class_id": 0}
    r.update(extra)
    return r


def cams_for(rows, status="propagated"):
    cam = camera()
    return {str(native_frame(r["timestamp_seconds"], 544, 16320, 30.0)): {"status": status, "pitch_to_pixel": cam.tolist()} for r in rows}


class PositionTests(unittest.TestCase):
    def test_foot_point_round_trips_to_the_pitch_point(self):
        cam = camera()
        rows = [row(0, 1, 40.0, 30.0, cam)]
        out = position_tracks(rows, cams_for(rows), BOUNDS, 544, 16320, 30.0)
        self.assertAlmostEqual(out[0]["x_m"], 40.0, places=4)
        self.assertAlmostEqual(out[0]["y_m"], 30.0, places=4)
        self.assertEqual(out[0]["pitch_state"], "inside")

    def test_boundary_states_use_the_margin(self):
        cam = camera()
        rows = [row(i, i, x, y, cam) for i, (x, y) in enumerate([(50, 1.0), (50, -1.0), (50, -4.0), (50, 35.0)])]
        states = [r["pitch_state"] for r in position_tracks(rows, cams_for(rows), BOUNDS, 544, 16320, 30.0, margin=2.0)]
        self.assertEqual(states, ["near_boundary", "near_boundary", "outside", "inside"])

    def test_unusable_camera_gives_no_position_and_is_not_held(self):
        cam = camera()
        rows = [row(0, 1, 40.0, 30.0, cam), row(1, 1, 41.0, 30.0, cam)]
        cams = cams_for(rows)
        cams[str(native_frame(rows[1]["timestamp_seconds"], 544, 16320, 30.0))] = {"status": "rejected_disagreement", "pitch_to_pixel": None}
        out = position_tracks(rows, cams, BOUNDS, 544, 16320, 30.0)
        self.assertEqual([r["position_status"] for r in out], ["projected", "unavailable"])
        self.assertIsNone(out[1]["x_m"])

    def test_missing_camera_frame_is_unavailable(self):
        cam = camera()
        out = position_tracks([row(0, 1, 40.0, 30.0, cam)], {}, BOUNDS, 544, 16320, 30.0)
        self.assertEqual(out[0]["position_status"], "unavailable")


class RoleTests(unittest.TestCase):
    def run_roles(self, rows):
        return classify_roles(position_tracks(rows, cams_for(rows), BOUNDS, 544, 16320, 30.0))

    def test_static_person_on_the_touchline_is_flagged(self):
        cam = camera()
        rows = [row(i, 7, 50.0 + 0.05 * (i % 3), -0.5, cam) for i in range(20)]
        self.assertTrue(all(r["role_hint"] == "touchline_person" for r in self.run_roles(rows)))

    def test_player_running_along_the_touchline_is_not_flagged(self):
        cam = camera()
        rows = [row(i, 8, 20.0 + 2.0 * i, -0.5, cam) for i in range(20)]          # 38 m of movement
        self.assertTrue(all(r["role_hint"] == "pitch_participant" for r in self.run_roles(rows)))

    def test_open_field_player_is_not_flagged_even_when_still(self):
        cam = camera()
        rows = [row(i, 9, 50.0, 35.0, cam) for i in range(20)]
        self.assertTrue(all(r["role_hint"] == "pitch_participant" for r in self.run_roles(rows)))

    def test_stray_referee_frames_do_not_make_a_referee_track(self):
        cam = camera()
        rows = [row(i, 20, 50.0, 35.0, cam) for i in range(20)]
        for r in rows[:3]:
            r["class_id"] = 1
        self.assertTrue(all(r["role_hint"] == "pitch_participant" for r in self.run_roles(rows)))

    def test_mostly_referee_track_is_a_referee_in_every_frame(self):
        cam = camera()
        rows = [row(i, 21, 50.0, 35.0, cam) for i in range(20)]
        for r in rows[:15]:
            r["class_id"] = 1
        self.assertTrue(all(r["role_hint"] == "referee" for r in self.run_roles(rows)))

    def test_short_track_is_not_flagged(self):
        cam = camera()
        rows = [row(i, 10, 50.0, -0.5, cam) for i in range(5)]
        self.assertTrue(all(r["role_hint"] == "pitch_participant" for r in self.run_roles(rows)))

    def test_contact_observations_are_marked_contact_group(self):
        cam = camera()
        rows = [row(i, 11, 50.0, 35.0, cam, identity_state="contact") for i in range(4)]
        self.assertTrue(all(r["role_hint"] == "contact_group" for r in self.run_roles(rows)))

    def test_summary_counts_roles(self):
        cam = camera()
        rows = [row(i, 7, 50.0, -0.5, cam) for i in range(12)] + [row(i, 9, 50.0, 35.0, cam) for i in range(12)]
        s = summarize(self.run_roles(rows))
        self.assertEqual(s["role_hint"], {"touchline_person": 12, "pitch_participant": 12})


if __name__ == "__main__":
    unittest.main()
