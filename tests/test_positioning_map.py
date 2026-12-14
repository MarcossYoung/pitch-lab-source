"""Manual R0 mapping keeps exclusions, raw coordinates and provenance explicit."""
import copy
import tempfile
import unittest
from pathlib import Path

from videoanalyst.camera_model import legacy_homography
from videoanalyst.positioning_map import build, project_players


def fixture():
    model = legacy_homography([[2, 0, 10], [0, 2, 20], [0, 0, 1]],
                             frame_index=30, timestamp_seconds=1., image_size=[1920, 1080])
    reference = {"fits": {"legacy_homography": {"model": model}}, "point_legend": [
        {"pixel": {"x": x, "y": y}, "included": True} for x, y in ((10, 20), (210, 20), (210, 160), (10, 160))]}
    player = {"observation_id": "f30-p1", "ground_pixel": {"x": 50., "y": 80.},
              "ground_status": "visible", "role": "player", "identity_id": None,
              "identity_status": "unknown", "team_id": "unknown"}
    return {"frame_status": "usable", "players": [player]}, reference, {
        "playing_area_length_m": 100, "playing_area_width_m": 70}


class PositioningMapTests(unittest.TestCase):
    def test_projection_and_unknown_identity_preserved(self):
        frame, ref, pitch = fixture()
        before = copy.deepcopy((frame, ref, pitch))
        row = project_players(frame, ref, pitch)[0]
        self.assertEqual(row["positions"]["legacy_homography"]["x_m"], 20)
        self.assertEqual(row["positions"]["legacy_homography"]["y_m"], 30)
        self.assertIsNone(row["identity_id"])
        self.assertFalse(row["outside_landmark_support"])
        self.assertEqual(row["positions"]["fixed_position"]["status"], "unavailable")
        self.assertEqual((frame, ref, pitch), before)

    def test_hidden_points_and_non_players_are_not_inferred(self):
        frame, ref, pitch = fixture()
        for key, value, reason in (("role", "referee", "non_player_role"),
                                   ("ground_status", "occluded", "ground_occluded"),
                                   ("ground_status", "ambiguous", "ground_ambiguous")):
            with self.subTest(value=value):
                changed = copy.deepcopy(frame)
                changed["players"][0][key] = value
                row = project_players(changed, ref, pitch)[0]
                self.assertEqual(row["positions"], {})
                self.assertEqual(row["not_mapped_reason"], reason)
        frame["frame_status"] = "unusable"
        self.assertEqual(project_players(frame, ref, pitch)[0]["not_mapped_reason"], "frame_not_usable")

    def test_off_pitch_is_not_clamped_and_support_excludes_obstructed(self):
        frame, ref, pitch = fixture()
        frame["players"][0]["ground_pixel"] = {"x": 310., "y": 180.}
        ref["point_legend"].append({"pixel": {"x": 500, "y": 500}, "included": False})
        row = project_players(frame, ref, pitch)[0]
        self.assertTrue(row["outside_landmark_support"])
        pos = row["positions"]["legacy_homography"]
        self.assertEqual(pos["x_m"], 150)
        self.assertEqual(pos["y_m"], 80)
        self.assertTrue(pos["outside_playing_area"])

    def test_invalid_projection_retains_observation(self):
        frame, ref, pitch = fixture()
        ref["fits"]["legacy_homography"]["model"] = {"mode": "free_camera"}
        rows = project_players(frame, ref, pitch)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["map_eligible"])
        self.assertEqual(rows[0]["positions"]["legacy_homography"]["status"], "invalid_projection")

    def test_existing_output_is_refused_before_any_write(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "fresh output"):
                build("missing", "missing", "missing", Path(temp))


if __name__ == "__main__":
    unittest.main()
