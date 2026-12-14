import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from videoanalyst import team_colour
from videoanalyst.team_colour import assign_track, cluster_tracks, fill_referee_gaps, kmeans, observation_teams, refine_roles, torso_pixels, track_histograms, yellow_share


def solid(bgr, size=(200, 100)):
    img = np.zeros((size[0], size[1], 3), np.uint8)
    img[:] = bgr
    return img


class TorsoTests(unittest.TestCase):
    def test_grass_patch_yields_no_pixels(self):
        self.assertIsNone(torso_pixels(solid((60, 160, 60)), [0, 0, 100, 200]))

    def test_kit_colour_patch_yields_pixels(self):
        px = torso_pixels(solid((240, 240, 240)), [0, 0, 100, 200])
        self.assertIsNotNone(px)
        self.assertGreater(px[:, 0].mean(), 200)          # white is light in Lab

    def test_tiny_box_is_skipped(self):
        self.assertIsNone(torso_pixels(solid((240, 240, 240)), [0, 0, 20, 30]))


class ClusterTests(unittest.TestCase):
    def test_kmeans_separates_two_blobs_and_orders_by_size(self):
        rng = np.random.default_rng(0)
        pts = np.vstack([rng.normal(0, .1, (30, 2)), rng.normal(5, .1, (10, 2))])
        _, labels = kmeans(pts, 2)
        self.assertEqual(set(labels[:30]), {0})
        self.assertEqual(set(labels[30:]), {1})

    def test_two_tone_kit_stays_one_team_and_small_odd_group_is_other(self):
        rng = np.random.default_rng(1)
        def h(v):
            v = np.asarray(v, float) + rng.uniform(0, .02, len(v))
            return v / v.sum()
        hists = {}
        for i in range(20): hists[i] = (h([.9, .0, .0, .1]), 5)        # team A, blue-heavy
        for i in range(20, 32): hists[i] = (h([.45, .0, .0, .55]), 5)   # team A, pink-heavy view of the same two-tone kit
        for i in range(32, 55): hists[i] = (h([.0, .9, .1, .0]), 5)     # team B
        for i in range(55, 58): hists[i] = (h([.0, .0, .95, .05]), 5)   # referee-like outlier
        out = cluster_tracks(hists, k=4)
        a = {out[i]["team"] for i in range(32)}
        b = {out[i]["team"] for i in range(32, 55)}
        self.assertEqual(len(a), 1)
        self.assertEqual(len(b), 1)
        self.assertNotEqual(a, b)
        self.assertTrue(all(out[i]["kind"] == "other" for i in range(55, 58)))

    def test_histograms_need_enough_observations(self):
        pal = np.array([[0., 0., 0.], [100., 0., 0.]])
        px = np.array([[0., 128., 128.]] * 40, np.float32)
        self.assertEqual(track_histograms({1: [px, px]}, pal), {})
        self.assertIn(1, track_histograms({1: [px, px, px]}, pal))


class YellowTests(unittest.TestCase):
    def test_yellow_shirt_is_detected_and_white_is_not(self):
        self.assertGreater(yellow_share(solid((0, 230, 240)), [0, 0, 100, 200]), 0.9)      # BGR fluorescent yellow
        self.assertEqual(yellow_share(solid((240, 240, 240)), [0, 0, 100, 200]), 0.0)
        self.assertIsNone(yellow_share(solid((0, 230, 240)), [0, 0, 20, 30]))


class RefineTests(unittest.TestCase):
    def test_referee_is_decided_per_observation_by_yellow(self):
        rows = [{"track_id": 1, "role_hint": "pitch_participant", "yellow_share": 0.4, "team_kind": "team"},
                {"track_id": 1, "role_hint": "referee", "yellow_share": 0.0, "team_kind": "team"},          # same track after an identity swap
                {"track_id": 2, "role_hint": "contact_group", "yellow_share": 0.5},
                {"track_id": 3, "role_hint": "touchline_person", "yellow_share": 0.5},
                {"track_id": 4, "role_hint": "pitch_participant", "yellow_share": None, "team_kind": "other"},
                {"track_id": 5, "role_hint": "pitch_participant", "yellow_share": 0.08, "class_name": "referee"},
                {"track_id": 6, "role_hint": "pitch_participant", "yellow_share": 0.08, "class_name": "player"}]
        for n, r in enumerate(rows):
            r.setdefault("frame_index", n)
        out = refine_roles(rows)
        self.assertEqual([r["role_hint"] for r in out], ["referee", "pitch_participant", "contact_group", "touchline_person", "pitch_participant", "referee", "pitch_participant"])
        self.assertTrue(out[4]["unknown_kit"])


class ObservationTeamTests(unittest.TestCase):
    def test_vote_follows_an_identity_swap_inside_a_track_and_fills_unjudged_observations(self):
        pal = np.array([[0., 0., 0.], [100., 0., 0.]])               # feature space: palette colour 0 = team 0 kit, 1 = team 1 kit
        px0 = np.array([[0., 128., 128.]] * 20, np.float32)           # L=0 -> nearest palette 0
        px1 = np.array([[200., 128., 128.]] * 20, np.float32)         # L=200*0.5=100 -> palette 1
        centroids = {0: np.array([1., 0.]), 1: np.array([0., 1.])}
        rows = [{"frame_index": i, "track_id": 1} for i in range(12)]
        by_obs = {(i, 1): (px0 if i < 6 else px1) for i in range(12) if i != 3}   # observation 3 has no judgement
        out = observation_teams(rows, by_obs, pal, centroids, {1: {"kind": "team", "team": 0}})
        self.assertEqual(out[0], 0)
        self.assertEqual(out[3], 0)
        self.assertEqual(out[11], 1)

    def test_other_kit_tracks_get_no_team(self):
        rows = [{"frame_index": 0, "track_id": 2}]
        self.assertEqual(observation_teams(rows, {}, np.zeros((1, 3)), {0: np.zeros(1)}, {2: {"kind": "other", "team": None}}), [None])


class RefereeGapTests(unittest.TestCase):
    def test_trace_of_yellow_next_to_referee_observations_is_filled_and_team_cleared(self):
        rows = [{"track_id": 1, "frame_index": i, "role_hint": "referee" if i in (0, 1, 5) else "pitch_participant", "yellow_share": 0.03 if i in (2, 4) else 0.0, "team": 0}
                for i in range(6)]
        out = fill_referee_gaps(rows)
        self.assertEqual([r["role_hint"] for r in out], ["referee", "referee", "referee", "pitch_participant", "referee", "referee"])
        self.assertTrue(all(r["team"] is None for r in out if r["role_hint"] == "referee"))


class TwoStepTests(unittest.TestCase):
    """Synthetic clip: 8 white-kit and 8 red-kit tracks with 100 px boxes, plus small (32 px) and tiny (22 px) boxes."""
    FRAMES = 6

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        rng = np.random.default_rng(0)
        white, red, yellow = (235, 235, 235), (40, 40, 200), (0, 230, 240)
        specs = [(t, white if t < 8 else red, 100) for t in range(16)]       # (track, kit, box height)
        specs += [(100, red, 32), (101, white, 32), (102, yellow, 32), (103, red, 22)]
        frames, rows = [], []
        for f in range(cls.FRAMES):
            image = np.zeros((520, 640, 3), np.uint8)
            image[:] = (60, 160, 60)
            for n, (t, kit, h) in enumerate(specs):
                x, y = 10 + 60 * (n % 8), 10 + 120 * (n // 8)
                shade = np.array(kit) + (t % 8) * np.array([-6, -3, -2])
                image[y:y + h, x:x + 40] = np.clip(shade + rng.integers(-8, 9, (h, 40, 3)), 0, 255)
                rows.append({"frame_index": f, "track_id": t, "bbox_xyxy": [x, y, x + 40, y + h], "role_hint": "pitch_participant"})
            # track 0 also has a small box in later frames: a clustered track with mixed sizes
            rows.append({"frame_index": f + cls.FRAMES, "track_id": 0, "bbox_xyxy": [10, 10, 50, 42], "role_hint": "pitch_participant"})
            frames.append(image)
        paths = []
        for i, image in enumerate(frames + frames):
            path = root / f"{i}.png"
            cv2.imwrite(str(path), image)
            paths.append({"path": str(path)})
        (root / "manifest.json").write_text(json.dumps({"frames": paths}), encoding="utf-8")
        (root / "in.json").write_text(json.dumps({"tracks": rows}), encoding="utf-8")
        cls.root = root
        cls.current = cls.run_cli("current")
        cls.at40 = cls.run_cli("at40", "--two-step-floor", "40")
        cls.at30 = cls.run_cli("at30", "--two-step-floor", "30")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def run_cli(cls, name, *extra):
        target = cls.root / f"{name}.json"
        argv = ["x", "--positions", str(cls.root / "in.json"), "--frames-manifest", str(cls.root / "manifest.json"), "--output", str(target), *extra]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            team_colour.main()
        return target.read_bytes()

    @staticmethod
    def rows(output, track):
        return [r for r in json.loads(output)["tracks"] if r["track_id"] == track]

    def test_floor_40_output_is_identical_to_current(self):
        self.assertEqual(self.at40, self.current)

    def test_small_only_tracks_are_assigned_to_the_existing_teams(self):
        red, white = self.rows(self.current, 8)[0]["team"], self.rows(self.current, 1)[0]["team"]
        self.assertNotEqual(red, white)
        for track, team in ((100, red), (101, white)):
            self.assertTrue(all(r["team"] is None for r in self.rows(self.current, track)))
            self.assertEqual({r["team"] for r in self.rows(self.at30, track)}, {team})

    def test_boxes_under_the_floor_stay_without_a_team(self):
        self.assertTrue(all(r["team"] is None and r["team_kind"] is None for r in self.rows(self.at30, 103)))

    def test_groups_large_boxes_and_referee_fields_do_not_change(self):
        before, after = json.loads(self.current), json.loads(self.at30)
        self.assertEqual(before["team_summary"], after["team_summary"])
        for a, b in zip(before["tracks"], after["tracks"]):
            self.assertEqual((a["role_hint"], a["yellow_share"]), (b["role_hint"], b["yellow_share"]))
            if a["bbox_xyxy"][3] - a["bbox_xyxy"][1] >= 40:
                self.assertEqual(a, b)
        self.assertTrue(all(r["yellow_share"] is None and r["role_hint"] == "pitch_participant" for r in self.rows(self.at30, 102)))

    def test_floor_above_the_cutoff_is_refused(self):
        with self.assertRaises(SystemExit):
            self.run_cli("bad", "--two-step-floor", "41")


class AssignTrackTests(unittest.TestCase):
    def test_assignment_reproduces_the_fit_for_a_copy_of_a_member_and_does_not_change_the_fit(self):
        rng = np.random.default_rng(2)
        hists = {}
        for i in range(30):
            v = np.array([.9, .0, .1] if i < 18 else [.0, .9, .1]) + rng.uniform(0, .05, 3)
            hists[i] = (v / v.sum(), 5)
        model = {}
        out = cluster_tracks(hists, k=4, model=model)
        self.assertEqual(out, cluster_tracks(hists, k=4))
        centres = model["centres"].copy()
        for i in (0, 25):
            self.assertEqual(assign_track(hists[i][0], model)["team"], out[i]["team"])
        np.testing.assert_array_equal(model["centres"], centres)


if __name__ == "__main__":
    unittest.main()
