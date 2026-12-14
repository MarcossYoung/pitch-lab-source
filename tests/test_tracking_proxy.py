import unittest

from videoanalyst.tracking_proxy import _Det, proxy_metrics, run_tracker

import numpy as np


def row(frame, t, tid, x, y=100, w=40, h=100):
    return {"frame": frame, "t": t, "id": tid, "bbox": [x, y, x + w, y + h], "conf": .9, "cls": 0}


class ProxyMetricTests(unittest.TestCase):
    def test_single_clean_track_has_no_flags(self):
        rows = [row(i, i * .2, 1, 100 + i * 2) for i in range(20)]
        m = proxy_metrics(rows)
        self.assertEqual((m["ids"], m["broken_link_starts"], m["implausible_jumps"], m["duplicate_track_frames"]), (1, 0, 0, 0))

    def test_split_track_is_flagged_as_broken_link(self):
        a = [row(i, i * .2, 1, 100 + i * 2) for i in range(10)]
        b = [row(i, i * .2, 2, 100 + i * 2) for i in range(12, 22)]   # same player, resumes 0.4 s later nearby
        m = proxy_metrics(a + b)
        self.assertEqual(m["ids"], 2)
        self.assertEqual(m["broken_link_starts"], 1)

    def test_far_start_is_not_a_broken_link(self):
        a = [row(i, i * .2, 1, 100) for i in range(10)]
        b = [row(i, i * .2, 2, 900) for i in range(12, 22)]           # appears 800 px away: a different player
        self.assertEqual(proxy_metrics(a + b)["broken_link_starts"], 0)

    def test_clip_start_births_are_not_counted(self):
        a = [row(i, i * .2, 1, 100) for i in range(5)]
        b = [row(i, i * .2, 2, 100) for i in range(0, 5)]
        self.assertEqual(proxy_metrics(a + b)["broken_link_starts"], 0)

    def test_jump_inside_a_track_is_flagged(self):
        rows = [row(0, 0., 1, 100), row(1, .2, 1, 110), row(2, .4, 1, 700)]   # 590 px in 0.2 s for a 100 px tall box
        self.assertEqual(proxy_metrics(rows)["implausible_jumps"], 1)

    def test_camera_pan_is_not_a_jump_when_compensated(self):
        # 4 players all shift 300 px between sampled frames (camera pan); raw check flags them, compensated check does not
        rows = []
        for tid in range(4):
            for i, f in enumerate((0, 1, 2)):
                rows.append(row(f, f * .2, tid + 1, 100 + tid * 150 + (300 if f >= 1 else 0) + (300 if f >= 2 else 0)))
        m = proxy_metrics(rows)
        self.assertGreater(m["implausible_jumps"], 0)
        self.assertEqual(m["implausible_jumps_cam_comp"], 0)

    def test_swap_remains_a_jump_after_compensation(self):
        rows = []
        for tid in range(4):
            for f in (0, 1, 2):
                x = 100 + tid * 150 + (0 if tid else (800 if f == 2 else 0))   # player 1 teleports at frame 2, others stay
                rows.append(row(f, f * .2, tid + 1, x))
        self.assertEqual(proxy_metrics(rows)["implausible_jumps_cam_comp"], 1)

    def test_duplicate_tracks_on_same_box_are_flagged(self):
        rows = [row(0, 0., 1, 100), row(0, 0., 2, 102), row(1, .2, 1, 100)]
        self.assertEqual(proxy_metrics(rows)["duplicate_track_frames"], 1)


class TrackerWrapperTests(unittest.TestCase):
    def cache(self, n=30):
        frames = [{"f": 1000 + i, "b": [[100 + 3 * i, 200, 140 + 3 * i, 300, .9, 0], [500, 220, 540, 320, .8, 1]]} for i in range(n)]
        return {"fps": 30.0, "first_frame": 1000, "last_frame": 1000 + n - 1, "frames": frames, "detector": {}}

    def test_bytetrack_follows_two_steady_objects(self):
        rows = run_tracker(self.cache(), "bytetrack", stride=1, min_det_conf=.1)
        self.assertEqual(len({r["id"] for r in rows}), 2)
        self.assertEqual({r["cls"] for r in rows}, {0, 1})

    def test_min_det_conf_drops_weak_detections(self):
        cache = self.cache()
        for f in cache["frames"]:
            f["b"][1][4] = .15
        rows = run_tracker(cache, "bytetrack", stride=1, min_det_conf=.25)
        self.assertEqual({r["cls"] for r in rows}, {0})

    def test_det_object_exposes_xyxy_for_motion_compensation(self):
        d = _Det(np.array([.9]), np.array([[100., 200., 40., 100.]]), np.array([0.]))
        np.testing.assert_allclose(d.xyxy, [[80., 150., 120., 250.]])
        self.assertEqual(len(d[np.array([True])].xyxy), 1)

    def test_det_object_supports_boolean_indexing(self):
        d = _Det(np.array([.9, .1]), np.zeros((2, 4)), np.array([0., 1.]))
        self.assertEqual(len(d[d.conf >= .25]), 1)


if __name__ == "__main__":
    unittest.main()
