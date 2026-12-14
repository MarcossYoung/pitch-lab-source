import unittest

from videoanalyst.track_review import choose_window, pick_crop_rows, score_review


def r(t, tid, x, y=100, w=40, h=100):
    return {"t": t, "id": tid, "bbox": [x, y, x + w, y + h], "frame": int(t * 30), "cls": 0, "conf": .9}


class TrackReviewTests(unittest.TestCase):
    def rows(self):
        out = []
        for k in range(30):                       # 15 s clip at 2 obs/s
            t = k * .5
            for tid in range(12):                 # 12 long, well separated players
                out.append(r(t, tid, 100 + tid * 150))
            if 5 <= t < 10:                       # a pile-up between 5 s and 10 s: extra boxes sitting on players
                for tid in range(12):
                    out.append(r(t, 100 + tid, 100 + tid * 150 + 5))
        return out

    def test_window_avoids_the_pile_up(self):
        start, scores = choose_window(self.rows(), length_s=4.0, clip_len_s=14.5)
        self.assertTrue(start + 4.0 <= 5.0 + 1e-6 or start >= 10.0 - 1e-6, start)
        self.assertTrue(all(s["long_tracks"] >= 0 for s in scores))

    def test_window_requires_enough_long_tracks(self):
        rows = [r(k * .5, 1, 100) for k in range(30)]
        with self.assertRaises(ValueError):
            choose_window(rows, length_s=4.0, clip_len_s=14.5)

    def test_crop_rows_are_spread_and_capped(self):
        track = [r(k * .2, 1, 100) for k in range(60)]     # 12 s track
        picks = pick_crop_rows(track)
        self.assertEqual(len(picks), 8)
        self.assertEqual((picks[0]["t"], picks[-1]["t"]), (0.0, track[-1]["t"]))

    def test_short_track_still_gets_three_crops(self):
        picks = pick_crop_rows([r(k * .2, 1, 100) for k in range(8)])
        self.assertGreaterEqual(len(picks), 3)

    def test_scoring_arithmetic(self):
        review = {"kind": "track_identity_review", "tracks_expected": 5, "links_expected": 3,
                  "tracks": {"1": {"verdict": "same"}, "2": {"verdict": "same"}, "3": {"verdict": "same"}, "4": {"verdict": "different"}, "5": {"verdict": "unusable"}},
                  "links": {"1-2": {"verdict": "same"}, "3-4": {"verdict": "same"}, "5-6": {"verdict": "different"}}}
        s = score_review(review)
        self.assertEqual((s["same"], s["different"], s["unusable"]), (3, 1, 1))
        self.assertAlmostEqual(s["swap_rate"], .25)
        self.assertAlmostEqual(s["link_precision"], 2 / 3)
        self.assertTrue(s["complete"])

    def test_incomplete_review_is_reported(self):
        review = {"kind": "track_identity_review", "tracks_expected": 4, "links_expected": 0, "tracks": {"1": {"verdict": "same"}}, "links": {}}
        self.assertFalse(score_review(review)["complete"])

    def test_wrong_file_is_rejected(self):
        with self.assertRaises(ValueError):
            score_review({"kind": "something_else"})


if __name__ == "__main__":
    unittest.main()
