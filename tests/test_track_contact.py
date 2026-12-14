import unittest

from videoanalyst.track_contact import ContactParams, contact_flag, cut_identities, segment_summary


def obs(frame, tid, x, y=100, w=40, h=100):
    return {"frame_index": frame, "timestamp_seconds": 544 + frame * .2, "track_id": tid, "bbox_xyxy": [x, y, x + w, y + h], "class_id": 0, "confidence": .9}


class ContactTests(unittest.TestCase):
    def test_isolated_players_are_never_cut(self):
        rows = [obs(f, t, 100 + t * 200) for f in range(10) for t in range(3)]
        out = cut_identities(rows)
        self.assertTrue(all(r["identity_state"] == "tracked" for r in out))
        self.assertEqual(segment_summary(out)["segments"], 3)

    def test_covered_box_is_flagged(self):
        self.assertTrue(contact_flag([0, 0, 40, 100], [[10, 0, 50, 100]], ContactParams()))
        self.assertFalse(contact_flag([0, 0, 40, 100], [[38, 0, 78, 100]], ContactParams()))   # 5% overlap

    def test_swallowing_cue_is_off_by_default_and_works_when_on(self):
        big, small = [0, 0, 200, 100], [[20, 10, 60, 90]]
        self.assertTrue(contact_flag(small[0], [big], ContactParams()))        # the small box is covered by the big one
        self.assertFalse(contact_flag(big, small, ContactParams()))             # the big box only 16% covered: no flag by default
        self.assertTrue(contact_flag(big, small, ContactParams(swallow_inside=.6)))

    def test_track_is_cut_when_contact_starts_and_resumes_as_new_segment(self):
        rows = []
        for f in range(20):
            rows.append(obs(f, 1, 100))
            if 6 <= f < 12:                                    # another player piles onto track 1 from frame 6 to 11
                rows.append(obs(f, 2, 105))
            else:
                rows.append(obs(f, 2, 600))
        out = [r for r in cut_identities(rows) if r["track_id"] == 1]
        state = {r["frame_index"]: r["identity_state"] for r in out}
        self.assertEqual(state[3], "tracked")
        self.assertEqual(state[7], "contact")
        self.assertEqual(state[19], "tracked")
        seg = {r["segment_id"] for r in out if r["segment_id"]}
        self.assertEqual(seg, {"1.0", "1.1"})

    def test_single_frame_flicker_does_not_cut_with_enter_run_two(self):
        rows = [obs(f, 1, 100) for f in range(10)] + [obs(f, 2, 600) for f in range(10)]
        rows.append(obs(4, 3, 105))                             # one frame of overlap only
        out = [r for r in cut_identities(rows) if r["track_id"] == 1]
        self.assertTrue(all(r["identity_state"] == "tracked" for r in out))

    def test_contact_boxes_stay_in_the_output(self):
        rows = [obs(f, 1, 100) for f in range(8)] + [obs(f, 2, 105) for f in range(8)]
        out = cut_identities(rows)
        self.assertEqual(len(out), len(rows))
        self.assertTrue(all(r["segment_id"] is None for r in out if r["identity_state"] == "contact"))


if __name__ == "__main__":
    unittest.main()
