import unittest

import numpy as np

from videoanalyst.player_linking import contact_episodes, segments, one_link_per_segment, pair_cost, propose_links


def obs(frame, tid, x, y, state="contact", seg=None, team=0):
    px = 100 + x * 10
    return {"frame_index": frame, "track_id": tid, "bbox_xyxy": [px, 100, px + 40, 200], "x_m": x, "y_m": y, "identity_state": state, "segment_id": seg,
            "team": team, "role_hint": "pitch_participant"}


class EpisodeTests(unittest.TestCase):
    def test_far_apart_groups_are_separate_episodes_even_if_a_track_is_in_both(self):
        rows = [obs(0, 1, 10, 10), obs(1, 2, 10.5, 10), obs(20, 1, 60, 30), obs(21, 3, 60.5, 30)]
        self.assertEqual(len(contact_episodes(rows)), 2)

    def test_nearby_contact_in_consecutive_samples_is_one_episode(self):
        rows = [obs(0, 1, 10, 10), obs(1, 2, 10.4, 10), obs(2, 3, 10.8, 10)]
        self.assertEqual(len(contact_episodes(rows)), 1)


class MetreChainTests(unittest.TestCase):
    def test_big_near_box_does_not_chain_a_far_player(self):
        near = obs(0, 1, 10, 10); near["bbox_xyxy"] = [100, 100, 400, 700]       # huge box in pixels
        far = obs(0, 2, 50, 30); far["bbox_xyxy"] = [350, 300, 380, 360]        # inside it in pixels, 40 m away on the pitch
        self.assertEqual(len(contact_episodes([near, far])), 2)


class RefereeSegmentTests(unittest.TestCase):
    def test_yellow_segment_is_never_a_linkable_player_segment(self):
        rows = [dict(obs(i, 1, 10, 10, "tracked", "1.0"), yellow_share=0.2) for i in range(4)] + [dict(obs(i, 2, 20, 10, "tracked", "2.0"), yellow_share=0.0) for i in range(4)]
        self.assertEqual(sorted(segments(rows)), ["2.0"])


class LinkTests(unittest.TestCase):
    def seg(self, first, last, pos_first, pos_last, team):
        return {"first": first, "last": last, "first_pos": pos_first, "last_pos": pos_last, "team": team, "track_id": 0, "n": 5}

    def test_team_mismatch_and_impossible_speed_are_not_allowed(self):
        a = {**self.seg(0, 10, (0, 0), (10, 10), 0), "sid": "a"}
        self.assertIsNone(pair_cost(a, {**self.seg(14, 20, (11, 10), (12, 10), 1), "sid": "b"}, {"a": np.array([1., 0]), "b": np.array([1., 0])}))
        self.assertIsNone(pair_cost(a, {**self.seg(12, 20, (60, 10), (62, 10), 0), "sid": "b"}, {"a": np.array([1., 0]), "b": np.array([1., 0])}))
        self.assertIsNotNone(pair_cost(a, {**self.seg(14, 20, (11, 10), (12, 10), 0), "sid": "b"}, {"a": np.array([1., 0]), "b": np.array([1., 0])}))

    def test_ambiguous_match_is_left_unlinked(self):
        episode = {"id": 0, "frames": [11, 13], "centre_m": [10.0, 10.0], "radius_m": 1.0}
        segs = {"a": self.seg(0, 10, (0, 0), (10, 10), 0), "x": self.seg(14, 20, (10, 10), (12, 10), 0), "y": self.seg(14, 20, (10, 11), (12, 10), 0)}
        same = {k: np.array([1., 0.]) for k in segs}
        self.assertEqual(propose_links(episode, segs, same)["links"], [])                      # x and y look identical: no clear winner
        distinct = {"a": np.array([1., 0.]), "x": np.array([1., 0.]), "y": np.array([0., 1.])}
        links = propose_links(episode, segs, distinct)["links"]
        self.assertEqual([(l["from"], l["to"]) for l in links], [("a", "x")])

    def test_each_segment_is_in_one_link_only(self):
        links = [{"from": "a", "to": "b", "cost": 0.2}, {"from": "a", "to": "c", "cost": 0.1}, {"from": "d", "to": "c", "cost": 0.3}]
        self.assertEqual([(l["from"], l["to"]) for l in one_link_per_segment(links)], [("a", "c")])


if __name__ == "__main__":
    unittest.main()
