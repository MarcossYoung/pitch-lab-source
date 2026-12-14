import unittest

import numpy as np

from videoanalyst.teams import REFEREE, TEAM_A, TEAM_B, cluster_team_colors, jersey_color_bgr, summarize_assignments


class TeamClusteringTests(unittest.TestCase):
    def test_clusters_two_large_teams_and_small_outlier_group(self):
        features = {}
        for idx in range(10):
            features[idx] = ((35.0 + idx % 3, 40.0, 220.0), 5)
        for idx in range(10, 20):
            features[idx] = ((220.0, 75.0 + idx % 3, 35.0), 5)
        features[99] = ((20.0, 225.0, 230.0), 5)

        assignments = cluster_team_colors(features)
        summary = summarize_assignments(assignments)

        self.assertEqual(summary[REFEREE], 1)
        self.assertEqual(summary[TEAM_A] + summary[TEAM_B], 20)

    def test_single_track_is_unknown(self):
        assignments = cluster_team_colors({7: ((10.0, 20.0, 30.0), 3)})

        self.assertEqual(assignments[7].team, "unknown")
        self.assertIsNone(assignments[7].cluster_id)

    def test_low_motion_dark_tracks_do_not_define_a_team_cluster(self):
        features = {}
        for idx in range(10):
            features[idx] = ((205.0 + idx % 3, 165.0, 85.0), 12, 180.0)
        for idx in range(10, 20):
            features[idx] = ((45.0, 35.0 + idx % 3, 130.0), 12, 160.0)
        for idx in range(20, 32):
            features[idx] = ((45.0, 45.0, 45.0 + idx % 2), 12, 2.0)

        assignments = cluster_team_colors(features)
        summary = summarize_assignments(assignments)

        self.assertEqual(summary[TEAM_A] + summary[TEAM_B], 20)
        self.assertEqual(summary[REFEREE], 12)

    def test_high_motion_dark_tracks_are_routed_to_referee_not_split_across_teams(self):
        # Regression test for a real clip finding: near-black clothing (referee/staff)
        # carries almost no hue signal, so if it's allowed into the jersey k-means it
        # gets split across both team clusters by brightness noise rather than being
        # recognized as "not a jersey color at all" - even when it has plenty of
        # motion/observations and would otherwise pass the existing candidate filter.
        features = {}
        for idx in range(10):
            features[idx] = ((90.0 + idx % 3, 150.0, 200.0), 12, 300.0)
        for idx in range(10, 20):
            features[idx] = ((200.0, 150.0, 90.0 + idx % 3), 12, 300.0)
        for idx in range(20, 30):
            features[idx] = ((30.0, 32.0 + idx % 3, 31.0), 12, 300.0)

        assignments = cluster_team_colors(features)
        summary = summarize_assignments(assignments)

        self.assertEqual(summary[TEAM_A] + summary[TEAM_B], 20)
        self.assertEqual(summary[REFEREE], 10)
        for idx in range(20, 30):
            self.assertEqual(assignments[idx].team, REFEREE)

    def test_hooped_jersey_crop_uses_saturated_band_not_blended_median(self):
        frame = np.full((120, 80, 3), (60, 140, 60), dtype=np.uint8)
        frame[20:32, 16:64] = (235, 235, 235)
        frame[32:44, 16:64] = (45, 35, 130)
        frame[44:56, 16:64] = (235, 235, 235)
        frame[56:68, 16:64] = (45, 35, 130)

        color = jersey_color_bgr(frame, (10, 10, 70, 100))

        self.assertIsNotNone(color)
        assert color is not None
        self.assertGreater(color[2], 100.0)
        self.assertLess(color[0], 90.0)


if __name__ == "__main__":
    unittest.main()
