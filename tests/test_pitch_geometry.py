import unittest

from videoanalyst.pitch_geometry import (
    LINE_CATALOG,
    POINT_LANDMARKS,
    available_point_landmark_names,
    explicit_intersection_points,
    explicit_landmark_points,
    intersection_points,
)


class PitchGeometryTests(unittest.TestCase):
    def test_known_intersection_coordinates(self):
        points = intersection_points(["halfway"], ["fifteen_m_touch_a"])

        self.assertEqual(len(points), 1)
        self.assertEqual(points[0].name, "halfway_x_fifteen_m_touch_a")
        self.assertEqual(points[0].pitch_x, 50.0)
        self.assertEqual(points[0].pitch_y, 15.0)

    def test_arbitrary_subsets_preserve_pairwise_order(self):
        points = intersection_points(["twenty_two_a", "ten_m_b"], ["five_m_touch_a", "touchline_b"])

        self.assertEqual(
            [(point.name, point.pitch_x, point.pitch_y) for point in points],
            [
                ("twenty_two_a_x_five_m_touch_a", 22.0, 5.0),
                ("twenty_two_a_x_touchline_b", 22.0, 70.0),
                ("ten_m_b_x_five_m_touch_a", 60.0, 5.0),
                ("ten_m_b_x_touchline_b", 60.0, 70.0),
            ],
        )

    def test_unknown_line_names_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, "unknown x-line"):
            intersection_points(["forty_two"], ["touchline_a"])

    def test_dead_ball_lines_require_explicit_in_goal_depths(self):
        with self.assertRaisesRegex(ValueError, "dead_ball_line_a requires in_goal_depth_a_m"):
            intersection_points(["dead_ball_line_a"], ["touchline_a"])

    def test_dead_ball_line_coordinates_use_supplied_in_goal_depths(self):
        points = intersection_points(
            ["dead_ball_line_a", "dead_ball_line_b"],
            ["touchline_a"],
            in_goal_depth_a_m=8.0,
            in_goal_depth_b_m=12.0,
        )

        self.assertEqual(
            [(point.name, point.pitch_x, point.pitch_y) for point in points],
            [
                ("dead_ball_line_a_x_touchline_a", -8.0, 0.0),
                ("dead_ball_line_b_x_touchline_a", 112.0, 0.0),
            ],
        )

    def test_catalog_line_names_do_not_contain_intersection_separator(self):
        self.assertFalse([name for name in LINE_CATALOG if "_x_" in name])

    def test_explicit_intersection_points_match_pairwise_intersections(self):
        explicit = explicit_intersection_points(["halfway_x_touchline_b"])
        pairwise = intersection_points(["halfway"], ["touchline_b"])

        self.assertEqual(explicit, pairwise)

    def test_explicit_intersection_points_reject_unknown_x_line(self):
        with self.assertRaisesRegex(ValueError, "unknown x-line.*forty_two_x_touchline_a"):
            explicit_intersection_points(["forty_two_x_touchline_a"])

    def test_explicit_intersection_points_reject_unknown_y_line(self):
        with self.assertRaisesRegex(ValueError, "unknown y-line.*halfway_x_far_touchline"):
            explicit_intersection_points(["halfway_x_far_touchline"])

    def test_explicit_intersection_points_reject_malformed_name(self):
        with self.assertRaisesRegex(ValueError, "malformed.*halfway-touchline_a"):
            explicit_intersection_points(["halfway-touchline_a"])

    def test_goalpost_base_landmarks_use_ground_plane_coordinates(self):
        self.assertEqual(
            available_point_landmark_names(),
            (
                "goal_post_a",
                "goal_post_b",
                "goal_post_c",
                "goal_post_d",
            ),
        )
        self.assertEqual(
            [
                (point.pitch_x, point.pitch_y)
                for point in POINT_LANDMARKS.values()
            ],
            [(0.0, 32.2), (0.0, 37.8), (100.0, 32.2), (100.0, 37.8)],
        )

    def test_explicit_landmark_points_accepts_intersections_and_goalposts(self):
        points = explicit_landmark_points(
            ["halfway_x_touchline_a", "goal_post_d"]
        )

        self.assertEqual(
            [(point.name, point.pitch_x, point.pitch_y) for point in points],
            [
                ("halfway_x_touchline_a", 50.0, 0.0),
                ("goal_post_d", 100.0, 37.8),
            ],
        )


if __name__ == "__main__":
    unittest.main()
