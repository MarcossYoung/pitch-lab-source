import unittest

import numpy as np

from videoanalyst.teams import TEAM_A
from videoanalyst.visualize import PITCH_MASK_DROPPED_COLOR_BGR, TEAM_DRAW_COLORS_BGR, render_overlay_frame


class VisualizeOverlayTests(unittest.TestCase):
    def test_non_kept_pitch_mask_status_uses_muted_box_style(self):
        frame = np.zeros((100, 120, 3), dtype=np.uint8)
        normal = {
            "track_id": 7,
            "bbox_xyxy": (20.0, 40.0, 60.0, 90.0),
            "team": TEAM_A,
        }
        dropped = {
            "track_id": 8,
            "bbox_xyxy": (70.0, 40.0, 110.0, 90.0),
            "team": TEAM_A,
            "pitch_mask_status": "dropped_off_pitch_position",
        }

        rendered = render_overlay_frame(frame, [normal, dropped])

        self.assertEqual(rendered.shape, frame.shape)
        self.assertEqual(tuple(int(value) for value in rendered[40, 20]), TEAM_DRAW_COLORS_BGR[TEAM_A])
        self.assertEqual(tuple(int(value) for value in rendered[40, 70]), PITCH_MASK_DROPPED_COLOR_BGR)
        self.assertNotEqual(tuple(int(value) for value in rendered[40, 70]), TEAM_DRAW_COLORS_BGR[TEAM_A])


if __name__ == "__main__":
    unittest.main()
