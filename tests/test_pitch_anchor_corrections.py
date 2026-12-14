"""Regression checks for explicitly reviewed landmark-side corrections."""
import json
from pathlib import Path
import unittest

from videoanalyst.auto_calibration import validate_corpus
from videoanalyst.pitch_collection import intersection_catalog


ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "benchmark/anchors/20250412-miami-sharks-v-houston-sabercats-cam1-wide.manual-anchors.json"


class AnchorCorrectionTests(unittest.TestCase):
    def test_side_labels_coordinates_pixels_and_split_membership(self):
        corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
        validate_corpus(corpus)
        catalog = intersection_catalog(corpus)
        splits = json.loads((ROOT / "benchmark/configs/pitch-detector-training.json").read_text(encoding="utf-8"))["splits"]
        cases = (
            (63810, "five_m_a_x_touchline_a", "five_m_b_x_touchline_a", "test",
             {"x": 1760.5390009097541, "y": 436.06800680278116}),
            (71700, "dead_ball_line_a_x_touchline_a", "dead_ball_line_b_x_touchline_a", "train",
             {"x": 1766.1466897374912, "y": 311.7419717046948}),
        )
        for index, old, new, split, pixel in cases:
            with self.subTest(frame_index=index):
                anchor = next(a for a in corpus["anchors"] if a["frame_index"] == index)
                points = {p["name"]: p for p in anchor["intersections"]}
                self.assertEqual(len(points), len(anchor["intersections"]))
                self.assertNotIn(old, points)
                point = points[new]
                for field in ("name", "pitch", "x_line", "y_line"):
                    self.assertEqual(point[field], catalog[new][field])
                self.assertEqual(point["pixel"], pixel)
                self.assertTrue(point["training_labels"]["manually_clicked"])
                self.assertFalse(point["training_labels"]["player_obstructed"])
                self.assertFalse(anchor["stored_homography_refit_after_review"])
                self.assertIn(index, splits[split])
                self.assertEqual(sum(index in indexes for indexes in splits.values()), 1)


if __name__ == "__main__":
    unittest.main()
