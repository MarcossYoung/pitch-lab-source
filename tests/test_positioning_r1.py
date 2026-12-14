"""R1 joins must not use pitch error, invent hidden feet, or hide missed players."""
import copy
import tempfile
import unittest
from pathlib import Path

from videoanalyst.camera_model import legacy_homography
from videoanalyst.positioning_r1 import compare_frame, match_boxes, metrics, run, validate_cache


def fixture():
    model = legacy_homography([[2., 0, 0], [0, 2., 0], [0, 0, 1]],
                             frame_index=30, timestamp_seconds=1., image_size=[200, 200])
    p = {"observation_id": "p1", "bbox_xyxy": [10., 10., 30., 50.], "role": "player",
         "map_eligible": True, "ground_pixel": {"x": 20., "y": 48.},
         "positions": {"legacy_homography": {"status": "projected_provisional", "x_m": 10., "y_m": 24.}}}
    f = {"frame_index": 30, "timestamp_seconds": 1., "image_sha256": "image", "width": 200, "height": 200,
         "players": [p], "reference": {"fits": {"legacy_homography": {"model": model}}}}
    d = {"detection_id": "d1", "bbox_xyxy": [10., 10., 30., 50.], "confidence": .8,
         "frame_index": 30, "timestamp_seconds": 1., "class_id": 0}
    return f, d


class PositioningR1Tests(unittest.TestCase):
    def test_iou_match_one_to_one_and_unmatched_denominators(self):
        f, d = fixture()
        f["players"].append({**copy.deepcopy(f["players"][0]), "observation_id": "p2", "bbox_xyxy": [100, 100, 120, 150]})
        extra = {**d, "detection_id": "d2", "bbox_xyxy": [160, 160, 180, 190]}
        pairs, missed, unmatched = match_boxes(f["players"], [d, extra])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(missed, [1])
        self.assertEqual(unmatched, [1])
        result = compare_frame(f, [d, extra])
        self.assertEqual(result["r1_counts"]["unmatched_reviewed_players"], 1)
        self.assertEqual(result["r1_metrics"]["legacy_homography"]["matched_projection_coverage"], .5)

    def test_bottom_centre_same_projection_and_inputs_unchanged(self):
        f, d = fixture()
        before = copy.deepcopy((f, d))
        result = compare_frame(f, [d])
        r = result["players"][0]["r1"]
        self.assertEqual(r["ground_pixel"], {"x": 20., "y": 50.})
        self.assertAlmostEqual(r["disagreement_metres"]["legacy_homography"], 1.)
        self.assertEqual(r["ground_disagreement_px"], 2.)
        self.assertFalse(r["score_eligible"])
        self.assertEqual((f, d), before)

    def test_ambiguous_candidates_are_not_scored(self):
        f, d = fixture()
        result = compare_frame(f, [d, {**d, "detection_id": "d2"}])
        self.assertEqual(result["players"][0]["r1"]["association_status"], "ambiguous")
        self.assertEqual(result["r1_metrics"]["legacy_homography"]["count"], 0)
        self.assertEqual(result["r1_counts"]["ambiguous_player_matches"], 1)
        self.assertEqual(result["r1_counts"]["unmatched_detections_needing_review"], 1)

    def test_hidden_players_and_officials_matched_but_not_position_scored(self):
        for role, reason in (("player", "ground_occluded"), ("referee", "non_player_role")):
            f, d = fixture()
            f["players"][0].update(role=role, map_eligible=False, ground_pixel=None, positions={}, not_mapped_reason=reason)
            result = compare_frame(f, [d])
            self.assertEqual(result["players"][0]["r1"]["exclusion_reason"], reason)
            self.assertEqual(result["r1_metrics"]["legacy_homography"]["count"], 0)
            self.assertEqual(result["r1_counts"]["unmatched_detections_needing_review"], 0)

    def test_association_does_not_use_identity_team_or_pitch(self):
        f, d = fixture()
        expected = match_boxes(f["players"], [d])
        f["players"][0].update(identity_id="different", team_id="different", positions={"invented": [1e6, -1e6]})
        self.assertEqual(expected, match_boxes(f["players"], [d]))
        self.assertEqual(match_boxes([], [d]), ([], [], [0]))
        self.assertEqual(match_boxes(f["players"], []), ([], [0], []))

    def test_cache_rejects_frame_image_and_box_changes(self):
        f, d = fixture()
        baseline = {"frames": [f], "provenance": {"source_video_sha256": "source"}}
        cache = {"schema_version": 1, "manifest_sha256": "manifest", "source_video_sha256": "source",
                 "frames": [{"frame_index": 30, "timestamp_seconds": 1., "image_sha256": "image", "detections": [d]}]}
        validate_cache(cache, baseline, "manifest")
        for key, value in (("timestamp_seconds", 2.), ("image_sha256", "changed"), ("frame_index", 31)):
            bad = copy.deepcopy(cache)
            bad["frames"][0][key] = value
            with self.assertRaises(ValueError):
                validate_cache(bad, baseline, "manifest")
        bad = copy.deepcopy(cache)
        bad["frames"][0]["detections"][0]["bbox_xyxy"][0] = -1
        with self.assertRaises(ValueError):
            validate_cache(bad, baseline, "manifest")

    def test_empty_errors_are_null_not_zero(self):
        self.assertIsNone(metrics([], 0)["fixed_position"]["median"])
        self.assertIsNone(metrics([], 0)["fixed_position"]["matched_projection_coverage"])

    def test_existing_output_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "fresh R1"):
                run(Path("missing"), Path("missing"), Path("missing"), Path(tmp), Path("missing"))


if __name__ == "__main__":
    unittest.main()
