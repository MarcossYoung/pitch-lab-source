import numpy as np
import pytest

from videoanalyst import positioning_auto as pa
from videoanalyst.camera_model import legacy_homography

IDENT = legacy_homography(np.eye(3), frame_index=1, timestamp_seconds=1., image_size=[1920, 1080])


def test_seed_pools_exclude_clip_and_never_mutate():
    anchors = [{"frame_index": i} for i in (10, 16320, 16800, 17220, 30000)]
    assert [a["frame_index"] for a in pa.seed_pool(anchors, "leave_target_out", (16320, 17220))] == [10, 16320, 16800, 17220, 30000]
    assert [a["frame_index"] for a in pa.seed_pool(anchors, "exclude_clip", (16320, 17220))] == [10, 30000]
    with pytest.raises(ValueError):
        pa.seed_pool(anchors, "other", (0, 1))


def player(oid, ground, ref, est=None, eligible=True, status="matched_unreviewed"):
    r1 = {"association_status": status if est else "unmatched", "exclusion_reason": None if est else "no_image_space_match",
          "ground_pixel": est, "positions": {}}
    if est:
        r1["positions"] = {"fixed_position": {"status": "projected_provisional", "x_m": est["x"]+.5, "y_m": est["y"]}}
    return {"observation_id": oid, "map_eligible": eligible, "ground_pixel": ground, "r1": r1,
            "positions": {"fixed_position": {"status": "projected_provisional", "x_m": ref[0], "y_m": ref[1]}}}


def test_a0_a1_arithmetic_and_exclusions():
    frame = {"players": [
        player("p1", {"x": 10., "y": 20.}, (13., 24.), est={"x": 11., "y": 20.}),   # A0 = 5, A1 = hypot(2,4)
        player("p2", {"x": 1., "y": 1.}, (1., 1.)),                                 # no detection: A0 only
        player("p3", {"x": 1., "y": 1.}, (1., 1.), eligible=False)]}
    rows = pa.compare_frame(frame, IDENT)
    assert rows[0]["a0"]["fixed_position"] == pytest.approx(5.)
    assert rows[0]["a1"]["fixed_position"] == pytest.approx(np.hypot(2, 4))
    assert rows[0]["a1_vs_r1"]["fixed_position"] == pytest.approx(.5)
    assert rows[1]["a0"]["fixed_position"] == 0 and "no_unambiguous_detection_match" in rows[1]["exclusions"]
    assert rows[2]["a0"] == {} and rows[2]["exclusions"]


def test_missing_calibration_scores_nothing():
    rows = pa.compare_frame({"players": [player("p1", {"x": 1., "y": 1.}, (0., 0.))]}, None)
    assert rows[0]["a0"] == {} and rows[0]["exclusions"] == ["no_automatic_calibration"]
    agg = pa.summarize([rows], 1)
    assert agg["fixed_position"]["a0"]["count"] == 0 and agg["fixed_position"]["a0"]["median"] is None


def test_unvalidated_prediction_gives_no_model():
    frame = {"frame_index": 1, "timestamp_seconds": 1., "width": 10, "height": 10}
    assert pa.auto_model({"provenance": {"globally_validated": False}}, frame) is None
