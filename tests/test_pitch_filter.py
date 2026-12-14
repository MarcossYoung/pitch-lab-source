import numpy as np
import pytest

from videoanalyst import pitch_filter as pf

PITCH = {"playing_area_length_m": 100., "playing_area_width_m": 70., "in_goal_depth_a_m": 10., "in_goal_depth_b_m": 10.}
FRAME = {"frame_index": 1, "timestamp_seconds": 1., "width": 1920, "height": 1080, "reference": {}}


def det(box):
    return {"bbox_xyxy": box}


@pytest.fixture
def linear(monkeypatch):
    """Pixel = 5 * metre + 500 (both axes); exact round trip. Offsets per mode optional."""
    shift = {"fixed_position": 0., "legacy_homography": 0.}
    monkeypatch.setattr(pf, "current_model", lambda frame, mode: {"mode": mode})
    monkeypatch.setattr(pf, "image_to_pitch", lambda m, pts: (np.array(pts, float)-500)/5 + shift[m["mode"]])
    monkeypatch.setattr(pf, "pitch_to_image", lambda m, pts: (np.array(pts, float)-shift[m["mode"]])*5+500)
    return shift


def test_bounds_include_in_goal_and_require_explicit_depths():
    assert pf.pitch_bounds(PITCH) == (-10., 110., 0., 70.)
    with pytest.raises(KeyError):
        pf.pitch_bounds({k: v for k, v in PITCH.items() if k != "in_goal_depth_a_m"})
    with pytest.raises(ValueError):
        pf.pitch_bounds({**PITCH, "in_goal_depth_b_m": -1})


def test_region_states_and_margin():
    b = pf.pitch_bounds(PITCH)
    assert pf.region((50, 35), b, 2)[0] == "inside"
    assert pf.region((-5, 35), b, 2)[0] == "inside"          # in-goal is inside
    assert pf.region((50, -1), b, 2)[0] == "near_boundary"
    assert pf.region((50, 1), b, 2)[0] == "near_boundary"
    assert pf.region((50, -4), b, 2)[0] == "outside"
    assert pf.region((50, -4), b, 5)[0] == "near_boundary"    # wider margin keeps it for review
    assert pf.region((120, 80), b, 2)[1] == pytest.approx(-np.hypot(10, 10))


def box_at(x_m, y_m):
    px, py = x_m*5+500, y_m*5+500
    return det([px-10, py-100, px+10, py])


def test_agreeing_models_classify_and_mark_hide_candidate(linear):
    inside = pf.classify_detection(box_at(50, 35), FRAME, PITCH)
    outside = pf.classify_detection(box_at(50, -8), FRAME, PITCH)
    assert inside["state"] == "inside" and not inside["preview_hide_candidate"]
    assert outside["state"] == "outside" and outside["preview_hide_candidate"]
    assert outside["pipeline_action"] == "keep" and outside["advisory_only"]


def test_disagreement_between_models_stays_uncertain(linear):
    linear["legacy_homography"] = 6.   # shifts the point 6 m in both axes in that model
    r = pf.classify_detection(box_at(50, -4), FRAME, PITCH)
    assert r["state"] == "uncertain" and not r["preview_hide_candidate"]
    assert r["reason"] == "reference_models_disagree_on_region"


def test_missing_calibration_and_truncated_box_do_not_reject(monkeypatch):
    r = pf.classify_detection(det([10, 10, 50, 100]), FRAME, PITCH)   # no reference at all
    assert r["state"] == "uncertain" and not r["preview_hide_candidate"]
    clipped = pf.classify_detection(det([10, 10, 50, 1080]), FRAME, PITCH)
    assert clipped["state"] == "uncertain" and clipped["reason"] == "image_edge_truncated_box"


def test_invalid_margin_and_box_rejected_as_uncertain():
    with pytest.raises(ValueError):
        pf.classify_detection(det([1, 2, 3, 4]), FRAME, PITCH, margin=-1)
    assert pf.classify_detection(det([50, 50, 40, 90]), FRAME, PITCH)["reason"] == "invalid_detection_box"


def test_stale_calibration_is_unusable():
    frame = {**FRAME, "reference": {"fits": {"fixed_position": {"model": {
        "mode": "fixed_position", "status": "estimated", "frame_index": 2, "timestamp_seconds": 1.,
        "image_size": [1920, 1080]}}}}}
    with pytest.raises(ValueError, match="stale"):
        pf.current_model(frame, "fixed_position")
