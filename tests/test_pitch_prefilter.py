import json

import pytest

np = pytest.importorskip("numpy")

from videoanalyst.pitch_prefilter import (best_match, box_on_pitch, filter_estimates, ground_orientation, metres_outside, nearest_sample_boxes,  # noqa: E402
                                          pixel_to_ground, split_rows, window_anchors)


def camera():
    """Pitch -> pixel for a camera 15 m up, 20 m behind touchline y = 70 (near side), looking across the pitch and down."""
    centre = np.array([50.0, 90.0, 15.0])
    forward = np.array([50.0, 35.0, 0.0]) - centre
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    k = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    return k @ np.column_stack([rotation[:, 0], rotation[:, 1], -rotation @ centre])


def pixel(h, x, y):
    p = h @ [x, y, 1.0]
    return p[:2] / p[2]


def box(h, x, y, height=40.0):
    u, v = pixel(h, x, y)
    return [u - 8, v - height, u + 8, v]


POINTS = [(40, 10), (50, 35), (60, 55)]


def orientation():
    return ground_orientation([(camera(), POINTS)])


def test_orientation_and_ground_do_not_depend_on_the_sign_of_the_matrix():
    h = camera()
    assert ground_orientation([(-h, POINTS)]) == orientation()
    for m in (h, -h, h / h[2, 2]):
        assert pixel_to_ground(m, pixel(h, 30, 20), orientation()) == pytest.approx([30, 20])


def test_anchors_that_disagree_are_refused():
    mirrored = camera() @ np.diag([-1.0, 1.0, 1.0])     # flips the handedness of the pitch coordinates
    with pytest.raises(ValueError):
        ground_orientation([(camera(), POINTS), (mirrored, [(-x, y) for x, y in POINTS])])


def test_pixel_above_the_horizon_is_not_ground_and_box_there_is_removed():
    h = camera()
    horizon_v = 360 - 900 * 15 / np.hypot(55, 0)       # level camera ray: v = cy - f * tan(pitch down)
    assert pixel_to_ground(h, (640, horizon_v - 30), orientation()) is None
    assert pixel_to_ground(h, (640, horizon_v + 30), orientation()) is not None
    assert not box_on_pitch(h, [632, horizon_v - 80, 648, horizon_v - 30], orientation())
    assert metres_outside(None) == float("inf")


def test_margins_use_the_foot_point_and_are_parameters():
    h, o = camera(), orientation()
    assert box_on_pitch(h, box(h, 50, -1.9), o) and not box_on_pitch(h, box(h, 50, -2.1), o)
    assert box_on_pitch(h, box(h, 50, 71.9), o) and not box_on_pitch(h, box(h, 50, 72.1), o)
    assert box_on_pitch(h, box(h, -9.9, 35), o) and not box_on_pitch(h, box(h, -10.1, 35), o)
    assert box_on_pitch(h, box(h, 109.9, 35), o) and not box_on_pitch(h, box(h, 110.1, 35), o)
    assert box_on_pitch(h, box(h, 50, -4), o, touch_margin=5)
    assert not box_on_pitch(h, box(h, -3, 35), o, goal_margin=2)


def test_rejected_candidate_and_extrapolation_are_used_and_missing_frames_keep_boxes():
    h, o = camera(), orientation()
    estimates = filter_estimates({
        10: {"status": "anchor", "pitch_to_pixel": h.tolist()},
        11: {"status": "rejected_disagreement", "pitch_to_pixel": None, "candidate": h.tolist()},
        12: {"status": "extrapolated_one_direction", "pitch_to_pixel": h.tolist()},
        13: {"status": "unavailable", "pitch_to_pixel": None},
    }, [10], fps=2.0)
    assert [estimates[f]["source"] for f in (10, 11, 12, 13)] == ["pitch_to_pixel", "candidate", "pitch_to_pixel", None]
    assert estimates[12]["seconds_from_anchor"] == 1.0
    rows = [{"frame_index": i, "track_id": 1, "bbox_xyxy": box(h, 50, -20)} for i in range(5)]
    kept, removed, unknown = split_rows(rows, [10, 11, 12, 13, 14], estimates, o)
    assert [r["frame_index"] for r in removed] == [0, 1, 2]
    assert [r["frame_index"] for r in kept] == [3, 4] and unknown == 2


def test_mask_boxes_come_from_the_nearest_sampled_frame():
    rows = [{"frame_index": 0, "bbox_xyxy": [1, 1, 2, 2], "confidence": 0.9},
            {"frame_index": 1, "bbox_xyxy": [5, 5, 6, 6], "confidence": 0.9},
            {"frame_index": 1, "bbox_xyxy": [7, 7, 8, 8], "confidence": 0.1}]
    boxes = nearest_sample_boxes(rows, [100, 105], 99, 106)
    assert boxes[99] == boxes[102] == [[1, 1, 2, 2]]
    assert boxes[103] == boxes[106] == [[5, 5, 6, 6]]


def test_window_anchors_include_both_ends():
    corpus = json.loads(json.dumps({"anchors": [{"frame_time_seconds": t} for t in (99.0, 100.0, 110.0, 130.0, 131.0)]}))
    assert [a["frame_time_seconds"] for a in window_anchors(corpus, 100.0, 30.0)] == [100.0, 110.0, 130.0]


def test_anchor_goes_to_the_matching_picture_not_its_label():
    assert best_match({100: 9.0, 113: 0.0, 120: 4.0}, 100) == 113
    assert best_match({98: 0.0, 101: 0.0, 140: 0.0}, 100) == 101
    with pytest.raises(RuntimeError):
        best_match({100: 2.0, 101: 3.0}, 100)
