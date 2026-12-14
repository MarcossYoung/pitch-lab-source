import pytest

from videoanalyst import detector_experiment as de


def test_overlap_flags_use_fraction_of_own_box():
    boxes = [[0, 0, 10, 10], [5, 0, 15, 10], [100, 100, 110, 110]]
    assert de.overlap_flags(boxes) == [True, True, False]
    assert de.overlap_flags([[0, 0, 10, 10], [9, 0, 19, 10]]) == [False, False]   # only 10% covered


def test_duplicate_pairs_by_iou():
    a = {"bbox_xyxy": [0, 0, 10, 10]}
    assert de.duplicate_pairs([a, {"bbox_xyxy": [0, 0, 10, 10.5]}, {"bbox_xyxy": [50, 50, 60, 60]}]) == 1
    assert de.duplicate_pairs([a]) == 0


def test_foot_pixel_needs_confident_ankles():
    kp = [[0, 0, 1.]]*15 + [[10., 20., .9], [14., 22., .8]]
    assert de.foot_pixel({"keypoints": kp}) == pytest.approx({"x": 12., "y": 21.})
    low = [[0, 0, 1.]]*15 + [[10., 20., .1], [14., 22., .2]]
    assert de.foot_pixel({"keypoints": low}) is None
    assert de.foot_pixel({}) is None
    one = [[0, 0, 1.]]*15 + [[10., 20., .9], [14., 22., .1]]
    assert de.foot_pixel({"keypoints": one}) == pytest.approx({"x": 10., "y": 20.})
