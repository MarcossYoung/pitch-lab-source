import numpy as np
import pytest

from videoanalyst.pitch_accept import accept_frame, grade_frame, landmark_pitch_xy, project

NAMES = [f"{x}_x_{y}" for x in ("twenty_two_a", "ten_m_a", "halfway")
         for y in ("touchline_a", "five_m_touch_a", "fifteen_m_touch_a", "fifteen_m_touch_b")]
# A side-on view: image x follows pitch x, far touchline higher in the image, with mild perspective.
H = np.array([[22.0, 6.0, 100.0], [0.0, 11.0, 150.0], [0.0, 0.004, 1.0]])


def predictions(h=H, names=NAMES, score=0.9):
    pixels = project(h, [landmark_pitch_xy(n) for n in names])
    return [{"name": n, "x": float(x), "y": float(y), "score": score} for n, (x, y) in zip(names, pixels)]


def labels(preds):
    return [{"name": p["name"], "supervised": True, "pixel": {"x": p["x"], "y": p["y"]}} for p in preds]


def test_clean_predictions_are_accepted_with_near_zero_error():
    preds = predictions()
    result = accept_frame(preds, 1920, 1080)
    assert result["status"] == "accepted"
    graded = grade_frame(result, labels(preds), 1920)
    assert max(graded["pixel_errors"]) < 0.5 and max(graded["metre_errors"]) < 0.05


def test_wild_points_are_dropped_not_fitted():
    preds = predictions()
    for p in preds[:3]:
        p["x"], p["y"] = p["x"] + 400, p["y"] - 90
    result = accept_frame(preds, 1920, 1080)
    assert result["status"] == "accepted" and result["inliers"] == len(preds) - 3
    assert not {p["name"] for p in preds[:3]} & set(result["inlier_names"])


def test_low_scores_refuse():
    result = accept_frame(predictions(score=0.2), 1920, 1080)
    assert result["reason"] == "too_few_confident_points"


def test_scattered_points_refuse():
    rng = np.random.default_rng(0)
    preds = [{"name": n, "x": float(rng.uniform(0, 1919)), "y": float(rng.uniform(0, 1079)), "score": 0.9}
             for n in NAMES]
    assert accept_frame(preds, 1920, 1080)["status"] == "refused"


def test_mirrored_view_refuses():
    preds = predictions()
    for p in preds:
        p["x"] = 1919 - p["x"]
    assert accept_frame(preds, 1920, 1080)["reason"] == "impossible_view"


def test_points_on_one_line_refuse():
    names = [f"halfway_x_{y}" for y in ("touchline_a", "five_m_touch_a", "fifteen_m_touch_a", "fifteen_m_touch_b",
                                         "five_m_touch_b", "touchline_b")]
    assert accept_frame(predictions(names=names), 1920, 1080)["status"] == "refused"


@pytest.mark.parametrize("name", ["dead_ball_line_a_x_touchline_a", "dead_ball_line_b_x_touchline_b"])
def test_dead_ball_corners_are_not_used(name):
    assert landmark_pitch_xy(name) is None
