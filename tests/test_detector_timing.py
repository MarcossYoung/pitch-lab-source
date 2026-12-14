"""Synthetic only: a fake tracker and model, no weights or footage."""
import types

import pytest

from videoanalyst.detector_timing import instrument_tracking, require_under_output, time_stats, tracking_breakdown
from videoanalyst.track_positions import roles_without_camera


def test_time_stats():
    s = time_stats([1.0, 2.0, 3.0, 4.0, 10.0])
    assert (s["n"], s["median"], s["mean"], s["total"]) == (5, 3.0, 4.0, 20.0)
    assert s["p90"] == pytest.approx(7.6)
    assert time_stats([])["median"] is None


def test_outputs_must_be_under_output(tmp_path):
    assert require_under_output("output/x/t.json", tmp_path) == (tmp_path / "output" / "x" / "t.json").resolve()
    for bad in ("benchmark/t.json", "output", "output/../src/t.json"):
        with pytest.raises(ValueError):
            require_under_output(bad, tmp_path)


def test_instrument_tracking_times_the_real_calls_and_restores():
    class Capture:
        def read(self):
            return True, "frame"

        def set(self, *_):
            return True

        def release(self):
            return "released"

    class Model:
        def track(self):
            return [types.SimpleNamespace(speed={"inference": 5.0})]

    class Tracker:
        def __init__(self):
            self.model = Model()

        def track_frame(self):
            return self.model.track()

    fake_cv2 = types.SimpleNamespace(VideoCapture=lambda *_: Capture(), CAP_PROP_FPS=5)
    module = types.SimpleNamespace(PlayerTracker=Tracker, _require_cv2=lambda: fake_cv2)
    original = module._require_cv2
    with instrument_tracking(module) as record:
        cv2 = module._require_cv2()
        capture = cv2.VideoCapture("v")
        capture.set(1, 2)
        assert capture.read() == (True, "frame") and capture.release() == "released" and cv2.CAP_PROP_FPS == 5
        tracker = module.PlayerTracker()
        tracker.track_frame()
        tracker.track_frame()
    assert module.PlayerTracker is Tracker and module._require_cv2 is original
    assert record["decode"]["calls"] == {"set": 1, "read": 1}
    breakdown = tracking_breakdown(10.0, record)
    assert breakdown["detect_and_track_per_call_after_first"]["n"] == 1
    assert breakdown["informational_ultralytics_detector_seconds"] == pytest.approx(0.01)


def test_roles_without_camera():
    rows = [{"track_id": 1, "class_id": 1} for _ in range(5)] + [{"track_id": 2, "class_id": 0, "identity_state": "contact"}]
    out = roles_without_camera(rows)
    assert [r["role_hint"] for r in out] == ["referee"] * 5 + ["contact_group"]
    assert all(r["position_status"] == "unavailable" and r["x_m"] is None for r in out)
