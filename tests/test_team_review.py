import json

import pytest

from videoanalyst.team_review import apply_verdicts, build_blind_page, context_rows, order_tracks, track_summary


def row(tid, fi, team, role="pitch_participant"):
    return {"track_id": tid, "frame_index": fi, "team": team, "role_hint": role, "unknown_kit": False}


def test_unassigned_tracks_come_first_then_low_agreement():
    s = {1: track_summary([row(1, i, 0) for i in range(5)]),
         2: track_summary([row(2, 0, 0), row(2, 1, 1), row(2, 2, 1)]),
         3: track_summary([row(3, 0, None), row(3, 1, 0)])}
    assert order_tracks(s) == [3, 2, 1]


def test_apply_overrides_and_leaves_input_and_mixed(tmp_path):
    rows = [row(1, 0, None), row(1, 1, 0, "contact_group"), row(2, 0, 1), row(3, 0, 1)]
    src = tmp_path / "t.json"
    src.write_text(json.dumps({"tracks": rows}))
    rev = tmp_path / "r.json"
    rev.write_text(json.dumps({"verdicts": {"1": "referee", "2": "team0", "3": "mixed"}}))
    s = apply_verdicts(src, rev, tmp_path / "out.json")
    out = json.loads((tmp_path / "out.json").read_text())["tracks"]
    assert out[0]["role_hint"] == "referee" and out[0]["team"] is None
    assert out[1]["role_hint"] == "contact_group" and out[1]["team"] is None
    assert out[2]["team"] == 0 and out[3]["team"] == 1
    assert s["mixed_tracks_unchanged"] == [3]
    assert json.loads(src.read_text())["tracks"][0]["team"] is None


def test_frame_corrections_win_over_track_verdict(tmp_path):
    rows = [{**row(1, i, 1), "segment_id": "1.0"} for i in range(4)]
    (tmp_path / "t.json").write_text(json.dumps({"tracks": rows}))
    (tmp_path / "r.json").write_text(json.dumps({"verdicts": {"1": "team1"}}))
    (tmp_path / "c.json").write_text(json.dumps({"corrections": [{"segment": "1.0", "label": "referee", "first_frame": 2, "last_frame": 3}]}))
    apply_verdicts(tmp_path / "t.json", tmp_path / "r.json", tmp_path / "o.json", tmp_path / "c.json")
    out = json.loads((tmp_path / "o.json").read_text())["tracks"]
    assert [r["team"] for r in out] == [1, 1, None, None] and out[2]["role_hint"] == "referee"


def test_blind_page_has_no_method_output(tmp_path):
    cv2, np = pytest.importorskip("cv2"), pytest.importorskip("numpy")
    frames = []
    for i in range(4):
        p = tmp_path / f"{i}.png"
        cv2.imwrite(str(p), np.zeros((100, 100, 3), np.uint8))
        frames.append({"path": str(p)})
    (tmp_path / "m.json").write_text(json.dumps({"frames": frames}))
    rows = [{**row(1, i, 1, "referee"), "segment_id": "1.0", "timestamp_seconds": i, "bbox_xyxy": [10, 10, 40, 90]} for i in range(4)]
    rows.append({**rows[0], "segment_id": None})
    (tmp_path / "t.json").write_text(json.dumps({"tracks": rows}))
    page, n = build_blind_page(tmp_path / "t.json", tmp_path / "m.json", tmp_path / "out", ["Hoops", "Navy"])
    data = json.loads(page.read_text(encoding="utf-8").split("const DATA = ")[1].split(";\n")[0])
    assert n == 1 and data["blind"] and data["reference"] == {"0": [], "1": []}
    assert set(data) == {"teams_file", "tracks", "reference", "blind", "names", "frames"}
    assert set(data["tracks"][0]) == {"id", "n", "t0", "t1", "crops", "context"}
    assert all(set(c) == {"t", "img"} for c in data["tracks"][0]["crops"])
    assert all(set(c) == {"f", "t", "box"} for c in data["tracks"][0]["context"])
    # first, middle, last; frames are linked relatively, not embedded
    assert [c["f"] for c in data["tracks"][0]["context"]] == [0, 1, 3]
    assert data["frames"] == {"0": "../0.png", "1": "../1.png", "3": "../3.png"}


def test_blind_context_stores_shared_frames_once_and_handles_short_segments(tmp_path):
    cv2, np = pytest.importorskip("cv2"), pytest.importorskip("numpy")
    (tmp_path / "my frames").mkdir()
    frames = []
    for i in range(3):
        p = tmp_path / "my frames" / f"{i}#.png"
        cv2.imwrite(str(p), np.zeros((100, 100, 3), np.uint8))
        frames.append({"path": str(p)})
    (tmp_path / "m.json").write_text(json.dumps({"frames": frames}))
    rows = [{"segment_id": s, "frame_index": i, "timestamp_seconds": i, "bbox_xyxy": [10, 10, 40, 90]}
            for s in ("1.0", "2.0") for i in range(3)]
    (tmp_path / "t.json").write_text(json.dumps({"tracks": rows}))
    page, _ = build_blind_page(tmp_path / "t.json", tmp_path / "m.json", tmp_path / "out", ["A", "B"])
    data = json.loads(page.read_text(encoding="utf-8").split("const DATA = ")[1].split(";\n")[0])
    assert data["frames"] == {str(i): f"../my%20frames/{i}%23.png" for i in range(3)}
    assert [len(c["context"]) for c in data["tracks"]] == [3, 3]
    assert [len(context_rows(rows[:n])) for n in (1, 2, 3)] == [1, 2, 3]
