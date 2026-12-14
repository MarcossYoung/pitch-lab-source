"""Device option, segment frame offset, the GPU test package and its comparison. Synthetic only: no weights, footage, GPU or network."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import compare_gpu_run as cmp  # noqa: E402
import kaggle_gpu_test_run as runner  # noqa: E402
import package_gpu_test as pack  # noqa: E402
from test_match_pipeline import Stubs, _make_root, _run  # noqa: E402

from videoanalyst import ingest, match_pipeline as mp, tracking, tracking_proxy, video_source  # noqa: E402


class FakeCapture:
    """Frame n of the underlying file is the number n."""

    def __init__(self, *_):
        self.position = 0

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.position = int(value)
        return True

    def get(self, prop):
        return float(self.position)

    def read(self):
        self.position += 1
        return True, self.position - 1

    def grab(self):
        self.position += 1
        return True

    def release(self):
        pass


FAKE_CV2 = types.SimpleNamespace(VideoCapture=FakeCapture, CAP_PROP_POS_FRAMES=1, CAP_PROP_FPS=5, imwrite=lambda *_: True)


# ---------------------------------------------------------------- frame offset

def test_offset_is_off_by_default_and_translates_seeks_when_set():
    assert type(video_source.open_video(FAKE_CV2, "v")) is FakeCapture
    cap = video_source.open_video(FAKE_CV2, "v", 16320)
    cap.set(FAKE_CV2.CAP_PROP_POS_FRAMES, 16512)
    assert cap.read() == (True, 192) and cap.get(FAKE_CV2.CAP_PROP_POS_FRAMES) == 16513
    with pytest.raises(RuntimeError, match="before this segment"):
        cap.set(FAKE_CV2.CAP_PROP_POS_FRAMES, 16319)
    with pytest.raises(ValueError):
        video_source.open_video(FAKE_CV2, "v", -1)


def test_ingest_keeps_full_video_numbers_on_a_segment(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "_require_cv2", lambda: FAKE_CV2)
    monkeypatch.setattr(ingest, "probe_video", lambda p: ingest.VideoMetadata(str(p), 1, 1, 30.0, None, None, None, "fake"))
    plain = ingest.sample_frames("v", tmp_path / "a", 5.0, 544.0, 1.0, end_exclusive=True)
    part = ingest.sample_frames("v", tmp_path / "b", 5.0, 544.0, 1.0, end_exclusive=True, video_first_frame=16320)
    assert [f["source_frame_index"] for f in part["frames"]] == [f["source_frame_index"] for f in plain["frames"]]
    assert part["frames"][0]["source_frame_index"] == 16320 and part["video_first_frame"] == 16320
    assert "video_first_frame" not in plain


# ---------------------------------------------------------------- device

def test_device_defaults_are_cpu_and_reach_the_model(tmp_path, monkeypatch):
    import inspect

    import cv2

    assert tracking.build_arg_parser().parse_args(["m", "--output-json", "o"]).device == "cpu"
    assert inspect.signature(tracking_proxy.cache_detections).parameters["device"].default == "cpu"
    seen = []

    class Model:
        def __init__(self, *_):
            pass

        def predict(self, image, **kwargs):
            seen.append(kwargs["device"])
            return [types.SimpleNamespace(boxes=[])]

        def track(self, **kwargs):
            seen.append(kwargs["device"])
            return [types.SimpleNamespace(boxes=None)]

    monkeypatch.setattr(tracking, "_require_yolo", lambda: Model)
    tracking.PlayerTracker(device="0").track_frame(None, 0, 0.0)
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=Model))
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    payload = tracking_proxy.cache_detections("v", 100, 102, "w.pt", 64, 0.1, [0], True, tmp_path / "c.json", device="0",
                                              video_first_frame=90)
    assert seen == ["0"] * 4 and payload["device"] == "0" and [f["f"] for f in payload["frames"]] == [100, 101, 102]


def test_device_names_and_a_gpu_that_is_not_there(monkeypatch):
    assert [mp.normalise_device(x) for x in ("cpu", "CPU", 0, "0", "cuda", "cuda:1")] == ["cpu", "cpu", "0", "0", "0", "1"]
    for bad in ("0,1", "gpu", "", "-1", "mps"):
        with pytest.raises(ValueError):
            mp.normalise_device(bad)
    assert mp.describe_device("cpu") == {"requested": "cpu", "gpu": None}
    cuda = types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda, __version__="x"))
    with pytest.raises(ValueError, match="cannot use that GPU"):
        mp.describe_device("0")


def test_device_is_recorded_and_part_of_the_resume_hashes(tmp_path, monkeypatch):
    config = _make_root(tmp_path)
    stubs = Stubs()
    first = _run(tmp_path, config, stubs, max_chunks=1)
    assert first["device"] == {"requested": "cpu", "gpu": None} and first["identity"]["device"] == "cpu"
    assert stubs.params[("p1-c000", "tracking")]["device"] == "cpu" == stubs.params[("p1-c000", "camera")]["device"]
    assert first["chunks"][0]["stages"]["tracking"]["memory"]["cuda_max_allocated_bytes"] is None
    gpu = {"requested": "0", "gpu": {"name": "Fake", "total_memory_bytes": 1}}
    monkeypatch.setattr(mp, "describe_device", lambda d: gpu if d == "0" else {"requested": "cpu", "gpu": None})
    with pytest.raises(mp.ResumeMismatch, match="device"):
        _run(tmp_path, config, Stubs(), max_chunks=1, device="0")
    other = tmp_path / "gpu"
    other.mkdir()
    config = _make_root(other)
    stubs = Stubs()
    done = _run(other, config, stubs, max_chunks=1, device="cuda:0")
    assert done["device"] == gpu and stubs.params[("p1-c000", "camera")]["device"] == "0"


def test_a_run_folder_made_before_the_device_option_counts_as_cpu(tmp_path):
    config = _make_root(tmp_path)
    _run(tmp_path, config, Stubs(), max_chunks=1)
    path = tmp_path / "output/run/run-identity.json"
    identity = json.loads(path.read_text())
    del identity["device"]
    path.write_text(json.dumps(identity))
    _run(tmp_path, config, Stubs(), max_chunks=1)


def test_stage_memory_reports_cuda_only_for_gpu_stages(monkeypatch):
    calls = []
    cuda = types.SimpleNamespace(reset_peak_memory_stats=calls.append, max_memory_allocated=lambda i: 11,
                                 max_memory_reserved=lambda i: 22)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    with mp.stage_memory("0", "tracking") as record:
        pass
    assert (record["cuda_max_allocated_bytes"], record["cuda_max_reserved_bytes"], calls) == (11, 22, [0])
    assert record["peak_rss_bytes"] is None or record["peak_rss_bytes"] > 0
    for device, stage, why in (("0", "teams", "does not use the GPU"), ("cpu", "tracking", "device is cpu")):
        with mp.stage_memory(device, stage) as record:
            pass
        assert record["cuda_max_allocated_bytes"] is None and why in record["cuda_note"]


def test_video_offset_in_a_config_is_checked_and_changes_nothing_when_absent(tmp_path):
    config = {**_make_root(tmp_path)}
    path = tmp_path / "c.json"
    path.write_text(json.dumps(config))
    assert "video_first_frame" not in mp.load_config(path)
    assert mp.offset_args(types.SimpleNamespace(video_first_frame=0)) == []
    assert mp.offset_args(types.SimpleNamespace(video_first_frame=16320)) == ["--video-first-frame", "16320"]
    path.write_text(json.dumps({**config, "video_first_frame": -3}))
    with pytest.raises(ValueError, match="video_first_frame"):
        mp.load_config(path)


# ---------------------------------------------------------------- package

def test_required_frames_stay_inside_the_clip():
    corpus = {"anchors": [{"frame_index": n} for n in (270, 16320, 16770, 17220, 24570)]}
    annotation = {"calibrations": [{"frame_index": 16512}]}
    assert pack.required_frames({}, (544, 574), 30.0, corpus, annotation) == (16320, 17220, [16320, 16770, 17220], [16512])
    with pytest.raises(SystemExit, match="outside"):
        pack.required_frames({}, (545, 574), 30.0, corpus, annotation)
    assert pack.parse_keyframe_times("a pts_time:542 x\nb pts_time:544.000 y") == [542.0, 544.0]
    assert pack.compare_hashes({1: "a", 2: "b", 3: "c"}, {1: "a", 2: "x"}) == [2, 3]


def test_still_list_is_trimmed_and_user_folder_paths_are_refused(tmp_path):
    listing = {"schema_version": 1, "source_video": "C:\\Users\\someone\\data\\match.mp4",
               "frames": [{"frame_index": 1}, {"frame_index": 2}]}
    trimmed = pack.trimmed_still_list(listing, [2])
    assert trimmed["source_video"] == "match.mp4" and trimmed["frames"] == [{"frame_index": 2}]
    (tmp_path / "ok.json").write_text(json.dumps(trimmed))
    (tmp_path / "bad.json").write_text(json.dumps(listing))
    (tmp_path / "bad2.py").write_text("x = '/home/someone/data'")
    (tmp_path / "media.png").write_bytes(b"C:\\Users\\someone\\")
    assert pack.user_folder_hits(tmp_path, ["ok.json", "bad.json", "bad2.py", "media.png"]) == ["bad.json", "bad2.py"]


def _package(tmp_path):
    stage = tmp_path / "pkg"
    (stage / "data").mkdir(parents=True)
    (stage / "data/clip.mp4").write_bytes(b"video")
    (stage / "run_gpu_test.py").write_text("pass")
    categories = {"data/clip.mp4": "match footage", "run_gpu_test.py": "source code"}
    manifest = {"files": pack.file_entries(stage, categories)}
    (stage / "MANIFEST.json").write_text(json.dumps(manifest))
    return stage, categories, manifest


def test_manifest_check_catches_changes_and_only_listed_files_are_used(tmp_path):
    stage, categories, manifest = _package(tmp_path)
    assert [f["sensitive"] for f in manifest["files"]] == [True, False]
    runner.verify_package(stage, runner.sha256_path(stage / "MANIFEST.json"))
    (stage / "json.py").write_text("planted")
    runner.copy_listed(stage, manifest, tmp_path / "copy")
    assert not (tmp_path / "copy/json.py").exists() and (tmp_path / "copy/data/clip.mp4").is_file()
    with pytest.raises(SystemExit, match="differ"):
        pack.file_entries(stage, categories)
    with pytest.raises(SystemExit, match="not the one"):
        runner.verify_package(stage, "0" * 64)
    (stage / "data/clip.mp4").write_bytes(b"other")
    with pytest.raises(SystemExit, match="changed: data/clip.mp4"):
        runner.verify_package(stage)
    (stage / "data/clip.mp4").unlink()
    with pytest.raises(SystemExit, match="missing"):
        runner.verify_package(stage)


def test_result_zip_content_and_child_environment(tmp_path):
    for name in ("run/tracks.json", "run/stage.log", "run/summary.md", "run/frame.jpg", "run/preview.mp4", "run/w.pt", "run/a.png"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    names = lambda files: [p.name for p in files]
    assert names(runner.result_files(tmp_path)) == ["stage.log", "summary.md", "tracks.json"]
    assert "preview.mp4" in names(runner.result_files(tmp_path, include_preview=True))
    env = runner.child_environment(tmp_path, tmp_path / "s", "1")
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["YOLO_OFFLINE"] == "True" and env["YOLO_AUTOINSTALL"] == "false"
    assert env["PYTHONPATH"] == str(tmp_path / "src") and env["WANDB_MODE"] == "disabled"


def test_notebook_leaves_torch_alone_and_upload_list_flags_the_sensitive_parts(tmp_path):
    book = pack.notebook("abc123", ["ultralytics==1.0"], "5.0.0.93")
    source = "".join("".join(c["source"]) for c in book["cells"])
    for cell in book["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "cell", "exec")
    assert "abc123" in source and "'--device', '0'" in source and "opencv-python-headless==5.0.0.93" in source
    assert "torch==" not in source and "torchvision==" not in source and "kaggle datasets" not in source.lower()
    _, _, manifest = _package(tmp_path)
    manifest.update(manifest_sha256="m", anchor_image_labels=[1],
                    segment={"frames": 30, "fps": 30.0, "first_frame": 0, "last_frame": 29})
    text = pack.upload_list(manifest, "p.zip", 10)
    for needle in ("SENSITIVE: **match footage**", "SENSITIVE: **manual labels**", "SENSITIVE: **model weights**", "data/clip.mp4"):
        assert needle in text


# ---------------------------------------------------------------- comparison

def _fake_run(root, device, seconds, shift_px=0.0, swap=False, metres=0.0):
    chunk = root / "chunks/c1"
    rows = []
    for frame in range(3):
        for track, (x, team) in enumerate(((100, 0), (400, 1)), 1):
            rows.append({"frame_index": frame, "track_id": track, "bbox_xyxy": [x + shift_px, 100, x + 50 + shift_px, 200],
                         "confidence": 0.9, "class_id": 0, "team": 1 - team if swap else team, "role_hint": "pitch_participant",
                         "position_status": "projected", "x_m": 10.0 * track + metres, "y_m": 20.0, "pitch_state": "inside"})
    matrix = [[15.0, 0.0, 100.0 + shift_px], [0.0, 12.0, 300.0], [0.0, 0.0, 1.0]]
    files = {"02_tracking/tracks.json": {"tracks": rows}, "05_positions/positions.json": {"tracks": rows},
             "06_teams/teams.json": {"tracks": rows},
             "04_camera/cal/cameras.json": {"anchor_frames": [0], "frames": {"0": {"status": "anchor", "pitch_to_pixel": matrix},
                                            "3": {"status": "rejected_disagreement" if swap else "propagated",
                                                  "pitch_to_pixel": None if swap else matrix}}}}
    for name, data in files.items():
        (chunk / name).parent.mkdir(parents=True, exist_ok=True)
        (chunk / name).write_text(json.dumps(data))
    stages = {n: {"status": "completed", "seconds": seconds, "counts": {}} for n in mp.STAGES}
    manifest = {"identity": {"video": {"sha256": "v"}, "weights": {"sha256": "w"}}, "config": {"imgsz": 1280},
                "device": {"requested": device}, "chunks": [{"id": "c1", "stages": stages}]}
    (root / "run-manifest.json").write_text(json.dumps(manifest))


def test_comparison_measures_speed_boxes_cameras_positions_and_swapped_teams(tmp_path):
    _fake_run(tmp_path / "ref", "cpu", 20.0)
    _fake_run(tmp_path / "result/run", "0", 5.0, shift_px=1.0, swap=True, metres=0.3)
    assert cmp.main([str(tmp_path / "result"), str(tmp_path / "ref"), "--output-dir", str(tmp_path / "out")]) == 0
    report = json.loads((tmp_path / "out/comparison.json").read_text())
    entry = report["chunks"]["c1"]
    assert entry["stages"]["tracking"]["speedup_reference_over_other"] == 4.0
    assert entry["tracking"]["matched_at_iou_0.5"] == 6 and entry["tracking"]["only_reference"] == 0
    assert 0.9 < entry["tracking"]["matched_iou"]["min"] < 1.0
    assert entry["tracking"]["matched_boxes_following_the_main_partner_track"] == 6
    assert entry["camera"]["status_differences"] == 1 and entry["camera"]["matrices_compared"] == 1
    assert np.isclose(entry["camera"]["pitch_grid_pixel_difference_per_frame_median"]["max"], 1.0)
    assert np.isclose(entry["positions"]["distance_metres"]["median"], 0.3)
    assert entry["teams"]["other_team_numbers_swapped"] and entry["teams"]["same_team_value"] == 6
    assert report["inputs"]["same"]["weights_sha256"] and "Speedup" in (tmp_path / "out/comparison.md").read_text()


def test_box_matching_is_one_to_one():
    boxes = [[0, 0, 10, 10], [100, 0, 110, 10]]
    assert [(i, j) for i, j, _ in cmp.match_boxes(boxes, [[0, 0, 10, 10], [0, 0, 10, 9], [500, 0, 510, 10]])] == [(0, 0)]
    assert cmp.match_boxes(boxes, []) == []


def test_result_zip_name_is_what_the_notebook_tells_the_owner_to_download():
    book = pack.notebook("a", [], "1")
    assert runner.RESULT_NAME in "".join("".join(c["source"]) for c in book["cells"])
