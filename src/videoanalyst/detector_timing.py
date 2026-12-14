"""CPU timing for detectors (docs/SCORING_GRID.md "seconds per frame": timed alone on this machine).

frames: one model, one process, over the OPEN test PNGs. Model load and warm-up are excluded; decode is timed separately.
clip:   one clip through the stages scripts/run_team_review_clip.py runs, by calling each stage's own entry point
        in this process. Ultralytics `model.track` runs detection and the tracker in ONE call, so they are one stage.
Outputs must be under output/; sampled frames and video are never committed.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .detection_testset import _read, _write, offline_yolo, sha256_file
from .detector_score import DEFAULT_TESTSETS, FIXED_CONF, NMS_IOU, PERSON_TARGETS, map_classes, select_frames

FRAMES_SCHEMA = "detector-timing-frames-v1"
CLIP_SCHEMA = "detector-timing-clip-v1"
WARMUP_RUNS = 3
# Same values as scripts/run_team_review_clip.py (sample rate, image size).
CLIP_SAMPLE_FPS = 5.0
CLIP_IMGSZ = 1280


def time_stats(seconds):
    import numpy as np

    if not seconds:
        return {"n": 0, "median": None, "mean": None, "p90": None, "total": 0.0}
    return {"n": len(seconds), "median": float(np.median(seconds)), "mean": float(np.mean(seconds)),
            "p90": float(np.percentile(seconds, 90)), "total": float(np.sum(seconds))}


def require_under_output(path, root="."):
    path = Path(path)
    full = (path if path.is_absolute() else Path(root) / path).resolve()
    if (Path(root) / "output").resolve() not in full.parents:
        raise ValueError(f"timing outputs go under output/, not {path}")
    return full


def environment():
    """Call after the model has run: Ultralytics resets the torch thread count when it sets up the CPU predictor."""
    from importlib.metadata import PackageNotFoundError, version

    import cv2
    import torch

    versions = {}
    for name in ("ultralytics", "torch", "torchvision", "numpy", "opencv-python", "opencv-python-headless"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "versions": versions, "cv2": cv2.__version__,
            "cpu": platform.processor(), "logical_cpus": os.cpu_count(), "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "cv2_threads": cv2.getNumThreads(),
            "thread_note": "Values after the run. Ultralytics itself may set these environment variables and thread counts.",
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"), "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS")}


# ---------------------------------------------------------------- seconds per frame

def time_frames(weights, output, testset_dirs=DEFAULT_TESTSETS, root=".", imgsz=1280, conf=FIXED_CONF, agnostic_nms=True,
                threads=None, warmup=WARMUP_RUNS, limit=None, load=offline_yolo, decode=None):
    root = Path(root)
    output = require_under_output(output, root)
    if output.exists():
        raise ValueError(f"{output} exists; choose a new path")
    if warmup < 1:
        raise ValueError("at least one warm-up run is needed")
    weights_path = root / weights
    if not weights_path.is_file():
        raise ValueError(f"weights file not found: {weights_path}")
    todo = []
    for directory in testset_dirs:
        manifest = _read(root / directory / "manifest.json")
        todo += [(manifest["testset_id"], f, root / manifest["images_dir"] / f["image"])
                 for f in select_frames(manifest["frames"])]  # open split only; there is no sealed option here
    todo = todo[:limit]
    if not todo:
        raise ValueError("no open frames to time")
    if decode is None:
        import cv2

        decode = cv2.imread
    images, decode_seconds = [], []
    for _, f, path in todo:
        if sha256_file(path) != f["sha256"]:  # also warms the file cache, so decode time is not disk time
            raise ValueError(f"{f['image']} does not match the manifest hash")
        start = time.perf_counter()
        image = decode(str(path))
        decode_seconds.append(time.perf_counter() - start)
        if image is None:
            raise ValueError(f"could not decode {path}")
        images.append(image)
    start = time.perf_counter()
    model = load(weights_path)
    load_seconds = time.perf_counter() - start
    mapping, _ = map_classes(model.names)

    def run(image):
        return model.predict(image, conf=conf, iou=NMS_IOU, imgsz=imgsz, classes=sorted(mapping),
                             agnostic_nms=agnostic_nms, augment=False, device="cpu", verbose=False)[0]

    start = time.perf_counter()
    for _ in range(warmup):
        run(images[0])
    warmup_seconds = time.perf_counter() - start
    if threads:
        import torch

        torch.set_num_threads(threads)  # after warm-up: predictor setup resets the count
    rows = []
    for (testset_id, f, _), image, decoded in zip(todo, images, decode_seconds):
        start = time.perf_counter()
        result = run(image)
        elapsed = time.perf_counter() - start
        rows.append({"id": f["id"], "testset_id": testset_id, "video": f["video"], "width": f["width"], "height": f["height"],
                     "seconds": elapsed, "decode_seconds": decoded, "detections": len(result.boxes),
                     "ultralytics_speed_ms": dict(getattr(result, "speed", {}) or {})})
    report = {"schema": FRAMES_SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "weights": Path(weights).as_posix(), "weights_sha256": sha256_file(weights_path),
              "settings": {"imgsz": imgsz, "conf": conf, "nms_iou": NMS_IOU, "agnostic_nms": agnostic_nms,
                           "classes": {str(k): v for k, v in mapping.items()}, "threads_requested": threads,
                           "warmup_runs": warmup, "split": "open", "limit": limit},
              "what_is_timed": "model.predict on an already decoded image (preprocess + inference + NMS), wall clock",
              "excluded": {"model_load_seconds": load_seconds, "warmup_seconds": warmup_seconds},
              "seconds_per_frame": time_stats([r["seconds"] for r in rows]),
              "png_decode_seconds_per_frame": time_stats([r["decode_seconds"] for r in rows]),
              "by_video": {v: time_stats([r["seconds"] for r in rows if r["video"] == v])
                           for v in sorted({r["video"] for r in rows})},
              "environment": environment(), "frames": rows}
    _write(output, report)
    return report


# ---------------------------------------------------------------- full clip, by stage

class _TimedCapture:
    """cv2.VideoCapture whose seeks and reads are added to a timer."""

    def __init__(self, capture, timer):
        self._capture, self._timer = capture, timer

    def _timed(self, name, *args):
        start = time.perf_counter()
        try:
            return getattr(self._capture, name)(*args)
        finally:
            self._timer["seconds"] += time.perf_counter() - start
            self._timer["calls"][name] = self._timer["calls"].get(name, 0) + 1

    def read(self):
        return self._timed("read")

    def set(self, *args):
        return self._timed("set", *args)

    def __getattr__(self, name):
        return getattr(self._capture, name)


class _TimedCv2:
    def __init__(self, cv2, timer):
        self._cv2, self._timer = cv2, timer

    def VideoCapture(self, *args):
        return _TimedCapture(self._cv2.VideoCapture(*args), self._timer)

    def __getattr__(self, name):
        return getattr(self._cv2, name)


@contextmanager
def instrument_tracking(tracking):
    """Wrap the tracking module's own decode, model load and per-frame track call; the loop itself is untouched."""
    record = {"decode": {"seconds": 0.0, "calls": {}}, "model_load_seconds": 0.0, "track_call_seconds": [],
              "ultralytics_speed_ms": []}
    original_class, original_cv2 = tracking.PlayerTracker, tracking._require_cv2

    class TimedTracker(original_class):
        def __init__(self, *args, **kwargs):
            start = time.perf_counter()
            super().__init__(*args, **kwargs)
            record["model_load_seconds"] += time.perf_counter() - start
            inner = getattr(self.model, "track", None)

            def track(*a, **k):
                results = inner(*a, **k)
                record["ultralytics_speed_ms"].append(dict(getattr(results[0], "speed", {}) or {}))
                return results

            if inner is not None:
                self.model.track = track

        def track_frame(self, *args, **kwargs):
            start = time.perf_counter()
            try:
                return super().track_frame(*args, **kwargs)
            finally:
                record["track_call_seconds"].append(time.perf_counter() - start)

    tracking.PlayerTracker = TimedTracker
    tracking._require_cv2 = lambda: _TimedCv2(original_cv2(), record["decode"])
    try:
        yield record
    finally:
        tracking.PlayerTracker, tracking._require_cv2 = original_class, original_cv2


def tracking_breakdown(stage_seconds, record):
    calls = record["track_call_seconds"]
    detector = sum(sum(v for v in s.values() if v) for s in record["ultralytics_speed_ms"]) / 1000.0
    other = stage_seconds - record["model_load_seconds"] - record["decode"]["seconds"] - sum(calls)
    return {
        "model_load_seconds": record["model_load_seconds"],
        "native_video_decode_seconds": record["decode"]["seconds"],
        "native_video_decode_calls": record["decode"]["calls"],
        "detect_and_track_seconds": sum(calls),
        "detect_and_track_first_call_seconds": calls[0] if calls else None,
        "detect_and_track_per_call_after_first": time_stats(calls[1:]),
        "other_seconds": other,
        "note": "model.track runs detection and the tracker (BoT-SORT with camera-motion compensation by default) in one "
                "call, so they are timed together. The first call includes predictor setup / warm-up.",
        "informational_ultralytics_detector_seconds": detector,
        "informational_note": "Sum of Ultralytics' own preprocess + inference + postprocess timers, which exclude the tracker "
                              "callback. What is left of detect_and_track is not measured separately and is NOT a tracker time."}


def call_main(main, argv, takes_argv):
    """Run a stage's command-line entry point with the given arguments."""
    if takes_argv:
        code = main(argv)
    else:
        saved = sys.argv
        sys.argv = [saved[0], *argv]
        try:
            code = main()
        finally:
            sys.argv = saved
    if code:
        raise RuntimeError(f"stage returned {code}")


def time_clip(video, start_seconds, duration_seconds, weights, output_dir, root=".", imgsz=CLIP_IMGSZ, overlay=True):
    root = Path(root)
    out = require_under_output(output_dir, root)
    if out.exists():
        raise ValueError(f"{out} exists; use a new directory")
    for path in (root / video, root / weights):
        if not path.is_file():
            raise ValueError(f"file not found: {path}")
    os.environ["YOLO_OFFLINE"] = "True"

    started = time.perf_counter()
    import cv2  # noqa: F401  imported up front so no stage pays for it
    import torch  # noqa: F401
    import ultralytics  # noqa: F401
    from ultralytics.utils import SETTINGS

    from . import ingest, team_colour, track_contact, track_positions, tracking, visualize

    if SETTINGS.get("sync"):
        SETTINGS.update({"sync": False})
    import_seconds = time.perf_counter() - started

    model = offline_yolo(root / weights)  # only to read class names; not part of any stage
    mapping, _ = map_classes(model.names)
    person_ids = [str(k) for k, v in sorted(mapping.items()) if v in PERSON_TARGETS]
    del model

    out.mkdir(parents=True)
    (out / ".gitignore").write_text("*.jpg\n*.png\n*.mp4\n", encoding="utf-8")
    frames_dir, manifest = out / "frames", out / "frames" / "manifest.json"
    tracks, cut = out / "tracks.json", out / "tracks-contact.json"
    team_input, teams = out / "team-input-no-camera.json", out / "teams.json"
    stages = {}
    report = {"schema": CLIP_SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "status": "running", "clip": {"video": Path(video).as_posix(), "start_seconds": start_seconds,
                                            "duration_seconds": duration_seconds},
              "weights": Path(weights).as_posix(), "weights_sha256": sha256_file(root / weights),
              "settings": {"imgsz": imgsz, "classes": [int(i) for i in person_ids], "sample_fps": CLIP_SAMPLE_FPS,
                           "tracking_cli_defaults": tracking.CLI_DEFAULTS},
              "python_import_seconds_excluded": import_seconds, "stages": stages,
              "not_timed": ["camera cache/chain/calibration (only run when the window has >= 2 anchors; diagnostic, the team "
                            "step does not use them)", "frozen-prediction and blind review page steps (review tooling)",
                            "pitch positions", "interpreter start-up (the real script starts one process per stage)"]}

    @contextmanager
    def stage(name, description):
        begin = time.perf_counter()
        yield
        stages[name] = {"seconds": time.perf_counter() - begin, "what": description}
        _write(out / "timing.json", report)
        print(f"{name}: {stages[name]['seconds']:.2f} s", flush=True)

    with stage("ingest", "videoanalyst.ingest: probe, video decode, sample at 5 fps, write JPEG frames and manifest"):
        call_main(ingest.main, [str(root / video), "--sample-fps", str(CLIP_SAMPLE_FPS), "--start-seconds",
                                 str(start_seconds), "--duration-seconds", str(duration_seconds), "--output-dir",
                                 str(frames_dir)], takes_argv=True)
    with instrument_tracking(tracking) as record:
        with stage("tracking", "videoanalyst.tracking: model load, native video decode again, detection + tracker, JSON"):
            call_main(tracking.main, [str(manifest), "--output-json", str(tracks), "--model", str(root / weights),
                                       "--image-size", str(imgsz), "--classes", *person_ids], takes_argv=True)
    stages["tracking"]["breakdown"] = tracking_breakdown(stages["tracking"]["seconds"], record)
    with stage("contact_cut", "videoanalyst.track_contact"):
        call_main(track_contact.main, ["--tracks", str(tracks), "--output", str(cut)], takes_argv=False)
    with stage("team_input", "role hints without a camera (as in run_team_review_clip.py)"):
        data = _read(cut)
        team_input.write_text(json.dumps({**data, "tracks": track_positions.roles_without_camera(data["tracks"])}),
                              encoding="utf-8")
    with stage("team_assignment", "videoanalyst.team_colour: re-reads the sampled JPEG frames (several passes) and assigns teams"):
        call_main(team_colour.main, ["--positions", str(team_input), "--frames-manifest", str(manifest), "--output",
                                      str(teams)], takes_argv=False)
    if overlay:
        with stage("overlay_video", "visualize.write_overlay_video: re-reads JPEG frames, draws boxes, H.264 via ffmpeg. "
                                    "NOT a step of run_team_review_clip.py; its colour table does not know team_colour's "
                                    "team values, so use this for timing only"):
            visualize.write_overlay_video(_read(manifest), _read(teams)["tracks"], out / "overlay.mp4", CLIP_SAMPLE_FPS)

    sampled = _read(manifest)
    review_total = sum(s["seconds"] for n, s in stages.items() if n != "overlay_video")
    total = sum(s["seconds"] for s in stages.values())
    seconds_of_video = (sampled["frames"][-1]["timestamp_seconds"] - sampled["frames"][0]["timestamp_seconds"]
                        + 1.0 / CLIP_SAMPLE_FPS)
    report.update(status="completed", sampled_frames=len(sampled["frames"]),
                  tracker_updates=len(record["track_call_seconds"]), source_metadata=sampled["metadata"],
                  totals={"pipeline_seconds_without_overlay": review_total, "pipeline_seconds_with_overlay": total,
                          "clip_seconds_covered": seconds_of_video,
                          "times_slower_than_real_time_without_overlay": review_total / seconds_of_video},
                  environment=environment())
    _write(out / "timing.json", report)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("frames", help="seconds per frame over the open test PNGs, one model")
    f.add_argument("--weights", required=True)
    f.add_argument("--output", required=True, help="new JSON under output/")
    f.add_argument("--testsets", nargs="+", default=list(DEFAULT_TESTSETS))
    f.add_argument("--imgsz", type=int, default=1280)
    f.add_argument("--conf", type=float, default=FIXED_CONF)
    f.add_argument("--agnostic-nms", action=argparse.BooleanOptionalAction, default=True)
    f.add_argument("--threads", type=int, help="torch threads (default: what Ultralytics sets)")
    f.add_argument("--warmup", type=int, default=WARMUP_RUNS)
    f.add_argument("--limit", type=int, help="smoke test: only the first N open frames")
    c = sub.add_parser("clip", help="one clip, by pipeline stage")
    c.add_argument("--video", required=True)
    c.add_argument("--start-seconds", type=float, required=True)
    c.add_argument("--duration-seconds", type=float, default=30.0)
    c.add_argument("--weights", required=True)
    c.add_argument("--output-dir", required=True, help="new directory under output/")
    c.add_argument("--imgsz", type=int, default=CLIP_IMGSZ)
    c.add_argument("--overlay", action=argparse.BooleanOptionalAction, default=True)
    for command in (f, c):
        command.add_argument("--root", default=".")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "frames":
            r = time_frames(a.weights, a.output, a.testsets, a.root, a.imgsz, a.conf, a.agnostic_nms, a.threads,
                            a.warmup, a.limit)
            s = r["seconds_per_frame"]
            print(f"n={s['n']} median {s['median']:.3f} mean {s['mean']:.3f} p90 {s['p90']:.3f} s/frame; torch threads "
                  f"{r['environment']['torch_threads']} -> {a.output}")
        else:
            r = time_clip(a.video, a.start_seconds, a.duration_seconds, a.weights, a.output_dir, a.root, a.imgsz, a.overlay)
            print(json.dumps(r["totals"]))
    except (OSError, ValueError, KeyError, RuntimeError, SystemExit) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
