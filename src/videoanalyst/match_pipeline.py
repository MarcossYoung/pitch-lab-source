"""One command from a match video to per-chunk detection, tracking, teams, preview and, where the manual inputs exist, pitch positions.

MANUAL-ASSISTED: see MANUAL_ASSISTED below; every JSON output, README and preview frame carries the label.

  python -m videoanalyst.match_pipeline --config configs/<match>.json --clip 544 574 --output-dir output/pipeline/<new>   (one clip)
  python -m videoanalyst.match_pipeline --config configs/<match>.json --output-dir output/pipeline/<new>                  (full match)
  --device 0 runs the detector (tracking and the camera's detection cache) on that GPU; the default is cpu. SIFT and every other step stay on
  the CPU. A config with "video_first_frame" points at a verified segment of the match video (see video_source).
  add --plan-only for the chunk count and a time estimate without processing.

Chunks come from videoanalyst.segments (or any --segments file). Each is processed alone: track ids are namespaced by chunk, identities are
never linked across chunks, and team clusters are anonymous per chunk. A camera is built only from manual anchors inside the chunk; nothing
is copied from a neighbouring chunk. Running the same command again resumes: a completed stage is skipped only if its inputs, settings,
stage code and own output files still hash the same. A changed run (video, weights, corpus, config or segments) needs a fresh folder.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import segments as seg
from .detection_testset import offline_yolo, sha256_file
from .detector_score import PERSON_TARGETS, map_classes
from .detector_timing import (CLIP_IMGSZ, CLIP_SAMPLE_FPS, call_main, environment, instrument_tracking, require_under_output,
                              tracking_breakdown)
from .track_positions import USABLE, roles_without_camera

LABEL = "manual-assisted"
MANUAL_ASSISTED = [
    "pitch anchor clicks (the anchor corpus) wherever a camera or pitch position is produced",
    "pitch size and in-goal depths recorded in that corpus (Miami: derived from dead-ball clicks, side B from 1 sample)",
    "thresholds chosen by hand on earlier footage: camera gate, contact cut, tracker preset, team colour",
    "team naming and team corrections: NONE applied by this runner (clusters stay anonymous)",
    "referee: the Miami v Houston yellow-shirt colour rule",
    "play periods typed into the match config",
]
RUN_SCHEMA = "match-pipeline-run-v1"
CAMERA_CONF = 0.10          # detector cut of the camera mask cache (docs/POSITIONING_PIPELINE.md); clip_camera masks boxes >= 0.25
MIN_CHUNK_ANCHORS = 2       # one anchor only extrapolates, which is never used for positions
TEAM_ALIGNMENT = "unaligned: team 0/1 are anonymous clusters of THIS chunk only and may swap between chunks"
STAGES = ("ingest", "tracking", "contact_cut", "camera", "positions", "teams", "preview")
FOLDERS = {name: f"{i:02d}_{name}" for i, name in enumerate(STAGES, 1)}
BLOCKED_BY = {"ingest": (), "tracking": ("ingest",), "contact_cut": ("tracking",), "camera": ("ingest",),
              "positions": ("contact_cut",), "teams": ("contact_cut",), "preview": ("contact_cut",)}
UPSTREAM = {"ingest": (), "tracking": ("ingest",), "contact_cut": ("tracking",), "camera": ("ingest",),
            "positions": ("contact_cut", "camera"), "teams": ("contact_cut", "positions"),
            "preview": ("contact_cut", "positions", "teams")}
STAGE_CODE = {"ingest": ("ingest.py", "video_source.py"), "tracking": ("tracking.py", "detection.py", "video_source.py"), "contact_cut": ("track_contact.py",),
              "camera": ("clip_camera.py", "frame_identity.py", "tracking_proxy.py", "pitch_prefilter.py", "video_source.py"),
              "positions": ("track_positions.py", "pitch_filter.py", "clip_camera.py"),
              "teams": ("team_colour.py", "track_positions.py"), "preview": ("positions_preview.py",)}
BEST_OUTPUT = {"ingest": "manifest.json", "tracking": "tracks.json", "contact_cut": "tracks-contact.json",
               "camera": "cal/cameras.json", "positions": "positions.json", "teams": "teams.json", "preview": "preview.mp4"}
NOT_OUTPUTS = ("status.json", "stage.log", "seam-check.json")
GPU_STAGES = ("tracking", "camera")     # the only stages that run the model on the chosen device
RSS_SAMPLE_SECONDS = 0.05


class ResumeMismatch(RuntimeError):
    pass


# ---------------------------------------------------------------- small helpers

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_atomic(path, data):
    """A crash leaves either the old file or the new one, never part of one."""
    write_text_atomic(path, json.dumps(data, indent=1) + "\n")


def write_text_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def code_version(root):
    def git(*args):
        try:
            done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
        except OSError:
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def normalise_device(device):
    """"cpu", or one GPU index as a string ("0"). "cuda" and "cuda:N" are accepted; a list of GPUs is not."""
    text = str(device).strip().lower()
    if text == "cpu":
        return "cpu"
    index = "0" if text == "cuda" else text.removeprefix("cuda:")
    if not index.isdigit():
        raise ValueError(f"--device must be cpu or one GPU index such as 0, not {device!r}")
    return str(int(index))


def describe_device(device):
    """What goes into the run manifest. Raises if a GPU was asked for and torch cannot use it: nothing falls back to the CPU."""
    if device == "cpu":
        return {"requested": "cpu", "gpu": None}
    import torch

    if not torch.cuda.is_available() or int(device) >= torch.cuda.device_count():
        raise ValueError(f"--device {device}: torch {torch.__version__} cannot use that GPU")
    properties = torch.cuda.get_device_properties(int(device))
    return {"requested": device, "gpu": {"name": properties.name, "total_memory_bytes": int(properties.total_memory),
                                         "torch_cuda_version": torch.version.cuda,
                                         "visible_gpu_count": torch.cuda.device_count()}}


@contextlib.contextmanager
def stage_memory(device, name):
    """Fills the yielded record with the stage's peak memory, or says that it was not measured."""
    record, stop, process, thread, cuda = {}, threading.Event(), None, None, None
    try:
        import psutil

        process = psutil.Process()
    except ImportError:
        pass
    if process is not None:
        peak = [process.memory_info().rss]

        def sample():
            while not stop.wait(RSS_SAMPLE_SECONDS):
                peak[0] = max(peak[0], process.memory_info().rss)

        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
    why = "device is cpu" if device == "cpu" else "this stage does not use the GPU" if name not in GPU_STAGES else None
    if why is None:
        try:
            import torch

            torch.cuda.reset_peak_memory_stats(int(device))
            cuda = torch.cuda
        except Exception as exc:     # measuring must never fail a stage
            why = f"{type(exc).__name__}: {exc}"
    try:
        yield record
    finally:
        if thread is None:
            record.update(peak_rss_bytes=None, rss_note="not measured: psutil is not installed")
        else:
            stop.set()
            thread.join()
            record.update(peak_rss_bytes=max(peak[0], process.memory_info().rss),
                          rss_note=f"this process only, sampled every {RSS_SAMPLE_SECONDS} s; includes memory kept from earlier stages")
        record.update(cuda_max_allocated_bytes=None, cuda_max_reserved_bytes=None, cuda_note=f"not measured: {why}")
        if cuda is not None:
            try:
                record.update(cuda_max_allocated_bytes=int(cuda.max_memory_allocated(int(device))),
                              cuda_max_reserved_bytes=int(cuda.max_memory_reserved(int(device))),
                              cuda_note="torch allocator only; the CUDA context and non-torch memory are not included")
            except Exception as exc:
                record["cuda_note"] = f"not measured: {type(exc).__name__}: {exc}"


def module_hashes(names):
    folder = Path(__file__).parent
    return {n: sha256_file(folder / n) for n in names}


def load_config(path):
    config = read_json(path)
    missing = [k for k in ("match_id", "video", "play_periods", "anchor_corpus", "referee_rule", "seek_numbering", "weights")
               if k not in config]
    if missing:
        raise ValueError(f"{path} is missing {missing}")
    if config["seek_numbering"] not in ("verified-stable", "unstable", "unverified"):
        raise ValueError("seek_numbering must be verified-stable, unstable or unverified")
    offset = config.get("video_first_frame", 0)     # no setdefault: it would change the config hash of every run
    if not isinstance(offset, int) or offset < 0:
        raise ValueError("video_first_frame must be a whole number of frames, 0 or more")
    config.setdefault("imgsz", CLIP_IMGSZ)
    config.setdefault("sample_fps", CLIP_SAMPLE_FPS)
    return config


def chunk_anchors(corpus, segment):
    """Manual anchors inside the chunk. The end time is included here (unlike samples): an anchor is a calibration input, and a click exactly on
    a boundary brackets the chunks on both sides."""
    return [a for a in corpus["anchors"] if segment["start_s"] <= float(a["frame_time_seconds"]) <= segment["end_s"]]


def has_in_goal_depths(corpus):
    system = corpus.get("coordinate_system", {})
    return all(system.get(k) is not None for k in ("in_goal_depth_a_m", "in_goal_depth_b_m"))


def estimate(config, selected, root="."):
    per_30 = config.get("measured_seconds_per_30s")
    corpus = read_json(Path(root) / config["anchor_corpus"]) if config.get("anchor_corpus") else None
    with_camera = [s["id"] for s in selected if corpus and len(chunk_anchors(corpus, s)) >= MIN_CHUNK_ANCHORS]
    video_s = sum(s["end_s"] - s["start_s"] for s in selected)
    return {"chunks": len(selected), "video_seconds": video_s,
            "estimated_seconds_without_camera": None if per_30 is None else round(per_30 * video_s / 30.0),
            "measured_seconds_per_30s": per_30, "measured_source": config.get("measured_source"),
            "chunks_with_enough_anchors_for_camera": with_camera,
            "chunks_that_could_get_positions": with_camera if corpus and has_in_goal_depths(corpus) else [],
            "note": "The estimate EXCLUDES camera and positions. Camera chunks add a second detector pass over the chain frames, the SIFT "
                    "chain and calibration; that time has not been measured."}


def annotate_output(path, chunk_id, extra=None):
    """Adds the run label and, to track rows, chunk-namespaced ids. Original ids are kept: later stages need them."""
    data = read_json(path)
    data.update({"run_label": LABEL, "chunk_id": chunk_id, **(extra or {})})
    rows = data.get("tracks")
    if isinstance(rows, list):
        for r in rows:
            r["chunk_id"] = chunk_id
            r["track_uid"] = f"{chunk_id}:{r['track_id']}"
            if "segment_id" in r:
                r["segment_uid"] = None if r["segment_id"] is None else f"{chunk_id}:{r['segment_id']}"
            if "team" in r:
                r["team_uid"] = f"{chunk_id}:team{r['team']}" if r["team"] in (0, 1) else None
    Path(path).write_text(json.dumps(data), encoding="utf-8")
    return data


class Chunk:
    def __init__(self, run, segment):
        self.run, self.segment, self.id = run, segment, segment["id"]
        self.dir = run.out / "chunks" / segment["id"]
        self.status = {}

    def folder(self, stage):
        return self.dir / FOLDERS[stage]

    def file(self, stage, name=None):
        return self.folder(stage) / (name or BEST_OUTPUT[stage])

    def done(self, stage):
        return self.status.get(stage, {}).get("status") == "completed"


class Run:
    def __init__(self, root, out, config, video_sha, weights_sha, device="cpu"):
        self.root, self.out, self.config = Path(root).resolve(), out, config
        self.device = device
        self.video_first_frame = config.get("video_first_frame", 0)
        self.video = self.root / config["video"]
        self.weights = self.root / config["weights"]
        self.video_sha, self.weights_sha = video_sha, weights_sha
        self.corpus_path = self.root / config["anchor_corpus"] if config.get("anchor_corpus") else None
        self.corpus = read_json(self.corpus_path) if self.corpus_path else None
        self.code = code_version(self.root)
        self._person_ids = None

    def person_ids(self):
        if self._person_ids is None:
            mapping, _ = map_classes(offline_yolo(self.weights).names)     # offline_yolo also turns downloads and telemetry off
            self._person_ids = [k for k, v in sorted(mapping.items()) if v in PERSON_TARGETS]
        return self._person_ids


# ---------------------------------------------------------------- what each stage needs
# check_<stage>(chunk) -> ("run", params, {name: input file}) or (status, reason).

def check_ingest(c):
    return "run", {"start_s": c.segment["start_s"], "end_s": c.segment["end_s"], "sample_fps": c.run.config["sample_fps"],
                   "interval": "half-open", "video_sha256": c.run.video_sha}, {}


def check_tracking(c):
    from .tracking import CLI_DEFAULTS

    settings = {**CLI_DEFAULTS, "tracker_config": Path(CLI_DEFAULTS["tracker_config"]).name}
    return "run", {"imgsz": c.run.config["imgsz"], "weights_sha256": c.run.weights_sha, "device": c.run.device, **settings}, {
        "frames": c.file("ingest"), "tracker_config": Path(CLI_DEFAULTS["tracker_config"])}


def check_contact_cut(c):
    return "run", {}, {"tracks": c.file("tracking")}


def check_camera(c):
    run = c.run
    if run.corpus is None:
        return "unavailable", "this match has no manual anchor corpus"
    inside = chunk_anchors(run.corpus, c.segment)
    if len(inside) < MIN_CHUNK_ANCHORS:
        return "unavailable", (f"{len(inside)} manual anchor(s) inside the chunk; the chain needs at least {MIN_CHUNK_ANCHORS}. "
                               "No neighbouring calibration is copied or held.")
    from .frame_identity import default_image_dir
    from .pitch_prefilter import ANCHOR_SEARCH_PAD

    labels = sorted(int(a["frame_index"]) for a in inside)
    images = default_image_dir(run.corpus_path) / "manifest.json"
    saved = {int(f["frame_index"]) for f in read_json(images)["frames"]} if images.is_file() else set()
    if set(labels) - saved:
        return "unavailable", f"no saved clean image for anchor(s) {sorted(set(labels) - saved)}, so they cannot be placed by picture"
    manifest = read_json(c.file("ingest"))
    first = int(round(manifest["start_seconds"] * manifest["metadata"]["fps"]))
    samples = [f["source_frame_index"] for f in manifest["frames"]]
    stable = run.config["seek_numbering"] == "verified-stable"
    pad = 0 if stable else ANCHOR_SEARCH_PAD     # on other files an anchor's picture can sit some frames after its label
    last = max(samples[-1], labels[-1] + pad)
    inputs = {"frames": c.file("ingest"), "corpus": run.corpus_path, "anchor_images": images}
    holdouts = []
    if run.config.get("reference_annotation"):
        inputs["reference_annotation"] = run.root / run.config["reference_annotation"]
        holdouts = [int(e["frame_index"]) for e in read_json(inputs["reference_annotation"])["calibrations"]]
    # step 3 (the documented Miami command) only if every picture that must be found lies on that grid
    needed = samples + [x for x in labels + holdouts if first <= x <= last] + [last]
    step = 3 if stable and all((x - first) % 3 == 0 for x in needed) else 1
    step = run.config.get("camera_step") or step
    return "run", {"first_frame": first, "last_frame": last, "step": step, "anchor_labels_in_chunk": labels,
                   "imgsz": run.config["imgsz"], "conf": CAMERA_CONF, "weights_sha256": run.weights_sha,
                   "video_sha256": run.video_sha, "device": run.device}, inputs


def check_positions(c):
    if c.run.corpus is None:
        return "unavailable", "this match has no manual anchor corpus"
    if not c.done("camera"):
        camera = c.status["camera"]
        return "unavailable", f"no camera for this chunk (camera stage {camera['status']}: {camera.get('reason')})"
    if not c.status["camera"]["counts"].get("usable_sample_frames"):
        return "unavailable", "the camera ran but no sampled frame has a usable calibration (gate rejected or unavailable)"
    if not has_in_goal_depths(c.run.corpus):
        return "unavailable", "the anchor corpus records no in-goal depths (in_goal_depth_a_m / _b_m); depths are never assumed"
    return "run", {}, {"tracks": c.file("contact_cut"), "cameras": c.file("camera"), "corpus": c.run.corpus_path,
                       "frames": c.file("ingest")}


def check_teams(c):
    if c.status["tracking"]["counts"].get("zero_detections"):
        return "unavailable", "zero detections in this chunk"
    source = "positions" if c.done("positions") else "contact_cut"
    return "run", {"input_from": source, "referee_rule": c.run.config["referee_rule"]}, {
        "rows": c.file(source), "frames": c.file("ingest")}


def check_preview(c):
    source = "teams" if c.done("teams") else "positions" if c.done("positions") else "contact_cut"
    return "run", {"input_from": source, "sample_fps": c.run.config["sample_fps"],
                   "referee_rule": c.run.config["referee_rule"]}, {"rows": c.file(source), "frames": c.file("ingest")}


# ---------------------------------------------------------------- running each stage (the real entry points)
# run_<stage>(chunk, folder, params) -> counts. Tests replace these; nothing else in the runner loads a model or decodes video.

def offset_args(run):
    """Empty for an ordinary video, so its commands are unchanged."""
    return ["--video-first-frame", str(run.video_first_frame)] if run.video_first_frame else []


def run_ingest(c, folder, params):
    from . import ingest

    call_main(ingest.main, [str(c.run.video), "--sample-fps", str(params["sample_fps"]), "--start-seconds", str(params["start_s"]),
                            "--duration-seconds", str(params["end_s"] - params["start_s"]), "--end-exclusive",
                            "--output-dir", str(folder), *offset_args(c.run)], takes_argv=True)
    manifest = annotate_output(folder / "manifest.json", c.id)
    frames = manifest["frames"]
    if not frames:
        raise RuntimeError("no frame was sampled (is the segment past the end of the video?)")
    wanted = (params["end_s"] - params["start_s"]) * params["sample_fps"]
    return {"sampled_frames": len(frames), "expected_about": round(wanted), "short": len(frames) < int(wanted) - 1,
            "first_source_frame": frames[0]["source_frame_index"], "last_source_frame": frames[-1]["source_frame_index"]}


def run_tracking(c, folder, params):
    from . import tracking

    ids = c.run.person_ids()
    out = folder / "tracks.json"
    started = time.perf_counter()
    with instrument_tracking(tracking) as record:
        call_main(tracking.main, [str(c.file("ingest")), "--output-json", str(out), "--model", str(c.run.weights), "--image-size",
                                  str(params["imgsz"]), "--classes", *map(str, ids), "--device", params["device"]],
                  takes_argv=True)
    breakdown = tracking_breakdown(time.perf_counter() - started, record)
    return {**tracking_counts(annotate_output(out, c.id)["tracks"], read_json(c.file("ingest"))),
            "tracker_updates": len(record["track_call_seconds"]), "classes": ids,
            "detect_and_track_seconds": breakdown["detect_and_track_seconds"]}


def tracking_counts(rows, manifest):
    seen = {r["frame_index"] for r in rows}
    return {"observations": len(rows), "tracks": len({r["track_id"] for r in rows}), "zero_detections": not rows,
            "frames_without_detections": sum(f["sample_index"] not in seen for f in manifest["frames"])}


def run_contact_cut(c, folder, params):
    from . import track_contact

    out = folder / "tracks-contact.json"
    call_main(track_contact.main, ["--tracks", str(c.file("tracking")), "--output", str(out)], takes_argv=False)
    return annotate_output(out, c.id)["contact_summary"]


def run_camera(c, folder, params):
    from . import clip_camera, tracking_proxy

    ids = c.run.person_ids()
    cache, chain, cal = folder / "detections-native.json", folder / "chain.json", folder / "cal"
    parts, started = {}, time.perf_counter()
    tracking_proxy.cache_detections(c.run.video, params["first_frame"], params["last_frame"], c.run.weights, params["imgsz"],
                                    params["conf"], ids, True, cache, step=params["step"], device=params["device"],
                                    video_first_frame=c.run.video_first_frame)
    parts["detection_cache"], started = time.perf_counter() - started, time.perf_counter()
    call_main(clip_camera.main, ["chain", "--video", str(c.run.video), "--first-frame", str(params["first_frame"]), "--last-frame",
                                 str(params["last_frame"]), "--step", str(params["step"]), "--detections-cache", str(cache),
                                 "--output", str(chain), *offset_args(c.run)], takes_argv=False)
    parts["chain"], started = time.perf_counter() - started, time.perf_counter()
    argv = ["calibrate", "--chain", str(chain), "--corpus", str(c.run.corpus_path), "--output-dir", str(cal), "--video",
            str(c.run.video), "--frames-manifest", str(c.file("ingest")), *offset_args(c.run)]
    if c.run.config.get("reference_annotation"):
        argv += ["--annotation", str(c.run.root / c.run.config["reference_annotation"])]
    call_main(clip_camera.main, argv, takes_argv=False)
    parts["calibrate"] = time.perf_counter() - started
    cameras = annotate_output(cal / "cameras.json", c.id)
    return {**camera_counts(cameras, read_json(c.file("ingest")), params["anchor_labels_in_chunk"]), "seconds_by_part": parts}


def camera_counts(cameras, manifest, labels_in_chunk):
    frames = cameras["frames"]
    samples = [frames.get(str(f["source_frame_index"])) for f in manifest["frames"]]
    placed = (cameras.get("anchor_placement") or {}).get("anchors", {})
    return {"chain_frame_statuses": dict(Counter(v["status"] for v in frames.values())),
            "sample_frame_statuses": dict(Counter("not_on_chain" if v is None else v["status"] for v in samples)),
            "usable_sample_frames": sum(v is not None and v["status"] in USABLE and v.get("pitch_to_pixel") is not None
                                        for v in samples),
            "sample_frames": len(samples), "anchors_in_chunk": len(labels_in_chunk),
            "anchors_outside_chunk_on_chain": sorted(int(k) for k in placed if int(k) not in labels_in_chunk)}


def run_positions(c, folder, params):
    from . import track_positions

    out = folder / "positions.json"
    call_main(track_positions.main, ["--tracks", str(c.file("contact_cut")), "--cameras", str(c.file("camera")), "--corpus",
                                     str(c.run.corpus_path), "--frames-manifest", str(c.file("ingest")), "--output", str(out)],
              takes_argv=False)
    data = annotate_output(out, c.id)
    unavailable = [r for r in data["tracks"] if r["position_status"] != "projected"]
    return {**data["summary"], "unavailable": len(unavailable),
            "unavailable_by_camera_status": dict(Counter(str(r["camera_status"]) for r in unavailable))}


def team_input_file(c, folder, params):
    """The positions file, or the contact-cut tracks with the no-camera role hints (no touchline-person filter)."""
    if params["input_from"] == "positions":
        return c.file("positions")
    data = read_json(c.file("contact_cut"))
    path = folder / "input-no-camera.json"
    path.write_text(json.dumps({**data, "tracks": roles_without_camera(data["tracks"]),
                                "note": "NO CAMERA: no touchline-person filter and no positions."}), encoding="utf-8")
    return path


def kit_colours(rows, frames_by_index):
    """Median torso colour of each anonymous team in this chunk, recorded so chunks can be aligned later. Nothing is aligned here."""
    import cv2
    import numpy as np

    from .team_colour import extract_pixels

    by_obs = {}
    extract_pixels(rows, frames_by_index, by_obs)
    pixels = {0: [], 1: []}
    for r in rows:
        px = by_obs.get((r["frame_index"], r["track_id"]))
        if px is not None and r.get("team") in pixels and r.get("role_hint") == "pitch_participant":
            pixels[r["team"]].append(px)
    out = {}
    for team, sets in pixels.items():
        if sets:
            lab = np.median(np.vstack(sets), axis=0)
            blue, green, red = cv2.cvtColor(np.uint8([[np.clip(np.round(lab), 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0]
            out[f"team{team}"] = {"opencv_lab_median": [round(float(v), 1) for v in lab], "rgb_hex": f"#{red:02x}{green:02x}{blue:02x}",
                                  "observations": len(sets)}
    return out


def run_teams(c, folder, params):
    from . import team_colour

    source, out = team_input_file(c, folder, params), folder / "teams.json"
    call_main(team_colour.main, ["--positions", str(source), "--frames-manifest", str(c.file("ingest")), "--output", str(out)],
              takes_argv=False)
    manifest = read_json(c.file("ingest"))
    kits = kit_colours(read_json(out)["tracks"], {i: f["path"] for i, f in enumerate(manifest["frames"])})
    data = annotate_output(out, c.id, {"team_alignment": TEAM_ALIGNMENT, "team_names": None, "team_kit_colours": kits,
                                       "referee_rule": params["referee_rule"], "positions_available": params["input_from"] == "positions"})
    rows = data["tracks"]
    players = [r for r in rows if r.get("role_hint") == "pitch_participant"]
    return {"observations": len(rows), "role_hint": dict(Counter(r.get("role_hint") for r in rows)),
            "player_observations_by_team": {str(k): v for k, v in Counter(r.get("team") for r in players).items()},
            "player_observations_without_team": sum(r.get("team") is None for r in players), "kit_colours": kits,
            "input_from": params["input_from"]}


def preview_banner(chunk_id, rule):
    lines = [f"MANUAL-ASSISTED  |  chunk {chunk_id}", "team 0/1: anonymous, this chunk only (may swap between chunks)"]
    if not rule.get("validated_for_this_match"):
        lines.append("referee colour rule is Miami v Houston yellow: NOT VALIDATED for this match")
    return lines


def run_preview(c, folder, params):
    from . import positions_preview

    source = c.file(params["input_from"])
    if params["input_from"] == "contact_cut":
        data = read_json(source)
        source = folder / "preview-input.json"
        source.write_text(json.dumps({**data, "tracks": roles_without_camera(data["tracks"])}), encoding="utf-8")
    result = positions_preview.render(source, c.file("ingest"), folder / "preview.mp4", params["sample_fps"],
                                      banner=preview_banner(c.id, params["referee_rule"]))
    if not (folder / "preview.mp4").is_file() or not (folder / "preview.mp4").stat().st_size:
        raise RuntimeError("the preview video was not written")
    return {"frames": result["frames"], "input_from": params["input_from"]}


def run_seam_check(c, previous):
    """On files whose seek numbering is not verified: where, in the previous chunk's read-forward numbering, is this chunk's first picture?"""
    import cv2

    from .frame_identity import match_pictures
    from .pitch_prefilter import ANCHOR_SEARCH_PAD, SAMPLE_MATCH_MAX_DIFF

    before, here = read_json(previous.file("ingest")), read_json(c.file("ingest"))
    first = here["frames"][0]
    seek = int(round(before["start_seconds"] * before["metadata"]["fps"]))
    differences, _ = match_pictures(c.run.video, seek, first["source_frame_index"] + ANCHOR_SEARCH_PAD,
                                    {"seam": cv2.imread(first["path"])}, video_first_frame=c.run.video_first_frame)
    found = min(differences["seam"], key=differences["seam"].get)
    return seam_record(previous.id, before["frames"][-1]["source_frame_index"], first["source_frame_index"], found,
                       differences["seam"][found], SAMPLE_MATCH_MAX_DIFF)


def seam_record(previous_id, previous_last, first_number, found, difference, max_difference):
    if difference > max_difference:
        return {"status": "not_found", "previous_chunk": previous_id, "best_difference": difference}
    return {"status": "checked", "previous_chunk": previous_id, "offset_frames": found - first_number,
            "frames_between_pictures": found - previous_last, "expected_if_stable": first_number - previous_last,
            "pictures_overlap": found <= previous_last, "difference": difference}


CHECKS = {name: globals()[f"check_{name}"] for name in STAGES}
RUNNERS = {**{name: globals()[f"run_{name}"] for name in STAGES}, "seam": run_seam_check}


# ---------------------------------------------------------------- stage bookkeeping

def output_hashes(folder):
    return {p.relative_to(folder).as_posix(): sha256_file(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name not in NOT_OUTPUTS and p.suffix != ".tmp"}


def load_status(folder):
    path = folder / "status.json"
    try:
        return read_json(path) if path.is_file() else None
    except ValueError:
        return None


def process_stage(c, name, runners, log=print):
    """Runs or skips one stage and records it. Only a ResumeMismatch (or an interrupt) leaves this function."""
    folder = c.folder(name)
    previous = load_status(folder)
    completed = previous if previous and previous.get("status") == "completed" else None
    # a completed stage may be replaced only if something upstream of it was produced after it
    stale = bool(completed) and any(c.status.get(u, {}).get("recorded_ns", 0) > completed["recorded_ns"] for u in UPSTREAM[name])

    def refuse(why):
        raise ResumeMismatch(f"chunk {c.id}, stage {name}: {why} since it completed. Use a fresh --output-dir.")

    def record(status, **fields):
        data = {"stage": name, "chunk_id": c.id, "run_label": LABEL, "status": status, **fields, "recorded_ns": time.time_ns(),
                "recorded_utc": now_utc(), "code": c.run.code}
        write_json_atomic(folder / "status.json", data)
        c.status[name] = data
        return data

    def clear():
        if folder.exists():
            shutil.rmtree(folder)     # only ever an incomplete or superseded stage folder of this run
        folder.mkdir(parents=True)

    def not_run(status, reason):
        if completed and not stale:
            refuse(f"it can no longer run ({reason}); something changed")
        # keep an identical earlier record, so resuming does not make downstream stages look older than this one
        if previous and (previous.get("status"), previous.get("reason")) == (status, reason):
            c.status[name] = previous
            return previous
        clear()
        return record(status, reason=reason)

    blocked = [u for u in BLOCKED_BY[name] if not c.done(u)]
    if blocked:
        return not_run("blocked", f"needs completed stage(s) {', '.join(blocked)}")
    started = time.perf_counter()
    try:
        decision = CHECKS[name](c)
        if decision[0] != "run":
            return not_run(*decision)
        _, params, inputs = decision
        input_hashes = {k: sha256_file(v) for k, v in inputs.items()}
        key = digest({"stage": name, "params": params, "inputs": input_hashes, "code": module_hashes(STAGE_CODE[name])})
        if completed:
            same_key = completed.get("key") == key
            if same_key and output_hashes(folder) == completed.get("outputs"):
                c.status[name] = completed
                log(f"  {name}: already completed, skipped")
                return completed
            if not stale:
                refuse("its own output files changed" if same_key else "its inputs, settings or code changed")
        clear()
        record("running", key=key, params=params, input_sha256=input_hashes)
        stage_log = folder / "stage.log"
        with stage_memory(c.run.device, name) as memory:
            with stage_log.open("w", encoding="utf-8") as handle, contextlib.redirect_stdout(handle):
                counts = runners[name](c, folder, params)
        done = record("completed", key=key, params=params, input_sha256=input_hashes, outputs=output_hashes(folder),
                      counts=counts, seconds=time.perf_counter() - started, memory=memory)
        log(f"  {name}: completed in {done['seconds']:.1f} s")
        return done
    except ResumeMismatch:
        raise
    except (Exception, SystemExit) as exc:     # stage entry points use SystemExit; one failed stage must not stop other chunks
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "stage.log").open("a", encoding="utf-8") as handle:
            handle.write(traceback.format_exc())
        log(f"  {name}: FAILED: {exc}")
        return record("failed", reason=f"{type(exc).__name__}: {exc}", seconds=time.perf_counter() - started)


def chunk_state(statuses):
    """One word for a chunk from its stage records."""
    if not statuses:
        return "not_run"
    if any(s["status"] == "failed" for s in statuses.values()):
        return "failed"
    if len(statuses) < len(STAGES) or any(s["status"] == "running" for s in statuses.values()):
        return "incomplete"
    return "ok_zero_detections" if statuses["tracking"].get("counts", {}).get("zero_detections") else "ok"


def process_chunk(c, runners, previous=None, log=print):
    for name in STAGES:
        process_stage(c, name, runners, log)
        if name == "ingest" and c.done("ingest") and previous is not None and c.run.config["seek_numbering"] != "verified-stable":
            seam_path = c.folder("ingest") / "seam-check.json"
            earlier = load_status(previous.folder("ingest"))
            if not seam_path.is_file() and earlier and earlier.get("status") == "completed":
                try:
                    result = runners["seam"](c, previous)
                except (Exception, SystemExit) as exc:
                    result = {"status": "error", "previous_chunk": previous.id, "reason": str(exc)}
                write_json_atomic(seam_path, result)
    write_chunk_readme(c)


def write_chunk_readme(c):
    s = c.segment
    lines = [f"# Chunk {c.id}: {s['start_s']:g} to {s['end_s']:g} s, half-open ({LABEL})", "",
             f"Match `{c.run.config['match_id']}`, segment source `{s['source']}`. One version of each stage per run folder.",
             "Track and segment ids hold inside this chunk only (`track_uid`, `segment_uid`); identities are not linked across chunks.",
             f"Teams: {TEAM_ALIGNMENT}. No team names or corrections are applied.",
             f"Referee rule: {c.run.config['referee_rule']['note']}", "", "| Folder | Status | Best output | Note |", "|---|---|---|---|"]
    for name in STAGES:
        state = c.status.get(name, {"status": "not_run"})
        best = f"`{BEST_OUTPUT[name]}`" if state["status"] == "completed" else ""
        lines.append(f"| `{FOLDERS[name]}/` | {state['status']} | {best} | {_cell(state.get('reason', ''))} |")
    lines += ["", "Manual or hand-set:", *[f"- {item}" for item in MANUAL_ASSISTED], ""]
    write_text_atomic(c.dir / "README.md", "\n".join(lines))


def _cell(text):
    return " ".join(str(text).split()).replace("|", "/")


# ---------------------------------------------------------------- run manifest and match summary

def summarise(run, planned):
    """Match summary from the status files on disk, so it covers every invocation of this run folder."""
    rows = []
    for s in planned:
        c = Chunk(run, s)
        stages = {n: st for n in STAGES if (st := load_status(c.folder(n)))}
        counts = {n: st.get("counts", {}) for n, st in stages.items() if st["status"] == "completed"}
        seam_path = c.folder("ingest") / "seam-check.json"
        rows.append({
            **s, "state": chunk_state(stages),
            "stages": {n: {"status": st["status"], "seconds": st.get("seconds"), "reason": st.get("reason"),
                           "counts": st.get("counts"), "code": st.get("code"), "memory": st.get("memory")}
                       for n, st in stages.items()},
            "seconds": sum(st.get("seconds") or 0.0 for st in stages.values()),
            "sampled_frames": counts.get("ingest", {}).get("sampled_frames"),
            "observations": counts.get("tracking", {}).get("observations"),
            "frames_without_detections": counts.get("tracking", {}).get("frames_without_detections"),
            "zero_detections": counts.get("tracking", {}).get("zero_detections"),
            "tracker_updates": counts.get("tracking", {}).get("tracker_updates"),
            "usable_camera_sample_frames": counts.get("camera", {}).get("usable_sample_frames", 0),
            "positions_projected": counts.get("positions", {}).get("projected", 0),
            "players_without_team": counts.get("teams", {}).get("player_observations_without_team"),
            "team_kit_colours": counts.get("teams", {}).get("kit_colours"),
            "seam_check": read_json(seam_path) if seam_path.is_file() else None})

    def total(key):
        return sum(r[key] or 0 for r in rows)

    run_rows = [r for r in rows if r["state"] != "not_run"]
    observations, projected = total("observations"), total("positions_projected")
    totals = {"chunks_planned": len(rows), "chunk_states": dict(Counter(r["state"] for r in rows)),
              "sampled_frames": total("sampled_frames"), "observations": observations, "tracker_updates": total("tracker_updates"),
              "usable_camera_sample_frames": total("usable_camera_sample_frames"),
              "chunks_with_usable_camera": sum(r["usable_camera_sample_frames"] > 0 for r in rows),
              "positions_projected": projected, "observations_without_position": observations - projected,
              "zero_detection_chunks": [r["id"] for r in rows if r["zero_detections"]],
              "frames_without_detections": total("frames_without_detections"),
              "failed": {r["id"]: {n: st["reason"] for n, st in r["stages"].items() if st["status"] == "failed"}
                         for r in rows if r["state"] == "failed"},
              "unavailable_reasons": {n: dict(Counter(r["stages"][n]["reason"] for r in run_rows
                                                      if r["stages"].get(n, {}).get("status") == "unavailable"))
                                      for n in ("camera", "positions", "teams")},
              "stage_seconds": {n: sum(r["stages"].get(n, {}).get("seconds") or 0.0 for r in rows) for n in STAGES}}
    return rows, totals


def summary_markdown(run, rows, totals):
    rule = run.config["referee_rule"]
    lines = [f"# Match summary: {run.config['match_id']} ({LABEL})", "",
             f"Teams: {TEAM_ALIGNMENT}.", f"Referee rule: {rule['note']}",
             "Track ids are namespaced by chunk; identities are not linked across chunks.", "",
             "| Chunk | Window s | State | Camera | Positions | Frames | Observations | Tracker updates | Usable camera samples | "
             "Positions projected | Seconds |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        stage = lambda n: r["stages"].get(n, {}).get("status", "-")
        show = lambda v: "-" if v is None else v
        lines.append(f"| {r['id']} | {r['start_s']:g}-{r['end_s']:g} | {r['state']} | {stage('camera')} | {stage('positions')} | "
                     f"{show(r['sampled_frames'])} | {show(r['observations'])} | {show(r['tracker_updates'])} | "
                     f"{r['usable_camera_sample_frames']} | {r['positions_projected']} | {r['seconds']:.0f} |")
    lines += ["", f"Chunk states: {totals['chunk_states']}. Observations {totals['observations']}, of which "
              f"{totals['positions_projected']} have a pitch position and {totals['observations_without_position']} do not.",
              f"Zero-detection chunks: {', '.join(totals['zero_detection_chunks']) or 'none among those run'}. "
              f"Sampled frames without any detection: {totals['frames_without_detections']}.", "", "## Unavailable"]
    for name, reasons in totals["unavailable_reasons"].items():
        lines += [f"- {name}: {count} chunk(s): {_cell(reason)}" for reason, count in reasons.items()]
    lines += ["", "## Failed"]
    lines += [f"- {cid} {name}: {_cell(reason)}" for cid, stages in totals["failed"].items() for name, reason in stages.items()] or ["- none"]
    seams = [(r["id"], r["seam_check"]) for r in rows if r["seam_check"]]
    if run.config["seek_numbering"] != "verified-stable":
        lines += ["", f"## Chunk seams (seek numbering in this video is {run.config['seek_numbering']})",
                  "Chunks are half-open in frame numbers and times. Pictures at a boundary are only checked where listed here."]
        lines += [f"- {cid}: " + (f"offset {s['offset_frames']} frames against {s['previous_chunk']}; pictures "
                                  f"{'OVERLAP' if s['pictures_overlap'] else 'do not overlap'}, {s['frames_between_pictures']} frames apart "
                                  f"(expected {s['expected_if_stable']})" if s["status"] == "checked" else s["status"])
                  for cid, s in seams] or ["- none checked"]
    lines += ["", "## Manual or hand-set", *[f"- {item}" for item in MANUAL_ASSISTED], ""]
    return "\n".join(lines)


def write_run_outputs(run, planned, identity, invocations, env=None, device_info=None):
    rows, totals = summarise(run, planned)
    manifest = {"schema": RUN_SCHEMA, "run_label": LABEL, "manual_assisted": MANUAL_ASSISTED, "updated_utc": now_utc(),
                "identity": identity, "config": run.config, "code": run.code,
                "stage_code_sha256": module_hashes(sorted({m for names in STAGE_CODE.values() for m in names})),
                "invocations": invocations, "team_alignment": TEAM_ALIGNMENT, "totals": totals, "chunks": rows,
                "device": device_info or {"requested": run.device, "gpu": None}}
    if env:
        manifest["environment"] = env
    write_json_atomic(run.out / "run-manifest.json", manifest)
    write_json_atomic(run.out / "summary.json", {"run_label": LABEL, "match_id": run.config["match_id"], "totals": totals,
                      "chunks": [{k: v for k, v in r.items() if k != "stages"} for r in rows]})
    write_text_atomic(run.out / "summary.md", summary_markdown(run, rows, totals))
    return manifest


def run_identity(root, config, planned, previous=None, device="cpu"):
    """What must not change between invocations on one run folder. A large video is rehashed only if its size or time changed."""
    video, weights = Path(root) / config["video"], Path(root) / config["weights"]
    for path in (video, weights):
        if not path.is_file():
            raise ValueError(f"file not found: {path}")
    stat = video.stat()
    old = (previous or {}).get("video", {})
    same_file = (old.get("size_bytes"), old.get("mtime_ns")) == (stat.st_size, stat.st_mtime_ns)

    def optional(key):
        return sha256_file(Path(root) / config[key]) if config.get(key) else None

    return {"match_id": config["match_id"], "config_sha256": digest(config), "segments_sha256": digest(planned), "device": device,
            "video": {"path": config["video"], "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                      "sha256": old["sha256"] if same_file else sha256_file(video)},
            "weights": {"path": config["weights"], "sha256": sha256_file(weights)},
            "anchor_corpus_sha256": optional("anchor_corpus"), "reference_annotation_sha256": optional("reference_annotation")}


def identity_differences(old, new):
    def comparable(identity):
        return {**identity, "video": {k: v for k, v in identity["video"].items() if k != "mtime_ns"}}

    a, b = comparable(old), comparable(new)
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def select_chunks(planned, only=None, max_chunks=None):
    if only:
        unknown = sorted(set(only) - {s["id"] for s in planned})
        if unknown:
            raise ValueError(f"unknown chunk id(s): {unknown}")
    chosen = [s for s in planned if not only or s["id"] in only]
    if max_chunks is not None:
        if max_chunks < 1:
            raise ValueError("--max-chunks must be at least 1")
        chosen = chosen[:max_chunks]
    return chosen


def run_pipeline(config, planned, output_dir, root=".", only=None, max_chunks=None, runners=None, log=print, device="cpu"):
    device = normalise_device(device)
    device_info = describe_device(device)
    planned = seg.validate_segments(planned)
    selected = select_chunks(planned, only, max_chunks)
    out = require_under_output(output_dir, root)
    identity_path = out / "run-identity.json"
    old = read_json(identity_path) if identity_path.is_file() else None
    if old is None and out.exists() and any(out.iterdir()):
        raise ResumeMismatch(f"{out} exists and is not a run folder of this pipeline; use a fresh --output-dir")
    identity = run_identity(root, config, planned, old, device)
    if old is not None:
        old.setdefault("device", "cpu")     # run folders made before the device option all ran on the CPU
        changed = identity_differences(old, identity)
        if changed:
            raise ResumeMismatch(f"{out} was made with different {', '.join(changed)}; use a fresh --output-dir")
    run = Run(root, out, config, identity["video"]["sha256"], identity["weights"]["sha256"], device)
    out.mkdir(parents=True, exist_ok=True)
    if old is None:
        (out / ".gitignore").write_text("# media and per-chunk outputs stay local; run-level summaries are small\n"
                                        "*.jpg\n*.png\n*.mp4\nchunks/\n", encoding="utf-8")
        write_json_atomic(out / "segments.json", seg.segments_document(config["match_id"], planned))
        write_json_atomic(identity_path, identity)
    manifest_path = out / "run-manifest.json"
    invocations = read_json(manifest_path)["invocations"] if manifest_path.is_file() else []
    invocations.append({"started_utc": now_utc(), "selected": [s["id"] for s in selected], "code": run.code, "device": device})
    write_text_atomic(out / "README.md", "\n".join([
        f"# Pipeline run: {config['match_id']} ({LABEL})", "",
        "`chunks/<id>/` holds numbered stage folders and a README for that chunk. `summary.md` / `summary.json` are the match table;",
        "`run-manifest.json` records input hashes, code version, per-stage status, seconds and counts; `segments.json` is the plan.",
        "Run the same command again to resume. Anything changed (video, weights, anchors, config, segments) needs a new folder.", "",
        "Manual or hand-set:", *[f"- {item}" for item in MANUAL_ASSISTED], ""]))
    runners = {**RUNNERS, **(runners or {})}
    write_run_outputs(run, planned, identity, invocations, device_info=device_info)
    for n, s in enumerate(selected, 1):
        log(f"chunk {s['id']} ({n}/{len(selected)}) {s['start_s']:g}-{s['end_s']:g} s")
        at = planned.index(s)
        previous = Chunk(run, planned[at - 1]) if at and abs(planned[at - 1]["end_s"] - s["start_s"]) < 1e-9 else None
        process_chunk(Chunk(run, s), runners, previous, log)
        env = environment() if "torch" in sys.modules else None      # after a model ran: Ultralytics resets thread counts
        if env:
            env["device"] = device_info
        manifest = write_run_outputs(run, planned, identity, invocations, env, device_info)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="match config, e.g. configs/miami.json")
    ap.add_argument("--output-dir", help="run folder under output/: new, or the same one to resume")
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--clip", type=float, nargs=2, metavar=("START_S", "END_S"), help="one half-open window")
    what.add_argument("--segments", help="a segments file; default: fixed-length chunks over the config's play periods")
    ap.add_argument("--chunk-seconds", type=float, default=seg.CHUNK_SECONDS)
    ap.add_argument("--min-tail-seconds", type=float, default=seg.MIN_TAIL_SECONDS,
                    help="a shorter final remainder joins the previous chunk")
    ap.add_argument("--only", nargs="+", help="process only these chunk ids")
    ap.add_argument("--max-chunks", type=int, help="process only the first N of the selection")
    ap.add_argument("--plan-only", action="store_true", help="print the chunk count and a time estimate; process nothing")
    ap.add_argument("--segments-out", help="with --plan-only: also write the segments file here (new path)")
    ap.add_argument("--device", default="cpu", help="cpu (default) or one GPU index such as 0; only the detector uses it")
    ap.add_argument("--root", default=".")
    a = ap.parse_args(argv)
    try:
        root = Path(a.root)
        config = load_config(root / a.config)
        if a.segments:
            planned = seg.load_segments(root / a.segments, config["match_id"])
        elif a.clip:
            planned = seg.validate_segments(seg.clip_segment(*a.clip))
        else:
            planned = seg.plan_fixed_segments(config["play_periods"], a.chunk_seconds, a.min_tail_seconds)
        if a.plan_only:
            selected = select_chunks(planned, a.only, a.max_chunks)
            report = estimate(config, selected, root)
            if a.segments_out:
                if (root / a.segments_out).exists():
                    raise ValueError(f"{a.segments_out} exists; choose a new path")
                write_json_atomic(root / a.segments_out, seg.segments_document(config["match_id"], planned))
            print(json.dumps(report, indent=1))
            hours = report["estimated_seconds_without_camera"]
            print(f"{LABEL}: {report['chunks']} chunk(s), {report['video_seconds']:.0f} s of video; estimate without camera "
                  + ("unknown" if hours is None else f"{hours} s ({hours / 3600:.2f} h)")
                  + f"; {len(report['chunks_with_enough_anchors_for_camera'])} chunk(s) would also run the camera (unmeasured)")
            return 0
        if not a.output_dir:
            raise ValueError("--output-dir is required unless --plan-only")
        manifest = run_pipeline(config, planned, a.output_dir, root, a.only, a.max_chunks, device=a.device,
                                log=lambda text: print(text, file=sys.__stdout__, flush=True))
        totals = manifest["totals"]
        print(json.dumps({"run_label": LABEL, "chunk_states": totals["chunk_states"], "observations": totals["observations"],
                          "tracker_updates": totals["tracker_updates"], "positions_projected": totals["positions_projected"],
                          "output": str(a.output_dir)}))
        return 1 if totals["failed"] else 0
    except (OSError, ValueError, KeyError, ResumeMismatch) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
