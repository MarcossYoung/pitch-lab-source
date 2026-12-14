"""Run the packaged one-clip pipeline test. Travels inside the package as run_gpu_test.py; the notebook and the local rehearsal both call it.

  python run_gpu_test.py --package <unzipped package> --work <new scratch folder> --results <folder> --device 0

Steps: check every file against MANIFEST.json; copy the package to the scratch folder; check that videoanalyst is imported from that copy;
check the segment's decoded frames (before any GPU time is spent); run videoanalyst.match_pipeline; write a timing and memory summary; zip
the JSON / markdown / log outputs; delete the scratch folder. The result zip holds no weights, frames or video (unless --include-preview).
Nothing is downloaded or sent anywhere: Ultralytics runs offline with sync off, in a settings folder inside the scratch folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

RUN_FOLDER = "output/pipeline/gpu-test-p0"
RESULT_NAME = "gpu-test-p0-result.zip"
RESULT_SUFFIXES = (".json", ".md", ".log")
VERSIONS = ("torch", "torchvision", "ultralytics", "ultralytics-thop", "numpy", "opencv-python", "opencv-python-headless", "lap",
            "imageio-ffmpeg", "psutil")
GPU_POLL_SECONDS = 2.0


def sha256_path(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def verify_package(package, expected_manifest_sha256=None):
    """Raises unless every file MANIFEST.json lists is present with that size and sha256. Returns the manifest."""
    package = Path(package)
    manifest_path = package / "MANIFEST.json"
    if expected_manifest_sha256 and sha256_path(manifest_path) != expected_manifest_sha256:
        raise SystemExit("MANIFEST.json is not the one this notebook was built with (rebuilt package with an old notebook, or the reverse)")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = []
    for entry in manifest["files"]:
        path = package / entry["path"]
        if not path.is_file():
            problems.append(f"missing: {entry['path']}")
        elif path.stat().st_size != entry["size"] or sha256_path(path) != entry["sha256"]:
            problems.append(f"changed: {entry['path']}")
    if problems:
        raise SystemExit("package check failed:\n" + "\n".join(problems))
    return manifest


def copy_listed(package, manifest, destination):
    """Only the listed files, so nothing else that happens to sit in the input folder is ever run."""
    destination = Path(destination)
    for relative in [e["path"] for e in manifest["files"]] + ["MANIFEST.json"]:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(package) / relative, target)


def child_environment(root, scratch, device):
    (Path(scratch) / "ultralytics-config").mkdir(parents=True, exist_ok=True)     # Ultralytics ignores a folder that is not there
    env = {**os.environ, "PYTHONPATH": str(Path(root) / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
           "YOLO_OFFLINE": "True", "YOLO_AUTOINSTALL": "false", "YOLO_CONFIG_DIR": str(Path(scratch) / "ultralytics-config"),
           "WANDB_MODE": "disabled", "WANDB_DISABLED": "true", "COMET_MODE": "disabled", "HF_HUB_OFFLINE": "1"}
    if device != "cpu":
        env["CUDA_VISIBLE_DEVICES"] = device     # one GPU only, also on a two-GPU machine; the pipeline then sees it as 0
    return env


SYNC_OFF = ("from ultralytics.utils import SETTINGS\n"
            "off = {k: False for k in ('sync','wandb','comet','clearml','mlflow','neptune','raytune','tensorboard','dvc','hub') if k in SETTINGS}\n"
            "SETTINGS.update(off)\n"
            "print('ultralytics settings sync =', SETTINGS.get('sync'))\n")


def frame_check(root, manifest):
    """Decode the segment here and compare with the hashes made on the laptop from the original video.

    Alignment (right picture at the right frame number) is required: without it the manual anchors cannot be placed. Exact pixels are only
    reported: another OpenCV / FFmpeg build may round the colour conversion differently."""
    import cv2

    from videoanalyst.frame_identity import load_anchor_images
    from videoanalyst.pitch_prefilter import ANCHOR_MATCH_MAX_DIFF, _small
    from videoanalyst.video_source import open_video

    root = Path(root)
    expected = json.loads((root / "frame_hashes.json").read_text(encoding="utf-8"))
    first, last = expected["first_frame"], expected["last_frame"]
    hashes = expected["bgr_sha256"]
    config = json.loads((root / manifest["config"]).read_text(encoding="utf-8"))
    labels = manifest["anchor_image_labels"]
    corpus = root / config["anchor_corpus"]
    folder = corpus.parent / "frames" / corpus.name.split(".")[0] / "clean"
    anchors = load_anchor_images(folder, labels)
    cap = open_video(cv2, root / config["video"], config["video_first_frame"])
    if not cap.isOpened():
        raise SystemExit("the segment could not be opened")
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    exact = decoded = 0
    anchor_differences = {}
    for n in range(first, last + 1):
        ok, image = cap.read()
        if not ok:
            break
        decoded += 1
        exact += hashlib.sha256(image.tobytes()).hexdigest() == hashes[str(n)]
        if n in anchors:
            anchor_differences[str(n)] = float(abs(_small(image) - _small(anchors[n])).mean())
    direct = {}
    for label in labels:
        cap.set(cv2.CAP_PROP_POS_FRAMES, label)
        ok, image = cap.read()
        direct[str(label)] = {"exact_hash": bool(ok) and hashlib.sha256(image.tobytes()).hexdigest() == hashes[str(label)],
                              "mean_grey_difference_to_anchor_image": float(abs(_small(image) - _small(anchors[label])).mean())
                              if ok else None}
    cap.release()
    wanted = last - first + 1
    aligned = (decoded == wanted and len(anchor_differences) == len(labels)
               and all(d <= ANCHOR_MATCH_MAX_DIFF for d in anchor_differences.values())
               and all(d["mean_grey_difference_to_anchor_image"] is not None
                       and d["mean_grey_difference_to_anchor_image"] <= ANCHOR_MATCH_MAX_DIFF for d in direct.values()))
    return {"frames_expected": wanted, "frames_decoded": decoded, "frames_bit_exact_vs_laptop": exact,
            "anchor_read_forward_mean_grey_difference": anchor_differences, "anchor_direct_seek": direct,
            "max_difference_allowed": ANCHOR_MATCH_MAX_DIFF, "aligned": aligned, "cv2": cv2.__version__}


def nvidia_smi(fields):
    try:
        done = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True,
                              text=True, check=False, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return [line.strip() for line in done.stdout.splitlines() if line.strip()] if done.returncode == 0 else None


def run_and_log(command, cwd, env, log_path):
    with open(log_path, "w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace")
        for line in process.stdout:
            log.write(line)
            print(line, end="", flush=True)
        return process.wait()


def timing_summary(run_manifest):
    chunks = {}
    for chunk in run_manifest["chunks"]:
        if not chunk["stages"]:
            continue
        chunks[chunk["id"]] = {name: {"status": s["status"], "seconds": s.get("seconds"), "reason": s.get("reason"),
                                      "memory": s.get("memory"),
                                      "seconds_by_part": (s.get("counts") or {}).get("seconds_by_part"),
                                      "detect_and_track_seconds": (s.get("counts") or {}).get("detect_and_track_seconds")}
                               for name, s in chunk["stages"].items()}
    return {"device": run_manifest.get("device"), "environment": run_manifest.get("environment"), "chunks": chunks,
            "totals": run_manifest["totals"]}


def summary_text(summary):
    def mib(value):
        return "not measured" if value is None else f"{value / 2**20:.0f}"

    lines = ["# GPU test: timing and memory (one run, not a benchmark)", "", f"Device: {json.dumps(summary['device'])}",
             f"Wall clock of the pipeline command: {summary['pipeline_wall_seconds']:.1f} s (includes imports and hashing).", "",
             "| Chunk | Stage | Status | Seconds | Peak RSS MiB | CUDA max allocated MiB | CUDA max reserved MiB |",
             "|---|---|---|---|---|---|---|"]
    for chunk_id, stages in summary["chunks"].items():
        for name, s in stages.items():
            memory = s.get("memory") or {}
            seconds = "-" if s["seconds"] is None else f"{s['seconds']:.1f}"
            lines.append(f"| {chunk_id} | {name} | {s['status']} | {seconds} | {mib(memory.get('peak_rss_bytes'))} | "
                         f"{mib(memory.get('cuda_max_allocated_bytes'))} | {mib(memory.get('cuda_max_reserved_bytes'))} |")
    for stages in summary["chunks"].values():
        for name, s in stages.items():
            if s.get("seconds_by_part"):
                lines += ["", f"{name} parts (s): " + ", ".join(f"{k} {v:.1f}" for k, v in s["seconds_by_part"].items())]
    peak = summary.get("nvidia_smi_peak_memory_used_mib")
    lines += ["", "nvidia-smi peak memory used (whole GPU, sampled): " + ("not measured" if peak is None else f"{peak} MiB"), ""]
    return "\n".join(lines)


def result_files(results_root, include_preview=False):
    """What goes into the result zip: text outputs only (plus the preview video if asked for)."""
    keep = []
    for path in sorted(Path(results_root).rglob("*")):
        if path.is_file() and (path.suffix in RESULT_SUFFIXES or (include_preview and path.name == "preview.mp4")):
            keep.append(path)
    return keep


def installed_versions():
    out = {}
    for name in VERSIONS:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--package", required=True, type=Path, help="folder holding MANIFEST.json (read only is fine)")
    ap.add_argument("--work", required=True, type=Path, help="new scratch folder; deleted afterwards")
    ap.add_argument("--results", required=True, type=Path, help="folder that receives the result zip")
    ap.add_argument("--device", default="cpu", help="cpu or one GPU index")
    ap.add_argument("--clip", type=float, nargs=2, help="default: the clip the package was built for")
    ap.add_argument("--manifest-sha256", help="expected hash of MANIFEST.json")
    ap.add_argument("--include-preview", action="store_true", help="also put preview.mp4 (match footage) in the result zip")
    ap.add_argument("--keep-work", action="store_true")
    a = ap.parse_args(argv)
    if a.work.exists():
        raise SystemExit(f"{a.work} exists; choose a new scratch folder")
    target = a.results / RESULT_NAME
    if target.exists():
        raise SystemExit(f"{target} exists; move it away first")
    manifest = verify_package(a.package, a.manifest_sha256)
    print(f"package check: {len(manifest['files'])} files match MANIFEST.json", flush=True)
    work = a.work.resolve()
    root, collected = work / "pkg", work / "result"
    collected.mkdir(parents=True)
    try:
        copy_listed(a.package, manifest, root)
        env = child_environment(root, work, a.device)
        where = subprocess.run([sys.executable, "-c", "import videoanalyst; print(videoanalyst.__file__)"], cwd=root, env=env,
                               capture_output=True, text=True, check=True).stdout.strip()
        if root not in Path(where).resolve().parents:
            raise SystemExit(f"videoanalyst would be imported from {where}, not from the package copy")
        print(f"videoanalyst imported from the package copy: {where}", flush=True)
        subprocess.run([sys.executable, "-c", SYNC_OFF], cwd=root, env=env, check=True)
        sys.path.insert(0, str(root / "src"))
        sys.dont_write_bytecode = True
        frames = frame_check(root, manifest)
        write_json(collected / "frame-check.json", frames)
        print(f"frame check: {frames['frames_decoded']}/{frames['frames_expected']} decoded, "
              f"{frames['frames_bit_exact_vs_laptop']} bit-exact with the laptop, aligned={frames['aligned']}", flush=True)
        run_info = {"requested_device": a.device, "videoanalyst_imported_from": where, "python": sys.version,
                    "versions": installed_versions(), "package_manifest_sha256": sha256_path(a.package / "MANIFEST.json"),
                    "built_from": manifest.get("built_from"),
                    "nvidia_smi": nvidia_smi("name,memory.total,memory.used,driver_version")}
        write_json(collected / "run-info.json", run_info)
        code = 3
        if frames["aligned"]:
            clip = a.clip or manifest["clip"]
            command = [sys.executable, "-m", "videoanalyst.match_pipeline", "--config", manifest["config"], "--clip", f"{clip[0]:g}",
                       f"{clip[1]:g}", "--output-dir", RUN_FOLDER, "--device", "cpu" if a.device == "cpu" else "0"]
            peak, stop = [None], threading.Event()

            def poll():
                while not stop.wait(GPU_POLL_SECONDS):
                    rows = nvidia_smi("memory.used")
                    if rows:     # CUDA_VISIBLE_DEVICES does not apply to nvidia-smi: take the requested card
                        used = int(rows[int(a.device)])
                        peak[0] = used if peak[0] is None else max(peak[0], used)

            thread = threading.Thread(target=poll, daemon=True)
            if a.device != "cpu":
                thread.start()
            started = time.perf_counter()
            try:
                code = run_and_log(command, root, env, collected / "pipeline-console.log")
            finally:
                stop.set()
            wall = time.perf_counter() - started
            run_folder = root / RUN_FOLDER
            if (run_folder / "run-manifest.json").is_file():
                for path in result_files(run_folder, a.include_preview):
                    destination = collected / "run" / path.relative_to(run_folder)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, destination)
                summary = timing_summary(json.loads((run_folder / "run-manifest.json").read_text(encoding="utf-8")))
                summary.update(pipeline_exit_code=code, pipeline_wall_seconds=wall, nvidia_smi_peak_memory_used_mib=peak[0],
                               frame_check={k: frames[k] for k in ("frames_expected", "frames_decoded",
                                                                   "frames_bit_exact_vs_laptop", "aligned")})
                write_json(collected / "timing-summary.json", summary)
                (collected / "timing-summary.md").write_text(summary_text(summary), encoding="utf-8")
                print(summary_text(summary), flush=True)
        else:
            print("STOPPED before the pipeline: the segment does not decode to the expected pictures here. See frame-check.json.",
                  flush=True)
        a.results.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in result_files(collected, a.include_preview):
                archive.write(path, path.relative_to(collected).as_posix())
        print(f"result zip: {target} ({target.stat().st_size / 1e6:.1f} MB); pipeline exit code {code}", flush=True)
        return code
    finally:
        if not a.keep_work:
            shutil.rmtree(work, ignore_errors=True)
            print(f"scratch folder removed: {not work.exists()}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
