"""Build the one-clip GPU test package: segment, frame proof, file list, zip and notebook. LOCAL ONLY: nothing is uploaded or downloaded.

  PYTHONPATH=src python scripts/package_gpu_test.py --config configs/miami.json --clip 544 574 --output output/kaggle_package/gpu-test-p0

The video is not re-encoded. The segment is a stream copy of the original H.264 packets starting at the keyframe at or before the clip, and
its config says which full-video frame its first picture is (video_first_frame). The build fails unless the decoded pictures are identical
(sha256 of the BGR pixels) to the original's at every frame number the pipeline reads, by reading forward and by direct seek.
docs/KAGGLE_PIPELINE_TEST.md has the owner's steps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path, PureWindowsPath

from kaggle_gpu_test_run import sha256_path, verify_package, write_json

PACKAGE_NAME = "gpu-test-p0"
SCHEMA = "gpu-test-package-v1"
TAIL_FRAMES = 6           # a few packets past the last needed frame, so reordered (B) frames are complete
SEEK_CHECK_FRAMES = 150   # read-forward frames compared after each seek point other than the clip start
STORED_SUFFIXES = (".mp4", ".png", ".pt", ".jpg")
PINNED = ("ultralytics", "ultralytics-thop", "lap", "imageio-ffmpeg")
CATEGORIES = {
    "match footage": "pictures from the match video (the video segment and the clean anchor stills)",
    "manual labels": "pitch clicks and reference calibrations made by hand",
    "model weights": "the trained e1 detector",
    "source code": "the videoanalyst Python package, its page templates and tracker settings, and the test runner",
    "config and checks": "the match config for this test and the frame hashes used to check decoding",
}
SENSITIVE = ("match footage", "manual labels", "model weights")


def ffmpeg_exe():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def parse_keyframe_times(showinfo_text):
    return [float(x) for x in re.findall(r"pts_time:\s*(-?\d+(?:\.\d+)?)", showinfo_text)]


def keyframe_at_or_before(video, seconds):
    start = max(0.0, seconds - 30.0)
    done = subprocess.run([ffmpeg_exe(), "-hide_banner", "-copyts", "-skip_frame", "nokey", "-ss", f"{start:.3f}", "-t",
                           f"{seconds - start + 1.0:.3f}", "-i", str(video), "-an", "-vf", "showinfo", "-f", "null", "-"],
                          capture_output=True, text=True, check=True)
    times = [t for t in parse_keyframe_times(done.stderr) if t <= seconds + 1e-6]
    if not times:
        raise SystemExit(f"no keyframe found in the 30 s before {seconds} s")
    return max(times)


def cut_segment(video, start_seconds, frames, fps, output):
    """Stream copy: the picture data is the original's. Audio, subtitles, data and container metadata are left out."""
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-ss", f"{start_seconds:.6f}", "-i", str(video),
                    "-map", "0:v:0", "-an", "-sn", "-dn", "-c", "copy", "-map_metadata", "-1", "-avoid_negative_ts", "make_zero",
                    "-frames:v", str(frames), str(output)], check=True)


def pixel_hash(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def forward_hashes(video, seek, last, offset=0):
    """{frame: hash} for "seek once, then read forward", the way ingest, tracking and the camera read."""
    import cv2

    from videoanalyst.video_source import open_video

    cap = open_video(cv2, video, offset)
    if not cap.isOpened():
        raise SystemExit(f"could not open {video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, seek)
    out = {}
    for n in range(seek, last + 1):
        ok, image = cap.read()
        if not ok:
            break
        out[n] = pixel_hash(image)
    cap.release()
    return out


def direct_hashes(video, labels, offset=0):
    from videoanalyst.frame_identity import direct_seek_pictures

    return {n: pixel_hash(p) for n, p in direct_seek_pictures(video, labels, offset).items()}


def compare_hashes(expected, got):
    """Frames of `got` that differ from `expected`; a frame that is missing from `got` counts too."""
    return sorted(n for n in expected if got.get(n) != expected[n])


def prove_segment(original, segment, offset, first, last, seek_points, direct_labels, anchor_images, log=print):
    """Compare the segment (read with the offset) with the original. Raises on any difference; returns the evidence."""
    import cv2

    from videoanalyst.ingest import probe_video

    log(f"proof: original, read forward {first}-{last}")
    reference = forward_hashes(original, first, last)
    if len(reference) != last - first + 1:
        raise SystemExit("the original did not decode every needed frame")
    log("proof: segment, read forward from the clip start")
    wrong = compare_hashes(reference, forward_hashes(segment, first, last, offset))
    if wrong:
        raise SystemExit(f"segment differs from the original at {len(wrong)} frame(s), first {wrong[:5]}")
    checks = []
    for seek in seek_points:
        end = min(last, seek + SEEK_CHECK_FRAMES - 1)
        expected = {n: reference[n] for n in range(seek, end + 1)}
        for name, video, shift in (("original", original, 0), ("segment", segment, offset)):
            wrong = compare_hashes(expected, forward_hashes(video, seek, end, shift))
            if wrong:
                raise SystemExit(f"{name}: seek to {seek} then read forward differs at {len(wrong)} frame(s), first {wrong[:5]}")
        checks.append({"seek": seek, "last": end, "frames": len(expected), "original_matches": True, "segment_matches": True})
    log(f"proof: direct seeks {direct_labels}")
    expected = {n: reference[n] for n in direct_labels}
    for name, video, shift in (("original", original, 0), ("segment", segment, offset)):
        wrong = compare_hashes(expected, direct_hashes(video, direct_labels, shift))
        if wrong:
            raise SystemExit(f"{name}: direct seek differs from read-forward at {wrong}")
    stills = {}
    segment_stills = direct_hashes(segment, sorted(anchor_images), offset)
    for label, picture in anchor_images.items():
        if segment_stills[label] != pixel_hash(picture):
            raise SystemExit(f"segment frame {label} is not pixel-identical to the saved anchor image")
        stills[str(label)] = True
    shifted = forward_hashes(segment, first + 1, min(last, first + 60), offset + 1)
    control = sum(shifted[n] == reference[n] for n in shifted)
    a, b = probe_video(original).fps, probe_video(segment).fps
    if a != b:
        raise SystemExit(f"probed fps differs: original {a}, segment {b}")
    return ({"method": "sha256 of the decoded BGR pixels (cv2), original against segment with video_first_frame",
             "cv2": cv2.__version__, "first_frame": first, "last_frame": last, "frames_compared": len(reference),
             "frames_identical": len(reference), "distinct_pictures": len(set(reference.values())),
             "seek_then_read_forward_checks": checks, "direct_seek_frames_identical": [int(n) for n in direct_labels],
             "anchor_stills_pixel_identical": stills,
             "negative_control_offset_wrong_by_one": {"frames_compared": len(shifted), "frames_identical": control},
             "probe_fps": a}, reference)


def required_frames(config, clip, fps, corpus, annotation):
    """(first, last, anchor labels, holdout labels). Raises if the camera would look for a picture outside the clip."""
    from videoanalyst.pitch_prefilter import ANCHOR_SEARCH_PAD

    first, last = int(round(clip[0] * fps)), int(round(clip[1] * fps))
    near = lambda n: first - ANCHOR_SEARCH_PAD <= n <= last + ANCHOR_SEARCH_PAD
    anchors = sorted(int(a["frame_index"]) for a in corpus["anchors"] if near(int(a["frame_index"])))
    holdouts = sorted(int(e["frame_index"]) for e in annotation["calibrations"] if near(int(e["frame_index"]))) if annotation else []
    outside = [n for n in anchors + holdouts if not first <= n <= last]
    if outside:
        raise SystemExit(f"anchor or reference frame(s) {outside} lie outside {first}-{last}; the segment would not contain them")
    return first, last, anchors, holdouts


def source_files(root):
    folder = Path(root) / "src" / "videoanalyst"
    return sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                  and p.suffix in (".py", ".yaml", ".html"))


def trimmed_still_list(listing, labels):
    """The still list for the package: only the stills that are shipped, and the video by name instead of by local path."""
    out = {**listing, "frames": [f for f in listing["frames"] if int(f["frame_index"]) in labels],
           "trimmed_for_package": "only the packaged stills; source_video reduced to its file name"}
    if out.get("source_video"):
        out["source_video"] = PureWindowsPath(out["source_video"]).name
    return out


# a drive-letter Users folder (single or JSON-escaped backslashes, or slashes), or a Unix home folder
USER_FOLDER = re.compile(rb"(?i)[a-z]:[\\/]+users[\\/]+\w|/home/\w[\w.-]*/|/Users/\w[\w.-]*/")


def user_folder_hits(stage, names):
    """Packaged text files that hold a path inside somebody's user folder."""
    return sorted(n for n in names if Path(n).suffix not in STORED_SUFFIXES and USER_FOLDER.search((Path(stage) / n).read_bytes()))


def file_entries(stage, categories):
    """categories: {relative posix path: category}. Every file in the stage folder must have one, so nothing slips in unlisted."""
    present = sorted(p.relative_to(stage).as_posix() for p in Path(stage).rglob("*") if p.is_file())
    if present != sorted(categories):
        raise SystemExit(f"staged files and the list differ: {sorted(set(present) ^ set(categories))}")
    return [{"path": name, "size": (Path(stage) / name).stat().st_size, "sha256": sha256_path(Path(stage) / name),
             "category": categories[name], "sensitive": categories[name] in SENSITIVE} for name in present]


def upload_list(manifest, zip_name, zip_bytes):
    lines = [f"# What leaves the laptop if you upload `{zip_name}` ({zip_bytes / 1e6:.1f} MB)", "",
             "Nothing has been uploaded. Check this list, then decide.", "",
             "**Sensitive: match footage, manual labels and model weights are all included.**", ""]
    for category, meaning in CATEGORIES.items():
        rows = [f for f in manifest["files"] if f["category"] == category]
        flag = "SENSITIVE: " if category in SENSITIVE else ""
        lines.append(f"- {flag}**{category}** ({len(rows)} file(s), {sum(f['size'] for f in rows) / 1e6:.1f} MB): {meaning}.")
    segment = manifest["segment"]
    lines += ["", "## In plain words",
              f"- About {segment['frames'] / segment['fps']:.1f} s of the match picture (no sound), full-video frames "
              f"{segment['first_frame']}-{segment['last_frame']}, 1920x1080. The 2-hour video is not included. Players, officials, "
              "spectators and any on-screen text in that window are visible.",
              f"- {len(manifest['anchor_image_labels'])} full-size stills from the same window (the pictures the pitch points were "
              "clicked on).",
              "- The anchor corpus file for the whole match: clicked pitch points and fits for ALL its anchor times, not only this "
              "clip (their stills are not included). The reference calibration file for this clip. The still list is a trimmed copy "
              "(shipped stills only). These files hold relative paths and file names that name the match; the build fails if a "
              "user-folder path is in any packaged text file.",
              "- The e1 detector weights (`best.pt`). A .pt file also stores training settings, which can include folder paths from "
              "the training machine.",
              "- The `videoanalyst` source code (all modules, not only the ones this test runs).",
              "- Not included: the full match video, other labels (team reviews, detection test set, formations), training data, "
              "the local reference run, git history, credentials.", "", "## Every file", "",
              "| File | Bytes | Category | sha256 |", "|---|---|---|---|"]
    lines += [f"| `{f['path']}` | {f['size']} | {'**' + f['category'] + '**' if f['sensitive'] else f['category']} | "
              f"`{f['sha256']}` |" for f in manifest["files"]]
    lines += [f"| `MANIFEST.json` | - | this list, in machine form | `{manifest['manifest_sha256']}` |", ""]
    return "\n".join(lines)


def notebook(manifest_sha256, pins, opencv_version):
    """A small notebook: GPU check, pinned installs that leave torch alone, then the packaged runner."""
    def code(text):
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                "source": text.splitlines(keepends=True)}

    def words(text):
        return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}

    cells = [
        words("# One-clip GPU test of the rugby pipeline\n"
              "Follow docs/KAGGLE_PIPELINE_TEST.md. Settings first: **private** dataset attached, accelerator = a GPU (this test uses "
              "one), Internet **on** (only for `pip`). Run the cells in order, interactively. Do **not** use *Save Version / Save & Run "
              "All*: it runs everything again on a new GPU session. Download the result zip, then **stop the session**.\n"),
        code("import subprocess, sys\n"
             "subprocess.run(['nvidia-smi'], check=False)\n"
             "import torch\n"
             "print('torch', torch.__version__, 'cuda', torch.version.cuda)\n"
             "assert torch.cuda.is_available(), 'No GPU: set the accelerator in the notebook settings (this uses GPU quota)'\n"
             "for i in range(torch.cuda.device_count()):\n"
             "    p = torch.cuda.get_device_properties(i)\n"
             "    print(i, p.name, round(p.total_memory / 2**30, 1), 'GiB')\n"
             "x = torch.ones(8, 8, device='cuda:0'); print('kernel test', float((x @ x).sum()))   # fails if torch lacks this GPU\n"
             "print('only GPU 0 is used')\n"),
        words("Installs. Needs Internet. Kaggle's own **torch and torchvision are not touched** (`--no-deps`). OpenCV is replaced by "
              "the headless build of the laptop's version, and only after its wheel has been fetched.\n"),
        code(f"PINS = {pins!r}\n"
             f"OPENCV = 'opencv-python-headless=={opencv_version}'\n"
             "torch_before = torch.__version__\n"
             "def pip(*args):\n"
             "    subprocess.run([sys.executable, '-m', 'pip', *args], check=True)\n"
             "pip('download', '-q', '--no-deps', '-d', '/tmp/wheels', OPENCV)\n"
             "pip('uninstall', '-y', '-q', 'opencv-python', 'opencv-python-headless', 'opencv-contrib-python', "
             "'opencv-contrib-python-headless')\n"
             "pip('install', '-q', '--no-deps', '--no-index', '--find-links', '/tmp/wheels', OPENCV)\n"
             "pip('install', '-q', '--no-deps', *PINS)\n"
             "pip('install', '-q', 'polars>=0.20.0', 'nvidia-ml-py>=12.0.0', 'filelock>=3.16.1')   # small ultralytics needs\n"
             "check = ('import cv2, numpy, torch, ultralytics, lap, imageio_ffmpeg, psutil, matplotlib, yaml; '\n"
             "         'print(cv2.__version__, numpy.__version__, torch.__version__, ultralytics.__version__, "
             "torch.cuda.is_available())')\n"
             "out = subprocess.run([sys.executable, '-c', check], capture_output=True, text=True, env={**__import__('os').environ, "
             "'YOLO_OFFLINE': 'True'})\n"
             "print(out.stdout, out.stderr)\n"
             "assert out.returncode == 0, 'imports failed: stop the session and report the message above'\n"
             "assert out.stdout.split()[-3] == torch_before, 'torch changed during the installs: stop and report'\n"),
        words("You may now switch **Internet off** in the settings if Kaggle lets you without restarting the session. The run itself "
              "needs no network.\n"),
        code("from pathlib import Path\n"
             "import zipfile\n"
             "found = sorted(Path('/kaggle/input').rglob('run_gpu_test.py'))\n"
             "if not found:   # the dataset still holds the zip\n"
             f"    zips = sorted(Path('/kaggle/input').rglob('{PACKAGE_NAME}.zip'))\n"
             "    assert len(zips) == 1, f'attach the private dataset with the package; found {zips}'\n"
             "    zipfile.ZipFile(zips[0]).extractall('/tmp/gpu-test-package')\n"
             "    found = sorted(Path('/tmp/gpu-test-package').rglob('run_gpu_test.py'))\n"
             "assert len(found) == 1, f'expected one package, found {found}'\n"
             "PACKAGE = found[0].parent\n"
             "print(PACKAGE)\n"),
        code("import hashlib\n"
             f"MANIFEST_SHA256 = '{manifest_sha256}'\n"
             "assert hashlib.sha256((PACKAGE / 'MANIFEST.json').read_bytes()).hexdigest() == MANIFEST_SHA256, "
             "'this notebook and this package were not built together'\n"
             "# the runner checks every file against the manifest before using it; scratch files stay outside /kaggle/working\n"
             "done = subprocess.run([sys.executable, str(PACKAGE / 'run_gpu_test.py'), '--package', str(PACKAGE),\n"
             "                       '--work', '/tmp/gpu-test-work', '--results', '/kaggle/working', '--device', '0',\n"
             "                       '--manifest-sha256', MANIFEST_SHA256])\n"
             "print('exit code', done.returncode, '(0 = all stages ran; 1 = a stage failed; 3 = stopped at the frame check)')\n"),
        code("shutil_rm = __import__('shutil').rmtree\n"
             "for leftover in ('/tmp/gpu-test-package', '/tmp/gpu-test-work', '/tmp/wheels'):\n"
             "    shutil_rm(leftover, ignore_errors=True)\n"
             "print(sorted(str(p) for p in Path('/kaggle/working').rglob('*') if p.is_file()))\n"),
        words(f"**Now:** download `/kaggle/working/{PACKAGE_NAME}-result.zip` from the Output panel, then **stop the session** (power "
              "button) so it stops using GPU quota. Add the hours to your usage ledger.\n"),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}


def git_state(root):
    def git(*args):
        done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
        return done.stdout.strip() if done.returncode == 0 else None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def build(config_path, clip, output, root="."):
    root = Path(root).resolve()
    sys.path.insert(0, str(root / "src"))
    from videoanalyst.frame_identity import default_image_dir, load_anchor_images
    from videoanalyst.ingest import probe_video
    from videoanalyst.match_pipeline import load_config
    from videoanalyst.segments import clip_segment

    out = root / output
    if (root / "output").resolve() not in out.resolve().parents:
        raise SystemExit("the package goes under output/")
    if out.exists():
        raise SystemExit(f"{out} exists; use a new folder")
    config = load_config(root / config_path)
    if config.get("video_first_frame"):
        raise SystemExit("this config already points at a segment")
    if config["seek_numbering"] != "verified-stable":
        raise SystemExit("only a video with verified-stable seek numbering can be packaged this way")
    video = root / config["video"]
    corpus_path = root / config["anchor_corpus"]
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    annotation_path = root / config["reference_annotation"] if config.get("reference_annotation") else None
    annotation = json.loads(annotation_path.read_text(encoding="utf-8")) if annotation_path else None
    fps = probe_video(video).fps
    clip_segment(*clip)
    first, last, anchors, holdouts = required_frames(config, clip, fps, corpus, annotation)

    stage = out / "stage"
    stage.mkdir(parents=True)
    categories = {}

    def add(source, relative, category):
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        categories[relative] = category

    start_time = keyframe_at_or_before(video, first / fps)
    offset = int(round(start_time * fps))
    if offset > first or abs(offset / fps - start_time) > 0.001:
        raise SystemExit(f"keyframe at {start_time} s does not fall on a whole frame at {fps} fps")
    segment_name = f"data/segment/clip-{clip[0]:g}-{clip[1]:g}-from-frame-{offset}.mp4"
    (stage / segment_name).parent.mkdir(parents=True)
    cut_segment(video, start_time, last - offset + 1 + TAIL_FRAMES, fps, stage / segment_name)
    categories[segment_name] = "match footage"
    print(f"segment: keyframe {start_time} s = frame {offset}; {(stage / segment_name).stat().st_size / 1e6:.1f} MB")

    image_dir = default_image_dir(corpus_path)
    pictures = load_anchor_images(image_dir, anchors)
    if sorted(pictures) != anchors:
        raise SystemExit(f"clean images missing for {sorted(set(anchors) - set(pictures))}")
    direct = sorted(set(anchors) | set(holdouts) | {first, last})
    proof, reference = prove_segment(video, stage / segment_name, offset, first, last, sorted(set(anchors) - {first, last}),
                                     direct, pictures)

    relative_dir = image_dir.relative_to(root).as_posix()
    listed = {int(f["frame_index"]): f for f in json.loads((image_dir / "manifest.json").read_text(encoding="utf-8"))["frames"]}
    write_json(stage / relative_dir / "manifest.json",
               trimmed_still_list(json.loads((image_dir / "manifest.json").read_text(encoding="utf-8")), anchors))
    categories[f"{relative_dir}/manifest.json"] = "manual labels"
    for label in anchors:
        add(image_dir / listed[label]["path"], f"{relative_dir}/{listed[label]['path']}", "match footage")
    add(corpus_path, config["anchor_corpus"], "manual labels")
    if annotation_path:
        add(annotation_path, config["reference_annotation"], "manual labels")
    add(root / config["weights"], config["weights"], "model weights")
    for path in source_files(root):
        add(path, path.relative_to(root).as_posix(), "source code")
    add(Path(__file__).with_name("kaggle_gpu_test_run.py"), "run_gpu_test.py", "source code")
    packaged_config = f"configs/{Path(config_path).stem}-gpu-test.json"
    raw = json.loads((root / config_path).read_text(encoding="utf-8"))
    video_sha = sha256_path(video)
    raw.update(video=segment_name, video_first_frame=offset,
               video_segment={"cut": "stream copy of the original video packets from a keyframe; no re-encode, no audio",
                              "source_video_sha256": video_sha, "verified_frames": [first, last],
                              "note": "frame numbers and times in all outputs are those of the full video"})
    write_json(stage / packaged_config, raw)
    categories[packaged_config] = "config and checks"
    write_json(stage / "frame_hashes.json", {"first_frame": first, "last_frame": last, "video_first_frame": offset,
                                             "made_with": {"cv2": proof["cv2"]},
                                             "bgr_sha256": {str(n): h for n, h in sorted(reference.items())}})
    categories["frame_hashes.json"] = "config and checks"

    leaks = user_folder_hits(stage, categories)
    if leaks:
        raise SystemExit(f"local user-folder paths found in {leaks}; nothing was packaged")

    manifest = {"schema": SCHEMA, "package": PACKAGE_NAME, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "clip": [float(clip[0]), float(clip[1])], "config": packaged_config,
                "segment": {"path": segment_name, "first_frame": offset, "last_frame": last + TAIL_FRAMES, "fps": fps,
                            "frames": last + TAIL_FRAMES - offset + 1, "needed_frames": [first, last]},
                "anchor_image_labels": anchors, "reference_frames": holdouts, "source_video_sha256": video_sha,
                "built_from": git_state(root), "files": file_entries(stage, categories)}
    write_json(stage / "MANIFEST.json", manifest)
    verify_package(stage)
    manifest_sha = sha256_path(stage / "MANIFEST.json")

    zip_path = out / f"{PACKAGE_NAME}.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for name in [f["path"] for f in manifest["files"]] + ["MANIFEST.json"]:
            archive.write(stage / name, name,
                          zipfile.ZIP_STORED if Path(name).suffix in STORED_SUFFIXES else zipfile.ZIP_DEFLATED)
    shutil.copyfile(stage / "MANIFEST.json", out / "MANIFEST.json")
    shutil.rmtree(stage)
    write_json(out / "frame-proof.json", {**proof, "segment_sha256": next(f["sha256"] for f in manifest["files"]
                                                                          if f["path"] == segment_name),
                                          "video_first_frame": offset, "source_video_sha256": video_sha})
    text = upload_list({**manifest, "manifest_sha256": manifest_sha}, zip_path.name, zip_path.stat().st_size)
    (out / "UPLOAD_LIST.md").write_text(text, encoding="utf-8")
    pins = [f"{name}=={version(name)}" for name in PINNED]
    (out / f"{PACKAGE_NAME}.ipynb").write_text(json.dumps(notebook(manifest_sha, pins, version("opencv-python")), indent=1) + "\n",
                                               encoding="utf-8")
    print(json.dumps({"zip": str(zip_path), "zip_bytes": zip_path.stat().st_size, "files": len(manifest["files"]) + 1,
                      "zip_sha256": sha256_path(zip_path), "manifest_sha256": manifest_sha}, indent=1))
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/miami.json")
    ap.add_argument("--clip", type=float, nargs=2, default=(544.0, 574.0))
    ap.add_argument("--output", default=f"output/kaggle_package/{PACKAGE_NAME}")
    ap.add_argument("--root", default=".")
    a = ap.parse_args(argv)
    build(a.config, a.clip, a.output, a.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
