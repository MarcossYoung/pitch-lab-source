"""Video probing and frame sampling utilities."""

from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .video_source import open_video


@dataclass(frozen=True)
class VideoMetadata:
    path: str
    width: int | None
    height: int | None
    fps: float | None
    duration_seconds: float | None
    frame_count: int | None
    codec: str | None
    probe_backend: str


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for frame reading and sampling. "
            "Install dependencies with `python -m pip install -e .`."
        ) from exc
    return cv2


def probe_video(video_path: str | Path) -> VideoMetadata:
    """Probe a video using ffmpeg, OpenCV, then a minimal MOV/MP4 parser."""

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(path)

    errors: list[str] = []
    for probe in (_probe_with_imageio_ffmpeg, _probe_with_cv2, _probe_mov_container):
        try:
            return probe(path)
        except Exception as exc:  # pragma: no cover - surfaced in final error
            errors.append(f"{probe.__name__}: {exc}")

    raise RuntimeError("Unable to probe video:\n" + "\n".join(errors))


def _probe_with_imageio_ffmpeg(path: Path) -> VideoMetadata:
    import imageio_ffmpeg  # type: ignore

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    output = "\n".join([proc.stdout, proc.stderr])

    duration = None
    duration_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", output)
    if duration_match:
        hours, minutes, seconds = duration_match.groups()
        duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    video_line = next((line for line in output.splitlines() if " Video: " in line), "")
    codec = None
    width = height = None
    fps = None
    codec_match = re.search(r"Video:\s*([^,\s]+)", video_line)
    if codec_match:
        codec = codec_match.group(1)
    size_match = re.search(r"(\d{2,5})x(\d{2,5})", video_line)
    if size_match:
        width, height = map(int, size_match.groups())
    fps_match = re.search(r"(\d+(?:\.\d+)?)\s*fps", video_line)
    if fps_match:
        fps = float(fps_match.group(1))

    if not any([width, height, fps, duration, codec]):
        raise RuntimeError("ffmpeg did not return parseable video metadata")

    frame_count = int(round(fps * duration)) if fps and duration else None
    return VideoMetadata(
        path=str(path),
        width=width,
        height=height,
        fps=fps,
        duration_seconds=duration,
        frame_count=frame_count,
        codec=codec,
        probe_backend="imageio-ffmpeg",
    )


def _probe_with_cv2(path: Path) -> VideoMetadata:
    cv2 = _require_cv2()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("cv2.VideoCapture could not open video")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or None
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or None
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or None
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        duration = frame_count / fps if frame_count and fps else None
        fourcc_raw = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc_raw >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")
    finally:
        cap.release()

    return VideoMetadata(
        path=str(path),
        width=width,
        height=height,
        fps=fps,
        duration_seconds=duration,
        frame_count=frame_count,
        codec=codec or None,
        probe_backend="opencv",
    )


def _read_atom_header(file_obj, end: int):
    pos = file_obj.tell()
    if pos + 8 > end:
        return None
    header_bytes = file_obj.read(8)
    if len(header_bytes) != 8:
        return None
    size, atom_type = struct.unpack(">I4s", header_bytes)
    header_size = 8
    if size == 1:
        extended = file_obj.read(8)
        if len(extended) != 8:
            return None
        size = struct.unpack(">Q", extended)[0]
        header_size = 16
    elif size == 0:
        size = end - pos
    if size < header_size or pos + size > end:
        return None
    return pos, size, atom_type, header_size


def _iter_atoms(buffer: bytes, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        size = int.from_bytes(buffer[pos : pos + 4], "big")
        atom_type = buffer[pos + 4 : pos + 8]
        header_size = 8
        if size == 1:
            size = int.from_bytes(buffer[pos + 8 : pos + 16], "big")
            header_size = 16
        elif size == 0:
            size = end - pos
        if size < header_size or pos + size > end:
            break
        yield pos, size, atom_type, header_size
        pos += size


def _find_child(buffer: bytes, start: int, end: int, atom_type: bytes):
    return next((atom for atom in _iter_atoms(buffer, start, end) if atom[2] == atom_type), None)


def _probe_mov_container(path: Path) -> VideoMetadata:
    """Read enough MOV/MP4 atoms to probe metadata when video libs are unavailable."""

    file_size = path.stat().st_size
    moov = None
    with path.open("rb") as file_obj:
        while file_obj.tell() < file_size:
            atom = _read_atom_header(file_obj, file_size)
            if atom is None:
                break
            pos, size, atom_type, _header_size = atom
            if atom_type == b"moov":
                file_obj.seek(pos)
                moov = file_obj.read(size)
                break
            file_obj.seek(pos + size)

    if moov is None:
        raise RuntimeError("MOV moov atom not found")

    movie_duration = _read_mvhd_duration(moov)
    video_track: dict[str, Any] | None = None

    for track_pos, track_size, track_type, track_header in _iter_atoms(moov, 8, len(moov)):
        if track_type != b"trak":
            continue
        track = _parse_track(moov, track_pos + track_header, track_pos + track_size)
        if track.get("handler") == "vide":
            video_track = track
            break

    if not video_track:
        raise RuntimeError("MOV video track not found")

    width = video_track.get("width")
    height = video_track.get("height")
    fps = video_track.get("fps")
    frame_count = video_track.get("samples")
    return VideoMetadata(
        path=str(path),
        width=int(width) if width else None,
        height=int(height) if height else None,
        fps=float(fps) if fps else None,
        duration_seconds=float(video_track.get("duration_seconds") or movie_duration)
        if video_track.get("duration_seconds") or movie_duration
        else None,
        frame_count=int(frame_count) if frame_count else None,
        codec=video_track.get("codec"),
        probe_backend="mov-container",
    )


def _read_mvhd_duration(moov: bytes) -> float | None:
    mvhd = _find_child(moov, 8, len(moov), b"mvhd")
    if not mvhd:
        return None
    pos, _size, _atom_type, header = mvhd
    version = moov[pos + header]
    base = pos + header + 4
    if version == 1:
        timescale = int.from_bytes(moov[base + 16 : base + 20], "big")
        duration = int.from_bytes(moov[base + 20 : base + 28], "big")
    else:
        timescale = int.from_bytes(moov[base + 8 : base + 12], "big")
        duration = int.from_bytes(moov[base + 12 : base + 16], "big")
    return duration / timescale if timescale else None


def _parse_track(moov: bytes, start: int, end: int) -> dict[str, Any]:
    track: dict[str, Any] = {}
    tkhd = _find_child(moov, start, end, b"tkhd")
    if tkhd:
        pos, size, _atom_type, header = tkhd
        version = moov[pos + header]
        width_offset = pos + header + (84 if version == 1 else 76)
        height_offset = width_offset + 4
        if height_offset + 4 <= pos + size:
            track["width"] = int.from_bytes(moov[width_offset : width_offset + 4], "big") / 65536
            track["height"] = int.from_bytes(moov[height_offset : height_offset + 4], "big") / 65536

    mdia = _find_child(moov, start, end, b"mdia")
    if not mdia:
        return track
    mdia_pos, mdia_size, _mdia_type, mdia_header = mdia
    mdia_start = mdia_pos + mdia_header
    mdia_end = mdia_pos + mdia_size

    hdlr = _find_child(moov, mdia_start, mdia_end, b"hdlr")
    if hdlr:
        pos, _size, _atom_type, header = hdlr
        track["handler"] = moov[pos + header + 8 : pos + header + 12].decode("latin1", "replace")

    mdhd = _find_child(moov, mdia_start, mdia_end, b"mdhd")
    if mdhd:
        pos, _size, _atom_type, header = mdhd
        version = moov[pos + header]
        base = pos + header + 4
        if version == 1:
            timescale = int.from_bytes(moov[base + 16 : base + 20], "big")
            duration = int.from_bytes(moov[base + 20 : base + 28], "big")
        else:
            timescale = int.from_bytes(moov[base + 8 : base + 12], "big")
            duration = int.from_bytes(moov[base + 12 : base + 16], "big")
        track["timescale"] = timescale
        track["duration_seconds"] = duration / timescale if timescale else None

    minf = _find_child(moov, mdia_start, mdia_end, b"minf")
    if not minf:
        return track
    minf_pos, minf_size, _minf_type, minf_header = minf
    stbl = _find_child(moov, minf_pos + minf_header, minf_pos + minf_size, b"stbl")
    if not stbl:
        return track
    stbl_pos, stbl_size, _stbl_type, stbl_header = stbl
    stbl_start = stbl_pos + stbl_header
    stbl_end = stbl_pos + stbl_size

    stsd = _find_child(moov, stbl_start, stbl_end, b"stsd")
    if stsd:
        pos, _size, _atom_type, header = stsd
        entry_count = int.from_bytes(moov[pos + header + 4 : pos + header + 8], "big")
        if entry_count:
            track["codec"] = moov[pos + header + 12 : pos + header + 16].decode("latin1", "replace")

    stts = _find_child(moov, stbl_start, stbl_end, b"stts")
    if stts:
        pos, size, _atom_type, header = stts
        entry_count = int.from_bytes(moov[pos + header + 4 : pos + header + 8], "big")
        offset = pos + header + 8
        samples = 0
        duration_units = 0
        for _ in range(entry_count):
            if offset + 8 > pos + size:
                break
            sample_count = int.from_bytes(moov[offset : offset + 4], "big")
            sample_delta = int.from_bytes(moov[offset + 4 : offset + 8], "big")
            samples += sample_count
            duration_units += sample_count * sample_delta
            offset += 8
        track["samples"] = samples
        if track.get("timescale") and duration_units:
            track["fps"] = samples / (duration_units / track["timescale"])

    return track


def sample_frames(
    video_path: str | Path,
    output_dir: str | Path,
    sample_fps: float = 5.0,
    start_seconds: float = 0.0,
    duration_seconds: float | None = None,
    limit_frames: int | None = None,
    image_ext: str = "jpg",
    end_exclusive: bool = False,
    video_first_frame: int = 0,
) -> dict[str, Any]:
    """Sample frames from a video at approximately `sample_fps`.

    With `end_exclusive` the window is half-open [start, start + duration): a frame at the end time belongs to the next window.
    `video_first_frame` (default 0) is for a verified segment of a longer video; frame numbers and times stay those of the full video."""

    if sample_fps <= 0:
        raise ValueError("sample_fps must be positive")
    if start_seconds < 0:
        raise ValueError("start_seconds must be non-negative")

    cv2 = _require_cv2()
    video = Path(video_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = probe_video(video)
    cap = open_video(cv2, video, video_first_frame)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")

    written: list[dict[str, Any]] = []
    source_fps = metadata.fps or float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    start_frame = int(round(start_seconds * source_fps))
    end_seconds = start_seconds + duration_seconds if duration_seconds is not None else None
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_index = start_frame
    next_sample_time = start_seconds
    sample_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = frame_index / source_fps
            if end_seconds is not None and (timestamp >= end_seconds - 1e-9 if end_exclusive else timestamp > end_seconds):
                break
            if timestamp + 1e-9 >= next_sample_time:
                filename = f"frame_{sample_index:06d}_t{timestamp:010.3f}.{image_ext.lstrip('.')}"
                frame_path = out_dir / filename
                if not cv2.imwrite(str(frame_path), frame):
                    raise RuntimeError(f"Failed to write frame: {frame_path}")
                written.append(
                    {
                        "sample_index": sample_index,
                        "source_frame_index": frame_index,
                        "timestamp_seconds": timestamp,
                        "path": str(frame_path),
                    }
                )
                sample_index += 1
                next_sample_time += 1.0 / sample_fps
                if limit_frames is not None and sample_index >= limit_frames:
                    break
            frame_index += 1
    finally:
        cap.release()

    manifest = {
        "video": str(video),
        "metadata": asdict(metadata),
        "sample_fps": sample_fps,
        "start_seconds": start_seconds,
        "duration_seconds": duration_seconds,
        "end_exclusive": end_exclusive,
        "frames": written,
    }
    if video_first_frame:
        manifest["video_first_frame"] = video_first_frame     # tracking reads it from here
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _default_output_dir(video_path: Path) -> Path:
    return Path("output") / "frames" / video_path.stem


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Probe a video or sample frames from it.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--probe-only", action="store_true", help="Only print video metadata.")
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--duration-seconds", type=float)
    parser.add_argument("--limit-frames", type=int)
    parser.add_argument("--end-exclusive", action="store_true", help="Half-open window: do not sample a frame at start + duration.")
    parser.add_argument("--video-first-frame", type=int, default=0, help="Full-video frame number of the first frame of a verified segment (default 0: an ordinary video).")
    parser.add_argument("--image-ext", default="jpg")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    metadata = probe_video(args.video)
    print(json.dumps(asdict(metadata), indent=2))
    if args.probe_only:
        return 0

    output_dir = args.output_dir or _default_output_dir(args.video)
    manifest = sample_frames(
        args.video,
        output_dir,
        sample_fps=args.sample_fps,
        start_seconds=args.start_seconds,
        duration_seconds=args.duration_seconds,
        limit_frames=args.limit_frames,
        image_ext=args.image_ext,
        end_exclusive=args.end_exclusive,
        video_first_frame=args.video_first_frame,
    )
    print(f"Wrote {len(manifest['frames'])} frame(s) to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
