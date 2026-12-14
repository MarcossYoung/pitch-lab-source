"""Segment planning for videoanalyst.match_pipeline. Planning only: nothing here reads video or runs a model.

A segments file is {"schema", "match_id", "segments": [{"id", "start_s", "end_s", "source"}]}. Every window is half-open [start_s, end_s).
The runner accepts any valid segments file, so another planner (for example a later formation model) can write one with its own `source`.

Fixed-length rule: each play period is cut from its own start into `chunk_s` windows and no window crosses a period boundary. A final remainder
of at least `min_tail_s` is its own short chunk; a shorter one is added to the previous chunk of the same period (so a chunk is at most
chunk_s + min_tail_s long). A period shorter than that is a single chunk.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

SEGMENTS_SCHEMA = "segments-v1"
CHUNK_SECONDS = 30.0
MIN_TAIL_SECONDS = 10.0
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def plan_fixed_segments(play_periods, chunk_s=CHUNK_SECONDS, min_tail_s=MIN_TAIL_SECONDS):
    if chunk_s <= 0 or not 0 <= min_tail_s <= chunk_s:
        raise ValueError("need chunk_s > 0 and 0 <= min_tail_s <= chunk_s")
    periods = [(float(a), float(b)) for a, b in play_periods]
    if not periods:
        raise ValueError("no play periods")
    for (a, b), following in zip(periods, periods[1:] + [None]):
        if not 0 <= a < b or (following is not None and following[0] < b):
            raise ValueError("play periods must be positive, ordered and non-overlapping")
    out = []
    for number, (start, end) in enumerate(periods, 1):
        edges = [start]
        k = 1
        while start + k * chunk_s < end - 1e-9:
            edges.append(round(start + k * chunk_s, 6))     # from the period start each time, so rounding never accumulates
            k += 1
        if len(edges) > 1 and end - edges[-1] < min_tail_s - 1e-9:
            edges.pop()
        edges.append(end)
        out += [{"id": f"p{number}-c{i:03d}", "start_s": a, "end_s": b, "source": f"fixed-{chunk_s:g}s"}
                for i, (a, b) in enumerate(zip(edges, edges[1:]))]
    return out


def clip_segment(start_s, end_s):
    """One hand-chosen window."""
    return [{"id": f"clip-{start_s:g}-{end_s:g}", "start_s": float(start_s), "end_s": float(end_s), "source": "manual-clip"}]


def validate_segments(segments):
    """Unique folder-safe ids, positive windows, no two windows overlapping (touching is fine). Returns them in time order."""
    if not segments:
        raise ValueError("no segments")
    seen = set()
    for s in segments:
        if not all(k in s for k in ("id", "start_s", "end_s", "source")):
            raise ValueError(f"a segment needs id, start_s, end_s and source: {s}")
        if not _ID.match(str(s["id"])) or str(s["id"]).lower() in seen:
            raise ValueError(f"segment id must be unique and safe as a folder name: {s['id']!r}")
        seen.add(str(s["id"]).lower())
        if not 0 <= float(s["start_s"]) < float(s["end_s"]):
            raise ValueError(f"segment {s['id']} needs 0 <= start_s < end_s")
    ordered = sorted(segments, key=lambda s: float(s["start_s"]))
    for a, b in zip(ordered, ordered[1:]):
        if float(b["start_s"]) < float(a["end_s"]) - 1e-9:
            raise ValueError(f"segments {a['id']} and {b['id']} overlap")
    return ordered


def load_segments(path, match_id=None):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != SEGMENTS_SCHEMA:
        raise ValueError(f"{path} is not a {SEGMENTS_SCHEMA} file")
    if match_id and data.get("match_id") not in (None, match_id):
        raise ValueError(f"{path} was planned for match {data['match_id']}, not {match_id}")
    return validate_segments(data["segments"])


def segments_document(match_id, segments):
    return {"schema": SEGMENTS_SCHEMA, "match_id": match_id, "interval_rule": "half-open [start_s, end_s)",
            "segments": validate_segments(segments)}
