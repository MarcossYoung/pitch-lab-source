"""Cut track identities at contact (ruck, scrum, maul, tackle pile-ups).

Why: a tracker that holds one ID through a pile-up ends up with a box that covers several players or follows a different one (identity review,
docs/TRACKING_PROXY.md). Identity is not meaningful there, so after contact starts the track's identity ends; the boxes inside the contact
stay in the output (they are still positioned) flagged `contact`, and a fresh segment starts when the player separates again.

Contact flag for an observation (class-agnostic, same frame, other tracks only):
- covered: another box covers >= cover_threshold of this box's area, or
- swallowing: this box contains >= swallow_inside of >= swallow_count other boxes (the box grew over a group).
A contact run starts after `enter_run` consecutive flagged observations and ends after `exit_run` consecutive unflagged ones.
"""
from __future__ import annotations

from dataclasses import dataclass

# Defaults chosen from the identity review (docs/TRACKING_PROXY.md): 0.2 cuts all 4 swap tracks at or before the change; the swallowing cue added nothing.
COVER_THRESHOLD = 0.20
SWALLOW_INSIDE = None
SWALLOW_COUNT = 1
ENTER_RUN = 2
EXIT_RUN = 2


@dataclass(frozen=True)
class ContactParams:
    cover_threshold: float = COVER_THRESHOLD
    swallow_inside: float | None = SWALLOW_INSIDE   # None disables the swallowing cue
    swallow_count: int = SWALLOW_COUNT
    enter_run: int = ENTER_RUN
    exit_run: int = EXIT_RUN


def _area(b):
    return max(0., b[2] - b[0]) * max(0., b[3] - b[1])


def _inter(a, b):
    return max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))


def contact_flag(box, others, params):
    """True if `box` is covered by one of `others` or swallows enough of them."""
    area = _area(box)
    if area <= 0:
        return False
    swallowed = 0
    for o in others:
        inter = _inter(box, o)
        if inter / area >= params.cover_threshold:
            return True
        oa = _area(o)
        if params.swallow_inside is not None and oa > 0 and inter / oa >= params.swallow_inside:
            swallowed += 1
    return params.swallow_inside is not None and swallowed >= params.swallow_count


def flag_observations(tracks, params=ContactParams()):
    """tracks: list of dicts with frame_index, track_id, bbox_xyxy (any extra keys kept). Returns the same list (copies) with `contact` set."""
    by_frame = {}
    for t in tracks:
        by_frame.setdefault(t["frame_index"], []).append(t)
    out = []
    for t in tracks:
        others = [o["bbox_xyxy"] for o in by_frame[t["frame_index"]] if o["track_id"] != t["track_id"]]
        item = dict(t)
        item["contact"] = bool(contact_flag(t["bbox_xyxy"], others, params))
        out.append(item)
    return out


def cut_identities(tracks, params=ContactParams()):
    """Adds `contact` (bool), `segment_id` (str, None while in contact) and `identity_state` ('tracked' | 'contact') to every observation.
    A track's segment ends when a contact run starts; a new segment begins after the run ends. Tracks never in contact keep segment '<id>.0'."""
    flagged = flag_observations(tracks, params)
    per_track = {}
    for index, t in enumerate(flagged):
        per_track.setdefault(t["track_id"], []).append(index)
    result = [dict(t) for t in flagged]
    for tid, indexes in per_track.items():
        indexes.sort(key=lambda i: flagged[i]["timestamp_seconds"] if "timestamp_seconds" in flagged[i] else flagged[i]["frame_index"])
        segment = 0
        flags = [flagged[i]["contact"] for i in indexes]
        in_contact = [False] * len(indexes)
        segs = [0] * len(indexes)
        # decide contact state with enter/exit hysteresis
        current, streak = False, 0
        for k, f in enumerate(flags):
            if not current:
                streak = streak + 1 if f else 0
                if streak >= params.enter_run:
                    current = True
                    for back in range(k - streak + 1, k + 1):    # the whole entering run counts as contact
                        in_contact[back] = True
                    streak = 0
            else:
                streak = streak + 1 if not f else 0
                if streak >= params.exit_run:
                    current = False
                    streak = 0
                    segment += 1
                    for back in range(k - params.exit_run + 1, k + 1):   # the exiting run belongs to the new segment
                        in_contact[back] = False
                        segs[back] = segment
                else:
                    in_contact[k] = True
            if not in_contact[k] and (not current or segs[k] != segment):
                segs[k] = segment
        for k, i in enumerate(indexes):
            result[i]["contact"] = in_contact[k]
            result[i]["identity_state"] = "contact" if in_contact[k] else "tracked"
            result[i]["segment_id"] = None if in_contact[k] else f"{tid}.{segs[k]}"
    return result


def segment_summary(rows):
    """Counts for reporting: observations in contact, identity segments, tracks that were cut."""
    segments = {r["segment_id"] for r in rows if r["segment_id"] is not None}
    cut = {r["track_id"] for r in rows if r["identity_state"] == "contact"}
    return {"observations": len(rows), "in_contact": sum(r["identity_state"] == "contact" for r in rows),
            "segments": len(segments), "tracks_with_contact": len(cut)}


def main():
    import argparse
    import json
    from pathlib import Path
    p = argparse.ArgumentParser(description="Cut track identities at contact; adds contact / segment_id / identity_state to every observation.")
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cover-threshold", type=float, default=COVER_THRESHOLD)
    p.add_argument("--swallow-inside", type=float, default=SWALLOW_INSIDE)
    p.add_argument("--enter-run", type=int, default=ENTER_RUN)
    p.add_argument("--exit-run", type=int, default=EXIT_RUN)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("Output exists; choose a new path")
    data = json.loads(a.tracks.read_text(encoding="utf-8"))
    params = ContactParams(a.cover_threshold, a.swallow_inside, SWALLOW_COUNT, a.enter_run, a.exit_run)
    rows = cut_identities(data["tracks"], params)
    summary = segment_summary(rows)
    a.output.write_text(json.dumps({**{k: v for k, v in data.items() if k != "tracks"}, "contact_params": params.__dict__, "contact_summary": summary, "tracks": rows}), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
