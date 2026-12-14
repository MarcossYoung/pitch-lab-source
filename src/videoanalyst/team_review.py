"""Human review of team / referee assignment, one track at a time.

build: page with a strip of crops per track, the automatic verdict, and Team 0 / Team 1 reference strips.
       Order: tracks with unassigned observations first, then tracks whose observations disagree, then the rest.
apply: read the exported verdicts and write a NEW teams json (the input is never changed).
Verdicts: team0, team1, referee, other (not a player: staff, spectator, touchline), mixed (track holds more than one
person; reported, not changed), skip. Contact-group boxes keep their role (a box of several players) but take the team.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import cv2

CROP_HEIGHT = 170
MARGIN = 0.1
MAX_CROPS = 8
MIN_OBS = 3
REF_CROPS = 6
VERDICTS = ("team0", "team1", "referee", "other", "mixed", "skip", "sub_team0", "sub_team1")   # sub_*: blind page only, applied as `other`


def auto_label(row):
    if row.get("role_hint") == "referee":
        return "referee"
    if row.get("role_hint") == "touchline_person":
        return "other"
    t = row.get("team")
    return "none" if t is None else f"team{t}"


def track_summary(rows):
    c = Counter(auto_label(r) for r in rows)
    top, n = c.most_common(1)[0]
    return {"counts": dict(c), "auto": top, "agreement": n / len(rows)}


def pick_rows(rows, n=MAX_CROPS):
    """Evenly spread through the track, preferring boxes that are not contact groups and are not tiny."""
    ok = [r for r in rows if r.get("role_hint") != "contact_group"] or rows
    ok = sorted(ok, key=lambda r: r["frame_index"])
    if len(ok) <= n:
        return ok
    return [ok[round(i * (len(ok) - 1) / (n - 1))] for i in range(n)]


def crop(image, bbox):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    mx, my = (x2 - x1) * MARGIN, (y2 - y1) * MARGIN
    x1, y1, x2, y2 = int(max(0, x1 - mx)), int(max(0, y1 - my)), int(min(w, x2 + mx)), int(min(h, y2 + my))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    p = image[y1:y2, x1:x2]
    p = cv2.resize(p, (max(8, int(p.shape[1] * CROP_HEIGHT / p.shape[0])), CROP_HEIGHT), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", p, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


def order_tracks(summaries):
    def key(tid):
        s = summaries[tid]
        return (0 if s["counts"].get("none") else 1, s["agreement"], -sum(s["counts"].values()))
    return sorted(summaries, key=key)


def reference_tracks(summaries, team):
    """Most consistent long tracks of one team, used to show what that kit looks like."""
    c = [(s["agreement"], sum(s["counts"].values()), tid) for tid, s in summaries.items() if s["auto"] == f"team{team}"]
    return [tid for _, _, tid in sorted(c, reverse=True)[:2]]


def build_page(teams_path, manifest_path, output_dir, min_obs=MIN_OBS):
    data = json.loads(Path(teams_path).read_text(encoding="utf-8"))
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    frames = {i: f["path"] for i, f in enumerate(manifest["frames"])}
    by_track = {}
    for r in data["tracks"]:
        by_track.setdefault(r["track_id"], []).append(r)
    by_track = {t: rs for t, rs in by_track.items() if len(rs) >= min_obs}
    summaries = {t: track_summary(rs) for t, rs in by_track.items()}
    refs = {team: reference_tracks(summaries, team) for team in (0, 1)}
    wanted_ids = set(by_track)
    picks = {t: pick_rows(by_track[t], MAX_CROPS) for t in wanted_ids}
    ref_picks = {t: pick_rows(by_track[t], REF_CROPS) for team in refs.values() for t in team}
    need = {}
    for src in (picks, ref_picks):
        for t, rs in src.items():
            for r in rs:
                need.setdefault(r["frame_index"], set()).add((t, r["frame_index"], tuple(r["bbox_xyxy"])))
    crops = {}
    for fi in sorted(need):
        img = cv2.imread(frames[fi])
        if img is None:
            continue
        for t, f, bb in need[fi]:
            crops[(t, f, bb)] = crop(img, bb)

    def strip(t, rs):
        out = []
        for r in rs:
            c = crops.get((t, r["frame_index"], tuple(r["bbox_xyxy"])))
            if c:
                out.append({"t": round(r["timestamp_seconds"], 1), "auto": auto_label(r), "img": c})
        return out
    cards = [{"id": t, "n": len(by_track[t]), "t0": round(by_track[t][0]["timestamp_seconds"], 1),
              "t1": round(by_track[t][-1]["timestamp_seconds"], 1), **summaries[t], "crops": strip(t, picks[t])}
             for t in order_tracks(summaries)]
    reference = {str(team): [c for t in ids for c in strip(t, ref_picks[t])][:REF_CROPS] for team, ids in refs.items()}
    payload = {"teams_file": str(teams_path), "tracks": cards, "reference": reference}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tpl = Path(__file__).with_name("team_review.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(tpl.replace("__DATA__", json.dumps(payload).replace("<", "\\u003c")), encoding="utf-8")
    return out / "index.html", len(cards)


BLIND_CROPS = 16


def context_rows(rows):
    """First, middle and last observation of a segment (fewer if the segment is shorter)."""
    return [rows[i] for i in sorted({0, (len(rows) - 1) // 2, len(rows) - 1})]


def frame_link(frame_path, output_dir):
    """Link from the page to a frame image, relative where possible so the page works from file://."""
    target = Path(frame_path).resolve()
    if not target.is_file():
        raise RuntimeError(f"Missing frame image: {frame_path}")
    try:
        rel = os.path.relpath(target, Path(output_dir).resolve())
    except ValueError:  # different Windows drive
        return target.as_uri()
    return quote(Path(rel).as_posix())


def build_blind_page(tracks_path, manifest_path, output_dir, team_names, min_obs=MIN_OBS):
    """Ground-truth page that shows no method's output: one card per segment (a track between contacts), in time order.
    Reads only boxes, segment ids and times, so any tracks json with `segment_id` works (use the contact-cut file).
    Each card also has context moments (frame number, time, box). The page draws them from the manifest's frame
    images, which are linked rather than embedded, so they must stay where they are relative to the page."""
    data = json.loads(Path(tracks_path).read_text(encoding="utf-8"))
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    by_segment = {}
    for r in data["tracks"]:
        if r.get("segment_id"):
            by_segment.setdefault(r["segment_id"], []).append(r)
    by_segment = {k: sorted(v, key=lambda r: r["frame_index"]) for k, v in by_segment.items() if len(v) >= min_obs}
    picks = {}
    for k, rs in by_segment.items():
        n = min(BLIND_CROPS, len(rs))
        picks[k] = [rs[round(i * (len(rs) - 1) / max(1, n - 1))] for i in range(n)]
    need = {}
    for k, rs in picks.items():
        for r in rs:
            need.setdefault(r["frame_index"], []).append((k, r))
    crops = {}
    for fi in sorted(need):
        img = cv2.imread(manifest["frames"][fi]["path"])
        if img is None:
            raise RuntimeError(f"Missing frame image: {manifest['frames'][fi]['path']}")
        for k, r in need[fi]:
            crops[(k, fi)] = crop(img, r["bbox_xyxy"])
    cards, frames = [], {}
    for k in sorted(by_segment, key=lambda k: (by_segment[k][0]["frame_index"], k)):
        rs = by_segment[k]
        cards.append({"id": k, "n": len(rs), "t0": round(rs[0]["timestamp_seconds"], 1), "t1": round(rs[-1]["timestamp_seconds"], 1),
                      "crops": [{"t": round(r["timestamp_seconds"], 1), "img": crops[(k, r["frame_index"])]} for r in picks[k] if crops[(k, r["frame_index"])]],
                      "context": [{"f": r["frame_index"], "t": round(r["timestamp_seconds"], 1),
                                   "box": [round(v, 1) for v in r["bbox_xyxy"]]} for r in context_rows(rs)]})
        for r in context_rows(rs):
            fi = r["frame_index"]
            if fi not in frames:
                frames[fi] = frame_link(manifest["frames"][fi]["path"], output_dir)
    payload = {"teams_file": str(tracks_path), "tracks": cards, "reference": {"0": [], "1": []}, "blind": True,
               "names": list(team_names), "frames": frames}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name("team_review.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(template.replace("__DATA__", json.dumps(payload).replace("<", "\\u003c")), encoding="utf-8")
    return out / "index.html", len(cards)


def apply_corrections(rows, corrections):
    """Frame-level fixes for boxes that change person inside a segment: {segment, label, first_frame?, last_frame?}. They win over track verdicts."""
    done = []
    for c in corrections:
        hit = [r for r in rows if r.get("segment_id") == c["segment"]
               and c.get("first_frame", 0) <= r["frame_index"] <= c.get("last_frame", 10 ** 9)]
        if not hit:
            raise ValueError(f"Correction matches no observation: {c}")
        for r in hit:
            set_label(r, c["label"])
        done.append({**c, "observations": len(hit)})
    return done


def set_label(r, v):
    contact = r.get("role_hint") == "contact_group"
    if v in ("team0", "team1"):
        r["team"] = int(v[-1])
        if not contact:
            r["role_hint"] = "pitch_participant"
        r["unknown_kit"] = False
    elif v == "referee":
        r["team"] = None
        if not contact:
            r["role_hint"] = "referee"
        r["unknown_kit"] = False
    elif v == "other":
        r["team"] = None
        r["role_hint"] = "touchline_person"
    else:
        raise ValueError(f"Unknown label: {v}")
    r["review_verdict"] = v


def apply_verdicts(teams_path, review_path, output_path, corrections_path=None):
    out_path = Path(output_path)
    if out_path.exists():
        raise SystemExit("Output exists; choose a new path")
    data = json.loads(Path(teams_path).read_text(encoding="utf-8"))
    verdicts = {int(k): v for k, v in json.loads(Path(review_path).read_text(encoding="utf-8"))["verdicts"].items()}
    changed = Counter()
    verdicts = {t: "other" if v.startswith("sub_") else v for t, v in verdicts.items()}
    mixed = sorted(t for t, v in verdicts.items() if v == "mixed")
    for r in data["tracks"]:
        v = verdicts.get(r["track_id"])
        if v not in ("team0", "team1", "referee", "other"):
            continue
        before = auto_label(r)
        set_label(r, v)
        changed[f"{before}->{v}"] += before != v
    fixed = []
    if corrections_path:
        fixed = apply_corrections(data["tracks"], json.loads(Path(corrections_path).read_text(encoding="utf-8"))["corrections"])
    summary = {"corrections": fixed, "verdicts": dict(Counter(verdicts.values())), "observations_changed": {k: n for k, n in changed.items() if n},
               "mixed_tracks_unchanged": mixed, "source": str(teams_path), "review": str(review_path)}
    data["team_review"] = summary
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("teams")
    b.add_argument("manifest")
    b.add_argument("output_dir")
    b.add_argument("--min-obs", type=int, default=MIN_OBS)
    bl = sub.add_parser("blind", help="ground-truth page with no automatic labels, one card per segment")
    bl.add_argument("tracks")
    bl.add_argument("manifest")
    bl.add_argument("output_dir")
    bl.add_argument("--team-names", nargs=2, required=True, metavar=("TEAM0", "TEAM1"), help="kit descriptions for the two buttons")
    a_ = sub.add_parser("apply")
    a_.add_argument("teams")
    a_.add_argument("review_json")
    a_.add_argument("output")
    a_.add_argument("--corrections", help="frame-level corrections JSON")
    a = ap.parse_args()
    if a.cmd == "build":
        page, n = build_page(a.teams, a.manifest, a.output_dir, a.min_obs)
        print(f"{n} tracks -> {page}")
    elif a.cmd == "blind":
        page, n = build_blind_page(a.tracks, a.manifest, a.output_dir, a.team_names)
        print(f"{n} segments -> {page}")
    else:
        print(json.dumps(apply_verdicts(a.teams, a.review_json, a.output, a.corrections), indent=1))


if __name__ == "__main__":
    main()
