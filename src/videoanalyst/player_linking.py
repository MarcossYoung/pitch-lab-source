"""Link identities across contact episodes (stage A, conservative).

Contact boxes (rucks, mauls, tackles) carry no identity (track_contact). This module:
1. groups contact observations into episodes (connected in time and space);
2. finds the identity segments that END as an episode starts (entering) and the ones that START as it ends (exiting), near its footprint;
3. proposes links entering -> exiting. A link needs: same team when both have a team verdict, exit after entry, physically reachable
   (distance vs. time), kit-appearance cost under a limit, and to be the clear best for BOTH segments (margin over the runner-up).
Anything else is left unlinked (a new identity). Nothing here edits tracks; the output is a list of proposed links with their evidence,
meant to be checked with the before/after crop sheet (scripts/link_sheet.py) before being applied.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

NEIGHBOUR_FRAMES = 2          # contact observations this close in time (samples) can belong to one episode
NEIGHBOUR_HEIGHTS = 1.5       # ... if their box centres are within this many box heights (only when a pitch position is missing)
NEIGHBOUR_M = 3.0             # ... or, preferably, if their ground points are within this many metres
ENTRY_SLACK = 4               # a segment counts as entering if it ends up to this many samples before the episode starts
EXIT_SLACK = 4                # ... and as exiting if it starts up to this many samples after the episode ends
RADIUS_PAD_M = 3.0
MAX_SPEED_MPS = 9.0
SAMPLE_FPS = 5.0
YELLOW_SEGMENT_SHARE = 0.05   # a segment where >= 30% of observations show this much yellow is the referee: never linked as a player
YELLOW_SEGMENT_FRACTION = 0.30
MAX_COST = 0.55
MARGIN = 0.08


def _centre(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def contact_episodes(rows):
    """rows: positioned observations. Returns episodes: dict(id, frames (first, last), obs (row indexes), tracks, centre_m, radius_m)."""
    idx = [i for i, r in enumerate(rows) if r.get("identity_state") == "contact"]
    parent = {i: i for i in idx}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    by_frame = {}
    for i in idx:
        by_frame.setdefault(rows[i]["frame_index"], []).append(i)
    for i in idx:
        r = rows[i]
        cx, cy = _centre(r["bbox_xyxy"])
        h = r["bbox_xyxy"][3] - r["bbox_xyxy"][1]
        for f in range(r["frame_index"], r["frame_index"] + NEIGHBOUR_FRAMES + 1):
            for j in by_frame.get(f, []):
                if j == i:
                    continue
                o = rows[j]
                ox, oy = _centre(o["bbox_xyxy"])
                oh = o["bbox_xyxy"][3] - o["bbox_xyxy"][1]
                if r.get("x_m") is not None and o.get("x_m") is not None:
                    near = ((r["x_m"] - o["x_m"]) ** 2 + (r["y_m"] - o["y_m"]) ** 2) ** 0.5 <= NEIGHBOUR_M     # metres: pixel distance chained far boxes to big near ones
                else:
                    near = ((cx - ox) ** 2 + (cy - oy) ** 2) ** 0.5 <= NEIGHBOUR_HEIGHTS * max(h, oh)
                if near:
                    parent[find(i)] = find(j)
    groups = {}
    for i in idx:
        groups.setdefault(find(i), []).append(i)
    episodes = []
    for k, members in enumerate(sorted(groups.values(), key=lambda m: min(rows[i]["frame_index"] for i in m))):
        pts = np.array([(rows[i]["x_m"], rows[i]["y_m"]) for i in members if rows[i].get("x_m") is not None])
        centre = np.median(pts, axis=0) if len(pts) else None
        radius = float(np.max(np.linalg.norm(pts - centre, axis=1))) if len(pts) else None
        frames = [rows[i]["frame_index"] for i in members]
        episodes.append({"id": k, "frames": [min(frames), max(frames)], "obs": members, "tracks": sorted({rows[i]["track_id"] for i in members}),
                         "centre_m": None if centre is None else centre.tolist(), "radius_m": radius})
    return episodes


def segments(rows):
    """Non-contact, on-pitch identity segments: {segment_id: dict(first, last, first_pos, last_pos, team, team_share, n, track_id, obs)}."""
    out = {}
    for i, r in enumerate(rows):
        if r.get("segment_id") is None or r.get("role_hint") in ("touchline_person", "referee") or r.get("x_m") is None:
            continue
        s = out.setdefault(r["segment_id"], {"track_id": r["track_id"], "obs": []})
        s["obs"].append(i)
    for sid in [k for k, v in out.items() if sum((rows[i].get("yellow_share") or 0) >= YELLOW_SEGMENT_SHARE for i in v["obs"]) >= YELLOW_SEGMENT_FRACTION * len(v["obs"])]:
        del out[sid]
    for sid, s in out.items():
        s["obs"].sort(key=lambda i: rows[i]["frame_index"])
        a, b = rows[s["obs"][0]], rows[s["obs"][-1]]
        s.update(first=a["frame_index"], last=b["frame_index"], first_pos=(a["x_m"], a["y_m"]), last_pos=(b["x_m"], b["y_m"]), n=len(s["obs"]))
        votes = [rows[i]["team"] for i in s["obs"] if rows[i].get("team") is not None]
        if votes:
            team = max(set(votes), key=votes.count)
            s["team"], s["team_share"] = team, votes.count(team) / len(votes)
        else:
            s["team"], s["team_share"] = None, 0.0
    return out


def entering_exiting(episode, segs):
    """Segments that end just before / start just after the episode, near its footprint."""
    if episode["centre_m"] is None:
        return [], []
    c = np.array(episode["centre_m"])
    r = episode["radius_m"] + RADIUS_PAD_M
    f0, f1 = episode["frames"]
    enter, leave = [], []
    for sid, s in segs.items():
        if f0 - ENTRY_SLACK <= s["last"] <= f1 and np.linalg.norm(np.array(s["last_pos"]) - c) <= r and s["last"] - s["first"] >= 0:
            enter.append(sid)
        if f0 <= s["first"] <= f1 + EXIT_SLACK and np.linalg.norm(np.array(s["first_pos"]) - c) <= r:
            leave.append(sid)
    leave = [x for x in leave if x not in enter]
    return enter, leave


def hellinger(a, b):
    return float(np.linalg.norm(np.sqrt(a) - np.sqrt(b)) / np.sqrt(2))


def pair_cost(e, x, hists):
    """None if the pair is not allowed, else the appearance cost."""
    if e["team"] is not None and x["team"] is not None and e["team"] != x["team"]:
        return None
    if x["first"] <= e["last"]:
        return None
    dt = (x["first"] - e["last"]) / SAMPLE_FPS
    d = float(np.linalg.norm(np.array(x["first_pos"]) - np.array(e["last_pos"])))
    if d > MAX_SPEED_MPS * dt + RADIUS_PAD_M:
        return None
    return float(hellinger(hists[e["sid"]], hists[x["sid"]])) if e["sid"] in hists and x["sid"] in hists else None


def propose_links(episode, segs, hists):
    enter, leave = entering_exiting(episode, segs)
    cost = {}
    for a in enter:
        for b in leave:
            c = pair_cost({**segs[a], "sid": a}, {**segs[b], "sid": b}, hists)
            if c is not None:
                cost[(a, b)] = c
    links = []
    for (a, b), c in cost.items():
        if c > MAX_COST:
            continue
        other_a = sorted(v for (x, y), v in cost.items() if x == a and y != b)
        other_b = sorted(v for (x, y), v in cost.items() if y == b and x != a)
        best_a = other_a[0] if other_a else None
        best_b = other_b[0] if other_b else None
        if (best_a is not None and best_a - c < MARGIN) or (best_b is not None and best_b - c < MARGIN):
            continue
        links.append({"episode": episode["id"], "from": a, "to": b, "cost": c,
                      "margin": min([m - c for m in (best_a, best_b) if m is not None], default=None),
                      "same_tracker_id": segs[a]["track_id"] == segs[b]["track_id"],
                      "team": segs[a]["team"] if segs[a]["team"] is not None else segs[b]["team"]})
    return {"episode": episode["id"], "entering": enter, "exiting": leave, "links": links}


def one_link_per_segment(links):
    """A segment can be the start or the end of one link only: keep the lowest-cost link when a segment shows up in several episodes."""
    kept, used_from, used_to = [], set(), set()
    for l in sorted(links, key=lambda l: l["cost"]):
        if l["from"] in used_from or l["to"] in used_to:
            continue
        kept.append(l); used_from.add(l["from"]); used_to.add(l["to"])
    return kept


def segment_histograms(rows, frames_by_index):
    """Palette histogram per segment from torso pixels (team_colour machinery)."""
    from . import team_colour as tc
    by_obs = {}
    per_track = tc.extract_pixels(rows, frames_by_index, by_obs)
    palette = tc.build_palette(per_track)
    seg_pixels = {}
    for r in rows:
        px = by_obs.get((r["frame_index"], r["track_id"]))
        if px is not None and r.get("segment_id") is not None:
            seg_pixels.setdefault(r["segment_id"], []).append(px)
    out = {}
    for sid, sets in seg_pixels.items():
        pts = tc.pixel_features(np.vstack(sets))
        idx = np.argmin(((pts[:, None] - palette[None]) ** 2).sum(2), axis=1)
        out[sid] = np.bincount(idx, minlength=len(palette)) / len(idx)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teams", type=Path, required=True, help="team_colour output (positions + team)")
    p.add_argument("--frames-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit("Output exists; choose a new path")
    rows = json.loads(a.teams.read_text(encoding="utf-8"))["tracks"]
    manifest = json.loads(a.frames_manifest.read_text(encoding="utf-8"))
    frames = {i: f["path"] for i, f in enumerate(manifest["frames"])}
    segs = segments(rows)
    hists = segment_histograms(rows, frames)
    eps = contact_episodes(rows)
    results = [propose_links(e, segs, hists) for e in eps]
    links = one_link_per_segment([l for r in results for l in r["links"]])
    summary = {"episodes": len(eps), "segments": len(segs), "episodes_with_entering_and_exiting": sum(1 for r in results if r["entering"] and r["exiting"]),
               "links": len(links), "links_same_tracker_id": sum(l["same_tracker_id"] for l in links)}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"summary": summary, "params": {"max_cost": MAX_COST, "margin": MARGIN, "max_speed_mps": MAX_SPEED_MPS},
                                    "episodes": [{k: v for k, v in e.items() if k != "obs"} | {"entering": r["entering"], "exiting": r["exiting"]} for e, r in zip(eps, results)],
                                    "links": links, "segments": {k: {kk: vv for kk, vv in v.items() if kk != "obs"} for k, v in segs.items()}}), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
