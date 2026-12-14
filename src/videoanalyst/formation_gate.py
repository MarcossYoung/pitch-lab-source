"""Stand-in formation gate (roadmap M3) while the formation detector cannot see our footage.

A scrum, ruck or maul shows up in tracker output as a group of boxes that stays put: players pack together, the tracker merges them into
contact-group boxes (a 16-player scrum gave only 4-9 boxes), and the group does not move for seconds. So the gate does not count players.
1. Per frame, join on-pitch boxes (players, contact groups, referee) that are close in the image (scaled by box height) into groups of >= MIN_BOXES.
2. Follow each group through frames by its pitch-metre centre, compared with the episode's running mean position (within MATCH_M, gaps up to MAX_GAP frames allowed).
3. A group that stays for >= MIN_SECONDS is a formation episode. Its team mix and a nearby referee are recorded as evidence, not required.
The type (scrum / ruck / maul) is not decided here. Tuned on one clip (clip_544_574, 31 owner-labelled frames): treat thresholds as provisional.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

JOIN_K = 1.0          # boxes join when centres are closer than JOIN_K x the taller box (vertical distance counted 1.5x)
MIN_BOXES = 3
MIN_POSITIONED = 2
MATCH_M = 3.0
MAX_GAP = 2
MIN_SECONDS = 2.0
REFEREE_NEAR_M = 6.0


def _centre(r):
    b = r["bbox_xyxy"]
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[3] - b[1]


def frame_groups(rows, join_k=JOIN_K):
    rows = [r for r in rows if r.get("role_hint") != "touchline_person"]
    n = len(rows)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    c = [_centre(r) for r in rows]
    for i in range(n):
        for j in range(i + 1, n):
            d = ((c[i][0] - c[j][0]) ** 2 + ((c[i][1] - c[j][1]) * 1.5) ** 2) ** 0.5
            if d < join_k * max(c[i][2], c[j][2]):
                parent[find(i)] = find(j)
    g = defaultdict(list)
    for i in range(n):
        g[find(i)].append(rows[i])
    out = []
    for members in g.values():
        pts = [(r["x_m"], r["y_m"]) for r in members if r.get("x_m") is not None]
        if len(members) >= MIN_BOXES and len(pts) >= MIN_POSITIONED:
            out.append({"x": st.median(p[0] for p in pts), "y": st.median(p[1] for p in pts), "boxes": len(members),
                        "teams": sorted({r["team"] for r in members if r.get("team") is not None}),
                        "contact_boxes": sum(r.get("role_hint") == "contact_group" for r in members),
                        "referee": any(r.get("role_hint") == "referee" for r in members)})
    return out


def episodes(rows, fps=5.0, match_m=MATCH_M, max_gap=MAX_GAP, min_seconds=MIN_SECONDS):
    by_frame = defaultdict(list)
    for r in rows:
        by_frame[r["frame_index"]].append(r)
    times = {r["frame_index"]: r["timestamp_seconds"] for r in rows}
    open_eps, done = [], []
    for fi in sorted(by_frame):
        used = set()
        groups = frame_groups(by_frame[fi])
        for ep in list(open_eps):
            cands = [(((g["x"] - ep["x"]) ** 2 + (g["y"] - ep["y"]) ** 2) ** 0.5, k) for k, g in enumerate(groups) if k not in used]
            cands = [c for c in cands if c[0] < match_m]
            if cands:
                _, k = min(cands)
                used.add(k)
                g = groups[k]
                ep["obs"].append({"frame_index": fi, **g})
                ep.update(x=st.mean(a["x"] for a in ep["obs"]), y=st.mean(a["y"] for a in ep["obs"]), last=fi, miss=0)   # running mean: a drifting group stops matching
            else:
                ep["miss"] += 1
                if ep["miss"] > max_gap:
                    open_eps.remove(ep)
                    done.append(ep)
        for k, g in enumerate(groups):
            if k not in used:
                open_eps.append({"x": g["x"], "y": g["y"], "first": fi, "last": fi, "miss": 0, "obs": [{"frame_index": fi, **g}]})
    done += open_eps
    out = []
    for ep in done:
        t0, t1 = times[ep["first"]], times[ep["last"]]
        if t1 - t0 + 1.0 / fps < min_seconds:
            continue
        o = ep["obs"]
        out.append({"first_frame": ep["first"], "last_frame": ep["last"], "t0": t0, "t1": t1,
                    "x_m": round(st.median(a["x"] for a in o), 1), "y_m": round(st.median(a["y"] for a in o), 1),
                    "median_boxes": st.median(a["boxes"] for a in o), "both_teams_share": round(sum(len(a["teams"]) == 2 for a in o) / len(o), 2),
                    "contact_box_share": round(sum(a["contact_boxes"] > 0 for a in o) / len(o), 2),
                    "referee_share": round(sum(a["referee"] for a in o) / len(o), 2)})
    return sorted(out, key=lambda e: e["t0"])


def frames_in_episodes(eps):
    return {f for e in eps for f in range(e["first_frame"], e["last_frame"] + 1)}


def score_against_labels(eps, labels, stride=5):
    """labels: owner labelling JSON; frame i of the labelling page is manifest frame i*stride."""
    pos = frames_in_episodes(eps)
    tp = fp = fn = tn = 0
    for i, f in enumerate(labels["frames"]):
        if not f.get("reviewed"):
            continue
        truth = bool(f["boxes"])
        pred = i * stride in pos
        tp += truth and pred
        fn += truth and not pred
        fp += (not truth) and pred
        tn += (not truth) and not pred
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("teams")
    ap.add_argument("output")
    ap.add_argument("--labels", help="owner formation labels JSON to score against")
    a = ap.parse_args()
    data = json.loads(Path(a.teams).read_text(encoding="utf-8"))
    eps = episodes(data["tracks"])
    result = {"source": a.teams, "params": {"join_k": JOIN_K, "min_boxes": MIN_BOXES, "match_m": MATCH_M, "max_gap": MAX_GAP, "min_seconds": MIN_SECONDS}, "episodes": eps}
    if a.labels:
        result["score"] = score_against_labels(eps, json.loads(Path(a.labels).read_text(encoding="utf-8")))
    Path(a.output).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({"episodes": len(eps), "score": result.get("score")}))


if __name__ == "__main__":
    main()
