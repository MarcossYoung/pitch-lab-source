"""Team separation by kit colour.

Per observation: take the torso patch of the box (central width, upper-middle height) and drop grass-coloured pixels (contact observations and
tiny boxes are skipped, they mix several players).
Pooled torso pixels define a kit palette (8 colours); each track is its palette histogram (so a two-tone kit stays one signature); tracks are
clustered on those histograms. Clusters holding >= 20% of the tracks are teams, smaller ones are `other` (referee, staff, outliers). Clusters are anonymous (0, 1, 2): which one is Miami and which is Houston is a label the owner supplies, never guessed here.
The output is advisory: every track keeps its position, `team_cluster` is None when there was too little usable evidence, and `team_margin`
(distance to the second-nearest centre divided by distance to the nearest) says how clear the call is.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

TORSO_X = (0.2, 0.8)       # share of box width
TORSO_Y = (0.15, 0.55)     # share of box height (head and shorts/legs excluded)
MIN_BOX_HEIGHT_PX = 40
MIN_PIXELS = 30
MIN_OBSERVATIONS = 3       # usable observations needed for a track colour
GRASS_HUE = (30, 90)       # OpenCV hue units (0-179)
GRASS_MIN_SAT = 50
PALETTE_SIZE = 16
PALETTE_PIXELS_PER_TRACK = 300
HIST_POWER = 0.5          # histogram transform: 0.5 = Hellinger; lower gives rare colours (a small pink share of a kit) more say
CLUSTERS = 7   # over-clustering before the merge into two teams
L_WEIGHT = 0.5             # lightness varies with shade and exposure; chroma carries the kit colour


def torso_pixels(image_bgr, bbox, max_pixels=150, rng=None, min_height=None):
    """Lab pixels (N, 3) of the torso patch with grass removed, subsampled to max_pixels; None if the box is too small or too little remains."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    if h < (MIN_BOX_HEIGHT_PX if min_height is None else min_height) or w <= 0:
        return None
    ix1, ix2 = int(round(x1 + TORSO_X[0] * w)), int(round(x1 + TORSO_X[1] * w))
    iy1, iy2 = int(round(y1 + TORSO_Y[0] * h)), int(round(y1 + TORSO_Y[1] * h))
    H, W = image_bgr.shape[:2]
    ix1, ix2, iy1, iy2 = max(0, ix1), min(W, ix2), max(0, iy1), min(H, iy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    patch = image_bgr[iy1:iy2, ix1:ix2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (hsv[:, 0] >= GRASS_HUE[0]) & (hsv[:, 0] <= GRASS_HUE[1]) & (hsv[:, 1] >= GRASS_MIN_SAT)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)[~grass]
    if len(lab) < MIN_PIXELS:
        return None
    if len(lab) > max_pixels:
        lab = lab[(rng or np.random.default_rng(0)).choice(len(lab), max_pixels, replace=False)]
    return lab


YELLOW_HUE = (18, 40)      # OpenCV hue units; the referee's fluorescent yellow shirt (Miami v Houston). Other referee kits would need their own colour.
YELLOW_MIN_SAT = 110
YELLOW_MIN_VAL = 140
YELLOW_REFEREE_SHARE = 0.25  # share of the torso patch that is yellow for the box to count as the referee
YELLOW_WITH_CLASS_SHARE = 0.05  # lower share accepted when the detector also called the box referee (a running referee's loose box dilutes the yellow)


def yellow_share(image_bgr, bbox):
    """Share of the torso patch that is fluorescent yellow, or None for a box too small to judge."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    if h < MIN_BOX_HEIGHT_PX or w <= 0:
        return None
    H, W = image_bgr.shape[:2]
    patch = image_bgr[max(0, int(y1 + TORSO_Y[0] * h)):min(H, int(y1 + TORSO_Y[1] * h)), max(0, int(x1 + TORSO_X[0] * w)):min(W, int(x1 + TORSO_X[1] * w))]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    return float(((hsv[:, 0] >= YELLOW_HUE[0]) & (hsv[:, 0] <= YELLOW_HUE[1]) & (hsv[:, 1] >= YELLOW_MIN_SAT) & (hsv[:, 2] >= YELLOW_MIN_VAL)).mean())


def yellow_shares(rows, frames_by_index):
    """One pass over the frames: {(frame_index, track_id): share or None}."""
    by_frame = {}
    for r in rows:
        by_frame.setdefault(r["frame_index"], []).append(r)
    out = {}
    for fi, rs in by_frame.items():
        img = cv2.imread(str(frames_by_index[fi])) if fi in frames_by_index else None
        for r in rs:
            out[(fi, r["track_id"])] = None if img is None else yellow_share(img, r["bbox_xyxy"])
    return out


def pixel_features(lab):
    """Lab -> feature space with lightness down-weighted (kit colour is mostly chroma)."""
    lab = np.asarray(lab, float)
    return np.stack([lab[:, 0] * L_WEIGHT, lab[:, 1] - 128.0, lab[:, 2] - 128.0], axis=1)


def build_palette(per_track, size=PALETTE_SIZE, per_track_pixels=PALETTE_PIXELS_PER_TRACK):
    """Kit palette discovered from the torso pixels in the clip: `size` colour centres. Every track contributes the same number of pixels so a
    rare kit (referee, staff) is not drowned by the two teams."""
    rng = np.random.default_rng(1)
    chunks = []
    for sets in per_track.values():
        if len(sets) < MIN_OBSERVATIONS:
            continue
        pts_t = pixel_features(np.vstack(sets))
        chunks.append(pts_t[rng.choice(len(pts_t), per_track_pixels, replace=len(pts_t) < per_track_pixels)])
    pts = np.vstack(chunks)
    centres, _ = kmeans(pts, size, restarts=5, iterations=40)
    return centres


def track_histograms(per_track_pixels, palette):
    """{track_id: (hist over palette, n_observations)} - the share of a track's torso pixels nearest each palette colour."""
    out = {}
    for t, sets in per_track_pixels.items():
        if len(sets) < MIN_OBSERVATIONS:
            continue
        pts = pixel_features(np.vstack(sets))
        idx = np.argmin(((pts[:, None] - palette[None]) ** 2).sum(2), axis=1)
        out[t] = (np.bincount(idx, minlength=len(palette)) / len(idx), len(sets))
    return out


TEAMS = 2
JOIN_SPREADS = 1.0         # tuned on the 544-574 s clip only (0.8 left two Miami tracks in 'other'; 1.5 let a staff vest in); a small group joins a team when its nearest member is within this multiple of the team's typical nearest-member distance
TEAM_MIN_SHARE = 0.10      # over-clustered groups holding at least this share of the coloured tracks are team candidates; smaller ones are 'other'


def cluster_tracks(hists, k=CLUSTERS, teams=TEAMS, model=None):
    """Clusters track palette histograms (Hellinger-style transform) into k groups, then merges the large groups into `teams` teams.
    Over-clustering first keeps a two-tone kit (blue-heavy and pink-heavy tracks) from being cut by a rare colour; the merge puts such groups
    back together. Groups below TEAM_MIN_SHARE of the tracks are `other` (referee, staff, odd crops).
    Returns {track_id: {cluster, kind ('team' | 'other'), team (0..teams-1 by size, None for other), margin}}. `cluster` is the pre-merge group.
    `model`, if given, is a dict filled with the fitted groups so that assign_track can place further tracks without refitting."""
    ids = sorted(hists)
    if len(ids) < k:
        return {}
    pts = np.array([hists[t][0] for t in ids]) ** HIST_POWER
    centres, labels = kmeans(pts, k)
    sizes = np.bincount(labels, minlength=k)
    big = [j for j in range(k) if sizes[j] / len(ids) >= TEAM_MIN_SHARE]
    groups = {j: [j] for j in big}                      # average-linkage merge of the big groups down to `teams`
    def centre(members):
        m = np.array([c for c in members for _ in range(int(sizes[c]))])
        return np.average(centres[list(set(members))], axis=0, weights=[sizes[c] for c in sorted(set(members))])
    while len(groups) > teams:
        keys = list(groups)
        a, b = min(((x, y) for ix, x in enumerate(keys) for y in keys[ix + 1:]),
                   key=lambda xy: np.linalg.norm(centre(groups[xy[0]]) - centre(groups[xy[1]])))
        groups[a] = groups[a] + groups.pop(b)
    order = sorted(groups, key=lambda g: -sum(sizes[c] for c in groups[g]))
    team_of = {c: rank for rank, g in enumerate(order) for c in groups[g]}
    team_centres = np.array([centre(groups[g]) for g in order]) if groups else None
    out = {}
    member = {t: team_of[int(l)] for t, l in zip(ids, labels) if int(l) in team_of}
    point = dict(zip(ids, pts))
    members = {r: [t for t, v in member.items() if v == r] for r in range(teams)}
    nn_spread = {}                                # per team: 90th percentile of each member's distance to its nearest other member
    for r, ms in members.items():
        if len(ms) > 1:
            nn = [min(np.linalg.norm(point[t] - point[u]) for u in ms if u != t) for t in ms]
            nn_spread[r] = float(np.percentile(nn, 90))
    fitted = {"centres": centres, "team_of": team_of, "member_points": {r: [point[t] for t in ms] for r, ms in members.items()},
              "nn_spread": nn_spread}
    if model is not None:
        model.update(fitted)
    for t, l in zip(ids, labels):
        out[t] = _track_verdict(point[t], int(l), fitted)
    return out


def _track_verdict(pt, label, fitted):
    """Verdict of one track point whose over-clustered group is `label`, against the fitted groups."""
    team_of, nn_spread = fitted["team_of"], fitted["nn_spread"]
    d = {r: min(float(np.linalg.norm(pt - q)) for q in ms) for r, ms in fitted["member_points"].items() if ms and r in nn_spread}
    ranked = sorted(d, key=d.get)
    margin = d[ranked[1]] / d[ranked[0]] if len(ranked) > 1 and d[ranked[0]] > 1e-9 else 99.0
    if label in team_of:
        return {"cluster": label, "kind": "team", "team": team_of[label], "margin": float(margin), "joined": False}
    if ranked and d[ranked[0]] <= nn_spread[ranked[0]] * JOIN_SPREADS:
        # a small group whose colours sit as close to a team member as members sit to each other (e.g. a pink-heavy view of the same kit) joins
        return {"cluster": label, "kind": "team", "team": ranked[0], "margin": float(margin), "joined": True}
    return {"cluster": label, "kind": "other", "team": None, "margin": None, "joined": False}


def assign_track(hist, fitted):
    """Places a track that took no part in the fit: nearest fitted over-clustered group, then the same team / join / other rule as the fitted tracks."""
    pt = np.asarray(hist, float) ** HIST_POWER
    label = int(np.argmin(((fitted["centres"] - pt) ** 2).sum(1)))
    return _track_verdict(pt, label, fitted)


def extract_pixels(rows, frames_by_index, by_obs=None, min_height=None):
    """rows: tracker observations (frame_index, track_id, bbox_xyxy, identity_state optional). frames_by_index: {frame_index: image path}.
    Returns {track_id: [pixel arrays]} from non-contact observations."""
    rng = np.random.default_rng(0)
    per_track = {}
    by_frame = {}
    for r in rows:
        if r.get("identity_state") != "contact" and r["frame_index"] in frames_by_index:
            by_frame.setdefault(r["frame_index"], []).append(r)
    for fi in sorted(by_frame):
        img = cv2.imread(str(frames_by_index[fi]))
        if img is None:
            continue
        for r in by_frame[fi]:
            px = torso_pixels(img, r["bbox_xyxy"], rng=rng, min_height=min_height)
            if px is not None:
                per_track.setdefault(r["track_id"], []).append(px)
                if by_obs is not None:
                    by_obs[(fi, r["track_id"])] = px
    return per_track


def assign_teams(rows, frames_by_index, k=CLUSTERS, per_track=None, model=None):  # per_track may be reused from extract_pixels
    per_track = per_track if per_track is not None else extract_pixels(rows, frames_by_index)
    palette = build_palette(per_track)
    hists = track_histograms(per_track, palette)
    return hists, cluster_tracks(hists, k, model=model), palette


def kmeans(points, k, seed=7, restarts=20, iterations=50):
    """Small deterministic k-means (numpy only). Returns (centres, labels). Best of several farthest-point initialisations."""
    points = np.asarray(points, float)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        centres = [points[rng.integers(len(points))]]
        while len(centres) < k:
            d = np.min([((points - c) ** 2).sum(1) for c in centres], axis=0)
            centres.append(points[rng.choice(len(points), p=d / d.sum())] if d.sum() > 0 else points[rng.integers(len(points))])
        centres = np.array(centres)
        for _ in range(iterations):
            labels = np.argmin(((points[:, None] - centres[None]) ** 2).sum(2), axis=1)
            new = np.array([points[labels == j].mean(0) if (labels == j).any() else centres[j] for j in range(k)])
            if np.allclose(new, centres):
                break
            centres = new
        labels = np.argmin(((points[:, None] - centres[None]) ** 2).sum(2), axis=1)
        inertia = float(((points - centres[labels]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, centres, labels)
    order = np.argsort(-np.bincount(best[2], minlength=k))   # cluster 0 = largest, so numbering is stable
    remap = {int(old): new for new, old in enumerate(order)}
    return best[1][order], np.array([remap[int(l)] for l in best[2]])


VOTE_WINDOW = 4            # observations either side (about 1 s at 5 fps) for the per-observation team vote
VOTE_REACH = 10            # an unjudged observation (contact, tiny box) takes the vote of the nearest judged one within this many observations


def team_centroids(hists, clusters, teams=TEAMS):
    """Mean (transformed) palette histogram of each team's member tracks."""
    out = {}
    for r in range(teams):
        pts = [np.asarray(hists[t][0]) ** HIST_POWER for t, c in clusters.items() if c["team"] == r and not c.get("joined")]
        if pts:
            out[r] = np.mean(pts, axis=0)
    return out


def observation_teams(rows, by_obs, palette, centroids, clusters):
    """Per-observation team, so an identity swap does not carry one team across a whole track.
    1. each judged observation votes for the nearest team centroid (its torso pixels -> palette histogram);
    2. a vote is the majority within +-VOTE_WINDOW judged observations of the same track;
    3. an observation with no judgement takes the nearest judged one in the track within VOTE_REACH, else the track's team.
    Tracks whose colours are `other` (staff vests) and tracks with no colour verdict stay None."""
    raw = {}
    for (fi, tid), px in by_obs.items():
        if clusters.get(tid, {}).get("kind") != "team" or not centroids:
            continue
        pts = pixel_features(px)
        idx = np.argmin(((pts[:, None] - palette[None]) ** 2).sum(2), axis=1)
        h = (np.bincount(idx, minlength=len(palette)) / len(idx)) ** HIST_POWER
        raw[(fi, tid)] = min(centroids, key=lambda r: float(np.linalg.norm(h - centroids[r])))
    by_track = {}
    for i, r in enumerate(rows):
        by_track.setdefault(r["track_id"], []).append(i)
    result = [None] * len(rows)
    for tid, idxs in by_track.items():
        c = clusters.get(tid)
        if c is None or c["kind"] != "team":
            continue
        idxs.sort(key=lambda i: rows[i]["frame_index"])
        votes = [raw.get((rows[i]["frame_index"], tid)) for i in idxs]
        judged = [k for k, v in enumerate(votes) if v is not None]
        for k, i in enumerate(idxs):
            window = [votes[j] for j in judged if abs(j - k) <= VOTE_WINDOW]
            if window:
                counts = {v: window.count(v) for v in set(window)}
                result[i] = max(counts, key=lambda v: (counts[v], v == c["team"]))
            else:
                near = [j for j in judged if abs(j - k) <= VOTE_REACH]
                result[i] = votes[min(near, key=lambda j: abs(j - k))] if near else c["team"]
    return result


def two_step_assign(rows, frames_by_index, floor, per_track, by_obs, palette, centroids, clusters, fitted, obs_team):
    """Opt-in second step. The palette, track clustering and centroids passed in were built from boxes >= MIN_BOX_HEIGHT_PX only and are NOT
    changed here. Boxes with floor <= height < MIN_BOX_HEIGHT_PX are then judged against them:
    - a track without a verdict that now has MIN_OBSERVATIONS usable observations is placed with assign_track;
    - observations under MIN_BOX_HEIGHT_PX, and all observations of newly placed tracks, take the usual per-observation vote over all judged boxes;
    - observations >= MIN_BOX_HEIGHT_PX of an already clustered track keep the first-step result.
    With floor == MIN_BOX_HEIGHT_PX nothing is added. yellow_share (referee) does not use the floor. Returns (obs_team, track verdicts)."""
    def height(r):
        return r["bbox_xyxy"][3] - r["bbox_xyxy"][1]
    small_by_obs = {}
    small = extract_pixels([r for r in rows if floor <= height(r) < MIN_BOX_HEIGHT_PX], frames_by_index, small_by_obs, min_height=floor)
    added = {}
    if fitted:                                  # no fitted groups (too few large-box tracks): nothing to assign to
        new = {t: per_track.get(t, []) + small.get(t, []) for t in sorted(set(per_track) | set(small)) if t not in clusters}
        for t, (hist, _) in track_histograms(new, palette).items():
            added[t] = assign_track(hist, fitted)
    verdicts = {**clusters, **added}
    second = observation_teams(rows, {**by_obs, **small_by_obs}, palette, centroids, verdicts)
    result = [obs_team[i] if r["track_id"] in clusters and height(r) >= MIN_BOX_HEIGHT_PX else second[i] for i, r in enumerate(rows)]
    return result, verdicts


def refine_roles(rows):
    """Referee is decided per observation by kit colour (yellow shirt), not per track: the tracker swaps identities (track 10 was the referee for
    17 s and then a Miami player), and the detector's referee class flickers. Role rules, in order:
    touchline_person and contact_group keep their role (a contact box is a group, not the referee); otherwise a yellow torso (or a slightly yellow one the detector also called referee) ->
    'referee'; anything else -> 'pitch_participant'. `unknown_kit` marks on-pitch tracks whose colours match neither team nor the referee."""
    out = []
    for r in rows:
        item = dict(r)
        role = item.get("role_hint")
        if role not in ("touchline_person", "contact_group"):
            share = item.get("yellow_share")
            is_ref = share is not None and (share >= YELLOW_REFEREE_SHARE or (share >= YELLOW_WITH_CLASS_SHARE and item.get("class_name") == "referee"))
            role = "referee" if is_ref else "pitch_participant"
        item["role_hint"] = role
        item["unknown_kit"] = item.get("team_kind") == "other" and role == "pitch_participant"
        out.append(item)
    return fill_referee_gaps(out)


REFEREE_GAP_OBS = 3        # an on-pitch observation within this many observations of a referee one in the same track, with a trace of yellow, is the referee
REFEREE_GAP_SHARE = 0.02


def fill_referee_gaps(rows):
    """Carries the referee role across short yellow dropouts (arm swing, a blurred frame) inside a track."""
    by_track = {}
    for i, r in enumerate(rows):
        by_track.setdefault(r["track_id"], []).append(i)
    for idxs in by_track.values():
        idxs.sort(key=lambda i: rows[i]["frame_index"])
        ref = [k for k, i in enumerate(idxs) if rows[i]["role_hint"] == "referee"]
        for k, i in enumerate(idxs):
            r = rows[i]
            if r["role_hint"] == "pitch_participant" and (r.get("yellow_share") or 0) >= REFEREE_GAP_SHARE and any(abs(k - j) <= REFEREE_GAP_OBS for j in ref):
                r["role_hint"] = "referee"
                r["unknown_kit"] = False
    for r in rows:
        if r["role_hint"] == "referee":
            r["team"] = None            # the referee belongs to no team
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--positions", type=Path, required=True)
    p.add_argument("--frames-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--k", type=int, default=CLUSTERS)
    p.add_argument("--two-step-floor", type=int, default=None,
                   help=f"opt-in: after grouping on boxes >= {MIN_BOX_HEIGHT_PX} px, also assign boxes down to this height to those groups")
    a = p.parse_args()
    if a.two_step_floor is not None and not 0 < a.two_step_floor <= MIN_BOX_HEIGHT_PX:
        raise SystemExit(f"--two-step-floor must be between 1 and {MIN_BOX_HEIGHT_PX}")
    if a.output.exists():
        raise SystemExit("Output exists; choose a new path")
    data = json.loads(a.positions.read_text(encoding="utf-8"))
    manifest = json.loads(a.frames_manifest.read_text(encoding="utf-8"))
    frames = {i: f["path"] for i, f in enumerate(manifest["frames"])}
    by_obs = {}
    per_track = extract_pixels(data["tracks"], frames, by_obs)
    fitted = {}
    hists, clusters, palette = assign_teams(data["tracks"], frames, a.k, per_track, model=fitted)
    centroids = team_centroids(hists, clusters)
    obs_team = observation_teams(data["tracks"], by_obs, palette, centroids, clusters)
    verdicts = clusters
    if a.two_step_floor is not None:
        obs_team, verdicts = two_step_assign(data["tracks"], frames, a.two_step_floor, per_track, by_obs, palette, centroids, clusters,
                                             fitted, obs_team)
    ys = yellow_shares(data["tracks"], frames)
    rows = []
    for n, r in enumerate(data["tracks"]):
        item = dict(r)
        c = verdicts.get(r["track_id"])
        item["team_cluster"] = None if c is None else c["cluster"]
        item["team_kind"] = None if c is None else c["kind"]
        item["team_track"] = None if c is None else c["team"]
        item["team"] = obs_team[n]
        item["yellow_share"] = ys.get((r["frame_index"], r["track_id"]))
        item["team_margin"] = None if c is None else c["margin"]
        rows.append(item)
    rows = refine_roles(rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    summary = {"tracks_with_colour": len(hists), "tracks_total": len({r["track_id"] for r in data["tracks"]}),
               "group_sizes": {str(j): sum(1 for c in clusters.values() if c["cluster"] == j) for j in range(a.k)},
               "team_sizes": {str(j): sum(1 for c in clusters.values() if c["team"] == j) for j in range(TEAMS)},
               "other_tracks": sum(1 for c in clusters.values() if c["kind"] == "other"),
               "palette_lab_chroma_space": palette.tolist()}
    a.output.write_text(json.dumps({**{k: v for k, v in data.items() if k != "tracks"}, "team_summary": summary, "tracks": rows}), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


