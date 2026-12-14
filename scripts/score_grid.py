"""Team gates of docs/SCORING_GRID.md (v1) over any set of (predictions file, blind review file) pairs.

python scripts/score_grid.py --kind development|test --pair PREDICTIONS REVIEW [--pair ...] [--append experiments/leaderboard.md]
Run from the repo root with PYTHONPATH="src;scripts". Predictions use the score_blind_teams format (`observations`), one file per clip.
Segment ids collide across clips, so each pair is tallied on its own and only COUNTS are pooled.

Interpretations (the grid does not spell these out):
- "points" are percentage points; limits are inclusive and compared on exact fractions of the counts, not on rounded shares.
- NO HARM's "between -1.0 and +3.0" is -1.0 <= T1 < +3.0 (exactly +3.0 passes T1).
- "baseline above 97%" is the pooled right share, strictly above; then only NO HARM or FAIL can be returned.
- Team numbers are scored under the better of the two namings, per clip and per method (as score_blind_teams does).
- Only team0/team1 verdicts are player observations; referee/other are non-players; mixed, skip and unreviewed segments are not scored.
- A clip without player observations is left out of T4; with no non-players at all, T3 has nothing to count and passes.
- A TEST block counts as frozen before labels only if every predictions file's current sha256 is in the freeze ledger on a line that says
  labels_at_record=none. Otherwise it is marked "after labels" and PASS is replaced by CANNOT PASS. The ledger is a local record: it shows
  the file is unchanged since that entry, and the entry states that no review file existed then; a hash alone cannot prove a time.
"""
import argparse
import datetime
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

BASELINE = "colour_current"
LEDGER = Path("experiments/frozen-predictions.txt")
DEVELOPMENT_CLIPS = ("1854_1872", "1225_1255", "1985_2015", "2570_2600")   # labels already used to choose or train methods
T1_MIN_GAIN = Fraction(3, 100)
T2_MAX_WRONG_RISE = Fraction(1, 100)
T3_MAX_NONPLAYER_RISE = Fraction(5, 100)
T4_MAX_CLIP_DROP = Fraction(2, 100)
NO_HARM_MIN_GAIN = Fraction(-1, 100)
BASELINE_CEILING = Fraction(97, 100)
DEFAULT_CHANGE_MIN_CLIPS, DEFAULT_CHANGE_MIN_OBS = 2, 1000
BUCKETS = ("< 25 px", "25-39 px", ">= 40 px", "height unknown")
KEYS = ("segment_id", "frame_index")
COUNTS = ("players", "right", "wrong", "none", "segments", "segments_not_right", "referee", "referee_given", "other", "other_given")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bucket(height):
    if height is None:
        return BUCKETS[3]
    return BUCKETS[0] if height < 25 else BUCKETS[1] if height < 40 else BUCKETS[2]


def tally(observations, verdicts, method, heights=None):
    """Counts for one method on ONE clip."""
    verdicts = {k: "other" if v.startswith("sub_") else v for k, v in verdicts.items()}   # substitutes are non-players
    heights = heights or {}
    players = [(o, int(verdicts[o["segment_id"]][-1])) for o in observations if verdicts.get(o["segment_id"]) in ("team0", "team1")]
    rights = [sum(o[method] is not None and o[method] ^ flip == t for o, t in players) for flip in (0, 1)]
    flip = 1 if rights[1] > rights[0] else 0
    c = dict.fromkeys(COUNTS, 0)
    c["buckets"] = {b: {"players": 0, "right": 0, "wrong": 0, "none": 0} for b in BUCKETS}
    segments = {}
    for o, t in players:
        outcome = "none" if o[method] is None else "right" if o[method] ^ flip == t else "wrong"
        b = c["buckets"][bucket(heights.get((o["segment_id"], o["frame_index"])))]
        for target in (c, b):
            target["players"] += 1
            target[outcome] += 1
        s = segments.setdefault(o["segment_id"], [0, 0])
        s[0] += outcome == "right"
        s[1] += 1
    c["segments"] = len(segments)
    c["segments_not_right"] = sum(2 * r <= n for r, n in segments.values())
    for o in observations:
        kind = verdicts.get(o["segment_id"])
        if kind in ("referee", "other"):
            c[kind] += 1
            c[f"{kind}_given"] += o[method] is not None
    return c


def pool(tallies):
    out = {k: sum(t[k] for t in tallies) for k in COUNTS}
    out["buckets"] = {b: {k: sum(t["buckets"][b][k] for t in tallies) for k in ("players", "right", "wrong", "none")} for b in BUCKETS}
    return out


def share(num, den):
    return Fraction(num, den) if den else Fraction(0)


def nonplayer_given(c):
    return share(c["referee_given"] + c["other_given"], c["referee"] + c["other"])


def gates(base_clips, challenger_clips):
    """base_clips / challenger_clips: {clip: tally}. Returns the deltas, the four gates and the verdict."""
    base, new = pool(list(base_clips.values())), pool(list(challenger_clips.values()))
    if not base["players"]:
        raise ValueError("No player observations")
    gain = share(new["right"], new["players"]) - share(base["right"], base["players"])
    wrong = share(new["wrong"], new["players"]) - share(base["wrong"], base["players"])
    nonplayer = nonplayer_given(new) - nonplayer_given(base)
    clip_deltas = {clip: share(challenger_clips[clip]["right"], challenger_clips[clip]["players"]) - share(b["right"], b["players"])
                   for clip, b in base_clips.items() if b["players"]}
    worst = min(clip_deltas, key=clip_deltas.get)
    t = {"T1": gain >= T1_MIN_GAIN, "T2": wrong <= T2_MAX_WRONG_RISE, "T3": nonplayer <= T3_MAX_NONPLAYER_RISE,
         "T4": clip_deltas[worst] >= -T4_MAX_CLIP_DROP}
    ceiling = share(base["right"], base["players"]) > BASELINE_CEILING
    safe = t["T2"] and t["T3"] and t["T4"]
    if safe and t["T1"] and not ceiling:
        verdict = "PASS"
    elif safe and NO_HARM_MIN_GAIN <= gain < T1_MIN_GAIN:
        verdict = "NO HARM"
    else:
        verdict = "FAIL"
    return {"gain": gain, "wrong_rise": wrong, "nonplayer_rise": nonplayer, "worst_clip": worst, "worst_clip_delta": clip_deltas[worst],
            "gates": t, "baseline_above_ceiling": ceiling, "verdict": verdict}


def read_ledger(path):
    """{sha256: ledger line} for entries recorded while no labels existed."""
    if not path or not Path(path).exists():
        return {}
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts and re.fullmatch(r"[0-9a-f]{64}", parts[0]) and "labels_at_record=none" in parts:
            out[parts[0]] = line
    return out


def clip_of(text):
    found = re.search(r"(?:clip_hindu_)?(\d+_\d+)", str(text).replace("\\", "/"))
    return found.group(1) if found else None


def load_pair(predictions_path, review_path):
    predictions = json.loads(Path(predictions_path).read_text(encoding="utf-8"))
    review = json.loads(Path(review_path).read_text(encoding="utf-8"))
    observations = predictions["observations"]
    verdicts = {k: "other" if v.startswith("sub_") else v for k, v in review["verdicts"].items()}
    clip = predictions.get("clip") or clip_of(re.sub(r".*(clip_hindu_\d+_\d+).*", r"\1", str(predictions_path).replace("\\", "/")))
    reviewed = re.search(r"clip_hindu_(\d+_\d+)", review.get("teams_file", ""))
    if reviewed and clip and reviewed.group(1) != clip:
        raise SystemExit(f"{predictions_path} (clip {clip}) is paired with a review of clip {reviewed.group(1)}")
    clip = clip or (reviewed.group(1) if reviewed else Path(predictions_path).stem)
    keys = [(o["segment_id"], o["frame_index"]) for o in observations]
    if len(keys) != len(set(keys)):
        raise SystemExit(f"{predictions_path}: duplicate observations")
    missing = {k for k, v in verdicts.items() if v in ("team0", "team1", "referee", "other")} - {k for k, _ in keys}
    if missing:
        raise SystemExit(f"{predictions_path}: {len(missing)} reviewed segments have no predictions")
    heights = {}
    tracks = Path(review.get("teams_file", "").replace("\\", "/"))
    if tracks.is_file():
        for r in json.loads(tracks.read_text(encoding="utf-8"))["tracks"]:
            if r.get("segment_id"):
                heights[(r["segment_id"], r["frame_index"])] = r["bbox_xyxy"][3] - r["bbox_xyxy"][1]
    methods = [k for k in observations[0] if k not in KEYS]
    if any(set(o) != set(observations[0]) for o in observations):
        raise SystemExit(f"{predictions_path}: observations do not all carry the same methods")
    return {"clip": clip, "predictions": str(predictions_path), "review": str(review_path), "predictions_sha256": sha256(predictions_path),
            "review_sha256": sha256(review_path), "observations": observations, "verdicts": verdicts, "heights": heights, "methods": methods,
            "cpu_seconds": predictions.get("cpu_seconds", {})}


def evaluate(pairs, kind, ledger=LEDGER, baseline=BASELINE):
    clips = [p["clip"] for p in pairs]
    if len(set(clips)) != len(clips):
        raise SystemExit(f"A clip appears twice: {clips}")
    if kind == "test" and set(clips) & set(DEVELOPMENT_CLIPS):
        raise SystemExit(f"Development clips cannot be in a TEST block: {sorted(set(clips) & set(DEVELOPMENT_CLIPS))}")
    methods = pairs[0]["methods"]
    if any(set(p["methods"]) != set(methods) for p in pairs):
        raise SystemExit("Predictions files do not hold the same methods")
    if baseline not in methods:
        raise SystemExit(f"Baseline {baseline} is missing")
    recorded = read_ledger(ledger)
    frozen = {p["clip"]: p["predictions_sha256"] in recorded for p in pairs}
    tallies = {m: {p["clip"]: tally(p["observations"], p["verdicts"], m, p["heights"]) for p in pairs} for m in methods}
    pooled = {m: pool(list(t.values())) for m, t in tallies.items()}
    results = {m: gates(tallies[baseline], tallies[m]) for m in methods if m != baseline}
    all_frozen = all(frozen.values())
    for r in results.values():
        r["shown"] = r["verdict"]
        if kind == "test" and not all_frozen and r["verdict"] == "PASS":
            r["shown"] = "CANNOT PASS (after labels)"
    cpu = {m: (sum(p["cpu_seconds"][m] for p in pairs) if all(m in p["cpu_seconds"] for p in pairs) else None) for m in methods}
    return {"kind": kind, "baseline": baseline, "pairs": pairs, "frozen": frozen, "all_frozen": all_frozen, "methods": methods,
            "tallies": tallies, "pooled": pooled, "results": results, "cpu_seconds": cpu}


def pct(num, den):
    return f"{100 * num / den:.1f}%" if den else "-"


def points(x):
    return f"{float(100 * x):+.2f}"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows] + [""]


def score_row(c):
    return [c["players"], pct(c["right"], c["players"]), pct(c["wrong"], c["players"]), pct(c["none"], c["players"]),
            f"{c['referee_given'] + c['other_given']}/{c['referee'] + c['other']} ({pct(c['referee_given'] + c['other_given'], c['referee'] + c['other'])})",
            f"{c['referee_given']}/{c['referee']}", f"{c['other_given']}/{c['other']}", f"{c['segments_not_right']}/{c['segments']}"]


SCORE_HEADER = ["player n", "right", "wrong", "no team", "non-players GIVEN a team", "referee given", "other given", "segments mostly not right"]


def markdown(ev, title="", date=None):
    date = date or datetime.date.today().isoformat()
    kind = ev["kind"].upper()
    status = "frozen before labels (sha256 verified in ledger)" if ev["all_frozen"] else "NOT verified as frozen before labels: AFTER LABELS"
    lines = [f"## {date} {kind}: {title}".rstrip(": "), "",
             f"Grid v1 (docs/SCORING_GRID.md). Baseline `{ev['baseline']}`. Predictions: **{status}**."]
    if ev["kind"] == "development":
        lines.append("Development data: verdicts show where the gates fall; they cannot pass a method or change the default.")
    elif not ev["all_frozen"]:
        lines.append("After labels: no verdict in this block can pass.")
    n = ev["pooled"][ev["baseline"]]["players"]
    if ev["kind"] == "test" and (len(ev["pairs"]) < DEFAULT_CHANGE_MIN_CLIPS or n < DEFAULT_CHANGE_MIN_OBS):
        lines.append(f"Too small to change a default: needs {DEFAULT_CHANGE_MIN_CLIPS} test clips and {DEFAULT_CHANGE_MIN_OBS} player observations"
                     f" (here {len(ev['pairs'])} and {n}).")
    lines += [""] + table(["clip", "player n", "player segments", "predictions sha256", "review sha256", "frozen before labels"],
                          [[p["clip"], ev["tallies"][ev["baseline"]][p["clip"]]["players"], ev["tallies"][ev["baseline"]][p["clip"]]["segments"],
                            p["predictions_sha256"][:16], p["review_sha256"][:16], "yes" if ev["frozen"][p["clip"]] else "no"] for p in ev["pairs"]])
    lines += ["### Gates (pooled; points against baseline)", ""]
    rows = []
    for m, r in ev["results"].items():
        mark = {k: "ok" if v else "fail" for k, v in r["gates"].items()}
        rows.append([m, f"{points(r['gain'])} {mark['T1']}", f"{points(r['wrong_rise'])} {mark['T2']}", f"{points(r['nonplayer_rise'])} {mark['T3']}",
                     f"{points(r['worst_clip_delta'])} on {r['worst_clip']} {mark['T4']}", f"**{r['shown']}**"])
    lines += table(["challenger", "T1 right (>= +3.0)", "T2 wrong (<= +1.0)", "T3 non-players (<= +5.0)", "T4 worst clip (>= -2.0)", "verdict"], rows)
    if any(r["baseline_above_ceiling"] for r in ev["results"].values()):
        lines += ["Baseline is above 97% on this clip set, so +3 points is impossible: only NO HARM is judged.", ""]
    lines += ["### Pooled", ""] + table(["method"] + SCORE_HEADER + ["CPU s"],
                                        [[m] + score_row(ev["pooled"][m]) + ["not recorded" if ev["cpu_seconds"][m] is None else f"{ev['cpu_seconds'][m]:.1f}"]
                                         for m in ev["methods"]])
    lines += ["### Per clip", ""] + table(["clip", "method"] + SCORE_HEADER,
                                          [[p["clip"], m] + score_row(ev["tallies"][m][p["clip"]]) for p in ev["pairs"] for m in ev["methods"]])
    lines += ["### By box height (pooled player observations; right / wrong / no team)", ""]
    used = [b for b in BUCKETS if ev["pooled"][ev["baseline"]]["buckets"][b]["players"]]
    lines += table(["method"] + [f"{b} (n={ev['pooled'][ev['baseline']]['buckets'][b]['players']})" for b in used],
                   [[m] + [" / ".join(pct(ev["pooled"][m]["buckets"][b][k], ev["pooled"][m]["buckets"][b]["players"]) for k in ("right", "wrong", "none"))
                           for b in used] for m in ev["methods"]])
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("PREDICTIONS", "REVIEW"))
    ap.add_argument("--kind", choices=("development", "test"), required=True)
    ap.add_argument("--ledger", type=Path, default=LEDGER)
    ap.add_argument("--title", default="")
    ap.add_argument("--note", action="append", default=[], help="extra line recorded under the block")
    ap.add_argument("--append", type=Path, help="markdown file to append the dated block to")
    a = ap.parse_args(argv)
    block = markdown(evaluate([load_pair(*p) for p in a.pair], a.kind, a.ledger), a.title)
    if a.note:
        block = block.rstrip("\n") + "\n\n" + "\n".join(f"- {n}" for n in a.note) + "\n"
    print(block)
    if a.append:
        a.append.parent.mkdir(parents=True, exist_ok=True)
        existing = a.append.read_text(encoding="utf-8") if a.append.exists() else "# Leaderboard\n"
        a.append.write_text(existing.rstrip("\n") + "\n\n" + block.rstrip("\n") + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
