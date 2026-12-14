"""Predictions for the scoring grid: two-step floor selection, development predictions, and the freeze for the unlabelled clips.

Run from the repo root with PYTHONPATH="src;scripts", in this order:
  select    choose the two-step floor from {30, 25, 20} on the four LABELLED clips; writes experiments/two-step-floor-selection.json
  dev       development predictions per labelled clip (trained model leave-one-clip-out) in <clip>/12_grid_v1/
  freeze3   freeze predictions for the three UNLABELLED clips in <clip>/11_team_review_context/predictions-frozen-v3.json and record their
            sha256 in the freeze ledger. Refuses to overwrite and prints no prediction values.

Floor rule (fixed before running): highest pooled (right share minus wrong share) among floors meeting grid gate T3 against colour_current;
if none meets T3, the smallest rise in non-players given a team; ties go to the higher floor.
"""
import contextlib
import datetime
import io
import json
import sys
import tempfile
import time
from pathlib import Path

from hindu_filtered_teams import card_segments, clip_root, filtered_input, read, team_of
from score_grid import LEDGER, T3_MAX_NONPLAYER_RISE, gates, load_pair, nonplayer_given, pool, share, sha256, tally
from videoanalyst import team_colour

FLOORS = (30, 25, 20)
LABELLED = ("1854_1872", "1225_1255", "1985_2015", "2570_2600")
UNLABELLED = ("100_120", "608_638", "1617_1647")
FILTERED = ("1854_1872", "1225_1255", "1985_2015", "2570_2600", "100_120")
REVIEWED_UNFILTERED_PAGE = ("1854_1872", "1225_1255")   # labelled on the unfiltered page: observation set = frozen v1, removed boxes = no team
MODEL = "mobilenet_v3_small"
CUTOFF = 25
SELECTION = Path("experiments/two-step-floor-selection.json")
REVIEWS = Path("benchmark/annotations/team-review")
CODE = ("src/videoanalyst/team_colour.py", "scripts/grid_predictions.py", "scripts/compare_team_methods.py", "scripts/hindu_filtered_teams.py")


def reviews_of(clip):
    return sorted(REVIEWS.glob(f"clip_hindu_{clip}-blind-review-*.json"))


def review_of(clip):
    found = reviews_of(clip)
    if len(found) != 1:
        raise SystemExit(f"Expected one blind review for {clip}, found {len(found)}")
    return found[0]


def input_of(clip):
    return filtered_input(clip, clip in FILTERED)


def colour_run(clip, data, cutoff=None, floor=None):
    """team_colour exactly as its CLI runs it. `cutoff` overrides the size constant for this call; `floor` is --two-step-floor.
    Its printed summary is discarded. Returns (rows, CPU seconds)."""
    original, argv = team_colour.MIN_BOX_HEIGHT_PX, sys.argv
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / "in.json", Path(tmp) / "out.json"
        source.write_text(json.dumps(data), encoding="utf-8")
        try:
            if cutoff is not None:
                team_colour.MIN_BOX_HEIGHT_PX = cutoff
            sys.argv = ["team_colour", "--positions", str(source), "--frames-manifest", str(clip_root(clip) / "frames/manifest.json"),
                        "--output", str(target)]
            if floor is not None:
                sys.argv += ["--two-step-floor", str(floor)]
            t0 = time.process_time()
            with contextlib.redirect_stdout(io.StringIO()):
                team_colour.main()
            seconds = time.process_time() - t0
        finally:
            team_colour.MIN_BOX_HEIGHT_PX, sys.argv = original, argv
        return read(target)["tracks"], seconds


def by_key(rows):
    return {(r["segment_id"], r["frame_index"]): team_of(r) for r in rows if r.get("segment_id")}


def segment_keys(segments):
    return {(k, r["frame_index"]) for k, rs in segments.items() for r in rs}


def observation_keys(clip):
    """The labelled clips' fixed observation set, in file order."""
    if clip in REVIEWED_UNFILTERED_PAGE:
        frozen = read(clip_root(clip) / "04_teams/predictions-frozen-v1.json")["observations"]
        return [(o["segment_id"], o["frame_index"]) for o in frozen]
    page = card_segments(read(clip_root(clip) / "09_pitch_filter/tracks-contact-filtered.json")["tracks"])
    return [(r["segment_id"], r["frame_index"]) for rs in page.values() for r in rs]


def select():
    if SELECTION.exists():
        raise SystemExit(f"{SELECTION} exists")
    names = ["colour_current"] + [f"two_step{f}" for f in FLOORS]
    tallies = {n: {} for n in names}
    checks = {}
    for clip in LABELLED:
        data = input_of(clip)
        current, _ = colour_run(clip, data)
        at40, _ = colour_run(clip, data, floor=40)
        check = {"floor40_rows_differing_from_current": sum(a != b for a, b in zip(current, at40)) + abs(len(current) - len(at40))}
        # defaults must still reproduce predictions saved before this change
        if clip in REVIEWED_UNFILTERED_PAGE:
            saved = read(clip_root(clip) / "04_teams/predictions-frozen-v1.json")["observations"]
            again = by_key(colour_run(clip, filtered_input(clip, False))[0])
        else:
            name = "predictions-frozen-v2.json" if clip == "1985_2015" else "predictions-v2-computed-after-labels.json"
            saved = read(clip_root(clip) / "10_team_review_filtered" / name)["observations"]
            again = by_key(current)
        check["colour_current_mismatches_vs_saved"] = sum(again.get((o["segment_id"], o["frame_index"])) != o["colour_current"] for o in saved)
        outputs = {"colour_current": current}
        for floor in FLOORS:
            rows, _ = colour_run(clip, data, floor=floor)
            check[f"floor{floor}_rows_with_changed_role"] = sum(a["role_hint"] != b["role_hint"] or a["yellow_share"] != b["yellow_share"]
                                                                 for a, b in zip(current, rows))
            outputs[f"two_step{floor}"] = rows
        checks[clip] = check
        verdicts = read(review_of(clip))["verdicts"]
        keys = observation_keys(clip)
        predictions = {n: by_key(rows) for n, rows in outputs.items()}
        for n in names:
            observations = [{"segment_id": s, "frame_index": f, n: predictions[n].get((s, f))} for s, f in keys]
            tallies[n][clip] = tally(observations, verdicts, n)
        print(clip, json.dumps(check), flush=True)
    table = {}
    for floor in FLOORS:
        n = f"two_step{floor}"
        c = pool(list(tallies[n].values()))
        result = gates(tallies["colour_current"], tallies[n])
        table[floor] = {"right_minus_wrong": share(c["right"] - c["wrong"], c["players"]), "t3": result["gates"]["T3"],
                        "nonplayer_rise": result["nonplayer_rise"], "pooled": c, "verdict": result["verdict"]}
    chosen = choose_floor(table)
    out = {"rule": __doc__.split("Floor rule (fixed before running): ")[1].strip(), "chosen_floor_px": chosen,
           "t3_limit_points": float(100 * T3_MAX_NONPLAYER_RISE), "checks": checks,
           "baseline_pooled": {k: v for k, v in pool(list(tallies["colour_current"].values())).items() if k != "buckets"},
           "floors": {str(f): {"right_minus_wrong_pct": round(float(100 * v["right_minus_wrong"]), 3), "meets_t3": v["t3"],
                               "nonplayer_rise_points": round(float(100 * v["nonplayer_rise"]), 3),
                               "nonplayer_given_pct": round(float(100 * nonplayer_given(v["pooled"])), 3),
                               **{k: x for k, x in v["pooled"].items() if k != "buckets"}} for f, v in table.items()}}
    SELECTION.parent.mkdir(parents=True, exist_ok=True)
    SELECTION.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("chosen_floor_px", "baseline_pooled", "floors")}, indent=1))


def choose_floor(table):
    """table: {floor: {right_minus_wrong, t3, nonplayer_rise}}."""
    eligible = [f for f in table if table[f]["t3"]]
    if eligible:
        return max(eligible, key=lambda f: (table[f]["right_minus_wrong"], f))
    return max(table, key=lambda f: (-table[f]["nonplayer_rise"], f))


def embed_rows(clip, rows):
    """As hindu_filtered_teams.freeze2: every row with a segment id; pitch participants fit the clustering."""
    from compare_team_methods import crops_of, embed

    paths = [f["path"] for f in read(clip_root(clip) / "frames/manifest.json")["frames"]]
    use = [{**r, "fit": r["role_hint"] == "pitch_participant"} for r in rows if r.get("segment_id")]
    crops, _ = crops_of(use, paths)
    return use, embed(MODEL, crops)[0]


def training_set(clips, cache):
    import numpy as np

    features, truth, counts = [], [], {}
    for clip in clips:
        if clip not in cache:
            cache[clip] = embed_rows(clip, colour_run(clip, filtered_input(clip))[0])
        use, e = cache[clip]
        verdicts = read(review_of(clip))["verdicts"]
        idx = [i for i, r in enumerate(use) if verdicts.get(r["segment_id"]) in ("team0", "team1")]
        features.append(e[idx])
        truth += [int(verdicts[use[i]["segment_id"]][-1]) for i in idx]
        counts[clip] = len(idx)
    return np.concatenate(features), truth, counts


def predict_clip(clip, keys, train_clips, floor, cache):
    """All grid methods on one clip for exactly `keys`. An observation absent from the (filtered) input gets no team from every method.
    CPU seconds: colour methods = the whole team_colour run; model methods = crops + embedding (shared by both, counted for each) + their own
    classification and vote. Training and the colour_current role pass the models read are not counted."""
    from compare_team_methods import cluster, fit_logistic, vote

    data = input_of(clip)
    cpu, outputs = {}, {}
    current, cpu["colour_current"] = colour_run(clip, data)
    outputs["colour_current"] = by_key(current)
    for name, kwargs in ((f"two_step{floor}", {"floor": floor}), (f"colour_cutoff{CUTOFF}", {"cutoff": CUTOFF})):
        rows, cpu[name] = colour_run(clip, data, **kwargs)
        outputs[name] = by_key(rows)
    x, truth, trained_on = training_set(train_clips, cache)
    model_predict = fit_logistic(x, truth)
    t0 = time.process_time()
    use, e = embed_rows(clip, current)
    embedding = time.process_time() - t0
    for name, run in (("mobilenet_trained", lambda: vote(model_predict(e), use)), (f"{MODEL}_cluster", lambda: vote(cluster(e, use, {}), use))):
        t0 = time.process_time()
        values = run()
        cpu[name] = embedding + time.process_time() - t0
        outputs[name] = {(r["segment_id"], r["frame_index"]): int(values[i]) for i, r in enumerate(use)}
    present = set(outputs["colour_current"])
    if any(set(v) != present for v in outputs.values()):
        raise SystemExit(f"{clip}: methods cover different observations")
    observations = [{"segment_id": s, "frame_index": f, **{m: v.get((s, f)) for m, v in outputs.items()}} for s, f in keys]
    return observations, {k: round(v, 2) for k, v in cpu.items()}, trained_on, sum(k not in present for k in keys)


def provenance(clip):
    root = clip_root(clip)
    out = {"input": (root / "04_teams/input-no-camera.json").as_posix(), "input_sha256": sha256(root / "04_teams/input-no-camera.json"),
           "filtered": clip in FILTERED, "removed_sha256": sha256(root / "09_pitch_filter/removed.json") if clip in FILTERED else None,
           "frames_manifest_sha256": sha256(root / "frames/manifest.json")}
    return out


def dev():
    floor = read(SELECTION)["chosen_floor_px"]
    targets = {c: clip_root(c) / "12_grid_v1/predictions-development.json" for c in LABELLED}
    if any(p.exists() for p in targets.values()):
        raise SystemExit("Development predictions exist; not overwriting")
    cache = {}
    for clip, target in targets.items():
        others = [c for c in LABELLED if c != clip]      # leave the scored clip out of training
        observations, cpu, trained_on, absent = predict_clip(clip, observation_keys(clip), others, floor, cache)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as fh:
            json.dump({"clip": clip, "status": "DEVELOPMENT, computed after labels", **provenance(clip), "two_step_floor_px": floor,
                       "trained_on_labelled_observations": trained_on, "observations_removed_by_filter": absent, "cpu_seconds": cpu,
                       "observations": observations}, fh)
        print(clip, len(observations), "observations,", absent, "removed by the filter ->", target.as_posix(), sha256(target), flush=True)


def page_payload(path):
    text = Path(path).read_text(encoding="utf-8")
    marker = text.index('"teams_file"')
    return json.JSONDecoder().raw_decode(text[text.rfind("{", 0, marker):])[0]


def checked_page(clip):
    """The observations behind the context page's cards, after checking the page against its tracks file and against the prediction input."""
    page_path = clip_root(clip) / "11_team_review_context/index.html"
    payload = page_payload(page_path)
    tracks_path = Path(payload["teams_file"].replace("\\", "/"))
    expected_tracks = clip_root(clip) / ("09_pitch_filter/tracks-contact-filtered.json" if clip in FILTERED else "02_contact_cut/tracks-contact.json")
    if tracks_path != expected_tracks:
        raise SystemExit(f"{clip}: page was built from {tracks_path}, expected {expected_tracks}")
    segments = card_segments(read(tracks_path)["tracks"])
    ids = [c["id"] for c in payload["tracks"]]
    if len(ids) != len(set(ids)) or set(ids) != set(segments):
        raise SystemExit(f"{clip}: card ids differ from the page")
    rows = {(r["segment_id"], r["frame_index"]): r for rs in segments.values() for r in rs}
    for card in payload["tracks"]:
        if card["n"] != len(segments[card["id"]]):
            raise SystemExit(f"{clip}: observation count differs on a card")
        for c in card["context"]:
            r = rows.get((card["id"], c["f"]))
            if r is None or [round(v, 1) for v in r["bbox_xyxy"]] != c["box"]:
                raise SystemExit(f"{clip}: a card's context box does not match the tracks file")
    available = {(r["segment_id"], r["frame_index"]): r["bbox_xyxy"] for r in input_of(clip)["tracks"] if r.get("segment_id")}
    if any(available.get(k) != r["bbox_xyxy"] for k, r in rows.items()):
        raise SystemExit(f"{clip}: the prediction input does not hold every page observation")
    keys = sorted(rows, key=lambda k: (k[1], k[0]))
    return keys, segments, {"page": page_path.as_posix(), "page_sha256": sha256(page_path), "page_tracks": tracks_path.as_posix(),
                            "page_tracks_sha256": sha256(tracks_path)}


def freeze3():
    floor = read(SELECTION)["chosen_floor_px"]
    targets = {c: clip_root(c) / "11_team_review_context/predictions-frozen-v3.json" for c in UNLABELLED}
    for clip, target in targets.items():
        if target.exists():
            raise SystemExit(f"{target} exists; predictions are frozen")
        if reviews_of(clip):
            raise SystemExit(f"{clip} already has a blind review: nothing can be frozen before labels")
    pages = {c: checked_page(c) for c in UNLABELLED}
    cache, results = {}, {}
    for clip in UNLABELLED:
        keys, segments, page = pages[clip]
        observations, cpu, trained_on, absent = predict_clip(clip, keys, LABELLED, floor, cache)
        if absent or {(o["segment_id"], o["frame_index"]) for o in observations} != segment_keys(segments) or len(observations) != len(keys):
            raise SystemExit(f"{clip}: observations do not match the page")
        results[clip] = ({"clip": clip, **provenance(clip), **page, "cards": len(segments), "two_step_floor_px": floor,
                          "colour_cutoff_px": CUTOFF, "trained_on_labelled_observations": trained_on,
                          "training_review_sha256": {c: sha256(review_of(c)) for c in LABELLED},
                          "code_sha256": {p: sha256(p) for p in CODE}, "cpu_seconds": cpu, "observations": observations}, len(segments))
    for clip, (result, cards) in results.items():
        target = targets[clip]
        if reviews_of(clip):
            raise SystemExit(f"A blind review for {clip} appeared during the run")
        with target.open("x", encoding="utf-8") as fh:
            json.dump(result, fh)
        digest = sha256(target)
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        existing = LEDGER.read_text(encoding="utf-8") if LEDGER.exists() else (
            "# Freeze ledger: sha256  clip  recorded_utc  labels_at_record  path. Add a line only while the clip has no review file.\n")
        LEDGER.write_text(existing + f"{digest} {clip} {stamp} labels_at_record=none {target.as_posix()}\n", encoding="utf-8")
        print(f"{clip}: froze {len(result['observations'])} observations in {cards} cards -> {target.as_posix()}\n  sha256 {digest}", flush=True)


def main():
    commands = {"select": select, "dev": dev, "freeze3": freeze3}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    commands[sys.argv[1]]()


if __name__ == "__main__":
    main()
