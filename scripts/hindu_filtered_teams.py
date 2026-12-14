"""Team review on PRE-FILTERED Hindu v Cuba boxes: cutoff selection, new blind pages, frozen v2 predictions.

Run from the repo root with PYTHONPATH="src;scripts", after videoanalyst.pitch_prefilter has written <clip>/09_pitch_filter/.
  select                  choose the colour size cutoff on the two LABELLED clips only; writes cutoff-selection.json (no other clip is read)
  pages <start_end> ...   blind page (no method output) from the filtered contact-cut tracks into <clip>/10_team_review_filtered/
  freeze2                 freeze predictions for the unlabelled 1985-2015 clip; refuses to overwrite and prints no prediction values

Selection rule (fixed before running): cutoffs 40/30/25/20 px, filtered input, pooled over both labelled clips, maximise
right share minus wrong share (score_blind_teams.score_predictions) on the frozen v1 observation set, a filtered-out box
counting as no team; ties go to the higher cutoff.
The cutoff overrides team_colour.MIN_BOX_HEIGHT_PX at run time only. That constant gates BOTH torso_pixels (team colour) and
yellow_share, so a lower value also lets smaller boxes be called referee (which then get no team). torso_pixels still needs
MIN_PIXELS non-grass pixels.
"""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

from score_blind_teams import score_predictions
from videoanalyst import team_colour
from videoanalyst.team_review import MIN_OBS, build_blind_page

CUTOFFS = (40, 30, 25, 20)
LABELLED = ("1854_1872", "1225_1255")
TARGET = "1985_2015"
TEAM_NAMES = ("Cream hoops", "Navy / pale blue")
SELECTION = Path(f"output/clip_hindu_{LABELLED[0]}/09_pitch_filter/cutoff-selection.json")


def clip_root(clip):
    return Path(f"output/clip_hindu_{clip}")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def key(r):
    return (r["frame_index"], r["track_id"])


def filtered_input(clip, apply_filter=True):
    """The v1 team input with the pre-filter's removed boxes dropped."""
    data = read(clip_root(clip) / "04_teams/input-no-camera.json")
    if apply_filter:
        gone = {key(r) for r in read(clip_root(clip) / "09_pitch_filter/removed.json")}
        data["tracks"] = [r for r in data["tracks"] if key(r) not in gone]
        data["note"] = "NO CAMERA positions. ROUGH off-pitch pre-filter applied. Team test input only."
    return data


def colour_rows(clip, data, cutoff):
    """team_colour exactly as its CLI runs it, with the size cutoff overridden for this call. Its printed summary is discarded."""
    original, argv = team_colour.MIN_BOX_HEIGHT_PX, sys.argv
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / "in.json", Path(tmp) / "out.json"
        source.write_text(json.dumps(data), encoding="utf-8")
        try:
            team_colour.MIN_BOX_HEIGHT_PX = cutoff
            sys.argv = ["team_colour", "--positions", str(source), "--frames-manifest", str(clip_root(clip) / "frames/manifest.json"),
                        "--output", str(target)]
            with contextlib.redirect_stdout(io.StringIO()):
                team_colour.main()
        finally:
            team_colour.MIN_BOX_HEIGHT_PX, sys.argv = original, argv
        return read(target)["tracks"]


def team_of(r):
    return r["team"] if r["role_hint"] == "pitch_participant" else None


def verdicts_of(clip):
    return read(f"benchmark/annotations/team-review/clip_hindu_{clip}-blind-review-20261125.json")["verdicts"]


def select():
    if SELECTION.exists():
        raise SystemExit(f"{SELECTION} exists")
    table = {str(c): {} for c in CUTOFFS}
    checks = {}
    for clip in LABELLED:
        frozen = read(clip_root(clip) / "04_teams/predictions-frozen-v1.json")["observations"]
        verdicts = verdicts_of(clip)
        # check: cutoff 40 on UNFILTERED input must reproduce the frozen v1 colour predictions
        again = {(r["segment_id"], r["frame_index"]): team_of(r) for r in colour_rows(clip, filtered_input(clip, False), 40) if r.get("segment_id")}
        checks[clip] = sum(again.get((o["segment_id"], o["frame_index"])) != o["colour_current"] for o in frozen)
        base_referee = None
        for cutoff in CUTOFFS:
            rows = colour_rows(clip, filtered_input(clip), cutoff)
            new = {(r["segment_id"], r["frame_index"]): team_of(r) for r in rows if r.get("segment_id")}
            obs = [{"segment_id": o["segment_id"], "frame_index": o["frame_index"], "m": new.get((o["segment_id"], o["frame_index"]))} for o in frozen]
            result = score_predictions(obs, verdicts)["m"]
            referee = {key(r) for r in rows if r["role_hint"] == "referee"}
            base_referee = referee if base_referee is None else base_referee
            labelled_new = [r for r in rows if key(r) in referee - base_referee]
            result["boxes_newly_called_referee_vs_40"] = len(referee - base_referee)
            result["of_which_labelled_player"] = sum(verdicts.get(r.get("segment_id")) in ("team0", "team1") for r in labelled_new)
            table[str(cutoff)][clip] = result
            print(clip, cutoff, json.dumps(result), flush=True)
    pooled = {}
    for cutoff in CUTOFFS:
        per = table[str(cutoff)]
        n = sum(per[c]["player_observations"] for c in LABELLED)
        share = {k: sum(per[c][k] * per[c]["player_observations"] for c in LABELLED) / n for k in ("right", "wrong", "unassigned")}
        pooled[str(cutoff)] = {**{k: round(v, 4) for k, v in share.items()}, "right_minus_wrong": round(share["right"] - share["wrong"], 4),
                               "player_observations": n,
                               "non_players_left_out": sum(per[c]["non_players_left_out"] for c in LABELLED),
                               "non_player_observations": sum(per[c]["non_player_observations"] for c in LABELLED)}
    chosen = max(CUTOFFS, key=lambda c: (pooled[str(c)]["right_minus_wrong"], c))
    out = {"chosen_cutoff_px": chosen, "frozen_v1_reproduction_mismatches": checks, "per_clip": table, "pooled": pooled}
    SELECTION.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"pooled": pooled, "chosen": chosen, "v1_mismatches": checks}, indent=1))


def card_segments(rows):
    """{segment_id: observations} for segments that get a card (same rule as team_review.build_blind_page)."""
    by = {}
    for r in rows:
        if r.get("segment_id"):
            by.setdefault(r["segment_id"], []).append(r)
    return {k: v for k, v in by.items() if len(v) >= MIN_OBS}


def pages(clips):
    for clip in clips:
        if clip in LABELLED:
            raise SystemExit(f"{clip} is already labelled")
        root = clip_root(clip)
        out = root / "10_team_review_filtered"
        if (out / "index.html").exists():
            raise SystemExit(f"{out}/index.html exists")
        before = len(card_segments(read(root / "02_contact_cut/tracks-contact.json")["tracks"]))
        _, after = build_blind_page(root / "09_pitch_filter/tracks-contact-filtered.json", root / "frames/manifest.json", out, TEAM_NAMES)
        print(clip, "cards before", before, "after", after)


def freeze2():
    root = clip_root(TARGET)
    output = root / "10_team_review_filtered/predictions-frozen-v2.json"
    if output.exists():
        raise SystemExit("Predictions exist; they are frozen. Choose a new path for a new run.")
    if not (root / "10_team_review_filtered/index.html").exists():
        raise SystemExit("Build the filtered blind page first")
    import numpy as np

    from compare_team_methods import cluster, crops_of, embed, fit_logistic, vote

    model = "mobilenet_v3_small"

    def prepare(clip, rows):
        paths = [f["path"] for f in read(clip_root(clip) / "frames/manifest.json")["frames"]]
        use = [{**r, "fit": r["role_hint"] == "pitch_participant"} for r in rows if r.get("segment_id")]
        crops, _ = crops_of(use, paths)
        return use, embed(model, crops)[0]

    chosen = read(SELECTION)["chosen_cutoff_px"]
    features, truth, trained_on = [], [], {}
    for clip in LABELLED:
        use, e = prepare(clip, colour_rows(clip, filtered_input(clip), 40))
        verdicts = verdicts_of(clip)
        idx = [i for i, r in enumerate(use) if verdicts.get(r["segment_id"]) in ("team0", "team1")]
        features.append(e[idx])
        truth += [int(verdicts[use[i]["segment_id"]][-1]) for i in idx]
        trained_on[clip] = len(idx)
    predict = fit_logistic(np.concatenate(features), truth)

    data = filtered_input(TARGET)
    current = colour_rows(TARGET, data, 40)
    lower = {(r["segment_id"], r["frame_index"]): team_of(r) for r in colour_rows(TARGET, data, chosen) if r.get("segment_id")}
    use, e = prepare(TARGET, current)
    trained = vote(predict(e), use)
    clustered = vote(cluster(e, use, {}), use)
    # exactly the observations behind the new page's cards, checked against the page's own input file
    page = card_segments(read(root / "09_pitch_filter/tracks-contact-filtered.json")["tracks"])
    observations = [{"segment_id": r["segment_id"], "frame_index": r["frame_index"], "colour_current": team_of(r),
                     f"colour_cutoff{chosen}": lower[(r["segment_id"], r["frame_index"])], "mobilenet_trained": int(trained[i]),
                     f"{model}_cluster": int(clustered[i])}
                    for i, r in enumerate(use) if r["segment_id"] in page]
    expected = {(k, r["frame_index"]) for k, rs in page.items() for r in rs}
    found = {(o["segment_id"], o["frame_index"]) for o in observations}
    if found != expected or len(observations) != len(expected):
        raise SystemExit("Observations do not match the filtered page")
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    result = {"clip": TARGET, "input": str(root / "04_teams/input-no-camera.json"), "input_sha256": sha(root / "04_teams/input-no-camera.json"),
              "removed_sha256": sha(root / "09_pitch_filter/removed.json"), "page_sha256": sha(root / "10_team_review_filtered/index.html"),
              "chosen_cutoff_px": chosen, "trained_on_labelled_observations": trained_on, "cards": len(page), "observations": observations}
    with output.open("x", encoding="utf-8") as fh:
        json.dump(result, fh)
    print(f"froze {len(observations)} observations in {len(page)} cards -> {output}\nsha256 {sha(output)}")


def main():
    if sys.argv[1:] == ["select"]:
        select()
    elif len(sys.argv) > 2 and sys.argv[1] == "pages":
        pages(sys.argv[2:])
    elif sys.argv[1:] == ["freeze2"]:
        freeze2()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
