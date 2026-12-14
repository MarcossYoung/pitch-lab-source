"""Freeze each team method's predictions for a new clip, then score them against a blind per-segment review.

freeze <teams.json> <frames manifest> <predictions.json>   run BEFORE any labels exist; refuses to overwrite
score  <predictions.json> <blind_review.json>              review JSON comes from the `team_review blind` page
Methods are the unlabelled ones from compare_team_methods.py (same code, same settings): colour_current and the two
ImageNet-model clusterings (+-4 observation vote). A method's team numbers are arbitrary, so each is scored under the
better of the two namings. Referee / other segments show whether a method leaves non-players out; the model
clusterings cannot, they always pick a team. Run from the repo root with PYTHONPATH=src.
"""
import hashlib
import json
import sys
from pathlib import Path

from compare_team_methods import MODELS, cluster, crops_of, embed, vote


def freeze(teams_path, manifest_path, output):
    if Path(output).exists():
        raise SystemExit("Predictions exist; they are frozen. Choose a new path for a new run.")
    rows = json.loads(Path(teams_path).read_text(encoding="utf-8"))["tracks"]
    paths = [f["path"] for f in json.loads(Path(manifest_path).read_text(encoding="utf-8"))["frames"]]
    use = [{**r, "fit": r["role_hint"] == "pitch_participant"} for r in rows if r.get("segment_id")]
    crops, _ = crops_of(use, paths)
    preds = {"colour_current": [r["team"] if r["role_hint"] == "pitch_participant" else None for r in use]}
    for name in MODELS:
        e, _ = embed(name, crops)
        preds[f"{name}_cluster"] = [int(v) for v in vote(cluster(e, use, {}), use)]
    out = {"teams_file": str(teams_path), "teams_sha256": hashlib.sha256(Path(teams_path).read_bytes()).hexdigest(),
           "observations": [{"segment_id": r["segment_id"], "frame_index": r["frame_index"], **{m: p[i] for m, p in preds.items()}}
                            for i, r in enumerate(use)]}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(out), encoding="utf-8")
    print(f"froze {len(use)} observations for {list(preds)} -> {output}")


def non_playing(verdicts):
    """Substitute verdicts (sub_team0 / sub_team1: team kit, not playing) are scored as `other`."""
    return {k: "other" if v.startswith("sub_") else v for k, v in verdicts.items()}


def score_predictions(observations, verdicts):
    verdicts = non_playing(verdicts)
    methods = [k for k in observations[0] if k not in ("segment_id", "frame_index")]
    players = [(o, int(verdicts[o["segment_id"]][-1])) for o in observations if verdicts.get(o["segment_id"]) in ("team0", "team1")]
    others = [o for o in observations if verdicts.get(o["segment_id"]) in ("referee", "other")]
    if not players:
        raise SystemExit("No segment was labelled with a team")
    result = {}
    for m in methods:
        best = None
        for flip in (0, 1):
            right = sum(o[m] is not None and o[m] ^ flip == t for o, t in players)
            if best is None or right > best[0]:
                best = (right, flip)
        right = best[0]
        none = sum(o[m] is None for o, _ in players)
        segments = {}
        for o, t in players:
            s = segments.setdefault(o["segment_id"], [0, 0])
            s[0] += o[m] is not None and o[m] ^ best[1] == t
            s[1] += 1
        result[m] = {"player_observations": len(players), "right": round(right / len(players), 4),
                     "wrong": round((len(players) - right - none) / len(players), 4), "unassigned": round(none / len(players), 4),
                     "player_segments": len(segments), "segments_mostly_not_right": sum(r <= n / 2 for r, n in segments.values()),
                     "non_player_observations": len(others), "non_players_left_out": sum(o[m] is None for o in others)}
    return result


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "freeze":
        freeze(*sys.argv[2:])
    elif len(sys.argv) == 4 and sys.argv[1] == "score":
        predictions = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
        review = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
        print(json.dumps(score_predictions(predictions["observations"], review["verdicts"]), indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
