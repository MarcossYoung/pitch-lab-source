"""What the pre-filter removes from the two blind-labelled Hindu v Cuba clips. Labelled clips ONLY.

Usage (repo root, PYTHONPATH=src): python scripts/validate_pitch_prefilter.py [<filter folder name, default 09_pitch_filter>]
Counts blind-labelled observations (segment verdicts) among the removed boxes and writes <clip>/<folder>/validation.json.
"""
import json
import sys
from collections import Counter
from pathlib import Path

LABELLED = ("1854_1872", "1225_1255")


def labels_of(clip):
    path = f"benchmark/annotations/team-review/clip_hindu_{clip}-blind-review-20261125.json"
    return json.loads(Path(path).read_text(encoding="utf-8"))["verdicts"]


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "09_pitch_filter"
    for clip in LABELLED:
        root = Path(f"output/clip_hindu_{clip}")
        verdicts = labels_of(clip)
        removed = {(r["frame_index"], r["track_id"]) for r in json.loads((root / folder / "removed.json").read_text(encoding="utf-8"))}
        total, gone, players = Counter(), Counter(), []
        for r in json.loads((root / "02_contact_cut/tracks-contact.json").read_text(encoding="utf-8"))["tracks"]:
            verdict = verdicts.get(r.get("segment_id"))
            kind = {"team0": "player", "team1": "player", "referee": "referee", "other": "other"}.get(verdict)
            if kind is None:
                continue
            total[kind] += 1
            if (r["frame_index"], r["track_id"]) in removed:
                gone[kind] += 1
                if kind == "player":
                    players.append({"segment_id": r["segment_id"], "frame_index": r["frame_index"], "timestamp_seconds": r["timestamp_seconds"]})
        result = {k: {"removed": gone[k], "labelled": total[k]} for k in ("player", "other", "referee")}
        (root / folder / "validation.json").write_text(json.dumps({**result, "players_removed_observations": players}, indent=1), encoding="utf-8")
        print(clip, folder, result)
        for segment, n in Counter(p["segment_id"] for p in players).items():
            print("    PLAYER removed: segment", segment, n, "observations")


if __name__ == "__main__":
    main()
