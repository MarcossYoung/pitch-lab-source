# Formation labeling tool (M4)

Why: e3 finds no formations on our footage (`FORMATION_DETECTOR_E3.md`), so we label our own frames.

1. Build the page (every 5th manifest frame = 1 per second; detector output is optional and shown only as dashed suggestions):
   `python -m videoanalyst.formation_labeler build output/clip_544_574/frames/manifest.json output/clip_544_574/07_labeling --detections output/clip_544_574/06_formations/detections-e3-c015.json`
2. Open `07_labeling/index.html`. Drag a box, keys 1-4 pick ruck / maul / scrum / lineout, Delete removes the selected box, arrows or A/D move between frames, S accepts suggestions. Leaving a frame marks it reviewed; a reviewed frame with no boxes is a true negative. Progress is kept in the browser; click Export to save `formation_labels.json` next to the page.
3. Convert: `python -m videoanalyst.formation_labeler export output/clip_544_574/07_labeling/formation_labels.json output/formation_labels/clip_544_574`
   gives `images/`, `labels/`, `data.yaml`, `summary.json`. Class ids equal `pilot-v4-formations` (ruck 3, maul 4, scrum 5, lineout 6). Only formation boxes are in these files; player/referee/ball are not labeled.

Unreviewed frames are never exported. Run from the repo with `PYTHONPATH=src` if the package is not installed.

## Team / referee review (companion tool)
`python -m videoanalyst.team_review build <teams.json> <frames manifest> <out_dir>` writes `08_team_review/index.html`: one track at a time, crops, the automatic verdict, Team 0 / Team 1 reference strips. Tracks with unassigned observations come first, then lowest-agreement tracks. Keys: 1 Team 0, 2 Team 1, 3 Referee, 4 Other, 5 Mixed (more than one person), 0 Skip. Export `team_review.json`, then
`python -m videoanalyst.team_review apply <teams.json> <team_review.json> <new teams.json>` writes a new file (input untouched). Contact-group boxes keep their role but take the team; `mixed` tracks are listed, not changed. Use the project's `.venv` (OpenCV).
