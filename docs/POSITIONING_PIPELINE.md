# Player marking and positioning pipeline (stage A)

Order of commands for a clip (Miami v Houston, 544-574 s shown; all paths under `output/`, untracked). Each step writes to a fresh folder.

1. Detect and track: `python -m videoanalyst.tracking <frames manifest> --output-json tracks.json --model <e1 best.pt> --image-size 1280 --classes 0 1`
   (defaults = rugby preset: BoT-SORT + camera-motion compensation, conf 0.10, 10 fps, agnostic NMS).
2. Cut identities at contact: `python -m videoanalyst.track_contact --tracks tracks.json --output tracks-contact.json`.
3. Camera per frame: `python -m videoanalyst.clip_camera chain --video <video> --first-frame F --last-frame L --step 3 --detections-cache <native detections cache> --output chain.json`,
   then `... calibrate --chain chain.json --corpus <manual anchors> --annotation <reference annotation> --output-dir cal`.
4. Positions and boundary: `python -m videoanalyst.track_positions --tracks tracks-contact.json --cameras cal/cameras.json --corpus <manual anchors> --output positions.json --clip-start-seconds 544 --first-frame 16320`.
4b. Teams and referee by kit colour: `python -m videoanalyst.team_colour --positions positions.json --frames-manifest <frames manifest> --output teams.json` (feed `teams.json` to the preview).
    Torso pixels -> 16-colour kit palette -> per-track histograms -> 7 groups merged into 2 teams; small odd groups are `other` (staff vests). Clusters are anonymous (`team` 0/1): the owner names them.
    Referee is decided per observation from a yellow torso (the Miami v Houston referee shirt), because track IDs swap (track 10 was the referee for 17 s, then a Miami player). `scripts/team_sheet.py` makes a one-crop-per-track sheet for checking.
5. Preview: `python -m videoanalyst.positions_preview --positions positions.json --frames-manifest <frames manifest> --output preview.mp4`.

## Camera validation (clip 544-574 s)
Anchors: 7 manual calibrations inside the clip. Frame-to-frame homographies (SIFT, players masked) chained forward and backward from the bracketing anchors and blended; 300 of 300 links estimated.
Validation = hide each interior anchor and predict it from its neighbours (5 targets) plus 3 independent reference calibrations that are not anchors (frames 16512, 16809, 17130).
Error against the reference at ground points (metres): median 0.12 to 0.48, 95th percentile 0.37 to 1.10, worst single point 2.05. Forward/backward disagreement in metres overstates the real error
(0.24 to 0.94 median) and is used as the gate: median <= 1.0 m and 95th percentile <= 2.0 m, set just above the validated envelope after seeing this clip (294 of 294 frames pass).
References are manual and provisional, so these are agreement figures, not surveyed accuracy. No frame ever inherits a neighbour's camera: a broken link leaves frames `unavailable`.

## Contact cutting (identity review, 4 swap tracks and 13 same tracks)
Cover threshold 0.2, enter after 2 observations, exit after 2: all 4 swap tracks cut at or before the change; 5 of 13 same tracks also cut (about 6% of their observations). Chosen on the same tracks it is scored on.
On the clip: 904 of 3,155 observations are contact; 100 tracks become 178 identity segments.

## Boundary rules and touchline people
Ground point = bottom centre of the box; pitch bounds from the anchor corpus (in-goal depths included); inside / near_boundary / outside with a 2 m margin; outside is advisory. A track that stays on or near the boundary
(>= 90% of observations, >= 10 observations) and barely moves (95th percentile of distance from its median position <= 3 m) is a `touchline_person`: reviewed tracks 18, 21 (not players) and 23 (an official) are flagged, no open-field player is.
On the clip: 2,953 inside, 177 near boundary, 25 outside; 173 observations are touchline people.

## Per-observation teams (added after owner review of v3)
Owner review of the v3 preview: colours right, but some players went to the wrong team and a few referee frames became a Miami player. Cause: one team per track, and tracks swap identity. Now `team` is a per-observation vote (nearest team histogram, majority within +-4 observations of the track, unjudged observations take the nearest judged one); `team_track` keeps the old whole-track value. Referee role is carried across short yellow dropouts (trace of yellow within 3 observations of a referee one) and referee boxes carry no team. Check with `scripts/team_disagree_sheet.py` (crops where `team` differs from `team_track`; on the clip these were mostly the old errors, e.g. a white player in track 6 that the track vote put on Miami). Output of the run: `teams-v9.json`, `positions-preview-v4.mp4`.

## Team and referee colour results (544-574 s clip, v7 numbers; per-observation results above supersede the team counts)
Checked only against my own reading of crop sheets, not owner labels: 64 of 76 coloured tracks are cleanly in a team (39 team 0 = blue/pink kit, 28 team 1 = white/black kit; one stray each way), 9 tracks are `other` (touchline vests, yellow touchline officials). Referee: 85 observations by yellow torso (+ detector class), mostly 0-12 s; later sightings are sparse because the referee is often inside contact boxes or merged with players. Limits: `JOIN_SPREADS`, the yellow thresholds and `TEAM_MIN_SHARE` were tuned on this one clip; a track whose ID swapped between teams gets one team for its whole length; the yellow rule is specific to this referee shirt (stage F needs a kit-colour discovery step).

## Team accuracy against the owner's review (2026-11-24, before corrections: teams-v9 / seg3 teams-v2)
Truth = owner per-track verdicts (`benchmark/annotations/team-review/`) plus frame-level corrections; contact-group boxes and uncorrected `mixed` tracks are not scored, so these are the easier observations (53% / 46% of all). One reviewer; a track verdict covers every frame, so an unnoticed swap inside a track is scored wrongly.
| | clip_544_574 | clip_1456_1486 (untuned) |
|---|---|---|
| players, right team | 99.0% of 1,488 | 93.4% of 1,782 |
| wrong team / unassigned or other | 0.5% / 0.5% | 3.5% / 3.1% |
- Second-clip errors the owner listed are all Miami: the kit is pale blue on one side and pink on the other, and the per-observation vote flips to the white team when the pink side is hidden.
- Referee is not measurable from this: first-clip `referee` verdicts are almost all a yellow-shirted official standing at the barrier (tracks 14, 23; 42 of those the pipeline calls touchline). The on-pitch referee sits mostly in boxes that change person; segment 56.0 frame 114 (yellow share 0.18) and 115 were missed.
- Boxes that change person inside one segment: 33.2, 56.0, 76.0, 63.1 (fixed by frame ranges in `*-corrections-20261124.json`, applied with `team_review apply --corrections`). Second clip: owner reports track 1.0 merging with 4.1 at contact; not fixed (identity, not team).
- Outputs: `teams-v10.json` + `positions-preview-v5.mp4`; seg3 `teams-v3.json` + `positions-preview-v3.mp4`. Uncorrected mixed tracks keep their automatic labels.

## Identity linking across contact (proposal stage, `player_linking`)
`python -m videoanalyst.player_linking --teams teams.json --frames-manifest <manifest> --output links.json`. Contact observations are grouped into episodes by ground distance (<= 3 m) and time (<= 2 samples); segments that end just before / start just after an episode near its footprint are entering / exiting. A link needs: no team conflict, exit after entry, reachable at <= 9 m/s, kit-histogram cost <= 0.55, and a clear best (margin 0.08) for both ends; each segment is in at most one link; yellow (referee) segments are excluded. Nothing is applied to tracks yet. Check with `scripts/link_pairs_sheet.py` (entering | exiting crops per link) and `scripts/link_sheet.py` (per episode). On the 544-574 s clip: 56 episodes (3 long chains of 14-18 m remain), 167 segments, 23 links (18 keep the tracker's own ID, 5 are new cross-ID links); the pair sheet looked right to me except one referee link, now excluded. Not owner-verified.

## Second clip (seg3, 1456-1486 s): portability check, 2026-11-20
Same commands, same thresholds, only 3 manual anchors. Details in `output/clip_1456_1486/README.md`.
- Tracking and contact cut ran unchanged (4050 observations, 47% in contact: a busier phase than the first clip).
- Camera is the weak step: forward/backward disagreement fails the gate for 155 of 301 frames, so only 0-14.3 s (plus the anchors at 15 s and 30 s) get positions (44% of observations). The left-out middle anchor is predicted with median 1.03 m / p95 1.58 m, against 0.12-0.48 m with 8 anchors. The gate was not loosened. Options: more anchors (owner clicks), or an automatic pitch-line refinement.
- Kit-colour teams transferred without retuning (blue/pink vs white); about 10 white players sit in `other`, and the referee (yellow) is found on only 32 observations. Not owner-verified.

### Noise-aware camera gate (added after the seg3 run)
The seg3 rejection was a steady 1.2-1.3 m forward/backward offset across the 15-30 s gap, not growing drift: the manual anchors there have recorded fit errors of 0.8 m (44130) and 0.36 m (44580), so two such anchors cannot agree within the fixed 1.0 m gate. Leave-one-out on 44130 (1.03 m median) is also mostly that anchor's own click error. Rule now: when both anchors of a gap record `internal_fit_rms_metres`, the gap's gate is widened to max(fixed, 2 x sqrt(rms_a^2 + rms_b^2)); frames that pass only under the wider gate get status `propagated_noisy_anchors` (used for positions, flagged in `cameras.json` with `gate_scale`). Anchors without a recorded error (the first clip) keep the fixed gate, so earlier results are unchanged. Result on seg3: 143 propagated + 155 `propagated_noisy_anchors` + 3 anchors; all 4050 observations projected (`03_positions/positions-v2.json`, `04_teams/teams-v2.json`, `positions-preview-v2.mp4`). Expected position error there is about 1 m, not the 0.1-0.5 m of the first clip. The 2 m boundary margin still separates inside / outside for most players, but near-boundary calls on this clip are less certain.
