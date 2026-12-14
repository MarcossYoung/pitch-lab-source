# Scoring grid (v1, written 2026-11-26, before the two-step method was built or scored)

The standard for deciding whether a change replaces the current default, including each round of a training loop.
Limits are fixed before predictions are scored. Changing one creates a new grid version and does not re-judge old tests.

## Rules for every test
1. **Freeze first.** Save predictions and their sha256 before any label of the test clips exists. Anything computed later is marked "after labels" and cannot pass.
2. **Label blind.** The review page shows no method output.
3. **Same observations.** Baseline and challenger are scored on identical observations and the same input (same filter or none).
4. **Pool, then check each clip.** Pooled numbers are weighted by observations. Report every labelled clip, plus n and the number of segments.
5. **Development vs test.** A clip whose labels were used to choose or train anything is development data for that method from then on. A trained method scored on development data must leave out the clip being scored.
6. **Baseline** = the current default, never the previous challenger.

Note (2026-11-26, added before any 100-120 / 608-638 / 1617-1647 label was scored; no gate changes): the review page can mark a **substitute** in either kit (warming up or waiting, not playing). Every scorer counts it as `other`, a non-player, so T3 applies to it. The count of substitute cards is reported with each result, because kit colour alone cannot tell a substitute from a player.

## Team assignment gates (challenger vs baseline, pooled over the test clips)
| gate | measure | pass |
|---|---|---|
| T1 gain | player observations given the right team | at least +3.0 points |
| T2 wrong team | player observations given the wrong team | at most +1.0 point |
| T3 non-players | referee + other observations that are GIVEN a team (share) | at most +5.0 points |
| T4 no bad clip | right-team share on each single clip | no clip more than 2.0 points below baseline |
**PASS** = all four. **NO HARM** = T2, T3, T4 pass and T1 is between -1.0 and +3.0 (may be kept for another reason such as speed; does not replace the default on accuracy). Otherwise **FAIL**.
A default changes only after PASS on at least two test clips with at least 1,000 player observations in total.
Also reported, not gated: share with no team, results by box height (< 25, 25-39, >= 40 px), segments mostly not right, referee and other separately, CPU time.
Limit of T1: when the baseline is above 97% on a clip set, +3 points is impossible; report that and judge NO HARM only.

## Detector gates (for the Kaggle training loop) - NOT YET MEASURABLE
The current review frames cannot support these (`docs/PLAYER_POSITIONING_REVIEW.md`: 8 frames, 126 players, not every person labelled, no ball).
Required before round 1: a **detection test set** from several clips of both matches, where every player, referee and visible ball on each frame is boxed, ignore regions mark crowds / background pitches, and no frame (or near-identical neighbour) is ever used for training. Keep part of it sealed: used only to confirm a final choice.
| column | measure |
|---|---|
| player recall / precision | at a fixed confidence, IoU 0.5, ignore regions excluded |
| referee recall / precision | one-to-one matching |
| player AP50, ball AP50 | on the exhaustive set |
| seconds per frame | timed alone on this machine |
Owner's scope rule (2026-11-26, before any detector was scored on these sets): **only people on the pitch (playing area and in-goals) count.** Labels and detections must be filtered by the same rule, so hand-drawn ignore regions are not needed for people off the pitch. **The boundary comes from the pitch homography (owner, 2026-11-26), not a hand-drawn outline:** reuse the calibration's pitch filter (`pitch_filter.py`: bottom centre of the box, bounds including both in-goal depths, edge margin). NOT BUILT for these sets: none of the 50 test frames has a calibration yet; Old Glory has no anchors; Hindu and Old Glory have no in-goal depths (the filter refuses to assume them). Still to fix before scoring: the edge margin, and what happens to boxes cut off by the image edge (the filter calls them uncertain). The ball is not filtered this way.

Pass limits will be set as grid v2 after the baseline (e1) has been measured on that set and the sampling noise is known (resample by clip, not by box), and before any challenger is scored.

Note (2026-11-27, owner-approved; no gate changes): **early look.** After e1, three other models (e3, the pilot fine-tune, stock YOLOv8n) were scored on the 35 open frames, preliminary and unfiltered, before any limit existed. This broke the ordering above. No model passed, failed or was promoted, and the sealed split was not scored. For grid v2: limits come only from the formulas and proposed minimums already in `docs/DETECTOR_RUBRIC.md` section 2 (written before any score existed), kept unchanged and fed only with filtered e1 results; no early number from another model may be used to set or adjust them; grid v2 must record this early look.
Note (2026-11-27, owner decision): in the detector gates a `substitute` box is neutral: a detection matching it counts neither for nor against. The team gates are unchanged.

## Training loop outline (Kaggle)
Round = propose one change -> build dataset zip -> **owner approves the upload** -> Kaggle GPU run -> download weights -> score locally on the grid -> keep or discard -> record in `experiments/leaderboard.md`.
One main change per round. Stop after 3 rounds or one full round without a PASS. Never commit frames or weights over 50 MB.
Own-footage frames may be used for training only when every player, referee and ball on them is boxed (formation-only labels would teach players as background).
