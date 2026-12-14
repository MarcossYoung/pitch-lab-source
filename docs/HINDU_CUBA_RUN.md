# Third clip: Hindu vs Cuba, 1854-1872 s (2026-11-24)

First run on a different match, camera and resolution (1280x720, 25.8 fps; earlier clips 1920x1080, 30 fps). No thresholds changed. Output: `output/clip_hindu_1854_1872/` (untracked).
Window: 6 manual pitch anchors (1854, 1860, 1863, 1866, 1869, 1872 s); one continuous camera, fast pan around 1860-1863 s. No 30 s window is covered this well.

## Fixes needed to run at all
- `clip_camera` assumed 1920x1080 in the blend and validation; the chain now stores `image_size` (older chains default to 1920x1080).
- `positions_preview` scaled boxes assuming a 1920 px wide frame.
- Camera chain needs `--step 1` and `track_positions --fps 25.8179...`: at this frame rate the 5 fps samples do not fall on a step-3 grid.

## Results
| stage | result |
|---|---|
| tracking + contact cut | 83 tracks, 1,528 observations, 199 (13%) in contact |
| camera chain | 465 / 465 frame links estimated |
| camera gate | **failed**: of 466 frames 6 anchors, 64 `propagated_noisy_anchors`, 396 rejected. Left-out anchor error median 0.74 / 1.06 / 0.86 / 3.87 m (1860, 1863, 1866, 1869 s), p95 3.6 / 2.6 / 7.4 / 18.6 m (first clip median 0.12-0.48 m) |
| positions | **not produced**: the corpus has no `in_goal_depth_a_m` / `_b_m`, which `pitch_bounds` requires (it does not assume zero) |
| teams | run without positions (`04_teams/input-no-camera.json`), so no touchline-person filter |

Camera cause not established. Anchor overlays roughly follow the painted lines by eye. Untested idea: the 1863, 1869 and 1872 s anchors use only goal-line / 5 m / 22 m lines on side B, leaving the rest of the pitch weakly constrained. The gate was not loosened.

Boxes are much smaller: non-contact median height 56 px (first two clips 87 and 132); **26% are under the 40 px colour cutoff** (3% and 0.1%). Colour got a track verdict for 40 of 83 tracks and leaves 310 of 1,329 non-contact observations (23%) without a team. Not yet known how many of those are players or whether any team call is right.

## Blind team test (waiting for the owner)
Predictions for current colour, MobileNetV3-small clusters and ResNet18 clusters were frozen before any labels: `04_teams/predictions-frozen-v1.json` (copy in `benchmark/predictions/`, git-ignored; sha256 `37f61bc038a0da32094a9f268ea09a1ecb93c98cb6ce164f8630cfed5f0529c1`).
1. Open `output/clip_hindu_1854_1872/08_team_review/index.html` (74 segments, no method output shown) and export the JSON.
2. `PYTHONPATH="src;scripts" .venv/Scripts/python.exe scripts/score_blind_teams.py score benchmark/predictions/hindu-1854-teams-frozen-v1.json <review.json>`
Trained models are left out: the Miami-Houston labels describe different kits.
Decision rule, set before labels: switching to MobileNet needs a clearly better share of right-team player observations here AND no worse than colour on the pooled three clips. Differences of a few points on one clip are not decisive. The model always picks a team, so non-player rejection (reported by the script) must also be weighed.

## All seven review clips (2026-11-24)
Run with `scripts/run_team_review_clip.py <start> <end>` (one subagent per new clip, in parallel). 320-400 s was left out: in the calibration set but with no frame in the manual anchor corpus. 1854-1872 is the first run above. 100-120 is 20 s, the others 30 s.
| clip (s) | cards | under 40 px | colour unassigned | footage notes (agent QC from sampled frames) | predictions sha256 (first 16) |
|---|---|---|---|---|---|
| 100-120 | 144 | 50% | 53% | stoppage throughout; very small players | `88d9b6cd72ba8be4` |
| 608-638 | 154 | 6% | 23% | mostly huddle and lineout setup; 61% contact | `cfbacc596a78e692` |
| 1225-1255 | 181 | 12% | 16% | open play with rucks/mauls; clearest new clip | `7812d4da81b1400e` |
| 1617-1647 | 192 | 32% | 26% | stoppage to about 1635; whip pan 1641-1643 | `7b44316492ac6947` |
| 1854-1872 | 74 | 26% | 23% | 18 s; fast pan 1860-1863 | `37f61bc038a0da32` |
| 1985-2015 | 138 | 13% | 17% | blurred wide section about 1986-2000 | `210442757a7bbef3` |
| 2570-2600 | 185 | 70% | 53% | small players; kits hard to separate far away | `64c422088e523c75` |
Camera (diagnostic; no positions produced): 608-638 rejected all 309 non-anchor frames; 1225-1255: 3 anchors, 386 propagated, 386 rejected. Other single-anchor clips skipped it.
Labelling order, fixed before any score: 1854-1872, 1225-1255, 1985-2015, then 608-638, 1617-1647, 100-120, 2570-2600. Pool all labelled Hindu clips for the MobileNet decision rule, and report every labelled clip.

## Blind test result (2026-11-25): clips 1854-1872 and 1225-1255, first two in the fixed order
Owner labelled all 255 cards blind (`benchmark/annotations/team-review/clip_hindu_*-blind-review-20261125.json`). Frozen prediction hashes match the table above. Player observations n = 1,218 / 1,939. One reviewer; segments under 3 observations and `skip` are not scored.
| frozen method | 1854-1872 right | 1225-1255 right | pooled right / wrong / no team | non-players left out |
|---|---|---|---|---|
| current kit colour | 83.1% | 97.9% | 92.2% / 0.6% / 7.2% | 362 of 369 |
| MobileNetV3-small clusters | 61.9% | 55.1% | 57.7% / 42.3% / 0% | 0 of 369 (always picks) |
| ResNet18 clusters | 58.8% | 54.5% | 56.2% / 43.8% / 0% | 0 of 369 |
**Decision (rule set before labels): do not replace kit colour with unlabelled model clustering.** Pooled with the two Miami clips (those labels were not blind): colour about 94.1%, MobileNet clusters about 77.8% of 6,427.
- Why the clusters fail: the two groups differ by box size and sharpness (median height 68 vs 39 px and 84 vs 35 px), not kit.
- Colour by box height: >= 40 px 98.3% / 98.1% right; < 40 px on 1854-1872 30.9% right and 69.1% without a team (n = 275). Its loss on that clip is mainly the 40 px cutoff.

Exploratory, NOT frozen before labels (same fixed code): logistic regression trained on one Hindu clip's blind labels, scored on the other, +-4 vote.
| features | train 1854 -> test 1225 | train 1225 -> test 1854 |
|---|---|---|
| torso colour histogram | 99.2% | 87.5% |
| MobileNetV3-small | 98.3% | 97.5% |
| ResNet18 | 98.2% | 97.6% |
It always picks a team (non-players need another filter), needs labels per kit pairing, and both clips are one match. A candidate for a pre-registered test: train on both labelled clips, freeze predictions on an unlabelled clip, then label it. Another candidate: a lower colour size cutoff, chosen on these clips and judged only on unlabelled ones.

## Off-pitch boxes and the pitch filter (2026-11-25, owner's idea; exploratory)
Filter = box bottom-centre outside touchlines + margin or goal lines + 10 m (in-goal depth assumed, not measured). Script: `scripts/test_pitch_filter_hindu.py`.
- 15 anchor frames (exact manual calibration, detector run on each, no labels): 121 of 499 boxes off pitch; median height 29 px vs 60 px inside; 81% of off-pitch boxes are under 40 px, but only 54% of under-40 boxes are off pitch. Margin 2 m. By eye, some people just behind the far touchline still pass.
- With camera estimates for all frames (including gate-rejected ones; 11 / 0 boxes had none), 2 m: **no blind-labelled player observation removed (0 of 1,218 and 0 of 1,939).**
| labelled non-player observations removed | 1854-1872 | 1225-1255 |
|---|---|---|
| other | 9 of 38 | 273 of 279 |
| referee (should be kept) | 0 of 24 | 0 of 28 |
| all under-40 boxes removed | 31 of 374 | 291 of 396 |
- The clips differ: on 1225-1255 under-40 boxes are mostly off-pitch people (236 labelled other vs 10 player); on 1854-1872 they are mostly real players (275 player, 22 other, 8 referee), so the filter does not recover their missing team.
- Team colour rerun on filtered boxes, same observations: right 83.1 -> 85.1% (1854), 97.9 -> 98.5% (1225); wrong 0.0 -> 0.0% and 1.0 -> 1.2%. Non-players given no team unchanged. At 5 m, 1854 is unchanged from before.
- With only gate-passed cameras the filter cannot see most boxes (1,395 of 1,528 and 2,060 of 3,989 have no camera).
Limits: two clips from one match, margin and in-goal depth not validated elsewhere; single-anchor clips have no camera estimates yet. The position gate is unchanged.

## CORRECTION: frame numbering in this video (2026-11-25)
Found by the pre-filter agent, rechecked independently. In the Hindu v Cuba `.mov`, seeking directly to frame N and seeking to the clip start then reading forward give different pictures at the same N. Anchor images (clicked on direct seeks) match exactly, but at these read-forward frames: 48025 -> 48019, 48103 -> 48095, 48180 -> 48169, 48258 -> 48245, 48335 -> 48319 (seek to 47871); 32017 -> 32005, 32404 -> 32380 (seek to 31630). That is up to 24 frames, about 0.9 s. (47870 had no exact match in that run.) The agent reports -24 to +65 over all clips (not all rechecked).
- Ingest and tracking both read forward and agree with each other, so **team crops, blind labels and team scores are unaffected.**
- The camera chain reads forward while anchors are keyed by direct-seek number, so **the camera/position runs above attached anchors to the wrong pictures.** This is a likely main cause of the Hindu gate failures; the "side-B lines only" idea above is no longer the leading explanation. Not yet fixed or re-gated in the position pipeline.
- The first "all estimates" filter test used those misaligned estimates. The 15-anchor-frame test used direct seeks and is correct.
- Miami `.mp4`: all 10 anchors of the two clips match exactly at offset 0, so Miami results are unaffected.

## Pitch pre-filter before team colour (2026-11-25)
`src/videoanalyst/pitch_prefilter.py` (rough; not used for positions), anchors re-placed on the matching read-forward frame. Labelled-clip check: players removed 0/1,218 and 0/1,939; `other` removed 13/38 and 273/279; referee 0/24 and 0/28.
| clip | verdict | cards before -> filtered page |
|---|---|---|
| 100-120 | accepted (a few people in hooped kit just behind the far line are removed; looked off pitch) | 144 -> 81 |
| 1985-2015 | accepted (some removed contact boxes at the far lineout hold partly hidden people) | 138 -> 94 |
| 2570-2600 | accepted with caution (near-side lines visibly off) | 185 -> 161 |
| 608-638 | not trusted (anchors disagree about 9-10 m; removes a lifted jumper) | not built |
| 1617-1647 | rejected (removes a real player behind the goal line) | not built |
| 1225-1255, 1854-1872 | already labelled | not rebuilt |
Filtered pages are in `10_team_review_filtered/`. Visual checks are samples, not labels.

### Frozen v2 test on filtered 1985-2015
`10_team_review_filtered/predictions-frozen-v2.json`, sha256 `d16d0a2d441b583fe1eef62d21f96daf6deadf65857ee24ce2b39b9d538a0a7c`, 1,399 observations in 94 cards, frozen before labels: `colour_current`, `colour_cutoff25`, `mobilenet_trained` (both labelled clips), `mobilenet_v3_small_cluster`.
Cutoff chosen on the two labelled filtered clips by the fixed rule max(right - wrong): 40 px 90.9, 30 px 89.1, **25 px 98.5**, 20 px 95.0. Results do not change steadily with the cutoff, so 25 may not carry over. On 1854 the filter alone slightly lowered colour at 40 px (83.1 -> 80.7% right). The cutoff override also changes the referee yellow check.
Decision rule for v2 (recorded before any 1985-2015 label): a challenger (`colour_cutoff25` or `mobilenet_trained`) is a candidate to replace `colour_current` (filtered) only if its right share is at least 3 points higher AND its wrong share is no more than 1 point higher; non-players left out is reported beside it. One clip cannot change the default: a candidate must repeat this on a second unlabelled clip, with predictions frozen first.

## Blind test: filtered 2570-2600 (labelled 2026-11-26; the 1985-2015 frozen v2 test is still unlabelled)
161 cards (92 team, 46 other, 5 referee, 15 skip, 3 mixed). Owner: many crops unclear (seen in a sample of skips: tiny figures near and behind the far touchline, enlarged about six times). `other` cards: 35 of 46 have median box height under 30 px, so the filter still passes many non-players here.
n = 1,884 player observations (92 segments); 521 non-player observations. v2 methods were **computed after labelling** (`10_team_review_filtered/predictions-v2-computed-after-labels.json`, sha256 5bdc8dfe70093f6c...), with code and settings unchanged since commit 14df830, i.e. fixed before these labels.
| method (filtered) | right | wrong | no team | non-players left out | right on 25-39 px players (n=1,069) |
|---|---|---|---|---|---|
| colour_current | 72.4% | 0.0% | 27.7% | 505 / 521 | 61% |
| colour_cutoff25 | 98.5% | 1.1% | 0.4% | 186 / 521 | 99% |
| mobilenet_trained | 93.6% | 6.4% | 0% | 0 / 521 | 92% |
| mobilenet_v3_small_cluster | 53.7% | 46.3% | 0% | 0 / 521 | 57% |
v1 frozen before labels (unfiltered): colour 72.0% right / 0.0% wrong; MobileNet clusters 53.0%; ResNet18 clusters 57.1%.
Against the v2 rule (written for 1985-2015, applied here for information): cutoff25 gains 26.1 points right but adds 1.1 points wrong, over the 1-point limit by 0.1; trained MobileNet adds 6.4 wrong. **Neither passes as written; the default is unchanged.** The rule did not limit the cutoff's main cost: it gives a team to 335 non-player observations (current: 16).

## Frozen v2 test result: filtered 1985-2015 (labelled 2026-11-26, before any context view existed)
94 cards (73 team segments, 1 mixed). Frozen file hash and review page unchanged. n = 1,203 player observations, 187 non-player.
| method | right | wrong | no team | non-players left out |
|---|---|---|---|---|
| colour_current (filtered) | **98.4%** | 0.9% | 0.7% | 169 / 187 |
| colour_cutoff25 | 89.9% | 1.0% | 9.1% | 187 / 187 |
| mobilenet_trained | 98.2% | 1.8% | 0% | 0 / 187 |
| mobilenet_v3_small_cluster | 50.7% | 49.3% | 0% | 0 / 187 |
**Pre-registered rule: both challengers FAIL** (cutoff25 -8.5 points right, +0.1 wrong; trained MobileNet -0.2 right, +0.8 wrong). Default unchanged.
- The cutoff's +26 points on 2570-2600 did not carry over, as the unsteady selection table suggested. Here its loss is on players >= 40 px (98.4% -> 89.8%); only 13 player observations were under 40 px. So changing the cutoff also changes how large players are grouped, not only whether small ones get a team (inferred from scores; the clustering itself was not inspected). Its non-player behaviour also flipped (leaves out more here, far fewer on 2570-2600).
- Untested idea: build palette and groups from >= 40 px boxes only, then assign smaller boxes to those groups. It needs frozen predictions on an unlabelled clip (left: 100-120, 608-638, 1617-1647).

## Frozen v3 test (grid v1), saved before any label of 100-120, 608-638, 1617-1647
Hashes and times: `experiments/frozen-predictions.txt` (committed before labelling). Pages: `<clip>/11_team_review_context/` (100-120 pre-filtered; the other two unfiltered). Methods: colour_current, two_step20, colour_cutoff25, mobilenet_trained, mobilenet_v3_small_cluster. Development results: `experiments/leaderboard.md`; `two_step20` met T1, T2 and T4 there and **failed T3** (non-players given a team 3.8% -> 13.6%).
Score after labelling: `scripts/score_grid.py --kind test`, one `--pair` per clip, all three pooled.

## Frozen v3 test result (2026-11-26): no challenger passes grid v1
Three unseen clips, all 427 cards labelled blind; frozen hashes verified. Full tables: `experiments/leaderboard.md`. n = 5,531 player observations.
- `two_step20`: right 91.2 -> 96.3% (T1 ok), wrong 0.4 -> 0.4% (T2 ok), no clip worse (T4 ok), **non-players given a team 22.2 -> 49.3% (T3 FAIL, +27.1)**. Default unchanged.
- Added after scoring, not a gate: 608-638 substitutes (253 observations) get a team from current 58.1% and two_step 92.9%. Leaving substitutes out, the non-player rise is still +25.3 (13.8 -> 39.0%), so T3 fails without them too.
- All seven Hindu clips in the review set are now labelled (937 cards): they are development data from here on. A further team test needs unseen footage.

## Anchors placed by picture, camera rerun (2026-11-26)
`clip_camera calibrate` now places each anchor on the chain frame whose picture matches its saved clean image (`frame_identity.py`; same 0.5 match limit as the pre-filter; mapping saved in `cameras.json`; fails if no match). `track_positions --frames-manifest` takes frame numbers from the ingest samples instead of time x fps (the old way was wrong for 67 of 150 samples on 1225 at fps 25.82). **No gate or threshold changed.** Offsets, anchor label to ingest numbering: 1854 0 to -16, 1225 0 to -24, 608 +16 and +65. The 608 chain was also 16 frames off the ingest and was rebuilt (`chain-fixed/`).
Miami 544-574 rerun with the new code: 301 camera frames identical to `cal-20261118` (checked twice).

**All three Hindu clips still fail.** Camera frames, old `cal-1` -> `00_camera/cal-fixed/` (old runs kept):
| status | 1854 | 1225 | 608 |
|---|---|---|---|
| anchors | 6 -> 6 | 3 -> 3 | 2 -> 2 |
| propagated | 0 -> 0 | 386 -> 374 | 0 -> 0 |
| noisy anchors | 64 -> 185 | 0 -> 0 | 0 -> 0 |
| rejected | 396 -> 259 | 386 -> 374 | 309 -> 358 |
| one direction only | 0 -> 16 | 0 -> 24 | 0 -> 410 (longer chain) |

Usable tracked samples (agent figures): 1854 14 -> 37 of 91 (all noisy-anchor), 1225 76 -> 73 of 150, 608 1 -> 1 of 150. Left-out anchor error on 1854 at 1866 s improved from 3.87/18.62 to 1.11/3.40 m (median/p95); at 1863 s the median improved (1.06 -> 0.73) but p95 got worse (2.63 -> 4.46).

Remaining causes:
- **Stored anchor matrices disagree with their own clicks (verified).** The camera uses each anchor's stored matrix, and `stored_homography_refit_after_review` is false. RMS over all stored clicks vs recorded fit error: 48180 **8.36 vs 0.41 m** (max 14.9), 48025 2.66 vs 0.53, 48258 2.41 vs 0.65 (max 10.2). 48180 records 12 points in its fit and now holds 26, so points were likely added in review without refitting (not proven). An agent's temporary refit let gap 48095-48169 pass strictly, but some left-out medians got worse and other frames passed only through the noisy-anchor gate. The corpus is unchanged.
- 608: chain drift likely (anchors agree to about 0.7 m by direct image match, 3.7 m through the chain; agent figures). Cause untested.
- 1225 second gap: 31 px drift; the anchor there has only two x-lines. Lens distortion untested.

Pitch positions also still need in-goal depths. They are not derivable yet (no dead-ball observations in the corpus). Per the camera agent, the dead-ball line looks clickable at 2145, 2190 and 2685 s for one end; 1875 and 2505 s have an unconfirmed candidate for the other. Alternative: tape-measure goal line to dead-ball line at each end.

## Anchor refit review copy (2026-11-26, NOT APPROVED, corpus unchanged)
Page and two corpus copies: `output/anchor_review/hindu-refit-v1/` (untracked). A = refit on all clicks; B = same, leaving flagged points out of the fit. Only 48025, 48180, 48258 differ; clicks and coordinate system are identical (verified).
Origin (agent, from backups and code): the pre-fill matrices were fitted to the imported clicks; the 2026-10-04 review added points and deliberately did not refit (`pitch_collection.py:248-296`, `finalize_pitch_review_20261004.py:58`). `clip_camera.py` / `auto_calibration.py` use the stored matrix and recorded error without checking that flag. Several other anchors, Hindu and Miami, have smaller mismatches (listed on the page).
- 48180: one flat mapping does not fit both areas: stored misses 14 added side-B points by 3.6-14.9 m; A (RMS 0.85) fits them but leaves the near halfway line. No single bad point. Cause untested (lens distortion, line spacing, far-side click error).
- 48025: added side-B points 2.1-5.5 m off the stored matrix; A (0.98) worsens a near-camera point. Two points flagged, misclick not proven.
- 48258: `halfway_x_fifteen_m_touch_b` appears to sit on the 5 m line (seen on the zoomed screenshot). Renaming it in a diagnostic helps but leaves 127 px error; not renamed.
Camera on 1854 (rejected of the clip: current -> A -> B): 259 -> 16 -> 128. **This is mostly not a real gain:** the refits record larger RMS, which widens the existing noisy-anchor gate. With the original RMS values (agent diagnostic): 259 -> 296 -> 221. Left-out errors improve for 48103 and 48258, are unchanged for 48025, and worsen for 48180. Neither copy is adopted. The 1854 pitch pre-filter used these anchors and was not rerun.
Owner confirmed (2026-11-26): the 48258 point stored as `halfway_x_fifteen_m_touch_b` is on the **5 m line, side B** (`halfway_x_five_m_touch_b`, pitch y 65 not 55). Diagnostic all-point refit with the correction: RMS 2.01 -> 0.78 m; with that point left out of the fit its miss is 10.12 -> 1.43 m (still 127 px; cause untested). **Not yet applied to the corpus or the review copies.**
