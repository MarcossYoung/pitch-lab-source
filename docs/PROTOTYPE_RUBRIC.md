# Prototype rubric: DRAFT v0 (2026-11-27)

**Draft, not in force.** `docs/SCORING_GRID.md` is authoritative; where they differ, the grid wins. This page joins the project areas into one path to a working prototype. It sets no pass limits: **PROPOSED** items need owner agreement, and numeric limits must be fixed before the thing they judge is scored. Person-detector grading is in `docs/DETECTOR_RUBRIC.md`.
**Measured** = a recorded result, with its file. **Planned** = not built or not run. Figures against our own manual references are agreement figures, not surveyed accuracy.

## 1. The first working prototype (PROPOSED definition)

"Prototype P0" is **reference-assisted, on one development clip**: Miami v Houston, camera 1 wide, 544-574 s.

| | Content |
|---|---|
| Input | the match video; manual anchors from `benchmark/anchors/20250412-...manual-anchors.json` (7 inside the clip); pitch size with both in-goal depths; person detector e1 (record weights sha256; weights are untracked); one frozen config |
| Output | a fresh numbered run folder: preview video (source boxes beside a 2D pitch), per-observation positions (metres, inside / near / outside, team, role, segment ID, camera status), counts of everything unavailable, and a run manifest with input hashes |
| Command | one command from video to outputs. **Planned:** today it is the manual step list in `docs/POSITIONING_PIPELINE.md`; `scripts/run_team_review_clip.py` is a Hindu team-review runner without positions |
| Done when | a second run from a fresh folder gives the same frame statuses and counts; the report in section 4 is filled in; the owner accepts the preview |

| Manual or hand-set in P0 | Automatic in P0 |
|---|---|
| pitch anchor clicks; pitch size and in-goal depths (Miami: derived from dead-ball clicks, side B from 1 sample); naming the two anonymous team clusters; yellow-shirt referee rule for this match; thresholds chosen on this clip (camera gate, contact cut, teams); any team corrections (report with and without) | person detection, tracking, contact cut, camera between anchors, kit-colour grouping, positions, preview |

P0 does **not** show: calibration without clicks, identity through rucks and scrums, a full match, another clip or match, formations or referee signals. Much of P0 already exists (`output/clip_544_574/README.md`; M1 "done enough", `docs/PROJECT_ROADMAP.md`). The latest preview named in `docs/POSITIONING_PIPELINE.md` is `output/clip_544_574/03_positions/positions-preview-v5.mp4`, which used owner team corrections.

**Owner decision 2026-11-27:** a manual-assisted, one-clip P0 is accepted (D1). Every output must be labelled "manual-assisted".

## 2. Stages and dependencies

Grading order: pitch/camera calibration -> on-pitch filter -> detection -> tracking/identity -> teams/referee -> pitch positions -> preview. Formations and referee signals come later.
Run order differs: detect and track on the whole image -> contact cut -> camera -> positions and boundary state -> teams -> preview. The camera chain can use person boxes to mask players from image matching, so calibration is **not automatically independent of the detector** (section 3.4). In today's pipeline `outside` is only a flag; nothing is removed (`src/videoanalyst/track_positions.py`, `positions_preview.py`).

| Stage | Needs | Status (measured unless marked) | P0 blocker |
|---|---|---|---|
| Calibration | anchors, video, pitch size | works on one clip; fails elsewhere | not for P0; yes beyond it |
| On-pitch filter | calibration, boxes | stills preview and per-track flag only; not built for the test sets | yes, as a fixed rule |
| Detection | frames | e1 is the baseline; no valid filtered grade | no |
| Tracking / identity | detections | usable in open play; fails in packs | no, if labelled as limits |
| Teams / referee | tracks, frames | kit colour is the default; referee weak | no, if limits are shown |
| Pitch positions | all above | produced for the clip; error of this route on players not measured | yes: never measured |
| Preview / output | positions | exists; no single runner or run manifest | yes |

## 3. Pitch detector and camera calibration

### 3.1 Evidence

| Route | Measured | Source |
|---|---|---|
| Manual anchors + SIFT chain, 544-574 s | 7 anchors, 294 other frames all `propagated` (gate passed by all). Left-out anchors and 3 non-anchor references: median 0.12-0.48 m, P95 0.37-1.10 m, worst point 2.05 m. The gate was set after seeing this clip | `output/clip_camera/cal-20261118/{cameras,validation}.json`; `docs/POSITIONING_PIPELINE.md` |
| Same route, 1456-1486 s (3 anchors) | original gate: 155 of 301 frames rejected; left-out anchor 1.03 m median / 1.58 m P95. All usable only after widening the gate for noisy anchors | `output/clip_1456_1486/README.md`; `docs/POSITIONING_PIPELINE.md` |
| Same route, Hindu | after placing anchors by picture, all 3 rerun clips still fail; usable tracked samples 37/91, 73/150, 1/150. No positions (no in-goal depths) | `docs/HINDU_CUBA_RUN.md`; `output/clip_hindu_*/00_camera/cal-fixed/` |
| Hindu anchor refits | stored matrices can disagree with their own clicks (48180: 8.36 m RMS vs 0.41 recorded). Neither refit copy adopted. Owner confirmed one point name on 48258; not applied to the corpus | `docs/HINDU_CUBA_RUN.md`; `output/anchor_review/hindu-refit-v1/` |
| Miami anchors in the P0 clip | 5 of 7 record no fit error; on 17019 the stored matrix gives 0.86 m RMS on current clicks vs 0.49 recorded (3 points added later) | `output/anchor_review/hindu-refit-v1/anchor-audit.json` |
| Learned keypoint detector, smoke run | validation median 468.5 px, P95 1287.5, 0/22 within 12 px; **worse than predicting each landmark's average training position** (364.8 px). 22-frame, single-match data | `output/pitch_detector/runs/baseline-20260924/report.json` |
| Learned detector, learning curve | 12 runs, 27 training frames at most: mean validation median 434-556 px (1920-wide scale), no steady gain with more data | `output/pitch_detector/learning-curve-20261004/`; `docs/PITCH_TRAINING_COLLECTION_38.md` |
| Learned detector, memorisation | 4 **training** frames, 200 epochs: median 10.85 px, P95 18.56. Shows it can fit, nothing about unseen frames. This and the curve predate two label corrections; no retraining since | `output/pitch_detector/four-frame-diagnostic-20261006/`; same doc |
| Full-image transfer from other anchors | 22 development frames: 18 accepted, 81.95% landmark coverage, 10.67 px median, 66.77 px P95; fails its gates | `docs/FULL_IMAGE_TRANSFER_VALIDATION_PLAN.md`; `benchmark/reports/*full-image.report.json` |
| Same transfer, player positions | 6 of 8 frames; 0.62 / 1.36 m median / P95 at manual ground points. With no in-clip anchors: 0 of 8 | `output/player_positioning/seg1-eight-frame-20261110/a0a1-*/report.md` |
| Fixed-position camera, 3 setup frames | 75 shared landmarks: 0.587 / 1.441 m (homography 0.651 / 1.584); on all 92 it covers, P95 3.519 m; one 574 s point about 7.95 m off | `output/camera_calibration/fixed-position-development-20261009-validated/report.json`; `docs/FIXED_POSITION_CAMERA_CALIBRATION.md` |

No newer learned-detector run was found than 2026-10-06. Corpora: Miami and Hindu exist; **Old Glory has none**. In-goal depths: recorded for Miami only. Nothing is anchor-free.

### 3.2 Calibration grade (all **report only** in v0; planned, no scorer yet)

Each frame returns a camera model or a **refusal with a reason**. No holding or copying a neighbour's calibration.

| id | measure | unit and rule |
|---|---|---|
| C1 coverage | share of requested frames with a usable calibration | fixed denominator. Usable = `anchor`, `propagated`, `propagated_noisy_anchors` (shown separately; so is any widened gate). Rejected, one-direction and unavailable count against it. Anchor frames are never scored as accuracy |
| C2 ground error | distance at check landmarks **not used by the fit** | metres: median, P95, worst, n; per frame and by near / middle / far |
| C3 boundary error | distance, perpendicular to the line, between a clicked point on a touchline, goal line or dead-ball line and that known line | metres. Any visible point on a painted line works, not only crossings. Report far touchline separately. This is the error that moves people in or out |
| C4 inside/outside flips | decisions under the candidate vs under the reference, on the same fixed foot points | counts in both directions, by distance from the line; list real players lost |
| C5 bad acceptance and refusal | accepted frames with large check-point error; refused frames and reasons | counts. A refusal costs coverage; a wrong accepted mapping is the worse failure |
| C6 cost | clicks, anchors per minute, interventions, seconds per frame; frame-to-frame jitter | report |

**Missing test data:** check points held out from fitting for the P0 clip and for any detector test frame; a repeat-click measurement (the same frame clicked twice) to get the noise floor of the reference itself. Existing references share clicks, assumptions or development exposure.
**Later gates (PROPOSED derivation, no numbers yet):** (1) measure the repeat-click floor, then the manual route on check points; (2) state what the product needs (team shape needs less than fine spacing or speed); (3) set coverage and boundary-error limits from both, before scoring any candidate. A limit below the click floor cannot be tested.

### 3.3 Learned detector against the manual-anchor route (planned)

- The learned code outputs only landmark candidates (`src/videoanalyst/pitch_detector.py`). Its peak score is not a visibility confidence. **Missing:** presence decision, outlier-resistant camera fit, validity checks and refusal. Until then there is no calibration to compare.
- Entry test (pixels, development data): beat the average-position baseline on the same validation frames.
- Comparison: same frames, same check points never given to either route, same output contract (`camera_model.py`), same refusal accounting. Report C1-C6; errors on jointly covered frames **and** each route's own coverage. Manual clicks are never used as a silent fallback.
- Frames must not be learned-detector training frames, anchors, or check-point sources. The 4 reserved pitch test frames are within-match, one-shot and too few; do not spend them in a loop. A claim of generalisation needs unseen footage.
- The manual route is allowed clicks on other frames, the learned route none: report that difference, do not hide it.

### 3.4 On-pitch filter, and how calibration error reaches it

Rule (grid, owner 2026-11-26): only people on the pitch count (playing area and in-goals), using the box's bottom centre and the homography, applied alike to labels and detections; the ball is not filtered.
`pitch_filter.py` cannot be reused as it stands: it is advisory only, reads an R1 comparison plus manifest, and calls a person outside only when **two** reference fits agree. Its `pitch_bounds` and `region` functions are reusable (`track_positions.py` already does this). Its 2 m margin is not agreed. `pitch_prefilter.py` assumes 10 m in-goals and uses rejected cameras: **do not use it for grading**.

**Propagation:** let `c` be a foot point's signed distance to the boundary and `e` the local error across that line (calibration plus foot point plus click). If |c| is smaller than `e`, the decision can flip: a player is dropped (counted as a miss or removed from truth) or a touch judge, substitute or staff member is kept. Image compression means a few pixels at the far touchline are more metres than near the camera. Jumping, lifted, lying and cut-off players break the foot-point assumption.

Requirements for grading (**PROPOSED**; decided before any challenger):
1. **Fixed inputs, independent of the graded detector.** Compute one calibration per frame once, hash it, and use it for truth, baseline and challenger. Never remask or refit with challenger boxes. Preferred for test frames: manual clicks on the exact saved test image (this also avoids the Hindu frame-numbering offset). If a chain is used, freeze its mask source (a named frozen cache, or none) first.
2. The 50 test frames were sampled away from anchor times (exclusion intervals in `benchmark/detection_testset*/manifest.json`) and **have no calibration**. A clip chain must not be assumed to reach them.
3. A frame needs fit points plus separate check points. A mapping that fits only its own clicks is unverified.
4. **Match first, then filter pairs:** a matched pair takes its status from the truth box; an unmatched box uses its own foot point. Otherwise small box differences at the line create false misses and false alarms.
5. **Boundary band:** half-width from measured boundary error, not copied from the 2 m default. Truth in the band, and its match, is neutral (as are cut-off boxes whose feet cannot be placed). Report neutral counts for truth and detections. A wide band re-admits sideline people or hides cases; show counts for several widths on **truth only**, then freeze one.
6. In-goal depths must be recorded per ground, never assumed. Missing depth, or no usable calibration, means refusal, not "unfiltered". Decide in advance how unfittable frames are handled (section 6).
7. A calibration, filter or band change makes a new filter version; e1 is remeasured and old results are not re-judged.

Detector verdicts stay **NOT MEASURABLE** until C2/C3 are reported for the filter's calibrations and the above is frozen.

## 4. The other stages

Unless stated, everything here is **report only**.

| Stage | Measured now | How graded | Test data: have / missing |
|---|---|---|---|
| Detection | e1 1280, agnostic NMS, 8 frames: player recall 0.992 of 126; referee found as referee 7/15; 63 unmatched against a limit of 60 (gate not met); 0.76 s/frame in that run (`docs/PLAYER_POSITIONING_REVIEW.md`) | recall, precision, AP50, s/frame per `DETECTOR_RUBRIC.md`; gates only after grid v2 | 50 labelled frames, 35 open / 15 sealed (counts in that rubric) / filtering, no suggestion-free labels, few referees and balls |
| Tracking / identity | 23 tracks reviewed in one 10 s window: 13 same, 4 swapped, 6 unusable (swap rate 4/17), all swaps in scrum/ruck; broken-link flags 8/14 correct. Second clip: 47% of observations in contact (`docs/TRACKING_PROXY.md`, `output/clip_1456_1486/README.md`) | human swap rate and fragmentation; proxies are not accuracy; show contact share. Never guess identity in contact | one reviewer, one window / continuous identity labels, in-pack truth |
| Teams | Miami reviewed, non-contact, before corrections: 99.0% right (tuning clip), 93.4% (second). Hindu 3-clip frozen test, `colour_current`: 91.2% right, 0.4% wrong, 22.2% of non-players given a team; no challenger passed (`docs/POSITIONING_PIPELINE.md`, `experiments/leaderboard.md`) | grid **T1-T4 gate default changes** | all 7 labelled Hindu clips are now development data / unseen footage |
| Referee | e1 7/15; yellow-shirt rule is specific to one kit; team accuracy review could not measure the on-pitch referee; no role gate | per-track majority recall and precision; list zero results | 15 boxes on 8 frames, a few team-review verdicts / referee tracks on own footage |
| Pitch positions | with the **provisional manual reference camera** (not the chain): e1 vs manual ground point median 0.80 m, P95 1.87 m, 103 matched. YOLOv8n box vs pose ankle: about 0.85 vs 0.52 m median (`docs/PLAYER_POSITIONING_REVIEW.md`) | R0 / R1 / A0 / A1 (`END_TO_END_POSITIONING_BENCHMARK_PLAN.md`): metres median, P95, coverage over all eligible players | 8 reviewed frames; references unapproved, 2 inventories incomplete. **6 of the 8 (16320, 16770, 16875, 17019, 17040, 17220) are chain anchors**: grade by leaving each out; only 16512 and 16809 are not anchors, and both were already camera validation references |
| Preview | preview video exists; owner called v4 the best run | checklist: sides, spacing, unavailable frames visible, no held positions, then owner acceptance (**the only P0 human gate**) | none missing / written checklist |
| Formations, referee signals (later) | formation model e3: **zero formation detections** on both Miami clips at full frame; tiling finds some (scrum 13/18, ruck 14/22) with many unmatched boxes. Referee signals not started (`docs/FORMATION_DETECTOR_E3.md`) | outside P0 | 31 labelled frames per clip / more own-footage labels |

**Failure behaviour, all stages:** keep the image-space box; leave the pitch position unavailable; never reuse an old position as current; report zero-detection and refused cases; count missing items in the denominator.

### P0 end-to-end scorecard (one table per run)

Frames requested / usable calibration (by status) -> C2/C3 on check points -> persons detected, by inside / near / outside / uncertain -> reviewed players found, and wrongly flagged outside -> positions available / eligible players -> position error in metres -> contact share and segment count -> team right / wrong / none and referee found -> manual clicks and corrections -> runtime -> owner verdict. No single combined score.

### Isolation testing and training loops

| Test | Frozen upstream input | Changes | Training or tuning loop now? |
|---|---|---|---|
| Calibration | video, anchors, check points, mask source | calibration only | **No**: no check set. Pixel diagnostics for the learned detector are development only |
| On-pitch filter | calibrations, truth foot points | rule and band | No training; freeze on truth only |
| Detection | test frames, truth, calibrations, filter | weights | **No**: needs section 3.4 and grid v2. Each Kaggle upload also needs owner approval |
| Tracking | one detection cache, camera | tracker settings | No: proxies cannot judge it |
| Teams | boxes, tracks, frames | team method | Development experiments yes; a default change needs unseen blind-labelled footage |
| Positions | observations and matches (R0/R1/A0/A1) | one source at a time | No: diagnosis |
| End to end | video and declared manual inputs | the frozen whole pipeline | No: run after a component change; it does not replace component tests |

## 5. Ordered path to the prototype

| # | Step | Exit test | Owner needed |
|---|---|---|---|
| 1 | Agree P0 (decisions D1-D3, D9) | recorded | yes: approval |
| 2 | Freeze P0 inputs; add one runner and run manifest; numbered stage folders with README | two fresh runs agree on frame statuses and counts; existing camera result reproduced or differences explained | no (commit approval) |
| 3 | P0 calibration check set and repeat clicks; check the 17019 anchor mismatch | C1-C3 reported, far touchline separate; any anchor change is a new corpus version, then rerun step 2 | **yes: clicks** |
| 4 | Fix and build the on-pitch filter on a single frozen calibration; show it as a flag in P0 | hand-worked tests; C4 on reviewed players; every reviewed player flagged outside is listed and explained | yes: band and edge rules |
| 5 | First end-to-end scorecard, with leave-one-anchor-out positions through the **chain** camera | every scorecard row filled or marked not measurable | **yes:** finish labels / confirm matches |
| 6 | Owner reviews the preview against the checklist | accepted, or a ranked list of failures; fix only the largest, then repeat 5. **P0 done** | **yes** |
| 7 | Portability: one clip not used for tuning, same thresholds, new anchors only, at least 10 s clear of detector test frames | frozen run, scorecard, no retuning; failures reported | **yes: clicks, verification** |
| 8 (parallel after 4) | Detector grading: calibrate the 50 test frames (Old Glory included), get depths, build filtered scorer, then `DETECTOR_RUBRIC.md` section 7 | e1 measured filtered; grid v2 approved before any challenger. Loop review never includes sealed frames | **yes: clicks (incl. sealed), measurements, approvals** |
| 9 (later) | Autonomy and scale: learned calibration (3.3), full match, identity, formations, referee signals | separate rubrics with own-footage evaluation | yes: labels, uploads |

P0 does not wait for step 8 or for a better detector. Clicks made for steps 3 and 8 are grading data: do not train or tune any pitch model on them.

## 6. Owner decisions

| id | Decision | Recommendation |
|---|---|---|
| D1 | Is a reference-assisted, one-clip prototype acceptable as P0? | Yes; label it "manual-assisted" in every output |
| D2 | Calibration route for P0 | Manual anchors + chain. Keep the learned detector as research with the 3.3 entry test |
| D3 | May team corrections be in P0? | Yes if listed; always report the automatic result beside them |
| D4 | In-goal depths for Hindu and Old Glory (and check Miami side B) | Tape or official ground drawing if possible, else dead-ball clicks with sample count and spread. No assumed values |
| D5 | How to calibrate detector test frames, including sealed | Per-frame manual fit and check clicks by the owner, with no model output shown; sealed work stays out of loop review |
| D6 | A test frame that cannot be calibrated (today the rubric makes the whole run unmeasurable) | Before filtered e1 is measured, exclude it from truth and detections in a new test-set version; report the count and recheck minimum numbers |
| D7 | Boundary band, cut-off boxes, officials and substitutes at the line | Position-only filter, match-then-filter, neutral band from measured error; freeze on truth only. Expect officials just off the touchline to drop out of referee counts |
| D8 | Anchor corpus repairs | Apply the confirmed 48258 rename as a new version; adopt neither refit copy until independent check points exist |
| D9 | P0 acceptance | Owner's visual acceptance plus a complete scorecard; no numeric gates yet |
| D10 | Portability clip (step 7) | A Miami clip first (depths exist), unseen by tuning; Hindu or Old Glory only after depths and anchors |
| D11 | Team default | Keep `colour_current`; no more team tuning before P0 |
