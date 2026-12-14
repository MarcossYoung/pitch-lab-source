# Detector grading rubric: DRAFT v0 (2026-11-27)

**Draft, not in force.** `docs/SCORING_GRID.md` stays authoritative; where the two differ, the grid wins. Nothing here can pass, fail or promote a model until section 7 is done. Numbers marked **PROPOSED** are not limits: grid v2 sets them after e1 is measured and before any challenger is scored. A later change makes a new version and re-judges nothing.

Project context: `docs/PROTOTYPE_RUBRIC.md` (DRAFT v0). The on-pitch filter depends on the calibration grading there (sections 3.2 and 3.4: fixed calibrations independent of the graded detector, check points held out from the fit, boundary error and band). Until that is reported and frozen, filtered detector verdicts stay NOT MEASURABLE.

Terms: **baseline** = the current default (e1), never the previous challenger. **Challenger** = new weights from one round. **Open / sealed** = the two splits of the test sets. **pt** = percentage point (AP50 is also shown on a 0-100 scale).

## 0. What the test sets can measure

| open split, unfiltered, 2026-11-27 | frames | player | referee | substitute | ball |
|---|---|---|---|---|---|
| Miami v Houston | 14 | 293 | 22 | 5 | 4 |
| Hindu v Cuba | 14 | 262 | 13 | 8 | 7 |
| Old Glory v Miami | 7 | 115 | 15 | 3 | 5 |
| total | 35 | 670 | 50 | 16 | 16 |

Sealed, totals only: 15 frames, 275 player, 21 referee, 17 substitute, 9 ball (none in Old Glory). The on-pitch filter will change all counts; recount after it is built.

- **Ball cannot be a hard gate.** One open box is 6.25 pt (14-25 pt within one match). Report ball AP50 with raw found / missed / false counts.
- **Referee** can only be a pooled guard on open, with little margin above the minimum n. It is not measurable per match (Hindu, Old Glory) or on sealed.
- **Label bias.** Labels started from e1 suggestions; "accepted unchanged" is 458 of 614 open boxes (75%) in the first set and 119 of 138 (86%) in Old Glory. This favours e1 on box position and possibly on which people were noticed. Report this with every e1 comparison, plus recall at IoU 0.4 and the matched-IoU distribution (report only).

## 1. Preconditions and disqualifiers (checked by program)

**D = disqualified (integrity breach):** verdict FAIL. **I = invalid run:** verdict NOT MEASURABLE; fix and rescore the same weights.

| id | check | type |
|---|---|---|
| P1 | Before scoring, a ledger line holds sha256 of weights, inference config and dataset manifest; predictions are saved and hashed before the scorer reads ground truth. All hashes match | D mismatch, I missing |
| P2 | Training manifest lists every image: sha256, source, and for own footage the video sha256 and timestamp | I |
| P3 | No training image from a test video lies within the test manifest's `training_exclusion_seconds` (now 10 s, inclusive) of any open or sealed frame. Videos are identified by content, not filename. Own-footage crops, tiles and augmented copies inherit the source time | D |
| P4 | Near-duplicate screen (needed, below) is run and every flag resolved | D confirmed, I unresolved |
| P5 | Same ground-truth and image hashes, inference settings and filter for baseline and challenger: image size, confidence, NMS IoU, agnostic NMS, max detections, class mapping (ball enabled), tiling, device, threads, library versions. Baseline is rerun or its predictions match by hash | I |
| P6 | Only the open split is read in the loop. Sealed scoring needs a recorded owner approval and no earlier sealed-use record (section 4) | D |
| P7 | Every own-footage training frame is declared exhaustively boxed (every player, referee, visible ball; "no visible ball" explicit). A program checks the declaration; the owner checks the boxes | D if absent or false |
| P8 | No committed frame, weight or other file over 50 MB (grid). Project rule is stricter: no frame folders or large media at all, commit only small summaries (about 10 MB total) | D for the record; block the commit |
| P9 | Owner approval is recorded for the exact upload zip (sha256) before each Kaggle upload; match footage is named explicitly in the approval | D |
| P10 | Every class and match reports truth count and detection count, including zeros. A missing value is not zero | I |
| P11 | A model is not called "working" without evaluation on the owner's footage. Public-split scores are report only | claim blocked |
| P12 | Frozen limits file (grid v2 or later) and baseline record exist, predate the challenger's ledger line, and match by hash | I |

**Freezing.** Grid rule 1 requires predictions frozen before any test labels exist. These labels already exist, so no new model can meet that. PROPOSED for grid v2: freeze weights and config before scoring (P1), with training-data leakage checks (P2-P4) standing in for label order.

**Near-duplicates.** The time rule is not enough: it misses replays, re-encodes, other copies of the match and public images with no timestamp. PROPOSED: compare every training image with every test frame by perceptual hash and by an image-embedding or feature match; flag for human review. Set cut-offs using known positives (neighbouring and re-encoded frames) and known negatives, and fix them before round 1. For crops and tiles, whole-image hashes are not enough. The screen reports only flagged training files, never sealed images or labels.

## 2. Measures and gates

**Scoring (PROPOSED):** player and referee are separate classes; IoU 0.5; one-to-one, highest confidence first; recall and precision at confidence 0.25. AP50 uses all detections down to a fixed floor (0.001) with fixed max detections (300). A detection otherwise unmatched that matches a substitute box is neutral (neither hit nor false alarm), one per box. Wrong-class detections count against both classes and are shown in a confusion table. Pooled = all counts from both sets together, never an average of percentages. Matches = Miami v Houston, Hindu v Cuba, Old Glory v Miami.

**Noise.** From e1 only, before any challenger: bootstrap by frame, resampled within each match, 10,000 draws, fixed seed. For each gated measure, s = pooled standard deviation and s_m = per-match value, in pt.

- **G (required gain)** = max(2s, 3.0 PROPOSED, 3 truth boxes in pt), rounded up to 0.5.
- **H (allowed pooled drop)** = max(s, 1.0 PROPOSED, 1 truth box in pt), rounded up to 0.5.
- **H_m (allowed per-match drop)** = max(2s_m, 2.0 PROPOSED, 2 truth boxes in pt), rounded up to 0.5.
- For precision, "truth box" means one detection of e1's denominator. For AP50 use one truth box.

**Three sources are weak evidence.** Resampling 3 videos has only 10 distinct mixes and cannot estimate between-match variation. Frame resampling treats frames from one match as independent and says nothing about a fourth match, so it likely understates uncertainty. Therefore: use it only for noise on these frames; always show all three matches and the three leave-one-match-out totals; require the per-match gate; claim results for "these frames from these three matches" only. Grid v2 must say whether this satisfies "resample by clip, not by box". Also, e1's own spread is not the spread of a challenger-minus-e1 difference, so a PASS also needs the paired frame bootstrap (same draws for both) to put the 95% interval of the primary gain above 0. Fix that condition with the limits.

**Primary measure:** one per loop version, fixed with grid v2 before round 1 (PROPOSED: player AP50). It is never chosen per round.

| id | measure (challenger minus e1) | better | role | limit (all derived above) |
|---|---|---|---|---|
| A | primary measure, pooled | up | gain gate | delta >= G and paired interval above 0 |
| N | primary measure, pooled | up | no-harm | delta >= -H |
| R1 | player recall @0.25, pooled | up | guard | delta >= -H |
| R2 | player precision @0.25, pooled | up | guard | delta >= -H |
| F1 | referee recall @0.25, pooled | up | guard | delta >= -H |
| F2 | referee precision @0.25, pooled | up | guard | delta >= -H; if e1 has no referee detections, NOT MEASURABLE |
| M | player recall, player precision, and primary: each match | up | no-regression guard | each delta >= -H_m |
| S | seconds per frame, challenger / e1 | down | guard | ratio <= max(1.10, 1 + 3v) PROPOSED; v = relative spread of at least 3 repeat e1 runs |
| - | player AP50 (if not primary) | up | report | |
| - | ball AP50, ball counts | up | report | not a gate at current n |
| - | referee per match, confusion, box height bands, duplicates, IoU 0.4, zero-detection list | - | report | |

**Minimum n (PROPOSED):** recall or AP50 needs at least 50 truth boxes pooled and 20 per match; precision needs the same truth minimum. Below it, print counts and "not measurable". Do not lower a minimum after seeing counts. If filtering takes open referees below 50, F1 and F2 make the verdict NOT MEASURABLE; the fix is more labelled frames or a grid version, fixed before challengers, that makes referee report-only.

**Headroom:** if e1 + G > 100 on the primary, PASS is impossible; report it and judge at best NO HARM. Check this when grid v2 is written.

**Speed:** this CPU, timed alone (no other heavy job), same session, e1 and challenger runs alternated, same frames and settings, model load and warm-up excluded, median seconds per frame, also split by frame resolution. The 0.12 s/frame at 960 px in the project notes is not a limit and not the e1 setting.

**Preliminary scorer.** It is unfiltered, so correct detections of off-pitch people count as false alarms and off-pitch truth rules may differ from detections. Output must say `preliminary: true`, verdict NOT MEASURABLE. It may show deltas but no gate passes or fails. Do not take final noise or limits from it. Do not score challengers with it: grid v2 limits must come first.

**Early look (2026-11-27, owner-approved handling).** e3, the pilot and stock YOLOv8n were scored (preliminary, unfiltered, open split only) before any limit existed, against the rule below and in the grid. The formulas and proposed minimums in this section were written before those scores and are kept unchanged. Grid v2 feeds them only filtered e1 results and records this early look. See the dated note in `docs/SCORING_GRID.md`.

## 3. Verdicts and actions

Apply in order; the first rule that matches ends the decision. Record every triggered reason.

1. Any D check fails: **FAIL** (`disqualified`).
2. Preliminary run, any I check fails, on-pitch filter not applied identically to truth and detections, missing detection files, or a scorer error: **NOT MEASURABLE** (`invalid_run`).
3. Challenger has zero detections of player or referee in any match where that class has truth boxes: **FAIL** (`zero_detections`), even below minimum n. Zero ball detections are reported only.
4. Any of A, N, R1, R2, F1, F2 lacks minimum n or a defined e1 value: **NOT MEASURABLE**. For M, skip only the match/measure below n and list it; if all of M is skipped, NOT MEASURABLE.
5. Any measurable N, R1, R2, F1, F2 or M fails, including an undefined challenger value where e1's is defined: **FAIL** (`regression`).
6. S has no valid timing: **NOT MEASURABLE**. S measured and over limit: **FAIL** (`too_slow`).
7. A passes and headroom exists: **PASS**.
8. Otherwise: **NO HARM**.

Compare unrounded values with the rounded limits; equality passes a ">=" or "<=" gate.

| verdict on open | action |
|---|---|
| PASS | keep as sealed candidate. This is not a promotion |
| NO HARM | does not replace e1 on accuracy; owner may retain it for a named reason such as speed |
| FAIL | discard as a candidate; keep the record and hashes |
| NOT MEASURABLE | hold; fix the cause and rescore the same weights. Changed weights or settings = new challenger |

**Promote** only if all hold: open PASS; one sealed confirmation passes; evaluation on the owner's footage is reported with zero-detection results; the owner approves the default change.

**Sealed confirmation (PROPOSED):** run steps 1-3, then require pooled primary delta > 0, R1 and R2 delta >= -H_sealed (H formula on sealed player counts, fixed with grid v2 from counts only: use open s scaled by sqrt(open frames / sealed frames)), and valid speed within S. Referee, ball and per-match values are reported only. Result is `confirmed`, `not_confirmed` or NOT MEASURABLE. It is a weak direction check on 15 frames, not a second full PASS; if the primary is referee-based it cannot be confirmed here.

**Loop stop** (proposed reading of the grid's "3 rounds or one full round without a PASS"): at most 3 rounds per loop version, and stop at the first completed round that is not PASS. Completed = scored to PASS, NO HARM or FAIL; a disqualification counts. A crashed or invalid run stays in the same round. Also stop after 2 invalid attempts in one round (PROPOSED), or if an owner approval is refused. Renaming the loop or version does not reset the count on the same open frames.

## 4. Overfitting protection

- Once an open result guides a choice, the open split is **development data** (grid rule 5). An open PASS means "candidate", not proof on unseen data.
- One challenger per round, one main change, declared before training. One model file chosen by a rule fixed in advance (no picking checkpoints or confidence by test score). No threshold or image-size sweeps on test frames.
- Every scoring call is appended to a log, including invalid and repeated ones. Report the cumulative number of challengers seen by the open split.
- Do not add training frames near open or sealed failures, and do not copy test labels into training. Looking at open error images is allowed only if logged; sealed images and results are not looked at.
- Sealed is used **once**, for one candidate, with e1 in the same session: the PASS with the largest primary delta (tie: earlier round). No runner-up if it is not confirmed.
- After use, all those sealed frames are marked **used** and become development data for later work, whatever the outcome. The next confirmation needs new sealed frames (new seed, preferably a new match, labelled without suggestions), fixed before the next loop. An invalid sealed run may be repeated only with identical hashes and only if no score was shown.
- Today the split is a convention: sealed truth sits in a readable file next to open truth. The harness must default to refusing it. Edit logs and suggestion files can also expose sealed content; keep sealed entries out of anything reviewed during a loop.

## 5. Harness interface sketch (logical fields, not code names)

**Round config** (written and hashed before training): rubric and grid version; loop id, round, attempt; hypothesis and the one change; parent dataset and weights hashes; baseline id and weights hash; training dataset manifest and zip sha256; starting weights; training script hash, image size, epochs, batch, patience, seed, deterministic flag, library versions; checkpoint rule; inference settings (P5); test set ids and manifest and ground-truth hashes; split; filter version, margin, edge-box rule, calibration hashes; limits file hash; primary measure; bootstrap seed and draws; approval references.

**Result record** (append-only, one per scoring call): ids and time; code commit; all input hashes; preliminary flag; each check P1-P12 with evidence; per match and pooled truth, detections, hits, false alarms, misses and metrics for both models; neutral substitute and filtered counts for truth and detections; s, s_m, limits, deltas, paired interval, leave-one-match-out totals; gate status (pass / fail / not measurable / report); raw timings; zero-detection list; verdict, decision step, all reasons; action; cumulative open-scoring count; sealed-use record.

**Leaderboard row** (`experiments/leaderboard.md`, separate detector section): date; loop/round/attempt; challenger and baseline; change; split; preliminary; weights sha256 (short); primary e1 -> challenger (delta); player R/P; referee R/P; ball AP50 (n); worst per-match delta and its match; seconds per frame and ratio; zero detections; verdict and reason; action. Full detail stays in the result record.

| step | who |
|---|---|
| build dataset and zip, leakage and duplicate screens, hashes | automatic; duplicate flags need a person |
| confirm own-footage boxing; approve each upload (and its retry) | **owner** |
| Kaggle run and weight download | after approval; manual or automatic |
| freeze, infer, score, time, verdict, result record, leaderboard draft | automatic (timing needs an idle machine) |
| start next round within stop rules | automatic to prepare; upload still needs the owner |
| open sealed; accept NO HARM for another reason; change default; change limits; commit | **owner** |

One training seed per round does not measure training-to-training noise (training is also set non-deterministic in `scripts/train_gpu.py`). A PASS applies to those weights, not to the recipe.

## 6. Open decisions for the owner

| decision | recommendation |
|---|---|
| Substitutes (DECIDED 2026-11-27: neutral) | Neutral for this detector rubric. This differs from the team scorers, which count them as `other`; record it in grid v2. Decide how an on-pitch filter treats substitutes at the touchline |
| Primary measure | Player AP50, with fixed-confidence guards. If e1 leaves less than G headroom, reconsider before any challenger; a referee primary needs many more referee boxes |
| Label bias | Before grid v2, have the owner box a few new frames per match with no suggestions to measure disagreement. Changing test truth needs new versioned files before e1 is measured; any new sealed frames should be labelled this way |
| Freeze and blind-label rules | Add the detector-specific freeze rule (section 1) and record that these sets used visible e1 suggestions, contrary to grid rule 2. Owner accepts it as a stated limitation or relabels |
| Filter edge rules | Choose margin and image-edge rule without looking at challenger results. Same rule for truth and detections; keep image-edge people when feet can be placed reliably, otherwise make truth and its matched detection neutral, and report counts |
| In-goal depths | Measure or obtain them per ground; do not assume values |
| Speed limit | Use the measured-spread rule; if a slower, more accurate model is acceptable, state the largest ratio now |
| Image size or NMS change as a round | Not allowed in loop v0: settings stay equal. Treat it as a separate system comparison |
| Promotion with weak sealed set | Allow `confirmed` as a direction check only; prefer adding a fourth match, with 50+ sealed referees, before the first promotion |
| Loop stop wording | Adopt section 3's reading |
| Match footage on Kaggle | Approve per upload; confirm the owner has the right to upload it; keep the dataset private |
| Ball | Report only. Label more ball-visible test frames, chosen without any model's output, before reconsidering |

## 7. Roadmap to grid v2 and enforcement

1. Check today's ground truth, then version it and record hashes (in git status the first set's truth and label drafts are untracked; Old Glory's truth is tracked). Check no size or privacy problem before committing.
2. Resolve label-bias, substitute, freeze and edge-rule decisions. If truth changes, make new versions now.
3. Calibrate all 50 frames; obtain in-goal depths; add Old Glory anchors (excluded from training like test frames); build the on-pitch filter. Verify calibration without using model scores, as graded in `docs/PROTOTYPE_RUBRIC.md` sections 3.2 and 3.4. A frame without a usable calibration is not silently left unfiltered: the run is NOT MEASURABLE.
4. Finish and test the scorer and timing tool against hand-worked cases, including substitutes, zero detections, undefined precision and sealed refusal.
5. Build training manifests, ledger, leakage and duplicate screens, and calibrate their cut-offs. Check e1's own training data too and report the result.
6. Measure **e1 only** on the filtered open split; time it alone at least 3 times. Preliminary unfiltered e1 numbers are diagnostics.
7. Compute noise and limits; check minimum n and headroom. Owner approves **grid v2**; hash the limits file. Only then score any challenger.
8. Add to grid v2 a detector replacement rule. The grid's "at least two test clips with at least 1,000 player observations" cannot be met by these sets (275 sealed player boxes); until the grid says whether it applies to detectors, no detector default can change.
9. Dry-run verdict steps 1-8 on made-up records, then start round 1.
