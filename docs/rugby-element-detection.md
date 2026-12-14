# Rugby element detection: custom model plan

## Context

The pipeline currently detects only one class: `person`, via stock COCO-pretrained
`yolov8n.pt` (`src/videoanalyst/detection.py`, `PERSON_CLASS_ID = 0`). Team assignment
(`teams.py`) then splits `person` boxes into `team_a`/`team_b`/`referee_or_outlier` via
jersey-color clustering, with a fragile HSV near-black heuristic standing in for a real
referee class. There is no ball detection and no game-phase detection (ruck, scrum, maul,
lineout) at all — phase detection is part of the project's original stated goal but has
never been built.

## Option considered and passed on: `augustomklee/rugby-element-detection`

A small public repo offering a YOLOv5s model fine-tuned on 2,100+ rugby images across 7
classes: player, referee, ball, ruck, scrum, maul, line out.

- Strong classes: scrum (94% mAP), player/referee (~90%), ruck (86%).
- Weak classes: line out (56.8% mAP), maul (12.5% mAP — not usable as-is).
- Repo is tiny and early-stage: 6 commits, 4 stars, 0 forks, **no LICENSE file**
  (all-rights-reserved by default — can't legally vendor the weights/code without asking
  the author).
- Trained on a different dataset/camera style than our Houston/Miami wide-broadcast
  footage — same domain-shift risk that already forced dropping the Hindu/Cuba clip for
  calibration work.

**Decision:** don't adopt their weights directly. Train our own YOLOv8 model via Roboflow
instead — it removes the license blocker, keeps the architecture consistent with the
existing YOLOv8 pipeline (no reconciling a different YOLO version), and — most
importantly — matches our own footage instead of theirs.

## Plan: custom YOLOv8 model via Roboflow

### Classes

`player`, `referee`, `ball`, `ruck`, `scrum`, `lineout`.

`maul` is deliberately excluded from v1 — even the reference repo's larger dataset
couldn't get it above 12.5% mAP, and mauls look visually similar to rucks from a
broadcast angle. Fold maul-like pileups into `ruck` for now; split it out later once
enough clean, distinct examples exist to disambiguate.

### Dataset sizing

The bottleneck is instance count per class, not raw frame count — these classes are not
equally common in match footage:

| Class | Target instances | Why |
|---|---|---|
| player | 3,000–5,000 | Free — 20+ per frame, comes with any frame annotated |
| referee | 300–500 | At most 1 per frame, not always in view |
| ball | 800–1,200 | Small object; needs frames deliberately chosen for visibility |
| ruck / scrum / lineout | 300–500 each | The real bottleneck — rare relative to open play |

Rough total: **800–1,200 annotated frames**, phase-balanced rather than time-uniform.
Uniform 5fps sampling (as `ingest.py` does today) would yield mostly open-play frames and
almost no scrums — frame selection needs to specifically hunt for ruck/scrum/lineout
moments across the existing Houston/Miami footage (both calibrated segments plus the rest
of the ~2h3m match) and the OldGlory vs Miami Sharks footage. This sourcing step is
inherently manual.

### Annotation workflow (Roboflow)

1. Upload extracted candidate frames to a Roboflow project.
2. Use model-assisted labeling to pre-populate boxes instead of annotating blind.
   Round 1 can use the existing `yolov8n.pt` COCO person detections to pre-fill
   `player`/`referee` boxes (still need hand-correction of which is which, plus
   ball/ruck/scrum/lineout labeled from scratch).
3. Export as YOLOv8 format.
4. Active-learning loop: train v1 → run it over a fresh batch → hand-correct its mistakes
   instead of labeling blind → retrain. Two to three rounds typical before precision
   stabilizes.

### Training

Train on Roboflow's hosted training or a rented GPU session, not the local box —
`detection.py` already defaults to `device="cpu"` with no GPU path wired up (flagged in
the earlier infra roadmap artifact). Fine-tuning YOLOv8 on CPU over 1,000+ frames would be
impractically slow. This is a concrete trigger to revisit that GPU-access decision.

### Integration points

- **`detection.py`** (`PERSON_CLASS_ID`, `DEFAULT_MODEL = "yolov8n.pt"`): point
  `DEFAULT_MODEL` at the new local weights; generalize the `classes=[PERSON_CLASS_ID]`
  filtering (in the detector call and in `detections_from_result`) to a configurable
  class-id list. The `Detection` dataclass already carries `class_id`/`class_name`, so no
  shape change is needed downstream — it just starts seeing `"referee"`, `"ball"`,
  `"ruck"`, etc. instead of only `"person"`.
- **`tracking.py`** (`PlayerTracker`, same `classes=[PERSON_CLASS_ID]` pattern): extend to
  track `player` + `referee` as persistent IDs, and likely `ball` too. `ruck`/`scrum`/
  `lineout` are formations, not persistent entities with identity — routing them through
  track-ID machinery built for players is the wrong fit. Better as a new, small
  events-style module that collapses per-frame formation detections into phase intervals
  (start/end timestamps) — this is the project's original "detect game phases" goal, not
  scope creep.
- **`teams.py`**: unaffected for the team_a/team_b color split on `player` boxes. The
  `achromatic_value_threshold` referee heuristic becomes redundant once the model
  natively flags `referee` — keep both running in parallel initially and only retire the
  heuristic after confirming the model's referee precision on real footage.

### Validation gate

Before wiring any of this into the pipeline: visually spot-check real Houston/Miami
sample frames against the trained model's output, not just Roboflow's own held-out
metrics — same rule this project has followed at every other checkpoint. The reference
repo's domain already proved not to transfer reliably to our footage; no reason to assume
a freshly-trained model transfers perfectly either without checking.

### Next step

Frame-extraction tooling to pull phase-diverse candidate frames from existing footage into
a Roboflow-ready folder, so there's something concrete to start labeling against. The
annotation pass itself (boxing 800–1,200 frames, especially hunting down scrums/lineouts)
is manual work for a human, not something that can be scripted.
