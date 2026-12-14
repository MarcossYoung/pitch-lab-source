# Pitch detector training baseline

Current priority (2026-10-08): assess existing components with the
[end-to-end player-positioning benchmark](END_TO_END_POSITIONING_BENCHMARK_PLAN.md)
under the [modular architecture](MODULAR_PLAYER_POSITIONING_ARCHITECTURE.md).
Further detector-resolution/refinement experiments are deferred, not discarded.
This document describes the existing training pipeline and historical baseline.

The next stage is the [38-frame collection and interactive learning-curve workflow](PITCH_TRAINING_COLLECTION_38.md).
It incorporates the CUBA-Hindu candidates using the requested lowest-RMS policy;
the 22-frame run below remains historical baseline evidence.

## Scope and current result (2026-09-24)

This is the first supervised **named-keypoint** training pipeline. It consumes image
pixels at inference, not a reference homography. It is not yet a line-segmentation
model, presence detector, or autonomous calibrator. The existing transfer/propagation
benchmarks and their quality gates are unchanged.

The audited export contains 62 landmark identities from the manual corpus:

| Split | Frames | Usable manual points | Obstructed, ignored |
| --- | --- | --- | --- |
| Training | 16 | 205 | 29 |
| Validation | 3 | 22 | 2 |
| Reserved test | 3 | 39 | 2 |

Validation is the complete 819/834/849s block. Test is 2050/2127/2142s. The other
frames train the model. Different splits must be at least 120 seconds apart; the
562/562.5 and 567.3/568 near-duplicates remain together. These are single-match
development holdouts previously inspected during algorithm development, not a fresh
final generalization test. A separate match/video is still needed.

There are 55 identities with usable training examples. Five identities present in
the test labels have no usable training support: `goal_post_a`, `goal_post_b`,
`dead_ball_line_a_x_touchline_a`, `goal_line_b_x_five_m_touch_a`, and
`goal_line_b_x_fifteen_m_touch_a`. They remain reported as missing support; test
examples are not moved into training to hide the gap. Two further corpus identities
have no usable supervision in any split. The manifest records per-class support.

### Five-epoch CPU smoke baseline

The small network is initialized from scratch, uses 384x216 RGB input, and predicts
one spatial heatmap per identity. This intentionally inexpensive run verifies the
training and evaluation path; it is not an architecture-quality conclusion.

| Validation measurement | Median error | P95 error | Within 12px |
| --- | --- | --- | --- |
| Untrained model | 794.75px | 1725.82px | 0/22 |
| Best trained checkpoint (epoch 3) | 468.51px | 1287.54px | 0/22 |
| Training-only mean location per identity | 364.80px | 957.86px | 1/22 |

Training loss decreased from 9.8263 to 8.2390. The detector still loses to the simple
location baseline and is **not quality-approved**. The test split was not loaded by
training or checkpoint selection. These metrics use 22 validation points and cannot
be compared directly to the 266-point transfer benchmark.

A second five-epoch run with the same seed produced identical epoch metrics and
identical best-checkpoint tensors on this CPU environment. Full suite: 154 tests,
150 passed and 4 skipped. Training completed successfully; accuracy remains failed.

## Data policy

- Only the manual corpus under `benchmark/anchors/` is accepted. The exporter does
  not read `benchmark/annotations/`, prediction JSONs, or stored homographies.
- Every included record must declare `manually_clicked: true`. Only usable,
  in-image points with `player_obstructed: false` receive supervision.
- Missing, obstructed, or unreviewed classes have **zero loss**, not negative labels.
  Supervised classes use a normalized Gaussian spatial target and spatial cross
  entropy. This teaches location conditional on presence, not whether the identity
  is present. Unseen classes are not emitted by inference.
- Raw-frame manifest, source-video identity, image dimensions, timestamps, SHA-256
  hashes, class ordering, and split membership are checked. Generated manifests and
  checkpoints retain data provenance. Evaluation rejects a mismatched manifest.
- Training reads only train and validation split files. Test evaluation is a separate,
  explicitly requested command. Checkpoint selection uses validation median error.
- Generated data and run artifacts live under `output/pitch_detector/`. Existing run
  directories cannot be overwritten. Re-exporting the generated split JSONs does not
  overwrite `line-review-tasks.json`, which might contain human work.

## Commands (Git Bash)

PyTorch is declared in the `training` optional dependency group. The existing
environment already has CPU PyTorch; no packages or pretrained weights were downloaded.

Export from the already available clean frames:

```bash
./.venv/Scripts/python.exe -m videoanalyst.pitch_detector export \
  --config benchmark/configs/pitch-detector-training.json
```

Run a new training experiment; choose a fresh output directory each time:

```bash
./.venv/Scripts/python.exe -m videoanalyst.pitch_detector train \
  --manifest output/pitch_detector/dataset-v1/manifest.json \
  --output-dir output/pitch_detector/runs/my-next-run \
  --epochs 5 --seed 42
```

Each epoch logs train loss and validation localization errors. Outputs include
`run.json`, `history.json`, `best.pt`, `validation.predictions.json`, and `report.json`.
The model is CPU-only in this baseline. Seeds and deterministic algorithms are set;
reproducibility is scoped to the same software/hardware environment, following
[PyTorch's reproducibility guidance](https://docs.pytorch.org/docs/stable/notes/randomness.html).

Predict on any frame without a manual reference:

```bash
./.venv/Scripts/python.exe -m videoanalyst.pitch_detector predict \
  --checkpoint output/pitch_detector/runs/baseline-20260924/best.pt \
  --image path/to/frame.png \
  --output-dir output/pitch_detector/predictions/new-frame
```

This writes `candidates.json` and an explicitly unvalidated overlay. A spatial softmax
always has a peak, even for an absent landmark: `peak_mass_not_presence_confidence`
must never be used as calibrated visibility confidence. Outputs are named `candidates`,
not accepted intersections, and are not passed into the propagation/anchor pipeline.

Evaluate a checkpoint separately:

```bash
./.venv/Scripts/python.exe -m videoanalyst.pitch_detector evaluate \
  --checkpoint output/pitch_detector/runs/baseline-20260924/best.pt \
  --manifest output/pitch_detector/dataset-v1/manifest.json \
  --split validation \
  --output-file output/pitch_detector/validation-check.json
```

Use `--split test` only after freezing the experiment. Repeated tuning against test
turns it into development data. CLI exit 0 means the requested operation completed,
not that model quality passed; invalid inputs use 2 and runtime failures use 4.

## Next training work

1. Add diverse training frames and usable examples for unsupported identities,
   while keeping the current holdout blocks intact. Collect another video/match
   for external evaluation. No fixed sample count is guaranteed to be sufficient.
2. Review visible line polylines and presence/absence/occlusion labels. The export
   includes `line-review-tasks.json` for training frames only, with empty polylines
   and pending status. This is a task scaffold, not a GUI, pseudo-ground-truth,
   reviewed annotation set, or implemented line-segmentation trainer.
3. Compare a pretrained feature backbone and richer training with the same splits
   and location baseline. Keep geometric augmentation labels consistent. The current
   small from-scratch model and upsampled heatmaps are only a smoke baseline.
4. Add visibility/presence prediction and evaluate false positives on absent and
   obstructed landmarks; sparse positive labels alone cannot establish that metric.
5. Feed reliable image-based proposals into multiple rugby-grid hypotheses, geometric
   verification, and temporal confirmation. Only then consider automatic anchors.

Training tests cover masked gradients, temporal leakage, source/image integrity,
coordinate scaling, checkpoint inference, ignored/unseen classes, synthetic learning,
and the absence of test-label reads during training.
