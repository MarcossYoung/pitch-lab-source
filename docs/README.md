# Documentation index

| Read | Purpose |
| --- | --- |
| [Modular player-positioning architecture](MODULAR_PLAYER_POSITIONING_ARCHITECTURE.md) | Current architectural decision: specialist components, interfaces, uncertainty and deterministic integration |
| [Fixed-position camera calibration](FIXED_POSITION_CAMERA_CALIBRATION.md) | Implemented opt-in camera contract, shared projection, setup/PTZ fitting and initial development comparison |
| [End-to-end positioning benchmark](END_TO_END_POSITIONING_BENCHMARK_PLAN.md) | Next implementation: manual-reference and automatic 2D player maps, error isolation and metrics in metres |
| [Player review: start here](PLAYER_POSITIONING_REVIEW.md) | Frozen 38-frame development selection, six-frame first pass, offline annotation page and validated manual-label import |
| [Collection and review workflow](PITCH_TRAINING_COLLECTION_38.md) | Reviewed 37-frame dataset, completed learning curve and four-frame diagnostic; ongoing label workflow |
| [Detector training](PITCH_DETECTOR_TRAINING.md) | Export, train, predict, evaluate, and understand the baseline's limitations |
| [Propagation implementation sequence](PITCH_LANDMARK_PROPAGATION_IMPLEMENTATION_SEQUENCE.md) | Phases 0-7, tracking checks, recovery, and the transition toward learned detection |
| [Full-image transfer validation](FULL_IMAGE_TRANSFER_VALIDATION_PLAN.md) | Reference-transfer experiments and why geometric agreement alone is insufficient |
| [Next priorities](NEXT_PRIORITIES_PLAN.md) | Earlier project-wide roadmap; use the architecture and positioning benchmark above for immediate priorities |
| [Rugby element detection](rugby-element-detection.md) | Future player/event detection work and additional footage |

Historical experiment output paths in these documents may now point into the
[recoverable cleanup archive](../archive/README.md). Code, configs, small benchmark
reports, loop logs, the current dashboard, and the baseline detector run remain live.

As of 2026-10-08, higher-resolution landmark prediction and coordinate refinement
are deferred while the existing components are assessed for player positioning.
As of 2026-10-09 the camera contract and held-out-landmark comparison are implemented
opt-in. Player integration and its end-to-end benchmark remain planned, pending
reviewed player observations. Neither status implies model-quality approval.

As of 2026-10-16 the source/frame selection and offline player-review workflow are
implemented. Human labels and reference-calibration validation remain pending;
the positioning scorer and minimap had not yet been implemented at that checkpoint.

As of 2026-11-03 the six-frame provisional R0 minimap is implemented: see the
[map guide](PLAYER_POSITIONING_REVIEW.md#provisional-r0-player-map). R1/A0/A1 scoring,
reference approval and continuous trajectories remain unimplemented or pending.

The same-day [R1 comparison](PLAYER_POSITIONING_REVIEW.md#r1-detection-comparison)
adds automatic person boxes and ground-point estimates to the six-frame map.
Its positional summaries are provisional; association review, A0/A1 and automatic
team/identity evaluation are still pending.
