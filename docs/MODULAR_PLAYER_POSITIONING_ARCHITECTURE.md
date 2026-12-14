# Modular player-positioning architecture

Decision date: 2026-10-08; camera contract updated 2026-10-09. Status: specialist
boundaries agreed; camera contract implemented opt-in. Player integration remains planned.

## Objective and decision

The product goal is to locate players on a metric 2D rugby pitch over time, retain
their track identities and teams, and later recognize patterns of play and events.
Pitch landmarks are evidence for the image-to-pitch mapping, not the final product.

Use separate specialist components with explicit inputs, outputs, versions, datasets
and evaluations. A component may be a trained model, geometric function, classifier
or tracking algorithm. Initially, a deterministic integration layer synchronizes
their outputs and produces player pitch coordinates. It is not another trained model.
Keep these boundaries in the current repository; separate services or repositories
are not required. Existing wrappers can be adapted without an immediate rewrite.

The next deliverable is the [small end-to-end positioning benchmark](END_TO_END_POSITIONING_BENCHMARK_PLAN.md).
Keep the existing pitch detector and calibration approaches as baselines. Defer
higher-resolution prediction and coordinate-refinement experiments until downstream
positioning errors establish their priority. This does not approve current accuracy.

## Responsibilities and current code

| Component | Owns | Current starting point / remaining work |
| --- | --- | --- |
| Video ingestion | Source identity, native frame/time mapping, image dimensions | `ingest.py`; normalize existing sampled-frame conventions through adapters |
| Pitch perception | Image-space field observations and landmark identities | `pitch_detector.py`, `pitch_lines.py`; learned predictions remain unvalidated proposals |
| Pitch calibration | Camera model, distortion-aware projections, geometric checks, validity and temporal provenance | New opt-in `camera_model.py`, `camera_calibration.py`; existing homography workflows remain explicit legacy baselines, not approved autonomous calibration |
| Player detection | Image-space person boxes and detection scores | `detection.py`; a person is not automatically an on-pitch rugby player |
| Ground-position estimation | A player's estimated ground-plane image location and observability | New explicit adapter; start with a documented box-bottom-centre approximation |
| Team classification | Team/role labels, unknown state and assignment provenance | `teams.py`; existing color-based classification, not necessarily a new trained model |
| Tracking | Temporal association and track lifecycle | `tracking.py`; ByteTrack wrapper currently also invokes detection |
| Integration | Frame joins, coordinate projection, status propagation, replayable position records | Planned deterministic layer; must not silently correct model outputs using benchmark truth |
| Visualization | Synchronized source overlay and 2D pitch tracks | `visualize.py` is the source-overlay starting point; benchmark minimap is planned |
| Tactical analysis | Patterns, phases and events from sufficiently reliable trajectories | Future work; do not infer readiness from a successful visualization |

```text
                       pitch observations
video/frame -----------------> calibration ------------------+
     |                                                      |
     +--> player detection --> tracking --> ground position -+--> integration
                                   +------> team/role -------+        |
                                                                    v
                                                          metric player tracks
                                                                    |
                                                          2D map / later tactics
```

Logical separation does not require duplicate inference: cache the detections used
by tracking. A calibration-based person filter must expose its inputs and rejection
reasons; it must not hide missing detections or distort benchmark denominators.

## Proposed interface contracts

Every artifact carries `schema_version`, `run_id`, `video_id`, producer code/config
versions or hashes, and model checkpoint identity when applicable. Predictions and
human annotations have distinct provenance and storage. Save intermediate artifacts
so one component can be replaced without recomputing all other components.

### Frame and coordinate identity

- Use the source video's native `frame_index`, source-relative `timestamp_seconds`,
  image width/height, and source identity. Keep `sample_index` and clip-relative time
  separate; adapters must not confuse them with source indexes/timestamps.
- Map processed pixels back to native-image coordinates, including resize, crop and
  letterbox offsets. Record these transforms and the pixel-centre convention.
- Pitch coordinates are metres in the established A/B orientation: goal lines
  `x=0` and `x=100`, touchlines `y=0` and `y=70` in the current canonical definition.
  Record a pitch-model ID and dimensions; do not silently assume every new venue
  has identical surveyed dimensions. Unknown dimensions limit absolute accuracy.
- Field A/B is not team A/B or current attacking direction. Preserve one field
  coordinate system across halves; store attacking direction separately if needed.
- In-goal depths retain their calibrated/unknown status. Do not invent them or clamp
  legitimately out-of-bounds player locations onto the touchline.

### Pitch observations and calibration

Observations identify the landmark or line, native-image geometry, visibility state,
and producer. An uncalibrated heatmap peak is not a presence probability. Missing or
ambiguous identities stay unknown rather than becoming trusted correspondences.

A calibration result provides a unique `calibration_id`, pitch-model identity,
camera parameters with a derived undistorted-plane homography, target frame, evidence IDs, source times,
method, fit diagnostics and rejection reasons. Separate acceptance status from
origin: manual-reference, image-only, reference-transfer, propagated or held.
Record source age for propagated/held results and whether propagation reached the
target. Never represent an old transform as a fresh target-frame estimate.

V1 uses `fixed_position`: one setup per physical camera session solves shared position
and lens parameters; each frame fits pan/tilt/focal length. `free_camera` is reserved
for later. Per-match setup is part of v1, and setup frames are never scored frames.
Report setup N (autonomy target: zero), clicks, time and interventions alongside
coverage and errors. A fixed mount is not a fixed pixel mapping.

All new consumers use `pitch_to_image` / `image_to_pitch` from `camera_model.py`.
These handle raw pixels and distortion; the physical model's derived homography
must only operate in undistorted pixel space. Existing raw-pixel homographies have
an explicit `legacy_homography` adapter, not fabricated camera parameters.
See [camera contract and assumptions](FIXED_POSITION_CAMERA_CALIBRATION.md) for
shared-lens limitations, signed vertical axes, setup fitting and the first comparison.

Use spatially informative landmarks/lines jointly with pitch geometry; exhaustive
intersection detection is not required. Geometric consistency alone cannot prove
correct field identity. Pan, zoom and cuts require a verified mapping update, even
when the camera remains the same physical camera. Only ground-plane points enter
a planar homography: goal-post bases are eligible, post tops are not.

### Player observations, identities and teams

- Detection supplies a per-frame observation ID, bounding box and detector score.
- Tracking supplies a run/sequence-scoped `track_id`, association state and lineage.
  A track ID is not a roster identity. Current negative fallback IDs from
  `tracking.py` must be treated as unassociated observations, not persistent players.
- Ground position supplies a native-image point, method (box-bottom-centre, manually
  reviewed, pose-based, etc.), and status (observable, estimated, occluded or unavailable).
  A box bottom is an approximation, not a measured foot contact. Jumping, tackles,
  truncation and occlusion need explicit handling; null is preferable to false certainty.
- Team and role remain separate: unknown team does not imply referee, and a jersey
  cluster ID is not a known team until its mapping is established.

### Integrated positions

Each proposed position record includes:

| Fields | Meaning |
| --- | --- |
| `video_id`, `frame_index`, `timestamp_seconds`, `run_id` | Exact source observation and run |
| `observation_id`, `track_id`, `player_id` | Observation, associated trajectory, optional verified roster identity |
| `team_id`, `role`, `team_status` | Classification without forcing an unknown assignment |
| `ground_pixel`, `ground_method`, `ground_status` | Image-space ground-position estimate and its limitations |
| `pitch_x_metres`, `pitch_y_metres`, `pitch_model_id` | Projected position, or null when unavailable |
| `position_status`, `reason_codes`, `calibration_id` | Why a result is accepted, estimated, rejected or missing |
| `component_artifact_ids`, `uncertainty_metres` | Replayable provenance; uncertainty null until defensibly estimated |

Do not multiply unrelated scores into an invented confidence. Keep detector score,
calibration diagnostics, association status and ground-point uncertainty distinct.
If calibration is invalid, preserve the image-space detection/track but leave the
pitch position unavailable. If smoothing or gap filling is later added, retain raw
positions, label synthesized points and prevent smoothing across cuts or ID changes.

## Dataset and evaluation ownership

Each specialist owns a documented label schema, training/evaluation split, metrics,
and versioned outputs. Shared videos and frames are referenced once; task labels
are separate. Human calibration inputs, independent evaluation annotations and
predictions must not be conflated. Never promote generated positions to manual truth.

Maintain a shared split/lineage registry across tasks. A clip used to train any
component cannot be described as an untouched end-to-end test. Existing development
clips and detector training frames remain useful for debugging, but their exposure
must be declared. Reserve a coordinated untouched evaluation set before any claim
about whole-system generalization. Do not reassign the existing detector holdouts.

Document for each component: purpose, non-goals, input/output contract, data lineage,
training or configuration recipe, limitations, evaluation, reproducible command,
artifact versions and failure examples. Pixel landmark accuracy remains a diagnostic;
pitch-position error in metres, coverage and trajectory stability are the downstream
measures. Independence of components does not eliminate accumulated system error.

## Implementation order and boundaries

1. Freeze and document one development clip, reference observations and component versions.
2. Implement frame/coordinate adapters and replayable position contracts.
3. Render a manual-reference-calibrated 2D player baseline with raw positions.
4. Substitute fixed automatic-calibration candidates and isolate their position error.
5. Rank calibration, ground-point, detection, team and tracking failures from evidence.
6. Improve the dominant component; replay the same benchmark before expanding scope.

The camera/projection path is now implemented opt-in; production calibration and
acceptance thresholds remain unchanged. Player integration and its reviewed-data
benchmark remain planned. No dataset move, retraining, automatic-anchor promotion
or service decomposition is implied by this architecture.
