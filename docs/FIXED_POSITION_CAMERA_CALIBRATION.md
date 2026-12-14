# Fixed-position camera calibration

Decision and first development run: 2026-10-09. Status: **opt-in implementation,
not production-quality approval**. Existing calibration commands and gates remain
unchanged. No detector was retrained and no camera fit was written into manual truth.

## Contract and assumptions

Calibration's new output is a camera model, with a derived ground-plane homography.
`camera_model.py` supplies the version-1 contract and shared `pitch_to_image` /
`image_to_pitch` functions. These functions consume/return **raw native pixels**;
they apply/remove lens distortion internally. Consumers must not apply the derived
homography directly to raw pixels.

| Mode | Behavior |
| --- | --- |
| `fixed_position` | V1: one physical camera session, shared position and lens parameters; pan, tilt and focal length estimated per frame |
| `legacy_homography` | Explicit adapter for existing raw-pixel homographies; no invented camera position or lens calibration |
| `free_camera` | Reserved contract mode for later moving-camera work; currently rejected |

A session records source/video and pitch-model IDs, native image dimensions, camera
position in metres, shared roll, lens parameters, setup frames/click count, diagnostics
and provenance. A frame adds source index/time, pan, tilt, focal length, intrinsics,
derived homography and evidence provenance. Results are `estimated`; numerical
convergence does not promote them to `accepted`.

Current fitting policy:

- Jointly fit camera XYZ, roll, one radial coefficient `k1`, and each setup frame's
  pan/tilt/focal length. Freeze the shared parameters for subsequent frames.
- Assume square pixels, zero skew and principal point at the image centre. Those
  values are **assumptions**, not independently solved lens measurements.
- Share `k1` across zoom in v1, explicitly labelled `constant_assumption_v1`.
  Real zoom-dependent distortion/centre changes may require a lens profile later.
- Assume fixed optical centre, stable mount/roll, no digital crop/stabilization,
  and a planar pitch with the supplied metric dimensions. Moving the camera, a
  source cut to another camera or changed image processing requires a new session.
- Preserve established field A/B axes. `world_z_direction` states whether positive
  z points up or down; physical height is positive above the plane. The Miami data
  resolves to `down` (negative camera z), not a reversal of field A/B identities.
- Goal-post **bases** can supply ground-plane evidence; post tops cannot.

Angles are radians, pan is from +x toward +y, tilt is positive downward, and camera
axes are right/down/forward. The undistorted plane mapping is
`H = K [r1 r2 -R C]`. Raw pixels additionally include radial distortion.
`derived_homography.image_space` is always `undistorted_native_pixels` for a
physical model. Behind-camera points, near-horizon projections, distortion folds,
nonfinite/singular transforms and failed inverse round trips are rejected.

The setup solver checks convergence, Jacobian rank and parameter bounds. These are
numerical safeguards, **not metre-error quality gates or uncertainty estimates**.
Well-spread setup clicks across views and zoom levels are still necessary.

## Setup-assisted development command

Install the optional fitting dependency once (the projection API itself does not
require SciPy):

```bash
./.venv/Scripts/python.exe -m pip install -e ".[camera-calibration]"
```

Run the comparison with a fresh output directory:

```bash
./.venv/Scripts/python.exe -B -m videoanalyst.camera_benchmark \
  --config benchmark/configs/fixed-position-camera.development.json \
  --output-dir output/camera_calibration/my-fresh-development-run
```

In PowerShell, put the command on one line instead of using Bash `\` continuation.
The runner refuses an existing output directory and produces `session.json`,
`predictions.json` and `report.json`. It checks source/frame identity, clean-image
hashes and dimensions, corpus validity, and split separation. Reports retain input,
image and implementation hashes. OpenCV uses one thread; numerical results may
still vary with library/platform versions.

Exit codes: `0` completed, `2` invalid input or setup not identifiable, `4` runtime
failure. There are no newly approved quality gates, so success explicitly reports
`completed_not_quality_approved`, not a deployment pass.

### Frozen initial protocol

- Setup: 9s, 562s, 2390s (source frames 270, 16860, 71700).
- Score: 559s, 562.5s, 567.3s, 568s, 574s, 4545s.
- All nine are existing detector **training/development** frames. Detector validation
  and reserved test frames are not used. Setup/scored overlap is an error.
- Only explicitly manually clicked, usable, reviewed-unobstructed observations enter
  either role. Scored target clicks never enter automatic target fitting.
- Both modes receive the same setup-to-target feature-transferred correspondences.
  The legacy baseline fits eight homography parameters; fixed-position fits only
  pan, tilt and focal length. Candidate selection never consults target truth.
- This is an **offline** setup-assisted experiment: a setup frame can be later than
  a target. It does not demonstrate causal online tracking or pixels-only autonomy.
- Setup N, click count, interventions, coverage and errors are reported together.
  Setup duration is null because historical click time was not recorded. N=0 remains
  the autonomy goal, not an implemented mode of this fitter.

The shared feature-transfer stage still uses an image homography. This comparison
does not replace it with a distortion-aware matcher or validate landmark identities.
Nearby setup/target frames and prior development exposure prevent generalization claims.

## First result and its limits

The run used three setup frames / 58 eligible setup clicks and six scored frames /
92 eligible landmarks. Error is the distance in metres between a target clicked
pixel projected onto the pitch and that landmark's recorded pitch coordinate.
These are **landmark-position errors, not player-position errors**.

| Evaluated cohort | Legacy median / P95 | Fixed-position median / P95 |
| --- | --- | --- |
| Same 75 jointly projectable landmarks | 0.651m / 1.584m | 0.587m / 1.441m |
| Each method's projectable landmarks | 0.651m / 1.584m (75/92) | 0.591m / 3.519m (92/92) |

Coverage here means mathematically projectable, **not accepted for production**.
At 574s, transferred evidence was five points, four sharing the 10m B line; the
legacy fit was singular. The physical prior produced a mapping but extrapolated
poorly near goal line B: worst landmark disagreement was approximately 7.95m.
Thus the shared-cohort improvement does not establish that the full model is safe.
The shared setup fit itself had 11.84px RMS; that is an internal fit diagnostic,
not held-out accuracy.

The final-code verification run is under
[`output/camera_calibration/fixed-position-development-20261009-validated/`](../output/camera_calibration/fixed-position-development-20261009-validated/).
The initial `fixed-position-development-20261009` run is retained separately; the
verification rerun reproduced the same metrics to the precision shown above.
Subsequent runs retain separate directories; never overwrite the baseline to hide
changes. Keep the observed edge failure in review when designing validity gates.

## Integration and next work

The review dashboard now uses the same projection API when a frame has an explicit
`camera_calibration` record, including lens distortion in its >50px click advisory.
Old stored homographies use the explicit legacy adapter. Invalid physical models do
not silently fall back to an old homography. Existing corpora remain legacy inputs;
the experimental fitted models are not automatically promoted into them.

Next, collect reviewed player ground-image points, visibility and identity matches
for the [small positioning benchmark](END_TO_END_POSITIONING_BENCHMARK_PLAN.md).
No such reviewed player labels currently exist, so the R0/R1/A0/A1 player comparison,
synchronized minimap and temporal positioning evaluation remain unimplemented.
Use this camera API there, freeze setup/scored roles first, and compare both modes
on identical cached player observations.

Before production adoption, review the recovered 574s view, define spatial-support
and uncertainty/rejection policies, validate zoom/lens assumptions and shared
position on further views, then establish operational metre-error and coverage gates.
Do not lower gates or score setup frames to make the current experiment pass.
