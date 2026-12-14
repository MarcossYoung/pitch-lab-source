# ONNX spike: can our two models run in the browser inside an artifact page?

Date: 2026-12-11. Context: Phase 1 of `docs/CONTRIBUTOR_TOOL_PLAN.md` (player detection and pitch suggestions inside the contributor page).

**Short answer.** Both models export cleanly to ONNX and run in onnxruntime-web (wasm, WebGPU) in a normal browser with the runtime and the
models served as the page's own files. **Whether the artifact sandbox allows WebAssembly is still unproven**: it can only be answered by
publishing `output/onnx_spike/test_page/` (no real weights in it) and reading its report. Everything below that says "browser" was measured
in headless Edge 158 on this laptop with a local static server, which does not reproduce the artifact sandbox.

## 1. What was installed

Into the project venv only: `./.venv/Scripts/python.exe -m pip install onnx onnxruntime onnxscript onnxconverter-common`
(resolved: onnx 1.23.2, onnxruntime 1.32.0, onnxscript 0.7.2, onnx-ir 1.2.0, onnxconverter-common 1.16.0, ml_dtypes 0.7.0).
`pyproject.toml` was not changed. Outside the venv: `npm pack onnxruntime-web@1.31.1` (unpacked in `output/onnx_spike/npm_pkg/`, source of
the runtime files) and `npm install playwright-core` in `output/onnx_spike/harness/` (drives the installed Edge; no browser download).

## 2. Exports (all files in `output/onnx_spike/`, which has its own `.gitignore` = `*`)

| File | Size | Notes |
|---|---|---|
| `pitch_fp32.onnx` | 45.9 MB | `PretrainedNet` from `kaggle-20261209b/run-E-both/last.pt` (epoch 600), input 1x3x544x960 RGB 0..1, output 1x62x136x240 logits. Opset 18, torch dynamo exporter. ImageNet normalisation is inside the graph. |
| `pitch_fp16.onnx` | 23.0 MB | fp16 weights/activations, float32 input/output (`onnxconverter_common`, `keep_io_types`). |
| `pitch_int8.onnx` | 12.5 MB | static QDQ, per-channel int8 weights, uint8 activations, calibrated on 27 training frames; last 6 Conv nodes (FPN laterals + head) kept float. |
| `players_1280_{fp32,fp16,int8}.onnx` | 44.9 / 22.5 / 11.9 MB | YOLOv8s `e1-v8s-1280/best.pt`, fixed input 1x3x736x1280 (Ultralytics' own 16:9 letterbox), raw head [1,7,19320], no NMS in graph, opset 17. |
| `players_960_{fp32,fp16,int8}.onnx` | 44.8 / 22.4 / 11.8 MB | same at 1x3x544x960. |

Every file is below the 32 MiB per-file artifact cap except the fp32 ones.

Reproduce: `./.venv/Scripts/python.exe scripts/export_onnx_pitch.py` and `./.venv/Scripts/python.exe scripts/export_onnx_players.py`
(both refuse to overwrite; reports land in `output/onnx_spike/pitch_report.json` and `players_report.json`).

## 3. Accuracy against PyTorch (onnxruntime CPU, 3 validation frames of `gpu-package-20261209b`)

**Pitch model** (argmax of each class heatmap, pixels at 1920 width; "clicked" = the 34 points with a human click on those frames):

| Variant | Clicked points that moved vs PyTorch | Largest move on a clicked point | Median error vs clicks |
|---|---|---|---|
| PyTorch | - | - | 6.9 px |
| fp32 | 0 / 34 | 0 px | 6.9 px |
| fp16 | 0 / 34 | 0 px | 6.9 px |
| int8 | 13 / 34 (none > 12 px) | 11.3 px | 7.2 px |

Over all 62 classes x 3 frames, fp16 flips one argmax (a class not visible in the frame, flat heatmap, so the peak jumps far: 1915 px).
That is noise on an absent point, not a regression. Check on all 6 validation frames (scratch run): fp16 identical to fp32;
int8 without the float tail moved 2-4 clicked points by > 12 px and raised median error to 8.5-10 px, which is why the head stays float.

**Player detector** (greedy one-to-one match, IoU >= 0.5, same class, conf 0.25):

| Input | Variant | PyTorch boxes matched | Mean IoU (min) | Max confidence diff | Extra boxes |
|---|---|---|---|---|---|
| 736x1280 | fp32 | 89/89 | 1.000 | 0.000 | 0 |
| 736x1280 | fp16 | 89/89 | 0.989 (0.906) | 0.109 | 0 |
| 736x1280 | int8 | 85/89 | 0.945 (0.731) | 0.466 | 11 |
| 544x960 | fp32 | 85/85 | 1.000 | 0.000 | 0 |
| 544x960 | fp16 | 85/85 | 0.991 (0.957) | 0.008 | 0 |
| 544x960 | int8 | 74/85 | 0.944 (0.711) | 0.434 | 8 |

int8 is **not** good enough for the detector (and with the box decode quantised it returned zero boxes; the script keeps the decode float).
Input size matters more than precision: PyTorch at 960 vs PyTorch at 1280 matched only 66 of 89 boxes (23 missed, 19 extra). Small, far
players are what drop out at 960.

## 4. Speed

Native onnxruntime on this laptop (Intel Core Ultra / Arc 130V, 8 cores), seconds per frame, single thread (closest to the browser):
pitch fp32 1.13, fp16 1.10, int8 0.45-0.52; players 1280 fp32 1.9, fp16 2.0, int8 0.53; players 960 fp32 0.90, fp16 0.89, int8 0.30.
(4-thread numbers in the JSON reports are noisy because other jobs shared the CPU.)

**In the browser** (headless Edge, onnxruntime-web 1.31.1, page's own runtime files, 1 thread, steady state after a warm-up run):

Two runs, seconds per frame (range across runs; the laptop was also busy with other jobs):

| Model | wasm (CPU, 1 thread) | WebGPU (Arc 130V iGPU) |
|---|---|---|
| pitch fp32 | 2.4-2.5 | 0.10-0.28 |
| pitch fp16 | 2.6-4.1 | 0.18-0.21 |
| pitch int8 | 1.3 | 0.6-0.9 (first run up to 137 s: shader compile) |
| players 960 fp32 / fp16 | 2.0-2.5 | 0.09-0.13 |
| players 960 int8 | 0.9 | 2.2-2.4 |
| players 1280 fp32 / fp16 | 3.7-4.2 | 0.08-0.20 |
| players 1280 int8 | 1.7 | 2.6-2.9 |

Session creation is 0.05-0.6 s; first run on WebGPU 0.3-8 s (shader compile).

Wasm is about 2-2.5x slower than native single-thread on the same model. fp16 gives no speed gain on wasm (it is converted back to float
for compute) but halves the download. Browser outputs match native (sum of the pitch fp32 output on a fixed input: -2280747 browser vs
-2280719 native; fp16 likewise). int8 differs a little more (0.4 %), because the wasm int8 kernels are not the x86 ones, so int8 must be
re-checked in the browser before it is trusted. WebGPU is roughly 20-30x faster than wasm for fp16/fp32, but slow for int8 (QDQ falls back).

## 5. The browser test page (`output/onnx_spike/test_page/`, safe to publish: no weights of ours)

Files: `index.html`, `app.js`, `worker.js`, `config.js` (expected values + the tiny model as base64), `tiny.onnx` (207 bytes: 3x3 conv
of ones + 0.5 on a 4x4 input), `bench.onnx` (5.8 KB: ResNet-18 + FPN layer shapes at 544x960 whose weights are made at load time by
ConstantOfShape; same compute as the pitch model, native 1.07 s vs 1.13 s), and `ort/` = onnxruntime-web 1.31.1 copies:
`ort.wasm.min.js` 54 KB, `ort-wasm-simd-threaded.mjs` 25 KB, `ort-wasm-simd-threaded.wasm` 14.8 MB, `ort.wasm.bundle.min.mjs` 77 KB,
`ort.webgl.min.js` 474 KB, `ort.webgpu.min.js` 71 KB, `ort-wasm-simd-threaded.asyncify.mjs` 53 KB, `ort-wasm-simd-threaded.asyncify.wasm`
28.7 MB (largest file, under the 32 MiB cap). Total about 45 MB. Built by `output/onnx_spike/make_test_page_models.py`.

What each row checks (PASS / FAIL / SKIP, with the exact error text):

| Row | Check |
|---|---|
| inline line, top | whether inline `<script>` runs; the verdict box stays at "waiting for scripts" if the page's own .js files are blocked |
| 1a-1e | `typeof WebAssembly`; validate (incl. SIMD, which onnxruntime-web needs); sync `new WebAssembly.Module`; `WebAssembly.instantiate` of an inline 41-byte `add` module; `instantiateStreaming`. **1c-1e are the crux**: if CSP forbids wasm compilation, the error says so ("violates the following Content Security policy directive...") and quotes the policy. |
| 2a / 2b | onnxruntime-web 1.31.1 classic script from jsdelivr; the page's own copy |
| 2c, 3a | relative fetch of the page's own 14.8 MB `.wasm` and of `tiny.onnx` (size and content type) |
| 3b, 4a | session with `wasmPaths` = own `ort/`, `numThreads = 1`, `proxy = false`; run and compare with the known answer |
| 4b | same from inline base64 bytes (separates "model fetch blocked" from "runtime blocked") |
| 5a | tiny model, 200 runs |
| 6 | CDN runtime with default paths: works only if fetch to jsdelivr is allowed (expected FAIL in the artifact) |
| 7 | ES-module bundle via `import()` with the wasm bytes handed over as `wasmBinary` (another way around path problems) |
| 8a, 8b | WebGL2 context + the WebGL backend (pure JS + shaders, **no wasm**) on the tiny model |
| 9a-9c | `navigator.gpu` adapter, own WebGPU build, WebGPU session |
| W1 | the same steps in `new Worker("worker.js")`, incl. a timed bench.onnx run |
| W2 | the same in a Worker from a `blob:` URL (text fetched from worker.js) |
| W3 | an inline `blob:` Worker that only instantiates wasm |
| 11 | bench.onnx on the main thread: seconds per run = estimate for the pitch model in this sandbox |

The verdict box sums it up (wasm yes/no, runtime yes/no, in a worker yes/no, WebGL, WebGPU, CSP violations). The report box (Copy report)
also lists every `securitypolicyviolation` event with the blocked URL and **the full CSP text** (`originalPolicy`), which answers the
"we cannot read the CSP" question as soon as anything is blocked.

Local proof (not the sandbox): served by `output/onnx_spike/harness/run.mjs` to headless Edge:
- no CSP: every row PASS; tiny model 0.08 ms/run; bench.onnx 2.5 s/run main thread, 3.0-3.4 s/run in workers; WebGPU present.
- a guessed artifact-like CSP **without** `'wasm-unsafe-eval'` (`node run.mjs ../test_page strict`): 1c-1e, 3b, 4b, 7, 9c, W*.2, W*.5 FAIL
  with "Compiling or instantiating WebAssembly module violates the following Content Security policy directive because 'unsafe-eval' is
  not an allowed source of script"; 6 FAILs because fetch to jsdelivr is blocked; **8b (WebGL) still PASSes**. So the page shows a wasm
  block clearly and names the policy.

How to read the real report: 1d PASS and 4a PASS = go (recommended path below). 1d FAIL with a CSP message = wasm is blocked; look at 8b.
2b/3a FAIL = own files are not reachable the way we assumed (check the relative URL rules). W1 FAIL but W2 PASS (or the reverse) decides how
to start the inference worker. 6 PASS would mean jsdelivr fetches are allowed, so the 14.8 MB wasm need not be shipped.

## 6. Recommended Phase-1 path if wasm works

- Runtime: onnxruntime-web 1.31.1, the page's own `ort.wasm.min.js` + `ort-wasm-simd-threaded.mjs` + `ort-wasm-simd-threaded.wasm`
  (14.8 MB), `wasmPaths` = absolute URL of the page's `ort/` folder, `numThreads = 1` (the page is not cross-origin isolated, so no
  SharedArrayBuffer and no threads), inference in a Web Worker so the page stays responsive. If `navigator.gpu` exists and the WebGPU row
  passes, use `ort.webgpu.min.js` + the asyncify wasm (28.7 MB) with fallback to wasm.
- Player detector: `players_1280_fp16.onnx` (22.5 MB, matches PyTorch box for box). 960 is 1.8x faster but loses about a quarter of
  the boxes; int8 loses boxes and confidence. Post-processing in JS: decode [1,7,19320] (cx,cy,w,h + 3 class scores), threshold, NMS
  (~40 lines), undo the letterbox (scale 1280/1920, pad 8 px top at 736).
- Pitch model (optional suggestions): `pitch_fp16.onnx` (23 MB, identical argmax) as default; `pitch_int8.onnx` (12.5 MB, 2x faster,
  median 7.2 vs 6.9 px) only after its argmax is re-checked inside the browser.
- Expected time for ~12 frames, wasm, one thread: this laptop measured 3.7-4.2 s (players 1280 fp16) + 2.6-4.1 s (pitch fp16) per
  frame, so ~1.5 min for 12 frames with both models, ~50 s detector only. A typical mid-range laptop is likely 1.5-2x slower: **about 2-3 min for
  12 frames with both models** (or ~1 min with pitch int8 and players at 960). With WebGPU: a few seconds in total plus 1-3 s of shader
  warm-up. Plus a one-time download of ~60 MB (runtime + two fp16 models).
- Before publishing: the model files are our trained weights. Publishing them in an artifact hands them to anyone with the link. That is
  an owner decision, separate from this spike.

## 7. Fallback if wasm is blocked

1. WebGL backend (`ort.webgl.min.js`, no wasm at all) passed the tiny model under the no-wasm CSP, **but none of our real models load
   in it** (tested locally): pitch fp32 fails with "data type is not float" (int64 shape tensors), the detector with "cannot resolve
   operator 'Split' with opsets: ai.onnx v17", every fp16 file with "unsupported data type: FLOAT16". The WebGL backend is deprecated
   and covers few ops. Making it work would mean graph surgery (fold shapes to constants, re-export the detector at an old opset with
   Split replaced by Slice) and fp32 files of 45 MB, which exceed the 32 MiB cap unless split into external-data chunks. Not recommended
   as a first fallback; worth one more half-day only if the owner wants in-browser detection badly.
2. TensorFlow.js with its WebGL backend (no wasm) is the other no-wasm route (Ultralytics can export `format="tfjs"`, needs the heavy
   `tensorflowjs` package). Untested here.
3. Otherwise the plan's own fallback: no in-browser detection; the tester still gets the homography overlay from their clicks, we run
   detection on the frames they send back and return an image.

## 8. Proven / not proven

Proven: both models export to ONNX and match PyTorch (fp32 exactly, fp16 within the numbers above); all variants fit under 32 MiB except
fp32; onnxruntime-web 1.31.1 runs them from the page's own files in a normal browser (main thread and workers, own-file and blob workers),
with WebGPU working on this machine; the test page detects and names a CSP wasm block. Also proven: the onnxruntime WebGL backend cannot load our models as exported.
Not proven: anything about the real artifact sandbox (wasm permission, worker rules, own-file fetch, CSP text), speed on other people's
laptops, Safari/Firefox, mobile.
