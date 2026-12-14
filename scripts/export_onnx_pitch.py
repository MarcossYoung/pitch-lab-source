"""Export the pitch-keypoint model (kaggle_pitch_run.PretrainedNet) to ONNX fp32, fp16 and int8, then check them against PyTorch.

Usage: export_onnx_pitch.py [--ckpt output/pitch_detector/kaggle-20261209b/run-E-both/last.pt]
                            [--package output/pitch_detector/gpu-package-20261209b/pitch_gpu_package]
                            [--out output/onnx_spike] [--opset 18] [--verify 3] [--calib 16]
Needs: onnx, onnxruntime, onnxscript, onnxconverter-common (dev only). Refuses to overwrite existing model files.
Model input: float32 [1,3,H,W] RGB in 0..1 (ImageNet normalisation is inside the graph); output: [1,classes,H/4,W/4] logits.
int8 = static QDQ quantisation (per-channel weights) calibrated on training frames of the package, never on the verify frames;
the last --fp-tail Conv nodes stay float (quantising them moved points by >12 px in the spike, see docs/ONNX_SPIKE.md).
Writes <out>/pitch_report.json with sizes, CPU timings and argmax agreement (pixels at 1920 width) on the verify frames.
"""
import argparse, json, sys, time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")  # the torch exporter prints emoji; the Windows console code page cannot

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="output/pitch_detector/kaggle-20261209b/run-E-both/last.pt")
ap.add_argument("--package", default="output/pitch_detector/gpu-package-20261209b/pitch_gpu_package")
ap.add_argument("--out", default="output/onnx_spike")
ap.add_argument("--opset", type=int, default=18)
ap.add_argument("--verify", type=int, default=3, help="validation frames used for the comparison")
ap.add_argument("--calib", type=int, default=32, help="training frames used to calibrate int8")
ap.add_argument("--fp-tail", type=int, default=6, help="last N Conv nodes (FPN laterals + head) left in float in the int8 model")
a = ap.parse_args()

import onnx, onnxruntime as ort
from onnxconverter_common import float16
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

runner = {}
src = Path(__file__).with_name("kaggle_pitch_run.py").read_text()
exec(compile(src.replace("\n\nmain()\n", "\n"), "runner", "exec"), runner)

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
paths = {k: out / f"pitch_{k}.onnx" for k in ("fp32", "fp16", "int8")}
if any(p.exists() for p in paths.values()):
    raise SystemExit(f"refusing to overwrite: {[str(p) for p in paths.values() if p.exists()]}")

ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
assert ck.get("backbone") == "resnet18", "only the resnet18 PretrainedNet is supported"
n, (W, H) = len(ck["classes"]), ck["size"]
model = runner["PretrainedNet"](n, None)
model.load_state_dict(ck["state_dict"])
model.eval()

# 1) fp32 export at the checkpoint's fixed input size
torch.onnx.export(model, (torch.zeros(1, 3, H, W),), str(paths["fp32"]), input_names=["image"], output_names=["heatmap"],
                  opset_version=a.opset, dynamo=True, external_data=False)
onnx.checker.check_model(str(paths["fp32"]))

# 2) fp16 weights and activations, float32 input/output so callers do not change
m16 = float16.convert_float_to_float16(onnx.load(str(paths["fp32"])), keep_io_types=True)
onnx.save(m16, str(paths["fp16"]))

# 3) int8 static QDQ, calibrated on training frames
pkg = Path(a.package)
samples = json.loads((pkg / "samples.json").read_text())
calib = samples["train"][:: max(1, len(samples["train"]) // a.calib)][: a.calib]


class Reader(CalibrationDataReader):
    def __init__(self):
        self.it = iter([{"image": runner["read"](pkg / s["image"], (W, H))[None].numpy()} for s in calib])

    def get_next(self):
        return next(self.it, None)


pre = out / "pitch_fp32.pre.onnx"
quant_pre_process(str(paths["fp32"]), str(pre))
convs = [nd.name for nd in onnx.load(str(pre)).graph.node if nd.op_type == "Conv"]
quantize_static(str(pre), str(paths["int8"]), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                nodes_to_exclude=convs[-a.fp_tail:] if a.fp_tail else [])
pre.unlink()

# 4) verify on validation frames: argmax per class vs PyTorch, and median error vs clicks
torch.set_num_threads(4)
so = ort.SessionOptions()
so.intra_op_num_threads = 4
sessions = {k: ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"]) for k, p in paths.items()}
frames = samples["validation"][: a.verify]


def locate(logits, s):
    hh, ww = logits.shape[-2:]
    idx = logits.reshape(n, -1).argmax(-1)
    k = 1920 / s["width"]
    return np.stack([((idx % ww) + .5) * s["width"] / ww - .5, ((idx // ww) + .5) * s["height"] / hh - .5], 1) * k


def click_errors(xy, s):
    k = 1920 / s["width"]
    return [float(np.linalg.norm(xy[l["class_id"]] - np.array([l["pixel"]["x"], l["pixel"]["y"]]) * k))
            for l in s["labels"] if l["supervised"] and ck["prior"][l["class_id"]] is not None]


def timeit(fn, reps=5):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps


report = {"checkpoint": a.ckpt, "input": [1, 3, H, W], "opset": a.opset, "calibration_frames": len(calib),
          "verify_frames": [s["image"] for s in frames], "variants": {}}
errs = {k: [] for k in ["torch", *paths]}
dis = {k: [] for k in paths}
dis_clicked = {k: [] for k in paths}
for s in frames:
    x = runner["read"](pkg / s["image"], (W, H))[None]
    with torch.no_grad():
        ref = model(x)[0].numpy()
    ref_xy = locate(ref, s)
    errs["torch"] += click_errors(ref_xy, s)
    for k, sess in sessions.items():
        y = sess.run(None, {"image": x.numpy()})[0][0]
        xy = locate(y, s)
        d = np.linalg.norm(xy - ref_xy, axis=1)
        dis[k].append(d)
        dis_clicked[k].append(d[[l["class_id"] for l in s["labels"] if l["supervised"]]])
        errs[k] += click_errors(xy, s)
x = runner["read"](pkg / frames[0]["image"], (W, H))[None]
with torch.no_grad():
    t_torch = timeit(lambda: model(x))
report["torch_cpu_s_per_frame"] = t_torch
report["torch_median_px_vs_clicks"] = float(np.median(errs["torch"]))
for k, sess in sessions.items():
    d = np.concatenate(dis[k])
    report["variants"][k] = {
        "file": str(paths[k]), "size_mb": paths[k].stat().st_size / 1e6,
        "cpu_s_per_frame_4threads": timeit(lambda: sess.run(None, {"image": x.numpy()})),
        "argmax_max_disagreement_px_1920_all_classes": float(d.max()), "classes_moved": int((d > 0).sum()), "classes_total": int(d.size),
        "argmax_max_disagreement_px_1920_clicked_classes": float(np.concatenate(dis_clicked[k]).max()),
        "clicked_classes_moved": int((np.concatenate(dis_clicked[k]) > 0).sum()),
        "clicked_classes_moved_over_12px": int((np.concatenate(dis_clicked[k]) > 12).sum()),
        "median_px_vs_clicks": float(np.median(errs[k])), "points_vs_clicks": len(errs[k])}
so1 = ort.SessionOptions()
so1.intra_op_num_threads = 1
for k, p in paths.items():
    s1 = ort.InferenceSession(str(p), so1, providers=["CPUExecutionProvider"])
    report["variants"][k]["cpu_s_per_frame_1thread"] = timeit(lambda: s1.run(None, {"image": x.numpy()}), reps=3)
(out / "pitch_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
print(json.dumps(report, indent=1))
