"""Export the fine-tuned YOLOv8s player detector to ONNX fp32, fp16 and int8 at one or more fixed input sizes, then check them.

Usage: export_onnx_players.py [--weights output/finetune/e1-v8s-1280/best.pt] [--out output/onnx_spike]
                              [--sizes 1280 960] [--opset 17] [--verify 3] [--calib 16]
Needs: ultralytics (already in the env), onnx, onnxruntime, onnxconverter-common. Auto-install is switched off.
Each export is a fixed 16:9 letterbox shape (1280 -> 736x1280, 960 -> 544x960), the shape Ultralytics itself uses for 1920x1080
frames, so PyTorch and ONNX see identical pixels. Output is the raw head [1, 4+classes, anchors] (no NMS in the graph).
int8 = static QDQ (per-channel) calibrated on training frames of the pitch package, box decode left in float; verification uses
its validation frames.
Writes <out>/players_report.json. Refuses to overwrite existing model files.
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "False"
sys.stdout.reconfigure(encoding="utf-8")

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="output/finetune/e1-v8s-1280/best.pt")
ap.add_argument("--package", default="output/pitch_detector/gpu-package-20261209b/pitch_gpu_package",
                help="frames for calibration (train split) and verification (validation split)")
ap.add_argument("--out", default="output/onnx_spike")
ap.add_argument("--sizes", type=int, nargs="+", default=[1280, 960])
ap.add_argument("--opset", type=int, default=17)
ap.add_argument("--verify", type=int, default=3)
ap.add_argument("--calib", type=int, default=16)
ap.add_argument("--conf", type=float, default=0.25)
a = ap.parse_args()

import onnx, onnxruntime as ort
from onnxconverter_common import float16
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

out = Path(a.out)
work = out / "players_work"
work.mkdir(parents=True, exist_ok=True)
pkg = Path(a.package)
samples = json.loads((pkg / "samples.json").read_text())
calib = samples["train"][:: max(1, len(samples["train"]) // a.calib)][: a.calib]
frames = [str(pkg / s["image"]) for s in samples["validation"][: a.verify]]
pt = YOLO(a.weights)


def shape_for(size):  # Ultralytics' own rect letterbox for a 16:9 frame: long side = size, short side rounded up to stride 32
    return [int(np.ceil(size * 1080 / 1920 / 32) * 32), size]


def blob(path, hw):
    im = LetterBox(hw, auto=False, stride=32)(image=cv2.imread(path))
    return (im[..., ::-1].transpose(2, 0, 1)[None] / 255).astype(np.float32).copy()


def keep_metadata(src, dst):  # so YOLO() can load the converted files (names, stride, imgsz)
    m, s = onnx.load(dst), onnx.load(src)
    del m.metadata_props[:]
    m.metadata_props.extend(s.metadata_props)
    onnx.save(m, dst)


def iou(a_, b_):
    x1, y1 = np.maximum(a_[:2], b_[:2])
    x2, y2 = np.minimum(a_[2:], b_[2:])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a_[2] - a_[0]) * (a_[3] - a_[1]) + (b_[2] - b_[0]) * (b_[3] - b_[1]) - inter)


def compare(ref, got):
    """Greedy one-to-one match by IoU (same class). Returns matched IoUs, |conf diff|, unmatched counts."""
    used, ious, dconf = set(), [], []
    for i in np.argsort(-ref["conf"]):
        best, bj = 0.0, None
        for j in range(len(got["conf"])):
            if j in used or got["cls"][j] != ref["cls"][i]:
                continue
            v = iou(ref["xyxy"][i], got["xyxy"][j])
            if v > best:
                best, bj = v, j
        if bj is not None and best >= 0.5:
            used.add(bj)
            ious.append(best)
            dconf.append(abs(ref["conf"][i] - got["conf"][bj]))
    return ious, dconf, len(ref["conf"]) - len(ious), len(got["conf"]) - len(used)


def predict(model, path, hw):
    r = model.predict(path, imgsz=hw, conf=a.conf, verbose=False, device="cpu")[0].boxes
    return {"xyxy": r.xyxy.numpy(), "conf": r.conf.numpy(), "cls": r.cls.numpy()}


def timeit(fn, reps=5):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps


report = {"weights": a.weights, "opset": a.opset, "conf": a.conf, "verify_frames": frames, "calibration_frames": len(calib),
          "classes": pt.names, "sizes": {}}
for size in a.sizes:
    hw = shape_for(size)
    paths = {k: out / f"players_{size}_{k}.onnx" for k in ("fp32", "fp16", "int8")}
    if any(p.exists() for p in paths.values()):
        raise SystemExit(f"refusing to overwrite: {[str(p) for p in paths.values() if p.exists()]}")
    w = work / f"players_{size}.pt"
    shutil.copy(a.weights, w)  # Ultralytics writes the .onnx next to the weights; keep it out of output/finetune
    f = YOLO(str(w)).export(format="onnx", imgsz=hw, opset=a.opset, simplify=False, dynamic=False, half=False, nms=False)
    shutil.move(f, paths["fp32"])
    w.unlink()
    onnx.save(float16.convert_float_to_float16(onnx.load(str(paths["fp32"])), keep_io_types=True), str(paths["fp16"]))
    keep_metadata(str(paths["fp32"]), str(paths["fp16"]))

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"images": blob(str(pkg / s["image"]), hw)} for s in calib])

        def get_next(self):
            return next(self.it, None)

    pre = work / f"players_{size}.pre.onnx"
    quant_pre_process(str(paths["fp32"]), str(pre))
    # the box decode (DFL, anchors, Concat of pixel boxes with 0..1 scores) must stay float: one shared int8 scale zeroes the scores
    decode = [nd.name for nd in onnx.load(str(pre)).graph.node if nd.name.startswith("/model.22/") and "/cv" not in nd.name]
    quantize_static(str(pre), str(paths["int8"]), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, nodes_to_exclude=decode)
    pre.unlink()
    keep_metadata(str(paths["fp32"]), str(paths["int8"]))

    refs = {p: predict(pt, p, hw) for p in frames}
    entry = {"input_hw": hw, "torch_boxes": int(sum(len(r["conf"]) for r in refs.values())),
             "variants": {}}
    x = blob(frames[0], hw)
    for k, p in paths.items():
        model = YOLO(str(p), task="detect")
        ious, dconf, missed, extra = [], [], 0, 0
        for fr in frames:
            i, d, m_, e_ = compare(refs[fr], predict(model, fr, hw))
            ious += i
            dconf += d
            missed += m_
            extra += e_
        v = {"file": str(p), "size_mb": p.stat().st_size / 1e6, "matched": len(ious),
             "mean_iou": float(np.mean(ious)) if ious else None, "min_iou": float(np.min(ious)) if ious else None,
             "max_conf_diff": float(np.max(dconf)) if dconf else None, "torch_boxes_missed": missed, "extra_boxes": extra}
        for threads in (4, 1):
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            s = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
            v[f"cpu_s_per_frame_{threads}thread"] = timeit(lambda: s.run(None, {"images": x}), 3)
        entry["variants"][k] = v
    if size != 1280:  # what the smaller input costs, measured against PyTorch at the training size
        big = {fr: predict(pt, fr, shape_for(1280)) for fr in frames}
        res = [compare(big[fr], refs[fr]) for fr in frames]
        entry["torch_this_size_vs_torch_1280"] = {"torch_1280_boxes": int(sum(len(b["conf"]) for b in big.values())),
                                                 "matched": sum(len(r[0]) for r in res),
                                                 "missed": sum(r[2] for r in res), "extra": sum(r[3] for r in res)}
    report["sizes"][str(size)] = entry
shutil.rmtree(work, ignore_errors=True)
(out / "players_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
print(json.dumps(report, indent=1))
