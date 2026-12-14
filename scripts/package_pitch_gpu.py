"""Package pitch-keypoint training data for a GPU notebook. Nothing is uploaded by this script.

Includes only the train and validation frames of a training manifest. The reserved test split, locked test_holdout
matches (Old Glory) and grading clicks are never read. Usage: package_pitch_gpu.py <manifest.json> <out_dir>
"""
import json, shutil, sys, zipfile
from pathlib import Path

manifest, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
m = json.loads(manifest.read_text())
if m.get("policy", {}).get("never_train"):
    raise SystemExit("Refusing: manifest is marked never_train")
out.mkdir(parents=True, exist_ok=False)
pkg = out / "pitch_gpu_package"
(pkg / "images").mkdir(parents=True)
data = {"classes": m["classes"], "source_manifest": str(manifest), "reserved": "test split excluded"}
for split in ("train", "validation"):
    rows = json.loads((manifest.parent / m["splits"][split]["path"]).read_text())["samples"]
    data[split] = []
    for s in rows:
        name = f"{s['sample_id'].replace(':', '-')}.png"
        shutil.copy2(s["image"], pkg / "images" / name)
        data[split].append({k: s[k] for k in ("sample_id", "frame_index", "width", "height", "image_sha256", "labels")} | {"image": f"images/{name}"})
(pkg / "samples.json").write_text(json.dumps(data))
shutil.copy2(Path(__file__).with_name("kaggle_pitch_run.py"), pkg / "kaggle_pitch_run.py")
zp = out / "pitch_gpu_package.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for p in pkg.rglob("*"):
        if p.is_file():
            z.write(p, p.relative_to(out))
print(zp, f"{zp.stat().st_size/1e6:.0f} MB", {k: len(data[k]) for k in ("train", "validation")})
