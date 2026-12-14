"""Package a merged training set for a free-tier GPU notebook (Kaggle/Colab): dataset zip + train.txt with ball-image oversampling.
Usage: package_gpu_run.py <training_set_dir> <out_dir>. Nothing is uploaded by this script."""
import shutil, sys, zipfile
from pathlib import Path

src = Path(sys.argv[1]).resolve(); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=False)
stage = out/"stage"/src.name; stage.mkdir(parents=True)
import ast, re
names = ast.literal_eval(re.search(r"^names: (\[.*\])$", (src/"data.yaml").read_text(), re.M).group(1))
RARE = {str(i) for i, n in enumerate(names) if n in ("ball", "maul", "lineout")}
for split in ("train", "valid", "test"):
    shutil.copytree(src/split, stage/split)
lines = []
for im in sorted((stage/"train"/"images").glob("*.jpg")):
    classes = {l.split()[0] for l in (stage/"train"/"labels"/(im.stem+".txt")).read_text().splitlines() if l.strip()}
    reps = 2 if classes & RARE else 1   # ball / maul / lineout images x2 (players and referees are in most images already)
    lines += [f"./train/images/{im.name}"]*reps
(stage/"train.txt").write_text("\n".join(lines)+"\n")
yaml_text = ("# no path key: Ultralytics then resolves everything relative to this file's folder\n" "train: train.txt\n" "val: valid/images\n" "test: test/images\n"
             f"nc: {len(names)}\n" f"names: {names}\n")
(stage/"data.yaml").write_text(yaml_text)
shutil.copy2(src/"BUILD_REPORT.json", stage/"BUILD_REPORT.json")
(stage/"CREDITS.md").write_text("Training images and labels are from public Roboflow Universe projects licensed CC BY 4.0: jfc/rugby-matches, "
    "evidence-informed-performance/rugby-referee, university-of-tokyo-eqewd/rugby-model, ana-workspace/rugby-9wam6 (rugby videos only). "
    "See each project page for attribution.\n")
zp = out/f"{src.name}.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:   # jpgs are already compressed
    for p in stage.rglob("*"):
        if p.is_file(): z.write(p, p.relative_to(stage.parent))
shutil.rmtree(out/"stage")
print(zp, f"{zp.stat().st_size/1e6:.0f} MB", "train list entries", len(lines))
