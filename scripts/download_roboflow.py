"""Read-only download of public Roboflow datasets (YOLOv8 export). Key is read from a file outside the repo."""
import io, json, sys, time, urllib.request, zipfile
from pathlib import Path

KEY = Path.home().joinpath(".roboflow_api_key").read_text().strip()
OUT = Path("output/external_datasets")
PROJECTS = ["ana-workspace/rugby-9wam6", "evidence-informed-performance/rugby-referee", "university-of-tokyo-eqewd/rugby-model",
            "jfc/rugby-matches", "rugby-vision/rugby-vision", "test-50qzh/rugby-ball-detection-7wifb",
            "dulan-jayasuriya-1cakd/rugby-scrum-v2", "epf-engineering-school/rugby-pitch-detection", "mindsys/rugby-field",
            "project-hch43/rugby-object-detection", "kwaga-veqmz/rugby-player-detection", "aap-blocky-yqzrb/nrl-player-detection",
            "max-hornigold-muhgz/rugby-league-player-tracking"]
SKIP = {"kwaga-veqmz/rugby-player-detection": "license is Private"}

def get(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()

def pick(versions):
    # Most images = fullest version. Roboflow augments only the train split, so valid/test stay unaugmented.
    return max(versions, key=lambda v: v["images"])

for p in PROJECTS:
    name = p.replace("/", "__")
    if p in SKIP:
        print(p, "SKIPPED:", SKIP[p]); continue
    try:
        info = json.loads(get(f"https://api.roboflow.com/{p}?api_key={KEY}"))
        versions = info.get("versions", [])
        if not versions:
            print(p, "NO VERSIONS (cannot export)"); continue
        v = pick(versions); num = v["id"].split("/")[-1]
        d = OUT/name
        if (d/"SOURCE.json").exists() and json.loads((d/"SOURCE.json").read_text())["version"] == v["id"]:
            print(p, "up to date", v["id"]); continue
        if d.exists():
            import shutil; shutil.rmtree(d)
        fmt = "yolov8" if "yolov8" in v.get("exports", ["yolov8"]) else v["exports"][0]
        exp = json.loads(get(f"https://api.roboflow.com/{p}/{num}/{fmt}?api_key={KEY}"))
        link = exp["export"]["link"]
        data = get(link)
        d = OUT/name; d.mkdir(parents=True)
        zipfile.ZipFile(io.BytesIO(data)).extractall(d)
        (d/"SOURCE.json").write_text(json.dumps({"project": p, "version": v["id"], "format": fmt, "images": v["images"],
            "license": info["project"]["license"], "attribution": f"https://universe.roboflow.com/{p}"}, indent=1))
        print(p, "OK v"+num, fmt, f"{len(data)/1e6:.1f} MB")
    except Exception as e:
        print(p, "FAILED", type(e).__name__, str(e)[:150])
