"""Assemble Pitch Lab into ONE self-contained page: output/pitch_lab/pitch-lab.html.

    python scripts/build_pitch_lab_page.py [--out PATH] [--config scripts/pitch_lab_config.json]

Everything is inlined (CSS, the owner's labeler core, the frame picker, the fit port, the page code, the landmark catalog
and a vendored JSZip fallback). The only external reference is JSZip 3.10.1 from cdnjs, pinned with Subresource
Integrity; when it cannot load (offline, blocked, hash mismatch) the inlined copy is used. Run from the repo root with
PYTHONPATH=src (the landmark catalog is exported from labeling_app.registry.catalog_for, never hand-copied).
"""
import argparse
import html
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "videoanalyst" / "labeling_app" / "static"
DEFAULT_OUT = ROOT / "output" / "pitch_lab" / "pitch-lab.html"
DEFAULT_CONFIG = Path(__file__).with_name("pitch_lab_config.json")
JSZIP = STATIC / "vendor" / "jszip-3.10.1.min.js"
# sha384 of the npm jszip@3.10.1 dist/jszip.min.js vendored above (cdnjs serves the npm build; if it ever differs the
# browser refuses the CDN copy and the inlined one is used).
JSZIP_SRI = "sha384-+mbV2IY1Zk/X1p/nWllGySJSUN8uMs+gUAN10Or95UBH0fpj6GfKgPmgC5EXieXG"
# Load order matters: config and catalog globals, LabelCore, sampler, fit, contributor rules, drawing, video, label, app.
SCRIPTS = ["core.js", "sampler.js", "pitch_lab_fit.js", "pitch_lab_core.js", "pitch_lab_draw.js", "pitch_lab_players.js", "pitch_lab_map.js",
           "pitch_lab_video.js",
           "pitch_lab_label.js", "pitch_lab_app.js"]
STYLES = ["style.css", "pitch_lab.css"]
# "Find players" needs files beside the page (they are far too big to inline): the detector folder of a site build.
ORT_DIST = ROOT / "output" / "onnx_spike" / "npm_pkg" / "package" / "dist"
# The public source repository ships the weights in weights/; a working checkout has them under output/.
MODEL = next((p for p in (ROOT / "weights" / "players_1280_fp16.onnx",) if p.is_file()), ROOT / "output" / "onnx_spike" / "players_1280_fp16.onnx")
# Copied into a site build when present (the public source repository has them at its root).
LICENCE_FILES = ["LICENSE", "THIRD_PARTY_NOTICES.md"]
ORT_FILES = ["ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm",
             "ort.webgpu.min.js", "ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm"]
SEARCH_META = ("Pitch Lab is a single page where rugby union and sevens filmers mark where painted pitch lines cross on "
               "about 12 frames from their own match video. The video never leaves their computer. The page draws the "
               "fitted pitch over each frame and builds one zip of frames and clicks that they can email to the project.")
TEXT_KEYS = {"SEND_TO": "send_to", "CONTACT": "contact", "ORG_NAME": "org_name", "PROJECT_NAME": "project_name",
             "COUNTRY": "country", "CONSENT_VERSION": "consent_version", "CONSENT_DATE": "consent_date",
             "CONSENT_DRAFT_NOTICE": "consent_draft_notice", "USE_EXTRA": "use_extra", "TEAM": "team",
             "STORAGE_PLACE": "storage_place", "PUBLISH_SAFEGUARD": "publish_safeguard", "RETENTION": "retention",
             "DELETE_DAYS": "delete_days", "RIGHTS_TEXT": "rights_text", "GROUNDS_LINE": "grounds_line", "SOURCE_URL": "source_url"}


def export_catalog():
    """{name: {pitch, kind, x_line, y_line}} for every point a contributor can place (dead-ball corners left out)."""
    sys.path.insert(0, str(ROOT / "src"))
    from videoanalyst.labeling_app.registry import catalog_for
    catalog = catalog_for({"in_goal_depth_a_m": {"known": False}, "in_goal_depth_b_m": {"known": False}})
    return {name: {"pitch": e["pitch"], "kind": e["kind"], "x_line": e["x_line"], "y_line": e["y_line"]}
            for name, e in sorted(catalog.items()) if e["pitch"] is not None}


def script_safe(code, label):
    """Inline code must not be able to close its <script> element."""
    if "</script" in code.lower() or "<!--" in code:
        raise SystemExit(f"{label} contains '</script' or '<!--' and cannot be inlined")
    return code


def json_for_script(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")


def build(out=DEFAULT_OUT, config_path=DEFAULT_CONFIG):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    catalog = export_catalog()
    page = (STATIC / "pitch_lab_shell.html").read_text(encoding="utf-8")
    style = "\n".join((STATIC / name).read_text(encoding="utf-8") for name in STYLES)
    if "</style" in style.lower():
        raise SystemExit("CSS contains '</style'")
    js_config = {"sendTo": config["send_to"], "consentVersion": config["consent_version"]}
    scripts = [f"window.PITCH_LAB_CONFIG={json_for_script(js_config)};",
               f"window.PITCH_LAB_CATALOG={json_for_script(catalog)};"]
    scripts += [f"/* ---- {name} */\n" + script_safe((STATIC / name).read_text(encoding="utf-8"), name) for name in SCRIPTS]
    jszip = script_safe(JSZIP.read_text(encoding="utf-8"), JSZIP.name)
    parts = {"STYLE": style, "SCRIPTS": "\n".join(scripts), "JSZIP_SRI": JSZIP_SRI, "SEARCH_META": html.escape(SEARCH_META),
             "JSZIP_FALLBACK": "/* inlined fallback: JSZip 3.10.1, (MIT OR GPL-3.0-or-later), see vendor/jszip-LICENSE.markdown */\n"
                               "if (!window.JSZip) {\n" + jszip + "\n}"}
    parts.update({key: html.escape(str(config[name])) for key, name in TEXT_KEYS.items()})
    # Fill text placeholders first, code last, so nothing inside the code is ever taken for a placeholder.
    for key in [k for k in parts if k not in ("STYLE", "SCRIPTS", "JSZIP_FALLBACK")] + ["STYLE", "JSZIP_FALLBACK", "SCRIPTS"]:
        token = "{{" + key + "}}"
        if token not in page:
            raise SystemExit(f"placeholder {token} missing from the shell")
        before, _, after = page.partition(token)
        if key in ("STYLE", "JSZIP_FALLBACK", "SCRIPTS"):
            page = before + parts[key] + after
        else:
            page = before + parts[key] + after.replace(token, parts[key])
    shell_left = [t for t in TEXT_KEYS if "{{" + t + "}}" in page]
    if shell_left:
        raise SystemExit(f"unfilled placeholders: {shell_left}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8", newline="\n")
    return out, len(page.encode("utf-8")), len(catalog)


def build_site(folder, config_path=DEFAULT_CONFIG):
    """index.html plus detector/ (worker, onnxruntime-web, player model): a folder that can be uploaded as it is."""
    files = [ORT_DIST / name for name in ORT_FILES] + [MODEL]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise SystemExit("detector files missing (see docs/ONNX_SPIKE.md): " + ", ".join(missing))
    folder = Path(folder)
    page = build(folder / "index.html", config_path)
    detector = folder / "detector"
    detector.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, detector / f.name)
    shutil.copy2(STATIC / "pitch_lab_detect_worker.js", detector / "worker.js")
    (folder / "jszip-LICENSE.markdown").write_bytes((STATIC / "vendor" / "jszip-LICENSE.markdown").read_bytes())
    for name in LICENCE_FILES:
        if (ROOT / name).is_file():
            shutil.copy2(ROOT / name, folder / name)
    return page, sum(f.stat().st_size for f in detector.iterdir())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--site", type=Path, help="also build this folder: index.html and the player detector beside it")
    args = parser.parse_args(argv)
    if args.site:
        (page, size, _), extra = build_site(args.site, args.config)
        print(f"wrote {page} ({size / 1024:.0f} KB) and detector/ ({extra / 1024 / 1024:.0f} MB)")
    out, size, n = build(args.out, args.config)
    print(f"wrote {out} ({size / 1024:.0f} KB, {n} landmarks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
