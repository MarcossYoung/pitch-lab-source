"""scripts/build_pitch_lab_page.py: one self-contained page, small, no external URL except the pinned JSZip on cdnjs."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_pitch_lab_page as build  # noqa: E402
import pytest  # noqa: E402

CDN = "https://cdnjs.cloudflare.com/ajax/libs/jszip/3.10.1/jszip.min.js"
# URLs that are only text inside the page, never requested: the SVG namespace and JSZip's licence banner / error message.
TEXT_ONLY_URLS = {"http://www.w3.org/2000/svg", "http://stuartk.com/jszip", "https://github.com/nodeca/pako/blob/main/LICENSE",
                  "https://raw.github.com/Stuk/jszip/main/LICENSE.markdown.", "https://stuk.github.io/jszip/documentation/howto/read_zip.html"}


def built(tmp_path):
    out, size, n = build.build(tmp_path / "page" / "pitch-lab.html")
    return out.read_text(encoding="utf-8"), size, n


def test_page_is_built_small_and_complete(tmp_path):
    page, size, n = built(tmp_path)
    assert (tmp_path / "page" / "pitch-lab.html").is_file()
    assert size < 3 * 1024 * 1024
    assert n == 58, "54 crossings and 4 post bases; dead-ball corners are left out"
    assert "{{" not in page.split("<script>")[0], "every text placeholder is filled"
    for name in build.SCRIPTS:
        assert f"/* ---- {name} */" in page


def test_title_and_search_meta(tmp_path):
    page, _, _ = built(tmp_path)
    head = page.split("</head>")[0]
    m = re.search(r"<title>([^<]+)</title>\s*<meta name=\"claude:search\" content=\"([^\"]+)\">", head)
    assert m, "claude:search meta right after the title"
    text = m.group(2)
    assert len(text) < 600 and 2 <= text.count(". ") + 1 <= 4
    assert '<meta name="viewport" content="width=device-width, initial-scale=1">' in head
    assert "viewport-fit" not in head


def test_no_external_url_except_the_pinned_cdn(tmp_path):
    page, _, _ = built(tmp_path)
    urls = set(re.findall(r"https?://[^\s\"'<>)]+", page))
    source = json.loads(build.DEFAULT_CONFIG.read_text(encoding="utf-8"))["source_url"]
    assert urls - TEXT_ONLY_URLS == {CDN, source}
    # the source repository appears once, as a link the person has to click: nothing is loaded from it
    assert page.count(source) == 1
    assert f'<a id="sourceLink" href="{source}" target="_blank" rel="noopener noreferrer">' in page
    tag = re.search(r"<script src=\"([^\"]+)\" integrity=\"(sha384-[A-Za-z0-9+/=]+)\" crossorigin=\"anonymous\"", page)
    assert tag and tag.group(1) == CDN
    # every src/href attribute is local, blob/data, or the CDN
    for attr in re.findall(r"(?:src|href)=\"([^\"]*)\"", page):
        assert attr in ("#", CDN, source) or attr.startswith(("blob:", "data:")), attr
    assert not re.search(r"\b(?:alert|confirm|prompt)\(", page.split("if (!window.JSZip)")[0] + page.split("/* ---- core.js */")[1])
    assert "fetch(" not in page.split("/* ---- core.js */")[1], "the page code never fetches"


def test_jszip_fallback_is_inlined_and_catalog_comes_from_the_registry(tmp_path):
    page, _, _ = built(tmp_path)
    assert "if (!window.JSZip) {" in page and "JSZip v3.10.1" in page
    catalog = json.loads(re.search(r"window.PITCH_LAB_CATALOG=(\{.*?\});", page).group(1))
    from videoanalyst.labeling_app.registry import catalog_for
    want = catalog_for({"in_goal_depth_a_m": {"known": False}, "in_goal_depth_b_m": {"known": False}})
    for name, entry in catalog.items():
        assert entry["pitch"] == want[name]["pitch"]
    assert not any(n.startswith("dead_ball") for n in catalog)


def test_placeholders_come_from_the_config(tmp_path):
    cfg = json.loads(build.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg["send_to"] = "x<y>@example.org"
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    out, _, _ = build.build(tmp_path / "p.html", path)
    page = out.read_text(encoding="utf-8")
    assert "x&lt;y&gt;@example.org" in page and "x<y>@example.org" not in page.split("<script>")[0]


def test_site_build_puts_the_detector_beside_the_page(tmp_path):
    if not build.MODEL.is_file() or not (build.ORT_DIST / build.ORT_FILES[0]).is_file():
        pytest.skip("detector files are not on this machine (docs/ONNX_SPIKE.md)")
    out, extra = build.build_site(tmp_path / "site")
    assert out[0] == tmp_path / "site" / "index.html"
    names = {p.name for p in (tmp_path / "site" / "detector").iterdir()}
    assert names == set(build.ORT_FILES) | {"worker.js", build.MODEL.name}
    assert extra > 20 * 1024 * 1024
