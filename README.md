# Pitch Lab and videoAnalyst

Tools for reading rugby match video filmed from the side of the pitch.

**Pitch Lab** is a browser page: you open your own match video, click where pitch lines cross on about 12 frames, and it
draws the pitch over each frame, finds the players and shows them on a top-down map with distances. Your video stays on
your computer. Live page: https://marcossyoung.github.io/pitch-lab/

The rest of the repository is the research code behind it (pitch calibration, player detection, tracking, teams). It is
work in progress. Match footage, hand-made labels, test sets and contributed data are not published, so scripts and tests
that need them will not run from this repository alone. Some documents in `docs/` mention those files and results from them.

## Build Pitch Lab

Python 3.11+, run from the repository root:

    python -m venv .venv
    .venv/Scripts/python -m pip install -e .        # .venv/bin/python on Mac and Linux
    npm pack onnxruntime-web@1.31.1                 # then unpack it to output/onnx_spike/npm_pkg/
    python scripts/build_pitch_lab_page.py --config scripts/pitch_lab_config.friends.json --site output/pitch_lab/site
    python scripts/serve_pitch_lab.py

`npm pack` downloads a `.tgz`; unpack it so that `output/onnx_spike/npm_pkg/package/dist/` exists.

`scripts/pitch_lab_config.json` holds placeholder text. Copy it and put in your own contact and consent wording before
you share a build.

## Player detector

`weights/players_1280_fp16.onnx` runs in the page. `weights/players_yolov8s_1280.pt` is the checkpoint it was exported
from. Input 1280 wide; classes player, referee, ball. It misses people and confuses referees: check its output.

## Licence

AGPL-3.0, see `LICENSE`. Credits and other licences are in `THIRD_PARTY_NOTICES.md`.
