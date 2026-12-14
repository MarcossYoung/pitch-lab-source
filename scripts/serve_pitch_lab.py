"""Serve the built Pitch Lab site on this computer only, so "Find players" can load its model (a page opened from disk cannot).

    python scripts/serve_pitch_lab.py [--dir output/pitch_lab/site] [--port 8788]
"""
import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "output" / "pitch_lab" / "site"


class Handler(SimpleHTTPRequestHandler):
    # Set here because the Windows registry can give .js/.mjs/.wasm types a browser refuses to run.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".mjs": "text/javascript",
                      ".wasm": "application/wasm", ".onnx": "application/octet-stream", ".html": "text/html; charset=utf-8"}

    def log_message(self, *args):
        pass


def make_server(folder, port):
    return ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(folder)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--port", type=int, default=8788)
    args = parser.parse_args(argv)
    if not (args.dir / "index.html").is_file():
        raise SystemExit(f"{args.dir} has no index.html: run scripts/build_pitch_lab_page.py --site {args.dir} first")
    with make_server(args.dir, args.port) as server:
        print(f"Pitch Lab: http://127.0.0.1:{server.server_address[1]}/   (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
