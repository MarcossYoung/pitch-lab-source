"""HTTP server (stdlib only), bound to 127.0.0.1. Every id is validated, no request value is ever used as a file path."""
from __future__ import annotations

import argparse
import json
import re
import socket
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .apply import apply_match
from .common import AppError, Context
from .drafts import frame_view, load_draft, reopen_draft, save_draft, set_progress, submit_draft
from .frames import import_open_frames, load_frame_image, sample_window
from .registry import (catalog_for, create_match, get_frame, get_match, get_set, load_registry, update_match)

HOST = "127.0.0.1"
MAX_BODY = 1_000_000
STATIC = Path(__file__).parent / "static"
PAGES = {"/": ("home.html", "text/html; charset=utf-8"), "/calibrate": ("calibrate.html", "text/html; charset=utf-8")}
ASSETS = {"core.js": "text/javascript; charset=utf-8", "home.js": "text/javascript; charset=utf-8",
          "calibrate.js": "text/javascript; charset=utf-8", "style.css": "text/css; charset=utf-8"}
ID = r"([a-z0-9][a-z0-9_-]{0,63})"
FRAME = r"(f[0-9]{1,9})"
ROUTES = [  # (method, regex, handler name)
    ("GET", r"/api/matches", "list_matches"), ("POST", r"/api/matches", "post_match"),
    ("GET", rf"/api/matches/{ID}", "get_match_detail"), ("PATCH", rf"/api/matches/{ID}", "patch_match"),
    ("GET", rf"/api/matches/{ID}/catalog", "get_catalog"), ("POST", rf"/api/matches/{ID}/sets", "post_set"),
    ("GET", rf"/api/matches/{ID}/sets/{ID}", "get_set_detail"), ("POST", rf"/api/matches/{ID}/apply", "post_apply"),
    ("GET", rf"/api/matches/{ID}/sets/{ID}/frames/{FRAME}", "get_frame_view"),
    ("GET", rf"/api/matches/{ID}/sets/{ID}/frames/{FRAME}/image", "get_image"),
    ("PUT", rf"/api/matches/{ID}/sets/{ID}/frames/{FRAME}/draft", "put_draft"),
    ("POST", rf"/api/matches/{ID}/sets/{ID}/frames/{FRAME}/submit", "post_submit"),
    ("POST", rf"/api/matches/{ID}/sets/{ID}/frames/{FRAME}/reopen", "post_reopen"),
]
COMPILED = [(m, re.compile(f"^{p}$"), h) for m, p, h in ROUTES]


def frame_status(draft):
    if draft is None:
        return "not_started"
    if draft.get("submitted"):
        return "not_usable" if draft.get("pitch_usable") is False else "submitted"
    return "in_progress"


def match_summary(ctx, match):
    sets = [{"id": s["id"], "label": s["label"], "grading": s.get("grading", False),
             "development_only": s.get("development_only", False), "restrictions": s.get("restrictions", []),
             "purpose": s.get("purpose", ""), "progress": set_progress(ctx, match["id"], match, s)}
            for s in match["sets"].values()]
    copy = {k: v for k, v in match.items() if k != "sets"}
    copy["sets"] = sets
    copy["tools"] = [{"id": "calibration", "label": "Pitch calibration", "url": f"/calibrate?match={match['id']}"}]
    return copy


class Handler(BaseHTTPRequestHandler):
    server_version = "LabelingApp/1"
    protocol_version = "HTTP/1.0"  # one request per connection

    # ---- plumbing
    def log_message(self, fmt, *args):
        sys.stderr.write("[labeling-app] " + fmt % args + "\n")

    @property
    def ctx(self):
        return self.server.ctx

    def send_bytes(self, status, body, content_type, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, value):
        self.send_bytes(status, json.dumps(value).encode("utf-8"), "application/json")

    def check_request(self, method):
        port = self.server.server_address[1]
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            raise AppError(403, "unexpected Host header")
        if method != "GET":
            origin = self.headers.get("Origin")
            if origin is not None and origin not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
                raise AppError(403, "cross-origin request refused")
            if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
                raise AppError(415, "Content-Type must be application/json")

    def read_body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise AppError(400, "bad Content-Length")
        if length < 0 or length > MAX_BODY:
            raise AppError(413, "body too large")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise AppError(400, "body is not valid JSON")
        if not isinstance(body, dict):
            raise AppError(400, "body must be a JSON object")
        return body

    def drain_unread_body(self):
        """A refused request can leave its body unread; closing then makes Windows reset the connection
        and the client may lose the error response. Finish sending, then read what is left, briefly."""
        try:
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(0.25)
            remaining = 65536
            while remaining > 0:
                chunk = self.connection.recv(min(remaining, 8192))
                if not chunk:
                    break
                remaining -= len(chunk)
        except OSError:
            pass

    def dispatch(self, method):
        try:
            self.check_request(method)
            parts = urlsplit(self.path)
            path = unquote(parts.path)
            if "\x00" in path or "\\" in path or ".." in path.split("/"):
                raise AppError(400, "bad path")
            query = parse_qs(parts.query)
            if method == "GET" and path in PAGES:
                name, kind = PAGES[path]
                return self.send_bytes(200, (STATIC / name).read_bytes(), kind)
            if method == "GET" and path.startswith("/static/"):
                name = path[len("/static/"):]
                if name not in ASSETS:  # whitelist: the name never becomes a free-form file path
                    raise AppError(404, "not found")
                return self.send_bytes(200, (STATIC / name).read_bytes(), ASSETS[name])
            for route_method, pattern, handler in COMPILED:
                found = pattern.match(path) if route_method == method else None
                if found:
                    body = self.read_body() if method in ("POST", "PUT", "PATCH") else None
                    return getattr(self, handler)(*found.groups(), body=body, query=query)
            raise AppError(404, "not found")
        except AppError as exc:
            self.send_json(exc.status, {"error": exc.message, "details": exc.details})
            self.drain_unread_body()
        except Exception as exc:  # never leak a traceback to the page
            sys.stderr.write(f"[labeling-app] internal error: {type(exc).__name__}: {exc}\n")
            self.send_json(500, {"error": "internal error (see the server console)"})

    def do_GET(self):
        self.dispatch("GET")

    def do_POST(self):
        self.dispatch("POST")

    def do_PUT(self):
        self.dispatch("PUT")

    def do_PATCH(self):
        self.dispatch("PATCH")

    def do_DELETE(self):
        self.dispatch("DELETE")

    # ---- handlers
    def list_matches(self, body=None, query=None):
        registry = load_registry(self.ctx)
        self.send_json(200, {"matches": [match_summary(self.ctx, m) for m in registry["matches"].values()]})

    def post_match(self, body=None, query=None):
        match = create_match(self.ctx, body)
        self.send_json(201, match_summary(self.ctx, match))

    def get_match_detail(self, match_id, body=None, query=None):
        self.send_json(200, match_summary(self.ctx, get_match(load_registry(self.ctx), match_id)))

    def patch_match(self, match_id, body=None, query=None):
        self.send_json(200, match_summary(self.ctx, update_match(self.ctx, match_id, body)))

    def get_catalog(self, match_id, body=None, query=None):
        match = get_match(load_registry(self.ctx), match_id)
        self.send_json(200, {"match_id": match_id, "points": list(catalog_for(match).values()),
                             "dead_ball_points_included": True,
                             "in_goal_depth": {s: match[f"in_goal_depth_{s}_m"] for s in ("a", "b")}})

    def post_set(self, match_id, body=None, query=None):
        kind = body.pop("type", None)
        if kind == "sample_window":
            frame_set = sample_window(self.ctx, match_id, body)
        elif kind == "detection_testset_open":
            frame_set = import_open_frames(self.ctx, match_id, body)
        else:
            raise AppError(400, "type must be 'sample_window' or 'detection_testset_open'")
        self.send_json(201, {"set_id": frame_set["id"], "frames": len(frame_set["frames"])})

    def get_set_detail(self, match_id, set_id, body=None, query=None):
        match = get_match(load_registry(self.ctx), match_id)
        frame_set = get_set(match, set_id)
        rows = []
        for frame in frame_set["frames"]:
            if frame["visibility"] != "open":
                continue
            draft = load_draft(self.ctx, match_id, set_id, frame) if _has_draft(self.ctx, match_id, set_id, frame) else None
            rows.append({"frame_id": frame["frame_id"], "frame_index": frame["frame_index"],
                         "time_seconds": frame["time_seconds"], "status": frame_status(draft),
                         "points": len(draft["points"]) if draft else 0,
                         "seconds_spent": draft["seconds_spent"] if draft else 0.0})
        info = match_summary(self.ctx, match)
        self.send_json(200, {"match": {k: info[k] for k in ("id", "role", "ground", "filmer")},
                             "set": next(s for s in info["sets"] if s["id"] == set_id), "frames": rows})

    def get_frame_view(self, match_id, set_id, frame_id, body=None, query=None):
        self.send_json(200, frame_view(self.ctx, match_id, set_id, frame_id,
                                       request_blind=(query or {}).get("blind") == ["1"]))

    def get_image(self, match_id, set_id, frame_id, body=None, query=None):
        match = get_match(load_registry(self.ctx), match_id)
        frame = get_frame(get_set(match, set_id), frame_id)
        self.send_bytes(200, load_frame_image(self.ctx, match_id, frame), "image/png")

    def put_draft(self, match_id, set_id, frame_id, body=None, query=None):
        self.send_json(200, save_draft(self.ctx, match_id, set_id, frame_id, body))

    def post_submit(self, match_id, set_id, frame_id, body=None, query=None):
        self.send_json(200, submit_draft(self.ctx, match_id, set_id, frame_id, body))

    def post_reopen(self, match_id, set_id, frame_id, body=None, query=None):
        self.send_json(200, reopen_draft(self.ctx, match_id, set_id, frame_id))

    def post_apply(self, match_id, body=None, query=None):
        self.send_json(200, apply_match(self.ctx, match_id, body))


def _has_draft(ctx, match_id, set_id, frame):
    from .drafts import draft_path
    return draft_path(ctx, match_id, set_id, frame["frame_id"]).is_file()


def make_server(root, project_root=None, port=8765):
    server = ThreadingHTTPServer((HOST, port), Handler)  # loopback only; there is deliberately no --host option
    server.daemon_threads = True
    server.ctx = Context(root, project_root)
    server.ctx.root.mkdir(parents=True, exist_ok=True)
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local labeling app (127.0.0.1 only).")
    parser.add_argument("--root", type=Path, required=True, help="folder for the app's data (registry, frames, drafts)")
    parser.add_argument("--project-root", type=Path, default=None, help="folder that video paths are relative to (default: cwd)")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    server = make_server(args.root, args.project_root, args.port)
    print(f"Labeling app on http://{HOST}:{server.server_address[1]}/  (data: {server.ctx.root})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
