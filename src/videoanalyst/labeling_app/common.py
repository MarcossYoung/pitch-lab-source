"""Shared helpers: errors, ids, time, atomic writes, hashing, path containment."""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import threading
from pathlib import Path

from ..auto_calibration import _write_json_atomic
from ..detection_testset import sha256_file

ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
FRAME_ID_PATTERN = re.compile(r"^f[0-9]{1,9}$")
LOCK = threading.RLock()  # one writer at a time: registry, drafts, corpus


class AppError(Exception):
    """A refusal that maps to an HTTP status and a message the page can show."""

    def __init__(self, status, message, details=None):
        super().__init__(message)
        self.status, self.message, self.details = status, message, details


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def check_id(value, label="id"):
    if not isinstance(value, str) or not ID_PATTERN.match(value):
        raise AppError(400, f"{label} must be 1-64 characters of a-z, 0-9, '_' or '-', starting with a letter or digit")
    return value


def check_frame_id(value):
    if not isinstance(value, str) or not FRAME_ID_PATTERN.match(value):
        raise AppError(400, "frame id must look like f012345")
    return value


def frame_id_for(frame_index):
    return f"f{int(frame_index):06d}"


def write_json(path, value):
    _write_json_atomic(Path(path), value)


def read_json_file(path, default=None):
    path = Path(path)
    if not path.is_file():
        if default is not None:
            return default
        raise AppError(404, f"not found: {path.name}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def bytes_sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    return sha256_file(path)


def backup_bytes(source, backup_dir):
    """Content-addressed copy of an existing file (named by its sha256). Returns the backup path or None."""
    source = Path(source)
    if not source.is_file():
        return None
    data = source.read_bytes()
    target = Path(backup_dir) / f"{bytes_sha256(data)}.json"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return target


def inside(path, folder):
    """True when `path` resolves to somewhere within `folder`."""
    try:
        Path(path).resolve().relative_to(Path(folder).resolve())
        return True
    except ValueError:
        return False


class Context:
    """Where the app keeps its data (`root`) and where project files such as videos live (`project_root`)."""

    def __init__(self, root, project_root=None):
        self.root = Path(root).resolve()
        self.project_root = Path(project_root or Path.cwd()).resolve()

    @property
    def registry_path(self):
        return self.root / "registry.json"

    def match_dir(self, match_id):
        return self.root / "matches" / check_id(match_id, "match id")

    def frames_dir(self, match_id):
        return self.match_dir(match_id) / "frames"

    def drafts_dir(self, match_id, set_id):
        return self.root / "drafts" / check_id(match_id, "match id") / check_id(set_id, "set id")

    def corpus_path(self, match_id):
        return self.root / "corpora" / f"{check_id(match_id, 'match id')}.manual-anchors.json"
