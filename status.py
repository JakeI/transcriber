#!/usr/bin/env python3
"""Shared status file for monitoring transcriber runs.

The runner, the transcriber and the summarizer all merge small JSON
updates into one status file (default /tmp/opencode/transcriber-status.json,
override with TRANSCRIBER_STATUS_FILE).  Writes are atomic (write to a
temporary file, then rename) and serialized with a lock file, so a crashed
run can never corrupt the status and concurrent transcriber/summarizer
processes do not clobber each other.

The file is purely informational: nothing in the pipeline reads it back to
make decisions, and monitor.py / `run.py --status` only display it.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
from pathlib import Path

DEFAULT_STATUS_FILE = "/tmp/opencode/transcriber-status.json"

# Shape of the document (all keys optional, merged individually):
# {
#   "updated": "2026-11-13 09:30",
#   "run": {"started": "...", "pid": 123, "host": "...",
#           "step": "all", "state": "running|finished|failed",
#           "finished": "...", "exit": 0},
#   "transcribe": {"state": "running|done|failed", "current": "file.m4a",
#                  "done": 3, "total": 7},
#   "summarize": {"state": "...", "current": "...", "done": 2, "total": 7},
# }


def status_file() -> Path:
    return Path(os.environ.get("TRANSCRIBER_STATUS_FILE",
                               DEFAULT_STATUS_FILE))


def _now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _merge(base: dict, update: dict) -> dict:
    """Deep-merge update into base (dicts merge, everything else replaces)."""
    result = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def read(path: Path | None = None) -> dict:
    """Read the current status; empty dict when missing or corrupt."""
    target = Path(path) if path else status_file()
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        return {}


def update(fields: dict, path: Path | None = None) -> dict:
    """Merge fields into the status file atomically. Returns the new status."""
    return modify(lambda state: _merge(state, dict(fields, updated=_now())),
                  path)


def modify(change, path: Path | None = None) -> dict:
    """Apply `change(state) -> state` to the status file atomically.

    The whole read-modify-write runs under the lock, so appends to lists
    (e.g. error entries) are race-free even with concurrent processes.
    """
    import fcntl  # deferred: keeps the module importable on any platform

    target = Path(path) if path else status_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_suffix(target.suffix + ".lock")
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            merged = change(read(target))
            # Write next to the target so os.replace stays on one filesystem.
            handle = tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=target.parent,
                prefix=target.name + ".", suffix=".tmp", delete=False)
            try:
                json.dump(merged, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                handle.close()
            os.replace(handle.name, target)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    return merged


def add_step_error(step: str, item: str, message: str,
                   path: Path | None = None) -> None:
    """Record one failed item (file) on a step and keep the step running."""
    entry = {"item": item, "error": message[:500]}

    def change(state: dict) -> dict:
        step_state = dict(state.get(step) or {})
        errors = [e for e in step_state.get("errors", []) if isinstance(e, dict)]
        errors.append(entry)
        step_state.update(state="running", errors=errors)
        state = dict(state)
        state[step] = step_state
        return state

    modify(change, path)


def step_started(step: str, extra: dict | None = None,
                 path: Path | None = None) -> None:
    update({"run": {"state": "running", "step": step},
            step: {"state": "running", "current": None, "done": 0,
                   "total": None, **(extra or {})}}, path=path)


def step_progress(step: str, *, current: str | None, done: int,
                  total: int | None, path: Path | None = None) -> None:
    update({step: {"state": "running", "current": current,
                   "done": done, "total": total}}, path=path)


def step_finished(step: str, *, ok: bool, extra: dict | None = None,
                  path: Path | None = None) -> None:
    update({step: {"state": "done" if ok else "failed",
                   "current": None, **(extra or {})}}, path=path)


def run_started(step: str, total: dict | None = None,
                path: Path | None = None) -> None:
    fields = {
        "run": {"state": "running", "step": step, "started": _now(),
                "pid": os.getpid(), "host": os.uname().nodename,
                "finished": None, "exit": None},
    }
    if total:
        for name, count in total.items():
            fields[name] = {"state": "pending", "current": None,
                            "done": 0, "total": count}
    update(fields, path=path)


def run_finished(exit_code: int, path: Path | None = None) -> None:
    update({"run": {"state": "finished" if exit_code == 0 else "failed",
                    "finished": _now(), "exit": exit_code}}, path=path)
