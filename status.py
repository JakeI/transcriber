#!/usr/bin/env python3
"""Shared status file for monitoring transcriber runs.

The runner, the transcriber and the summarizer all merge small JSON
updates into one status file (default /tmp/transcrber-status.json,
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
import time
from pathlib import Path

from diagnostics import redact

DEFAULT_STATUS_FILE = "/tmp/transcrber-status.json"

# Shape of the document (all keys optional, merged individually):
# {
#   "updated": "2026-11-13 09:30",
#   "run": {"started": "...", "pid": 123, "host": "...",
#           "step": "all", "state": "running|finished|failed",
#           "parallel": ["transcribe", "cleanup"],   # currently running steps
#           "child_pids": {"transcribe": 111}, "nice": 10,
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
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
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
            merged["updated"] = _now()
            merged = snapshot(merged)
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
    entry = {"item": item, "error": redact(message)[:4000], "time": _now()}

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
    def change(state):
        # The runner owns run["step"] (it may be a comma-joined list of
        # parallel steps); a child only fills it in when nobody did yet.
        run = state.setdefault("run", {})
        run.update(state="running")
        run.setdefault("step", step)
        state[step] = {
            "state": "running", "started": _now(), "started_at": time.time(),
            "current": None, "item": None, "done": 0, "failed": 0,
            "completed": 0, "written": 0, "total": None, "errors": [],
            "completed_weight": 0, "items": [], **(extra or {}),
        }
        return state
    modify(change, path)


def step_progress(step: str, *, current: str | None, done: int,
                  total: int | None, path: Path | None = None) -> None:
    update({step: {"state": "running", "current": current,
                   "done": done, "total": total}}, path=path)


def step_finished(step: str, *, ok: bool, extra: dict | None = None,
                   path: Path | None = None) -> None:
    def change(state):
        info = state.setdefault(step, {})
        info.update(extra or {})
        _finish_step(info, "done" if ok else "failed", time.time(),
                     info.get("error") or ("Completed successfully" if ok else "Step failed"))
        return state
    modify(change, path)


def step_skipped(step: str, reason: str, path: Path | None = None) -> None:
    def change(data):
        _finish_step(data.setdefault(step, {}), "skipped", time.time(), reason)
        return data
    modify(change, path)


def _finish_step(info: dict, state: str, ended_at: float, reason: str) -> None:
    """Close live activity without losing the file/phase where a run stopped."""
    item = info.get("item")
    if item:
        info["last_item"] = dict(
            item, state=state, finished_at=ended_at,
            elapsed_seconds=max(0, ended_at - item["started_at"]),
            phase_elapsed_seconds=max(0, ended_at - item["phase_started_at"]),
        )
        if state == "done":
            info["last_item"].update(progress=1, progress_percent=100, eta_seconds=0)
    if state != "done":
        info["progress_at_finish"] = info.get("progress_percent")
    info.update(state=state, current=None, item=None, phase=state,
                finished=dt.datetime.fromtimestamp(ended_at).strftime("%Y-%m-%d %H:%M:%S"),
                finished_at=ended_at, reason=redact(reason))


def run_started(step: str, total: dict | None = None,
                 path: Path | None = None, *, steps: list[str] | None = None) -> None:
    steps = steps if steps is not None else ["transcribe", "summarize"] if step == "all" else [step]
    fields = {
        "schema_version": 2,
        "run": {"state": "running", "step": step, "started": _now(),
                "started_at": time.time(), "requested_step": step,
                "steps": steps,
                "pid": os.getpid(), "host": os.uname().nodename,
                "parallel": [], "child_pids": {}, "nice": None,
                "finished": None, "exit": None},
        **{name: {"state": "pending", "current": None, "done": 0,
                  "completed": 0, "failed": 0, "total": None}
           for name in steps},
    }
    if total:
        for name, count in total.items():
            fields[name] = {"state": "pending", "current": None,
                            "done": 0, "total": count}
    # A new run must not inherit stale errors, counters, or resource samples.
    modify(lambda old: dict(fields, timing=old.get("timing", {})), path)


PIPELINE_STEPS = ("transcribe", "summarize", "cleanup")


def set_parallel(running_steps: list[str], child_pids: dict[str, int],
                 path: Path | None = None) -> None:
    """Publish the set of concurrently running children.

    Atomically updates run["parallel"] (running step names, pipeline
    order), run["child_pids"] and run["child_pid"], and run["step"]: the
    comma-joined running steps while anything runs, otherwise the last
    finished step.
    """
    ordered = [name for name in PIPELINE_STEPS if name in running_steps]
    ordered += sorted(name for name in running_steps if name not in PIPELINE_STEPS)

    def change(state: dict) -> dict:
        run = state.setdefault("run", {})
        run["parallel"] = list(ordered)
        run["child_pids"] = {name: child_pids[name] for name in ordered
                             if name in child_pids}
        run["child_pid"] = next(iter(run["child_pids"].values()), None)
        if ordered:
            run["step"] = ", ".join(ordered)
        else:
            finished = [(name, (state.get(name) or {}).get("finished_at") or 0)
                        for name in run.get("steps", [])
                        if (state.get(name) or {}).get("finished_at") is not None]
            if finished:
                run["step"] = max(finished, key=lambda entry: entry[1])[0]
        return state

    modify(change, path)


def run_finished(exit_code: int, path: Path | None = None, *,
                 reason: str | None = None) -> None:
    """Persist one terminal result, including steps that never got to finish."""
    def change(data):
        run = data.setdefault("run", {})
        interrupted = exit_code in (130, 143)
        state = "finished" if exit_code == 0 else "interrupted" if interrupted else "failed"
        message = reason or (
            "Completed successfully" if exit_code == 0 else
            f"Interrupted by {'SIGINT' if exit_code == 130 else 'SIGTERM'}" if interrupted else
            run.get("error") or f"Run failed (exit code {exit_code})")
        finalized_names = {name.strip()
                           for name in str(run.get("step") or "").split(",")}
        ended_at = time.time()
        run.update(state=state, reason=redact(message), finished=_now(),
                   finished_at=ended_at, exit=exit_code,
                   last_child_pid=run.get("child_pid"),
                   last_child_pids=run.get("child_pids"),
                   child_pid=None, child_pids={}, parallel=[])
        if exit_code == 0:
            run["error"] = None
        for step in run.get("steps", ["transcribe", "summarize"]):
            info = data.setdefault(step, {})
            if exit_code == 0:
                # The child exit status is authoritative even if it omitted
                # its final progress update. Never leave success at 50%.
                if info.get("state") != "done":
                    _finish_step(info, "done", ended_at, "Completed successfully")
            elif info.get("state") in (None, "pending"):
                _finish_step(info, "skipped", ended_at, "Not started: " + message)
            elif info.get("state") == "running" or (
                    interrupted and step in finalized_names
                    and info.get("state") == "failed"):
                _finish_step(info, "interrupted" if interrupted else "failed",
                             ended_at, message)
        if exit_code != 0:
            # An in-flight Windows recycle whose confirmation never arrived
            # must not be reported as either kept or recycled.
            for decision in data.get("cleanup", {}).get("decisions", []):
                if decision.get("action") == "recycling":
                    decision.update(
                        action="unconfirmed", reason_code="outcome_unconfirmed",
                        reason=redact(message)
                        + "; recycling was not confirmed. Check the Windows Recycle Bin.")
        return data
    modify(change, path)


def item_started(step: str, name: str, *, weight: float = 1,
                 timing_key: str = "", path: Path | None = None,
                 **details) -> None:
    """Start one input file; weight is audio seconds or transcript size."""
    def change(state):
        info = state.setdefault(step, {})
        timing = state.get("timing", {}).get(timing_key, {})
        rate = (timing.get("seconds", 0) / timing["weight"]
                if timing.get("weight") else None)
        info.update(state="running", current=name, item={
            "name": name, "started": _now(), "started_at": time.time(),
            "weight": max(1, weight or 1), "timing_key": timing_key,
            "expected_seconds": rate * max(1, weight or 1) if rate else None,
            "phase": "preparing", "phase_started_at": time.time(),
            "progress": 0, "phase_progress": None, **details,
        })
        return state
    modify(change, path)


def item_progress(step: str, phase: str, *, progress: float | None = None,
                  phase_progress: float | None = None,
                  path: Path | None = None, **details) -> None:
    """Publish a real checkpoint or measurable fraction, never transcript text."""
    if not read(path).get(step, {}).get("item"):
        return
    def change(state):
        info = state.get(step, {})
        item = info.get("item")
        if not item:  # library calls outside a running pipeline have no status
            return state
        if item.get("phase") != phase:
            item["phase_started_at"] = time.time()
        item.update(phase=phase, phase_progress=phase_progress, **details)
        if progress is not None:
            item["progress"] = max(item.get("progress") or 0,
                                   min(1, max(0, progress)))
        return state
    modify(change, path)


def item_finished(step: str, *, ok: bool, written: int = 0,
                  path: Path | None = None) -> None:
    def change(state):
        info = state.get(step, {})
        item = info.get("item")
        if not item:
            return state
        seconds = max(0, time.time() - item["started_at"])
        weight = item["weight"]
        entry = dict(item, state="done" if ok else "failed",
                     elapsed_seconds=seconds, finished=_now(), written=written)
        info["items"] = (info.get("items", []) + [entry])[-100:]
        info["completed"] = info.get("completed", 0) + 1
        info["done"] = info.get("done", 0) + int(ok)
        info["failed"] = info.get("failed", 0) + int(not ok)
        info["written"] = info.get("written", 0) + written
        info["completed_weight"] = info.get("completed_weight", 0) + weight
        info.update(current=None, item=None)
        if ok and item.get("timing_key"):
            timing = state.setdefault("timing", {}).setdefault(
                item["timing_key"], {"seconds": 0, "weight": 0, "samples": 0})
            timing.update(seconds=timing["seconds"] + seconds,
                          weight=timing["weight"] + weight,
                          samples=timing["samples"] + 1)
        return state
    modify(change, path)


def snapshot(data: dict, now: float | None = None) -> dict:
    """Derive elapsed times, weighted completion and explicitly approximate ETAs."""
    # Work on a copy so renderers never mutate a caller's status fixture.
    data = json.loads(json.dumps(data))
    now = time.time() if now is None else now
    run = data.get("run", {})
    terminal = run.get("state") in ("finished", "failed", "interrupted")
    stopped_at = run.get("finished_at") if terminal else None
    if run.get("started_at") is not None:
        run["elapsed_seconds"] = max(
            0, (run.get("finished_at") or now) - run["started_at"])
    fractions = []
    etas = []
    for step in run.get("steps", ["transcribe", "summarize", "cleanup"]):
        info = data.get(step, {})
        if not info:
            continue
        if info.get("started_at") is not None:
            info["elapsed_seconds"] = max(
                0, (info.get("finished_at") or now) - info["started_at"])
        item = info.get("item") or {}
        fraction = item.get("progress") or 0
        eta = None
        basis = "checkpoints"
        if item:
            item_now = item.get("finished_at") or stopped_at or now
            elapsed = max(0, item_now - item["started_at"])
            item["elapsed_seconds"] = elapsed
            item["phase_elapsed_seconds"] = max(0, item_now - item["phase_started_at"])
            expected = item.get("expected_seconds")
            if expected and item.get("phase_progress") is None:
                fraction = max(fraction, min(.95, elapsed / expected))
                eta = max(0, expected - elapsed)
                basis = "previous successful files (estimate)"
            elif fraction >= .1 and elapsed >= 2:
                eta = elapsed * (1 - fraction) / fraction
                basis = "measured checkpoints / audio position (estimate)"
            item.update(progress_percent=round(fraction * 100, 1),
                        eta_seconds=eta, estimate_basis=basis)
        completed = info.get("completed", info.get("done", 0) + info.get("failed", 0))
        total = info.get("total")
        weight = info.get("total_weight")
        if info.get("state") == "done":
            progress = 1.0
            eta = 0
        elif info.get("state") == "skipped":
            progress = 0.0
        elif total is None:
            progress = None
        elif not total:
            progress = 1.0
        elif weight:
            progress = min(1, (info.get("completed_weight", 0)
                               + (item.get("weight", 0) * fraction)) / weight)
        else:
            progress = min(1, (completed + fraction) / total)
        if info.get("finished_at") is not None:
            eta = 0
            if info.get("state") != "done" and info.get("progress_at_finish") is not None:
                progress = info["progress_at_finish"] / 100
        # Estimate remaining queue work from observed processing rate.
        if item and eta is not None and weight:
            spent_weight = info.get("completed_weight", 0) + item["weight"]
            remaining = max(0, weight - spent_weight)
            rate = (elapsed + eta) / item["weight"]
            eta += remaining * rate
        info.update(progress_percent=round(progress * 100, 1) if progress is not None else None,
                    eta_seconds=eta, estimate_basis=basis)
        fractions.append(progress)
        etas.append(eta)
    run["progress_percent"] = (round(sum(p or 0 for p in fractions)
                                     / len(fractions) * 100, 1) if fractions else None)
    run["eta_seconds"] = (sum(etas) if etas and all(e is not None for e in etas) else None)
    if terminal:
        run["eta_seconds"] = 0
    if run.get("state") == "finished" and run.get("exit") == 0:
        run["progress_percent"] = 100
    return data


def refresh(resources: dict | None = None, path: Path | None = None) -> None:
    """Heartbeat, including rolling CPU/RAM samples and peak values."""
    def change(state):
        if resources:
            previous = state.get("resources", {})
            history = previous.get("history", []) + [{
                "time": time.time(),
                "cpu_percent": resources.get("process", {}).get("cpu_percent"),
                "rss_bytes": resources.get("process", {}).get("rss_bytes"),
                "system_cpu_percent": resources.get("system", {}).get("cpu_percent"),
            }]
            resources["history"] = history[-90:]
            resources["peak_rss_bytes"] = max(
                previous.get("peak_rss_bytes", 0),
                resources.get("process", {}).get("rss_bytes") or 0)
            resources["peak_cpu_percent"] = max(
                previous.get("peak_cpu_percent", 0),
                resources.get("process", {}).get("cpu_percent") or 0)
            state["resources"] = resources
        state["heartbeat_at"] = time.time()
        return state
    modify(change, path)
