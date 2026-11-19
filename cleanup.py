#!/usr/bin/env python3
"""Recycle old recordings only after verifying their transcript and linked summaries.

Retention is per recording source: a ``config.RecordingSource`` carries its
own ``trash_after_days`` (``None`` disables recycling for that source), while
legacy plain ``Path`` sources have no configured policy and therefore get
``DEFAULT_RETENTION_DAYS`` (``None``: recycling disabled, strictly opt-in).
Each recording is compared against its own source's cutoff, and that same
cutoff is revalidated natively by the Windows recycle step.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo

from config import ConfigError, RecordingSource, load_config
from diagnostics import configure, redact
from recording_identity import fingerprint, sha256_file
import recorder as recorder_device
import status
from transcriber import (AUDIO_EXTENSIONS, Meta, format_clock, format_duration,
                         format_time_of_day, note_stem, probe_metadata, sanitize_filename)
from windows_trash import delete_windows_file, recycle_recording

LOG = logging.getLogger("recordings.cleanup")
AGE = timedelta(days=7)
#: Retention for legacy ``Path`` sources without a configured policy:
#: ``None`` disables recycling — deletion of recordings is strictly opt-in.
DEFAULT_RETENTION_DAYS = None
HASH = re.compile(r"[0-9a-fA-F]{64}")


def retention_cutoff(now: datetime, days: float) -> datetime:
    """Return ``now - days``; invalid or overflowing retentions fail closed."""
    if (isinstance(days, bool) or not isinstance(days, (int, float))
            or not math.isfinite(days) or days <= 0):
        raise ValueError(
            f"retention must be a positive finite number of days (got {days!r})")
    try:
        return now - timedelta(days=days)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"retention {days!r} days cannot produce a cutoff: {exc}") from exc


def source_policies(sources: list[Path | RecordingSource]) -> dict[Path, RecordingSource]:
    """Normalize sources to per-folder retention policies keyed by absolute path.

    Legacy ``Path`` entries get ``DEFAULT_RETENTION_DAYS`` (``None``:
    recycling disabled unless a policy is configured).  When the same folder
    appears more than once, a disabled source wins outright; otherwise the
    longest retention wins, so deduplication can never bypass a policy.
    Paths stay logical (``Path.absolute()``, never ``resolve()``): normalizing
    symlinks must not hide the symlink veto.  ``discover`` sources have no
    folder and are handled by :func:`clean_device_recordings` instead.
    """
    policies: dict[Path, RecordingSource] = {}
    for source in sources:
        if isinstance(source, RecordingSource):
            if source.discover:
                # Device recordings are verified against notes separately
                # (clean_device_recordings); they have no folder to scan.
                continue
            entry = RecordingSource(Path(source.path).absolute(),
                                    source.trash_after_days)
        else:
            entry = RecordingSource(Path(source).absolute(), DEFAULT_RETENTION_DAYS)
        current = policies.get(entry.path)
        if current is None or entry.trash_after_days is None:
            policies[entry.path] = entry  # first policy seen, or disabled wins
        elif (current.trash_after_days is not None
                and entry.trash_after_days > current.trash_after_days):
            policies[entry.path] = entry  # longest retention wins
    return policies


def retention_window(days: float | None) -> str:
    """Human-readable retention window text, never a hard-coded age."""
    if days is None:
        return "the configured retention window"
    number = float(days)
    return f"the {int(number) if number.is_integer() else repr(number)}-day retention window"


@dataclass
class Note:
    path: Path
    meta: dict
    body: str
    signature: tuple


def load_note(path: Path) -> Note | None:
    """Accept the pipeline's flat frontmatter; ambiguity/malformed YAML is a veto."""
    try:
        if path.is_symlink():
            return None
        before = fingerprint(path.stat())
        text = path.read_text(encoding="utf-8")
        if fingerprint(path.stat()) != before:
            return None
    except (OSError, UnicodeError):
        return None
    match = re.fullmatch(r"---\n(.*?)\n---(?:\n|$)(.*)", text, re.DOTALL)
    if not match:
        return None
    meta = {}
    for line in match[1].splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        pair = re.fullmatch(r"([A-Za-z_][\w-]*):\s*(.*)", line)
        if not pair or pair[1] in meta:
            return None
        value = pair[2]
        if value.startswith('"'):
            try:
                value = json.loads(value)
            except ValueError:
                return None
            if not isinstance(value, str):
                return None
        elif value.startswith("'"):
            if not value.endswith("'") or len(value) < 2:
                return None
            value = value[1:-1].replace("''", "'")
        meta[pair[1]] = value
    return Note(path, meta, match[2], before)


def has_content(body: str) -> bool:
    return any(line.strip() and not line.lstrip().startswith(("#", "Recorded on "))
               for line in body.splitlines())


def index_notes(folder: Path) -> tuple[dict, dict]:
    transcripts, summaries = defaultdict(list), defaultdict(list)
    for path in sorted(folder.glob("*.md")):
        note = load_note(path)
        if note is None or not has_content(note.body):
            continue
        if note.meta.get("type") == "recording/transcript":
            transcripts[note.meta.get("source", "")].append(note)
        elif note.meta.get("type") == "recording/summary":
            summaries[note.meta.get("source", "")].append(note)
    return transcripts, summaries


def linked_summary(note: Note, transcript: Note, vault: Path | None) -> bool:
    if note.meta.get("source") != transcript.path.name:
        return False
    link = re.fullmatch(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]",
                        note.meta.get("prev", ""))
    if not link:
        return False
    targets = {transcript.path.name, transcript.path.stem}
    if vault is not None:
        try:
            relative = transcript.path.absolute().relative_to(vault.absolute())
            targets.update((relative.as_posix(), relative.with_suffix("").as_posix()))
        except ValueError:
            pass
    return link[1].replace("\\", "/") in targets


def matching_times(note: Note, meta: Meta) -> bool:
    if meta.started_at is None or meta.ended_at is None or meta.duration is None:
        return False
    expected_stem = sanitize_filename(note_stem(meta.started_at, meta.duration, meta.started_at))
    stem = note.path.stem
    suffix = stem[len(expected_stem) + 1:] if stem.startswith(expected_stem + " ") else ""
    if stem != expected_stem and not (suffix.isdigit() and int(suffix) >= 2):
        return False
    expected = {
        "recorded": format_clock(meta.started_at),
        "start_time": format_time_of_day(meta.started_at),
        "end_time": format_time_of_day(meta.ended_at),
        "duration": format_duration(meta.duration),
    }
    if any(note.meta.get(key) != value for key, value in expected.items()):
        return False
    try:
        for key, value in (("recording_started_at", meta.started_at),
                           ("recording_ended_at", meta.ended_at)):
            if key in note.meta and datetime.fromisoformat(note.meta[key]) != value:
                return False
        if "recording_duration_seconds" in note.meta and not math.isclose(
                float(note.meta["recording_duration_seconds"]), meta.duration, abs_tol=.01):
            return False
    except (ValueError, TypeError):
        return False
    return True


@dataclass
class Decision:
    path: Path
    action: str = "kept"
    reason: str = ""
    code: str = ""
    size: int = 0
    digest: str | None = None
    signature: tuple = ()
    transcript: Note | None = None
    summaries: list[Note] = field(default_factory=list)
    checks: dict = field(default_factory=dict)
    source: Path | None = None
    retention_days: float | None = None
    cutoff: datetime | None = None
    #: Display name overriding ``path.name`` (device recordings are shown
    #: by their file name, not their pseudo Windows path).
    label: str | None = None

    def keep(self, code: str, reason: str):
        self.action = "kept"
        self.code, self.reason = code, reason
        return self

    @property
    def name(self) -> str:
        return self.label or self.path.name

    def report(self) -> dict:
        return {
            "file": self.name, "action": self.action, "reason": self.reason,
            "reason_code": self.code, "bytes": self.size, "checks": self.checks,
            "sha256": self.digest,
            "source": str(self.source) if self.source else None,
            "retention_days": self.retention_days,
            "cutoff": self.cutoff.isoformat() if self.cutoff else None,
            "transcript": str(self.transcript.path) if self.transcript else None,
            "summaries": [str(note.path) for note in self.summaries],
        }


def evaluate(path: Path, transcripts: dict, summaries: dict, tz: ZoneInfo,
             cutoff: datetime, vault: Path | None = None, progress=None,
             source: Path | None = None,
             retention_days: float | None = None) -> Decision:
    """Cheap names/times first, then the complete hash, then linked summaries."""
    decision = Decision(path, source=source, retention_days=retention_days, cutoff=cutoff)
    if path.is_symlink():
        return decision.keep("symlink", "Recording is a symlink")
    stat = path.stat()
    decision.signature, decision.size = fingerprint(stat), stat.st_size
    decision.checks["old_modification_time"] = stat.st_mtime < cutoff.timestamp()
    if not decision.checks["old_modification_time"]:
        return decision.keep("too_recent", f"Modified within {retention_window(retention_days)}")
    candidates = transcripts.get(path.name, [])
    decision.checks["source_filename"] = bool(candidates)
    if not candidates:
        return decision.keep("no_transcript", "No nonempty transcript with this source filename")
    if progress:
        progress("checking recording times", progress=.1)
    meta = probe_metadata(path, tz)
    if (meta.duration is None or not math.isfinite(meta.duration) or meta.duration <= 0
            or meta.started_at is None or meta.ended_at is None):
        return decision.keep("metadata_unavailable", "Recording date/duration could not be verified")
    decision.checks["old_recording_end"] = meta.ended_at < cutoff
    if not decision.checks["old_recording_end"]:
        return decision.keep("too_recent",
                             f"Recording ended within {retention_window(retention_days)}")
    candidates = [note for note in candidates if matching_times(note, meta)]
    decision.checks["transcript_times_and_name"] = bool(candidates)
    if not candidates:
        return decision.keep("times_mismatch", "Transcript filename or recording times/duration do not match")
    hashed = [note for note in candidates if HASH.fullmatch(note.meta.get("recording_sha256", ""))]
    if not hashed:
        return decision.keep("missing_hash", "Matching transcript has no valid recording SHA-256")
    sized = []
    for note in hashed:
        try:
            if int(note.meta.get("recording_size_bytes", stat.st_size)) == stat.st_size:
                sized.append(note)
        except ValueError:
            pass
    if not sized:
        return decision.keep("size_mismatch", "Transcript recording byte size does not match")
    if progress:
        progress("verifying recording SHA-256", progress=.2)

    def hash_progress(done, total):
        if progress:
            progress("verifying recording SHA-256", progress=.2 + .4 * done / max(total, 1),
                     phase_progress=done / max(total, 1), bytes_hashed=done, input_bytes=total)

    decision.digest = sha256_file(path, hash_progress)
    if fingerprint(path.stat()) != decision.signature:
        return decision.keep("changed", "Recording changed during verification")
    candidates = [note for note in sized
                  if note.meta["recording_sha256"].lower() == decision.digest]
    decision.checks["sha256"] = bool(candidates)
    if not candidates:
        return decision.keep("hash_mismatch", "Recording SHA-256 differs from the transcript")
    if progress:
        progress("checking linked summaries", progress=.65)
    decision.transcript, decision.summaries = linked_evidence(
        candidates, summaries, vault, stat.st_size)
    if decision.transcript is not None:
        decision.checks["linked_summaries"] = True
        decision.action = "eligible"
        decision.reason = "Age, filename, times, SHA-256 and linked summaries verified"
        decision.code = "verified"
        return decision
    decision.checks["linked_summaries"] = False
    return decision.keep("no_summary", "No nonempty summary with matching source and prev link")


def linked_evidence(candidates: list[Note], summaries: dict, vault: Path | None,
                    size: int) -> tuple[Note | None, list[Note]]:
    """Find a candidate transcript whose linked summaries prove a recording.

    ``candidates`` are transcripts whose name/times/hash already match; a
    transcript qualifies when its recorded size fits and it has a nonempty
    summary linked back to it.
    """
    for transcript in candidates:
        try:
            if ("recording_size_bytes" in transcript.meta
                    and int(transcript.meta["recording_size_bytes"]) != size):
                continue
        except ValueError:
            continue
        linked = [note for note in summaries.get(transcript.path.name, [])
                  if linked_summary(note, transcript, vault)]
        if linked:
            return transcript, linked
    return None, []


def evidence_unchanged(decision: Decision) -> bool:
    if fingerprint(decision.path.stat()) != decision.signature or decision.path.is_symlink():
        return False
    # Reject changes even if a note was only edited innocuously during hashing.
    for note in [decision.transcript, *decision.summaries]:
        if note is None:
            return False
        current = load_note(note.path)
        if (current is None or current.signature != note.signature
                or current.meta != note.meta or current.body != note.body):
            return False
    return True


def evaluate_device_recording(recording: recorder_device.DeviceRecording,
                              transcripts: dict, summaries: dict, tz: ZoneInfo,
                              cutoff: datetime, vault: Path | None = None,
                              progress=None, retention_days: float | None = None,
                              source: Path | None = None) -> Decision:
    """Verify one recording that sits on the USB voice recorder.

    Reading the device is expensive, so every check that runs without the
    file content comes first: age (from the device listing), transcript
    name, recorded SHA-256 field and byte size, and the linked summaries.
    Only when all of those say the recording should be recycled is it
    copied off the device once — the copy then provides the metadata probe
    and the SHA-256, and the delete step re-verifies the original file
    natively on the device before removing it permanently (the device is
    removable media: Windows never offers the Recycle Bin there).
    """
    decision = Decision(Path(recording.windows_path), label=recording.name,
                        source=source, retention_days=retention_days, cutoff=cutoff)
    decision.checks["old_modification_time"] = recording.mtime < cutoff.timestamp()
    if not decision.checks["old_modification_time"]:
        return decision.keep("too_recent",
                             f"Modified within {retention_window(retention_days)}")
    candidates = transcripts.get(recording.name, [])
    decision.checks["source_filename"] = bool(candidates)
    if not candidates:
        return decision.keep("no_transcript",
                             "No nonempty transcript with this source filename")
    hashed = [note for note in candidates if HASH.fullmatch(
        note.meta.get("recording_sha256", ""))]
    if not hashed:
        return decision.keep("missing_hash",
                             "Matching transcript has no valid recording SHA-256")
    sized = []
    for note in hashed:
        try:
            if int(note.meta.get("recording_size_bytes", recording.size)) == recording.size:
                sized.append(note)
        except ValueError:
            pass
    if not sized:
        return decision.keep("size_mismatch",
                             "Transcript recording byte size does not match")
    if progress:
        progress("checking linked summaries", progress=.1)
    transcript, linked = linked_evidence(sized, summaries, vault, recording.size)
    if transcript is None:
        decision.checks["linked_summaries"] = False
        return decision.keep("no_summary",
                             "No nonempty summary with matching source and prev link")
    decision.transcript, decision.summaries = transcript, linked

    # All note-side checks passed: fetch the file content once and verify it.
    if progress:
        progress("copying recording for verification", progress=.3)
    temp = recorder_device.copy_recording(
        recording, recorder_device.TEMP_DIR / "verify")
    try:
        decision.checks["copied_for_verification"] = True
        verified = evaluate(temp, transcripts, summaries, tz, cutoff, vault,
                            progress, source=source, retention_days=retention_days)
        decision.checks.update(verified.checks)
        decision.size = verified.size
        decision.digest = verified.digest
        decision.signature = verified.signature
        if verified.action != "eligible":
            decision.action, decision.code = verified.action, verified.code
            decision.reason = verified.reason
            return decision
        decision.checks["evidence_unchanged"] = evidence_unchanged(verified)
        if not decision.checks["evidence_unchanged"]:
            return decision.keep(
                "changed", "Recording or transcript/summary changed; recording kept")
        decision.action = "eligible"
        decision.reason = ("Age, filename, times, SHA-256 and linked summaries "
                           "verified")
        decision.code = "verified"
        return decision
    finally:
        temp.unlink(missing_ok=True)  # scratch copy; the device keeps the original


def clean_device_recordings(entries: list[tuple[RecordingSource,
                                                   recorder_device.RecorderDevice,
                                                   list[recorder_device.DeviceRecording],
                                                   datetime | None]],
                            transcripts: dict, summaries: dict, tz: ZoneInfo, *,
                            vault: Path | None, dry_run: bool) -> tuple[int, int]:
    """Evaluate and recycle recordings found on discovered recorder devices.

    ``entries`` holds ``(source, device, recordings, cutoff)`` per
    discovered device.  Returns ``(recycled, failed)`` counts; every
    decision is recorded like the folder-based ones.
    """
    recycled = failed = 0
    for source, device, recordings, cutoff in entries:
        for recording in recordings:
            if not dry_run:
                status.item_started("cleanup", recording.name,
                                    recording=recording.windows_path,
                                    source=device.name)
            report_progress = (None if dry_run else
                               lambda phase, **details:
                               status.item_progress("cleanup", phase, **details))
            decision = Decision(Path(recording.windows_path), label=recording.name,
                                source=Path(device.name),
                                retention_days=source.trash_after_days,
                                cutoff=cutoff)
            try:
                if source.trash_after_days is None:
                    decision.keep("retention_disabled",
                                  "Recycling is disabled for this source")
                else:
                    decision = evaluate_device_recording(
                        recording, transcripts, summaries, tz, cutoff, vault,
                        report_progress, retention_days=source.trash_after_days,
                        source=Path(device.name))
                if decision.action == "eligible":
                    if dry_run:
                        decision.action = "would_recycle"
                        recycled += 1
                        LOG.info("Would recycle: %s (transcript %s; %s linked summaries)",
                                 decision.name, decision.transcript.path.name,
                                 len(decision.summaries))
                    else:
                        decision.action = "recycling"
                        record_decision(decision)
                        status.item_progress(
                            "cleanup", "deleting verified recording", progress=.8,
                            transcript=str(decision.transcript.path),
                            summaries=[str(note.path) for note in decision.summaries],
                            sha256_verified=True)
                        delete_windows_file(recording.windows_path,
                                            decision.digest, decision.size, cutoff)
                        decision.action = "recycled"
                        recycled += 1
                        LOG.info("Recycled (deleted): %s", decision.name)
                if decision.action == "kept":
                    LOG.info("Kept: %s (%s)", decision.name, decision.reason)
                if not dry_run:
                    record_decision(decision)
                    status.item_progress("cleanup", decision.action, progress=1,
                                         action=decision.action, reason=decision.reason)
                    status.item_finished("cleanup", ok=True)
            except Exception as exc:
                failed += 1
                message = redact(str(exc) or type(exc).__name__)
                LOG.error("Cleanup failed for %s: %s", decision.name, message)
                decision.action, decision.reason, decision.code = "failed", message, "error"
                if not dry_run:
                    record_decision(decision)
                    status.add_step_error("cleanup", recording.name, message)
                    status.item_finished("cleanup", ok=False)
    return recycled, failed


def record_decision(decision: Decision) -> None:
    """Persist every outcome, not only the generic step's last 100 items."""
    report = decision.report()

    def change(data):
        info = data.setdefault("cleanup", {})
        entries = [entry for entry in info.get("decisions", []) if entry["file"] != report["file"]]
        info["decisions"] = entries + [report]
        info["recycled"] = sum(entry["action"] == "recycled" for entry in info["decisions"])
        info["kept"] = sum(entry["action"] == "kept" for entry in info["decisions"])
        info["bytes_recycled"] = sum(entry["bytes"] for entry in info["decisions"]
                                     if entry["action"] == "recycled")
        return data
    status.modify(change)


def clean_recordings(sources: list[Path | RecordingSource], notes: Path, tz: ZoneInfo, *,
                     vault: Path | None = None, dry_run: bool = False,
                     now: datetime | None = None) -> int:
    """Recycle recordings per source policy; legacy ``Path`` lists still work.

    Every recording is compared against its own source's cutoff, and that
    same cutoff is passed to the native recycle step for revalidation.
    Sources with ``trash_after_days=None`` are still scanned, but every file
    is kept with ``retention_disabled`` and never hashed, probed or recycled.
    """
    current = now or datetime.now(timezone.utc)
    policies = source_policies(sources)
    # Validate every retention before scanning or writing any status: a bad
    # age must fail closed with no actions at all.
    cutoffs = {path: None if source.trash_after_days is None
               else retention_cutoff(current, source.trash_after_days)
               for path, source in policies.items()}
    owners: dict[Path, Path] = {}
    for folder, source in policies.items():
        if not source.path.is_dir():
            continue
        for path in source.path.iterdir():
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
                owners[path.absolute()] = folder
    recordings = sorted(owners)
    # Discover recorder devices before any status write: a bad retention or
    # a discovery failure must fail closed with no actions at all.
    device_entries: list[tuple[RecordingSource, recorder_device.RecorderDevice,
                               list[recorder_device.DeviceRecording],
                               datetime | None]] = []
    for source in sources:
        if not (isinstance(source, RecordingSource) and source.discover):
            continue
        cutoff = (None if source.trash_after_days is None
                  else retention_cutoff(current, source.trash_after_days))
        try:
            device = recorder_device.discover_recorder()
        except Exception as exc:
            LOG.error("Recorder discovery failed (%s); nothing will be "
                      "recycled from the recorder", redact(str(exc)))
            continue
        if device is None:
            LOG.info("Recorder not plugged in; skipping: %s", source.discover)
            continue
        try:
            on_device = recorder_device.list_recordings(device)
        except Exception as exc:
            LOG.error("Listing the recorder failed (%s); nothing will be "
                      "recycled from it", redact(str(exc)))
            continue
        device_entries.append((source, device, on_device, cutoff))
    enabled = {path: cutoff for path, cutoff in cutoffs.items() if cutoff is not None}
    transcripts, summaries = index_notes(notes)
    if not dry_run:
        status.step_started("cleanup", {
            "total": len(recordings) + sum(len(entry[2]) for entry in device_entries),
            "cutoff": min(enabled.values()).isoformat() if enabled else None,
            "cutoffs": {**{str(path): cutoff.isoformat()
                           for path, cutoff in enabled.items()},
                        **{entry[1].name: entry[3].isoformat()
                           for entry in device_entries if entry[3] is not None}},
            "phase": "checking recording evidence", "recycled": 0, "kept": 0,
            "decisions": [], "bytes_recycled": 0, "weight_unit": "recordings",
        })
    recycled = failed = 0
    for path in recordings:
        folder = owners[path]
        policy = policies[folder]
        cutoff = cutoffs[folder]
        if not dry_run:
            status.item_started("cleanup", path.name, recording=str(path),
                                source=str(folder))
        report_progress = (None if dry_run else
                           lambda phase, **details: status.item_progress("cleanup", phase, **details))
        decision = Decision(path, source=folder, retention_days=policy.trash_after_days,
                            cutoff=cutoff)
        try:
            if policy.trash_after_days is None:
                decision.keep("retention_disabled", "Recycling is disabled for this source")
            else:
                decision = evaluate(path, transcripts, summaries, tz, cutoff, vault,
                                    report_progress, source=folder,
                                    retention_days=policy.trash_after_days)
            if decision.action == "eligible":
                if not evidence_unchanged(decision):
                    decision.keep("changed", "Recording or transcript/summary changed; recording kept")
                elif dry_run:
                    decision.action = "would_recycle"
                    recycled += 1
                    LOG.info("Would recycle: %s (transcript %s; %s linked summaries)",
                             path, decision.transcript.path.name, len(decision.summaries))
                else:
                    decision.action = "recycling"
                    record_decision(decision)
                    status.item_progress("cleanup", "moving to Windows Recycle Bin", progress=.8,
                                         transcript=str(decision.transcript.path),
                                         summaries=[str(note.path) for note in decision.summaries],
                                         sha256_verified=True)
                    recycle_recording(path, decision.digest, decision.size, cutoff)
                    decision.action = "recycled"
                    recycled += 1
                    LOG.info("Recycled: %s", path)
            if decision.action == "kept":
                LOG.info("Kept: %s (%s)", path.name, decision.reason)
            if not dry_run:
                record_decision(decision)
                status.item_progress("cleanup", decision.action, progress=1,
                                     action=decision.action, reason=decision.reason)
                status.item_finished("cleanup", ok=True)
        except Exception as exc:
            failed += 1
            message = redact(str(exc) or type(exc).__name__)
            LOG.error("Cleanup failed for %s: %s", path.name, message)
            decision.action, decision.reason, decision.code = "failed", message, "error"
            if not dry_run:
                record_decision(decision)
                status.add_step_error("cleanup", path.name, message)
                status.item_finished("cleanup", ok=False)
    device_recycled, device_failed = clean_device_recordings(
        device_entries, transcripts, summaries, tz,
        vault=vault, dry_run=dry_run)
    recycled += device_recycled
    failed += device_failed
    if not dry_run:
        status.step_finished("cleanup", ok=not failed)
    print(f"recycled: {recycled}" + (" (dry run)" if dry_run else ""), flush=True)
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="verify eligibility without moving any files")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--tz", help="override TRANSCRIBER_TZ")
    parser.add_argument("--config", help="path to config.yaml (default: TRANSCRIBER_CONFIG, "
                                         "then the platform default config location)")
    args = parser.parse_args(argv)
    configure(verbose=args.verbose, quiet=args.quiet)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        parser.error(f"invalid configuration: {exc}")
    environ = cfg.environment(os.environ)
    # The YAML config only fills gaps: variables already present in the
    # environment (usually set by run.py) keep overriding it.
    for key, value in environ.items():
        os.environ.setdefault(key, value)

    def setting(key: str) -> str:
        """Effective value: config-resolved first, then the raw environment.

        ``Config.environment`` omits keys the configuration does not manage
        (e.g. TRANSCRIPTS_DIR when no config file sets it), so legacy
        env-only invocations must fall back to the process environment.
        """
        return environ.get(key) or os.environ.get(key) or ""

    # run.cleanup is normally gated by run.py; a directly invoked cleanup
    # respects the same global switch instead of acting against it.
    if environ.get("TRANSCRIBER_CLEANUP_ENABLED", "1") == "0":
        print("cleanup is disabled by configuration (run.cleanup: false); nothing to do",
              flush=True)
        return 0
    sources = list(cfg.recording_sources(os.environ))
    if not sources or not setting("TRANSCRIPTS_DIR"):
        parser.error("no recording sources or transcripts dir: configure sources and "
                     "transcripts_dir (or set TRANSCRIBER_SOURCE and TRANSCRIPTS_DIR)")
    tz_name = args.tz or environ.get("TRANSCRIBER_TZ", "UTC")
    try:
        tz = ZoneInfo(tz_name)
    except Exception as exc:
        parser.error(f"invalid time zone {tz_name!r}: {exc}")
    return clean_recordings(sources, Path(setting("TRANSCRIPTS_DIR")), tz,
                            vault=Path(setting("VAULT_DIR")) if setting("VAULT_DIR") else None,
                            dry_run=args.dry_run)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        LOG.error("Cleanup failed: %s", redact(str(exc)))
        sys.exit(1)
