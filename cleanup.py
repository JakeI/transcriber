#!/usr/bin/env python3
"""Recycle old recordings only after verifying their transcript and linked summaries."""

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

from diagnostics import configure, redact
from recording_identity import fingerprint, sha256_file
import status
from transcriber import (AUDIO_EXTENSIONS, Meta, format_clock, format_duration,
                         format_time_of_day, note_stem, probe_metadata, sanitize_filename)
from windows_trash import recycle_recording

LOG = logging.getLogger("recordings.cleanup")
AGE = timedelta(days=7)
HASH = re.compile(r"[0-9a-fA-F]{64}")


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

    def keep(self, code: str, reason: str):
        self.action = "kept"
        self.code, self.reason = code, reason
        return self

    def report(self) -> dict:
        return {
            "file": str(self.path), "action": self.action, "reason": self.reason,
            "reason_code": self.code, "bytes": self.size, "checks": self.checks,
            "sha256": self.digest,
            "transcript": str(self.transcript.path) if self.transcript else None,
            "summaries": [str(note.path) for note in self.summaries],
        }


def evaluate(path: Path, transcripts: dict, summaries: dict, tz: ZoneInfo,
             cutoff: datetime, vault: Path | None = None, progress=None) -> Decision:
    """Cheap names/times first, then the complete hash, then linked summaries."""
    decision = Decision(path)
    if path.is_symlink():
        return decision.keep("symlink", "Recording is a symlink")
    stat = path.stat()
    decision.signature, decision.size = fingerprint(stat), stat.st_size
    decision.checks["old_modification_time"] = stat.st_mtime < cutoff.timestamp()
    if not decision.checks["old_modification_time"]:
        return decision.keep("too_recent", "Modified within the last seven days")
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
        return decision.keep("too_recent", "Recording ended within the last seven days")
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
    for transcript in candidates:
        try:
            if ("recording_size_bytes" in transcript.meta
                    and int(transcript.meta["recording_size_bytes"]) != stat.st_size):
                continue
        except ValueError:
            continue
        linked = [note for note in summaries.get(transcript.path.name, [])
                  if linked_summary(note, transcript, vault)]
        if linked:
            decision.transcript, decision.summaries = transcript, linked
            decision.checks["linked_summaries"] = True
            decision.action = "eligible"
            decision.reason = "Age, filename, times, SHA-256 and linked summaries verified"
            decision.code = "verified"
            return decision
    decision.checks["linked_summaries"] = False
    return decision.keep("no_summary", "No nonempty summary with matching source and prev link")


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


def clean_recordings(sources: list[Path], notes: Path, tz: ZoneInfo, *,
                     vault: Path | None = None, dry_run: bool = False,
                     now: datetime | None = None) -> int:
    cutoff = (now or datetime.now(timezone.utc)) - AGE
    recordings = sorted({path.absolute() for source in sources if source.is_dir()
                         for path in source.iterdir()
                         if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS})
    transcripts, summaries = index_notes(notes)
    if not dry_run:
        status.step_started("cleanup", {
            "total": len(recordings), "cutoff": cutoff.isoformat(),
            "phase": "checking recording evidence", "recycled": 0, "kept": 0,
            "decisions": [], "bytes_recycled": 0, "weight_unit": "recordings",
        })
    recycled = failed = 0
    for path in recordings:
        if not dry_run:
            status.item_started("cleanup", path.name, recording=str(path))
        report_progress = (None if dry_run else
                           lambda phase, **details: status.item_progress("cleanup", phase, **details))
        decision = Decision(path)
        try:
            decision = evaluate(path, transcripts, summaries, tz, cutoff, vault, report_progress)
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
    args = parser.parse_args(argv)
    configure(verbose=args.verbose, quiet=args.quiet)
    if not os.environ.get("TRANSCRIBER_SOURCE") or not os.environ.get("TRANSCRIPTS_DIR"):
        parser.error("set TRANSCRIBER_SOURCE and TRANSCRIPTS_DIR (usually done in run.sh)")
    sources = [Path(part).expanduser() for part in os.environ["TRANSCRIBER_SOURCE"].split(":") if part]
    return clean_recordings(sources, Path(os.environ["TRANSCRIPTS_DIR"]),
                            ZoneInfo(args.tz or os.environ.get("TRANSCRIBER_TZ", "UTC")),
                            vault=Path(os.environ["VAULT_DIR"]) if os.environ.get("VAULT_DIR") else None,
                            dry_run=args.dry_run)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        LOG.error("Cleanup failed: %s", redact(str(exc)))
        sys.exit(1)
