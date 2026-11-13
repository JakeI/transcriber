#!/usr/bin/env python3
"""Transcribe Windows Sound Recorder audio files into Obsidian markdown notes.

For every audio file in the recordings folder that does not yet have a
transcript note, runs Whisper (via faster-whisper) and writes one markdown
note per recording.  There is no state file: each run inspects the file
system.  A transcript note belongs to a recording via its frontmatter
`source` field, so notes are only skipped while they still exist — deleted
notes are simply recreated on the next run.

Configuration comes from environment variables (set in run.sh):
- TRANSCRIBER_SOURCE   folders to scan for audio files (':'-separated)
- TRANSCRIPTS_DIR      folder the transcript notes are written to
- TRANSCRIBER_MODEL    whisper model size (tiny, base, small, medium, large-v3)
- TRANSCRIBER_TZ       IANA time zone for timestamps
- TRANSCRIBER_LANGUAGE optional forced language code (de, en, ...)
- TRANSCRIBER_ENGINE  transcription engine: local (faster-whisper, default)
                      or kit (KIT KI-Toolbox hosted API, key in
                      ~/.config/transcriber/kit-api-key)
- TRANSCRIBER_DIARIZATION  set to 0 to skip speaker diarization (default on)

Timestamps: the embedded media `creation_time` is the moment the recording
ENDED, so the recording start is computed as end minus duration.  Titles and
readable times use the 24-hour `HH:MM` form; file names cannot contain ':'
and therefore use compact `HHMM` / `HHMMSS` numbers instead.

The version (a git tag of the current commit if present, otherwise the short
git hash) is recorded in each note as `transcriber_version`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from diagnostics import configure, redact
import status

AUDIO_EXTENSIONS = {".m4a", ".wav", ".mp3", ".wma", ".flac", ".ogg", ".opus",
                    ".mka"}

# Segments are merged into one paragraph when the silence between them is
# shorter than this many seconds.
PARAGRAPH_GAP = 2.0

NOTE_PREFIX = "Transcript from "
LOG = logging.getLogger("recordings.transcriber")
VERBOSE = False


def log(msg: str) -> None:
    LOG.info(msg)


def result(msg: str) -> None:
    """Final count line; always printed, even in quiet mode."""
    print(msg, flush=True)


def die(msg: str, code: int = 1) -> None:
    LOG.error(msg)
    sys.exit(code)


def resolve(cli_value: str | None, env_name: str, required: bool = False) -> str | None:
    """CLI flag wins over environment variable; empty values count as unset."""
    value = (cli_value or os.environ.get(env_name) or "").strip() or None
    if required and not value:
        die(f"missing configuration: set {env_name} (usually done in run.sh)")
    return value


def recorder_name(source: Path) -> str:
    """Human-readable name of the app that produced a recording."""
    s = str(source)
    if "WindowsSoundRecorder" in s:
        return "Windows Sound Recorder"
    if "StreamTap" in s:
        return "StreamTap"
    return source.name


def format_duration(seconds: float) -> str:
    """Format a duration as H:MM:SS for use in titles and body text."""
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_compact_duration(seconds: float) -> str:
    """Duration as HHMMSS without separators, for use inside file names.

    File names cannot contain ':' and the vault avoids '.' inside times, so
    the compact number form is used there only.
    """
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}{m:02d}{s:02d}"


def format_clock(dt: datetime) -> str:
    """Format a datetime as YYYY-MM-DD HH:MM (24-hour, German standard)."""
    return dt.strftime("%Y-%m-%d %H:%M")


def format_time_of_day(dt: datetime) -> str:
    """Format only the clock time as HH:MM."""
    return dt.strftime("%H:%M")


def sanitize_filename(name: str) -> str:
    """Remove characters Windows/Obsidian do not allow in file names."""
    return re.sub(r'[\\/:*?"<>|]', ".", name).strip()


_VERSION: str | None = None


def version(project: Path | None = None) -> str:
    """Version of the running transcriber.

    Uses the git tag of the current commit if one exists (preferred form
    `v<major>.<minor>`), otherwise the short commit hash. Falls back to
    "unknown" outside a git repository.
    """
    global _VERSION
    if _VERSION is not None:
        return _VERSION
    directory = str(project or Path(__file__).resolve().parent)
    for git_args in (
        ["describe", "--tags", "--exact-match", "HEAD"],
        ["rev-parse", "--short", "HEAD"],
    ):
        try:
            out = subprocess.run(["git", "-C", directory, *git_args],
                                 capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            break
        if out.returncode == 0 and out.stdout.strip():
            _VERSION = out.stdout.strip().splitlines()[0]
            break
    else:
        _VERSION = "unknown"
    LOG.debug("Transcriber version: %s", _VERSION)
    return _VERSION


# ---------------------------------------------------------------------------
# Metadata extraction (ffprobe)
# ---------------------------------------------------------------------------


@dataclass
class Meta:
    duration: float | None
    # Both timezone-aware, converted to the target time zone.  Note:
    # creation_time marks when the recording ENDED; started_at is computed
    # as ended_at minus duration when a duration is available.
    started_at: datetime | None
    ended_at: datetime | None


def probe_metadata(path: Path, tz: ZoneInfo) -> Meta:
    """Read duration and creation_time from an audio file using ffprobe."""
    meta = Meta(duration=None, started_at=None, ended_at=None)
    if shutil.which("ffprobe") is None:
        LOG.warning("ffprobe not found; duration and embedded date unavailable")
        return meta

    started = time.monotonic()
    LOG.debug("Probing metadata: %s (ffprobe=%s)", path, shutil.which("ffprobe"))
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error", "-print_format", "json",
                "-show_format", "-show_streams", str(path),
            ],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout
    except (subprocess.SubprocessError, OSError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        LOG.warning("ffprobe failed for %s: %s", path.name, redact(detail))
        LOG.debug("ffprobe traceback", exc_info=True)
        return meta

    data = json.loads(out or "{}")
    fmt = data.get("format", {})

    duration = fmt.get("duration")
    if duration is None:
        for stream in data.get("streams", []):
            if stream.get("duration"):
                duration = stream["duration"]
                break
    try:
        if duration is not None:
            meta.duration = float(duration)
    except (TypeError, ValueError):
        pass

    # creation_time may live in the container tags or in stream tags.
    # Windows Sound Recorder / StreamTap store the recording END time there.
    creation = fmt.get("tags", {}).get("creation_time")
    if not creation:
        for stream in data.get("streams", []):
            creation = stream.get("tags", {}).get("creation_time")
            if creation:
                break
    if creation:
        meta.ended_at = parse_creation_time(creation, tz)

    # Fall back to the file modification time if there is no embedded date.
    if meta.ended_at is None:
        LOG.debug("No usable creation_time in %s; using file modification time", path.name)
        meta.ended_at = datetime.fromtimestamp(
            path.stat().st_mtime, tz=timezone.utc
        ).astimezone(tz)

    # The start time is what people care about: end minus duration.
    if meta.duration is not None and meta.duration > 0:
        meta.started_at = meta.ended_at - timedelta(seconds=meta.duration)
    else:
        LOG.debug("No duration for %s; treating end time as start time", path.name)
        meta.started_at = meta.ended_at
    LOG.debug("Metadata in %.1fs: duration=%s; creation_time=%s; started=%s; ended=%s",
              time.monotonic() - started, meta.duration, creation,
              meta.started_at, meta.ended_at)
    return meta


def parse_creation_time(value: str, tz: ZoneInfo) -> datetime | None:
    """Parse ffprobe's ISO-8601 creation_time (usually UTC, '...Z')."""
    value = value.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        # ffprobe also writes shorter forms like '2024-01-02 15:36:25'
        for pattern in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
            try:
                dt = datetime.strptime(value, pattern)
                dt = dt.replace(tzinfo=timezone.utc)
                break
            except ValueError:
                continue
        else:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(tz)


# ---------------------------------------------------------------------------
# Transcript notes on disk
# ---------------------------------------------------------------------------


def note_source(path: Path) -> str:
    """The recording a transcript note belongs to (frontmatter `source`)."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        LOG.warning("Cannot read transcript source from %s: %s", path, exc)
        return ""
    m = re.search(r'^source:\s*"?(.+?)"?\s*$', text, re.MULTILINE)
    return m.group(1) if m else ""


def existing_notes(dest: Path) -> dict[str, str]:
    """Map of transcript note file name -> recording it belongs to."""
    notes: dict[str, str] = {}
    if dest.is_dir():
        for note in dest.glob(f"{NOTE_PREFIX}*.md"):
            notes[note.name] = note_source(note)
            LOG.debug("Existing transcript: %s; source=%s", note.name, notes[note.name])
    return notes


def free_variant(dest: Path, stem: str, taken: set[str]) -> Path:
    """First unused file name among stem.md, stem 2.md, stem 3.md, ..."""
    candidate = dest / f"{stem}.md"
    n = 1
    while candidate.name in taken:
        n += 1
        candidate = dest / f"{stem} {n}.md"
    taken.add(candidate.name)
    return candidate


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------


def segments_to_markdown(segments: list[dict], timestamps: bool) -> str:
    """Join transcript segments into paragraphs.

    Segments are dicts with `start`, `end`, `text` and an optional
    `speaker` label.  A new paragraph starts after a silence gap or when
    the speaker changes; speaker changes are marked with bold labels.
    """
    parts: list[str] = []
    buffer: list[str] = []
    last_end = 0.0
    last_speaker: str | None = None

    def flush() -> None:
        if not buffer:
            return
        text = " ".join(part.strip() for part in buffer).strip()
        if text:
            parts.append(text)
        buffer.clear()

    for count, seg in enumerate(segments, 1):
        speaker = seg.get("speaker")
        if buffer and (seg["start"] - last_end > PARAGRAPH_GAP
                       or (speaker and speaker != last_speaker)):
            flush()
        stamp = f"[{format_duration(seg['start'])}] " if timestamps else ""
        label = f"**{speaker}:** " if speaker and speaker != last_speaker else ""
        buffer.append(f"{stamp}{label}{seg['text']}")
        last_end = seg["end"]
        last_speaker = speaker
        LOG.debug("Segment %s: %.1fs-%.1fs (speaker=%s)",
                  count, seg["start"], seg["end"], speaker or "-")
    flush()
    return "\n\n".join(parts).strip()


def apply_diarization(path: str, segments: list[dict],
                      enabled: bool) -> tuple[list[dict], int | None]:
    """Attach speaker labels to segments using the local diarization module.

    Returns the segments and the number of identified speakers (None when
    diarization is disabled or failed; the module itself degrades
    gracefully and then simply returns the segments unchanged).
    """
    if not enabled:
        return segments, None
    try:
        import diarize
    except ImportError as exc:
        LOG.warning("Diarization unavailable: %s", exc)
        return segments, None
    started = time.monotonic()
    labeled = diarize.assign_speakers(path, segments)
    count = diarize.count_speakers(labeled)
    if count:
        LOG.debug("Diarization: %s speaker(s) in %.1fs", count,
                  time.monotonic() - started)
        log(f"  speakers: {count}")
    else:
        LOG.warning("Diarization produced no speaker labels "
                    "(see debug log for the reason)")
    return labeled, (count or None)


def transcribe(path: Path, model_name: str, language: str | None,
               timestamps: bool, engine: str,
               diarization: bool = True) -> tuple[str, str, str, int | None]:
    """Transcribe an audio file.

    Returns (markdown text, detected language, speech model label,
    participant count or None).
    """
    if engine == "kit":
        import engine_kit  # deferred: local engine stays independent

        LOG.debug("Transcribing via KIT toolbox API: %s", path)
        kit = engine_kit.transcribe_kit(str(path), language=language)
        segments = kit["segments"]
        detected = kit.get("language") or "unknown"
        log(f"  detected language: {detected}")
        label = f"kit/{kit.get('model') or 'unknown'}"
    else:
        from faster_whisper import WhisperModel  # deferred: slow import

        started = time.monotonic()
        LOG.debug("Loading Whisper model=%s; device=cpu; compute_type=int8",
                  model_name)
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        LOG.debug("Whisper model loaded in %.1fs; transcribing %s (language=%s)",
                  time.monotonic() - started, path, language or "auto")

        raw_segments, info = model.transcribe(
            str(path), language=language, vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
        detected = info.language or "unknown"
        log(f"  detected language: {detected} "
            f"(probability {info.language_probability:.2f})")
        segments = [{"start": seg.start, "end": seg.end, "text": seg.text}
                    for seg in raw_segments]
        LOG.debug("Whisper finished: %s segments; %.1fs elapsed",
                  len(segments), time.monotonic() - started)
        label = f"local/{model_name}"

    segments, participants = apply_diarization(str(path), segments, diarization)
    return segments_to_markdown(segments, timestamps), detected, label, participants


# ---------------------------------------------------------------------------
# Note writing
# ---------------------------------------------------------------------------


def build_note(title: str, body: str, src: Path, recorder: str,
               started: datetime | None, ended: datetime | None,
               transcribed_str: str, dur_str: str, version_str: str,
               speech_model: str, language: str | None,
               participants: int | None = None) -> str:
    day = started.strftime("%Y-%m-%d") if started else None
    lines = [
        "---",
        "type: recording/transcript",
        f"source: \"{src.name}\"",
        f"recorder: \"{recorder}\"",
        f"recorded: {format_clock(started) if started else 'unknown'}",
    ]
    if started is not None:
        lines.append(f"start_time: {format_time_of_day(started)}")
    if ended is not None:
        lines.append(f"end_time: {format_time_of_day(ended)}")
    if participants is not None:
        lines.append(f"participants: {participants}")
    lines += [
        f"duration: \"{dur_str}\"",
        f"transcribed: {transcribed_str}",
        f"transcriber_version: {version_str}",
        f"speech_model: \"{speech_model}\"",
        f"language: {language or 'auto'}",
        "tags: transcripts/full",
        "---",
        "",
        f"# {title}",
    ]
    if day and started is not None:
        if ended is not None and ended > started:
            lines.append(f"Recorded on [[{day}]] from {format_time_of_day(started)} "
                         f"to {format_time_of_day(ended)} ({dur_str}).")
        else:
            lines.append(f"Recorded on [[{day}]] at {format_time_of_day(started)}.")
    lines.append("")
    if body:
        lines.append(body)
        lines.append("")
    return "\n".join(lines)


def note_title(started: datetime | None, duration: float | None,
               transcribed: datetime) -> str:
    """Human-readable title; readable times use HH:MM colons."""
    if started is not None:
        return (f"Transcript from {format_clock(started)}"
                f" + {format_duration(duration or 0)}")
    return (f"Transcript transcribed on {format_clock(transcribed)}"
            f" + {format_duration(duration or 0)}")


def note_stem(started: datetime | None, duration: float | None,
              transcribed: datetime) -> str:
    """File name stem for the same title; compact HHMM/HHMMSS because file
    names cannot contain ':' and times in names use no separator."""
    if started is not None:
        return (f"Transcript from {started.strftime('%Y-%m-%d')} "
                f"{started.strftime('%H%M')} + {format_compact_duration(duration or 0)}")
    return (f"Transcript transcribed on {transcribed.strftime('%Y-%m-%d')} "
            f"{transcribed.strftime('%H%M')} + {format_compact_duration(duration or 0)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Transcribe Windows Sound Recorder recordings into "
                    "Obsidian markdown notes. Configuration comes from "
                    "environment variables (see module docstring).")
    p.add_argument("--model", default=None,
                   help="override TRANSCRIBER_MODEL")
    p.add_argument("--engine", choices=("local", "kit"), default=None,
                   help="transcription engine: local faster-whisper or the "
                        "KIT KI-Toolbox API (override TRANSCRIBER_ENGINE)")
    p.add_argument("--language", default=None,
                   help="override TRANSCRIBER_LANGUAGE (e.g. 'en', 'de')")
    p.add_argument("--tz", default=None,
                   help="override TRANSCRIBER_TZ (IANA time zone)")
    p.add_argument("--timestamps", action="store_true",
                   help="prefix transcript paragraphs with [H:MM:SS] stamps")
    p.add_argument("--no-diarization", action="store_true",
                   help="skip speaker diarization (otherwise automatic, "
                        "graceful fallback on failure)")
    p.add_argument("--force", action="store_true",
                   help="re-transcribe recordings that already have a note")
    p.add_argument("--dry-run", action="store_true",
                   help="only show what would be transcribed")
    p.add_argument("--quiet", action="store_true",
                   help="suppress progress output; only print the final count")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="show debug diagnostics and error tracebacks")
    args = p.parse_args(argv)
    if args.quiet and args.verbose:
        p.error("--quiet and --verbose cannot be combined")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    global VERBOSE
    VERBOSE = args.verbose
    configure(verbose=args.verbose, quiet=args.quiet)

    source = resolve(None, "TRANSCRIBER_SOURCE", required=True)
    dest = Path(resolve(None, "TRANSCRIPTS_DIR", required=True))
    model_name = resolve(args.model, "TRANSCRIBER_MODEL", required=True)
    engine = (resolve(args.engine, "TRANSCRIBER_ENGINE") or "local").lower()
    if engine not in ("local", "kit"):
        die(f"unknown transcription engine: {engine} (use local or kit)")
    LOG.debug("Engine: %s", engine)
    tz_name = resolve(args.tz, "TRANSCRIBER_TZ", required=True)
    language = resolve(args.language, "TRANSCRIBER_LANGUAGE")

    # TRANSCRIBER_SOURCE may contain several folders, separated by ':'.
    sources = [Path(p) for p in source.split(":") if p.strip()]
    if not sources:
        die("no recordings folders configured in TRANSCRIBER_SOURCE")
    if not args.dry_run:
        dest.mkdir(parents=True, exist_ok=True)
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        die(f"unknown time zone: {tz_name}")

    recordings: list[tuple[Path, str]] = []
    for src_dir in sources:
        LOG.debug("Scanning source folder: %s", src_dir)
        if not src_dir.is_dir():
            LOG.warning("Recordings folder not found, skipping: %s", src_dir)
            continue
        app = recorder_name(src_dir)
        for f in sorted(src_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS:
                recordings.append((f, app))
                LOG.debug("Found recording: %s (%s, %s bytes)", f, app, f.stat().st_size)
    recordings.sort(key=lambda item: item[0])
    if not recordings:
        log("no audio files found in recordings folder(s)")
        result("transcripts: 0")
        return 0

    notes = existing_notes(dest)
    sources_done = set(notes.values())
    for f, _ in recordings:
        LOG.debug("%s: %s", f.name,
                  "forced" if args.force else "skip (existing transcript source matches)"
                  if f.name in sources_done else "pending (no transcript source matches)")
    pending = [(f, app) for f, app in recordings
               if args.force or f.name not in sources_done]
    log(f"{len(pending)} of {len(recordings)} recording(s) to transcribe")
    if args.dry_run:
        for f, app in pending:
            log(f"  would transcribe: {f.name} ({app})")
        result(f"transcripts: {len(pending)} (dry run)")
        return 0

    if not pending:
        result("transcripts: 0")
        return 0

    if engine == "local":
        try:
            import faster_whisper  # noqa: F401  (only check availability)
        except ImportError:
            die("faster-whisper is not installed. Run: uv sync")

    taken = set(notes)
    version_str = version()
    transcribed = 0
    status.step_started("transcribe", {"total": len(pending)})
    try:
        for f, app in pending:
            status.step_progress("transcribe", current=f.name, done=transcribed,
                                 total=len(pending))
            started = time.monotonic()
            log(f"transcribing: {f.name} ({app})")
            meta = probe_metadata(f, tz)
            if meta.duration is None:
                LOG.warning("No duration detected for %s, using 0", f.name)

            now = datetime.now(tz)
            transcribed_str = format_clock(now)
            title = note_title(meta.started_at, meta.duration, now)
            stem = note_stem(meta.started_at, meta.duration, now)

            owned = sorted(name for name, src in notes.items() if src == f.name)
            if owned and args.force:
                dest_path = dest / owned[0]  # overwrite the existing own note
            else:
                dest_path = free_variant(dest, sanitize_filename(stem), taken)

            LOG.debug("Transcript destination: %s", dest_path)
            body, detected, speech_model, participants = transcribe(
                f, model_name, language, args.timestamps, engine,
                diarization=not args.no_diarization
                and os.environ.get("TRANSCRIBER_DIARIZATION", "1") != "0")
            note = build_note(
                title=title,
                body=body,
                src=f,
                recorder=app,
                started=meta.started_at,
                ended=meta.ended_at,
                transcribed_str=transcribed_str,
                dur_str=format_duration(meta.duration or 0),
                version_str=version_str,
                speech_model=speech_model,
                language=language or detected,
                participants=participants,
            )

            tmp = dest_path.with_suffix(".md.tmp")
            tmp.write_text(note, encoding="utf-8")
            tmp.replace(dest_path)

            notes[dest_path.name] = f.name
            transcribed += 1
            log(f"  wrote: {dest_path} ({time.monotonic() - started:.1f}s)")
    except Exception as exc:
        status.step_finished("transcribe", ok=False,
                             extra={"error": redact(str(exc))[:300]})
        raise
    log(f"done: {transcribed} note(s) written")
    result(f"transcripts: {transcribed}")
    status.step_finished("transcribe", ok=True, total=len(pending))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        LOG.error("Interrupted")
        sys.exit(130)
    except Exception as exc:
        LOG.error("Transcriber failed: %s", redact(str(exc)), exc_info=VERBOSE)
        sys.exit(1)
