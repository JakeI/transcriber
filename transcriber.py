#!/usr/bin/env python3
"""Transcribe Windows Sound Recorder, StreamTap and USB voice recorder
audio files into Obsidian markdown notes.

For every audio file in the recordings folder that does not yet have a
transcript note, runs Whisper (via faster-whisper) and writes one markdown
note per recording.  There is no state file: each run inspects the file
system.  A transcript note belongs to a recording via its frontmatter
`source` field, so notes are only skipped while they still exist — deleted
notes are simply recreated on the next run.

Configuration comes from the user-config YAML; legacy environment overrides:
- TRANSCRIBER_SOURCE   folders to scan for audio files (':'-separated)
- TRANSCRIPTS_DIR      folder the transcript notes are written to
- TRANSCRIBER_MODEL    whisper model size (tiny, base, small, medium, large-v3)
- TRANSCRIBER_TZ       IANA time zone for timestamps
- TRANSCRIBER_LANGUAGE optional forced language code (de, en, ...)
- TRANSCRIBER_ENGINE  transcription engine: kit (KIT KI-Toolbox API, default;
                      key in the configured kit.api_key_file)
                      or local (faster-whisper)
- TRANSCRIBER_DIARIZATION  set to 0 to skip speaker diarization (default on)

Timestamps: the embedded media `creation_time` is the moment the recording
STARTED (verified against recordings whose mtime equals creation_time plus
the media duration); the recording end is start plus duration.  Recorders
without tags give the start in their file names (YYYYMMDDHHMMSS.WAV =
voice recorder start, StreamTap_... = StreamTap session stop).  Titles and
readable times use the 24-hour `HH:MM` form; file names cannot contain ':'
and therefore use compact `HHMM` / `HHMMSS` numbers instead.

The version (a git tag of the current commit if present, otherwise the short
git hash) is recorded in each note as `transcriber_version`.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from diagnostics import configure, redact
from recording_identity import fingerprint, sha256_file
import recorder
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
        die(f"missing configuration: set the corresponding config.yaml setting or {env_name}")
    return value


def recorder_name(source: Path) -> str:
    """Human-readable name of the app that produced a recording."""
    s = str(source)
    if "WindowsSoundRecorder" in s:
        return "Windows Sound Recorder"
    if "StreamTap" in s:
        return "StreamTap"
    if s.rstrip("/") == str(recorder.TEMP_DIR):
        return recorder.LABEL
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
    # creation_time marks when the recording STARTED; ended_at is start
    # plus duration when a duration is available.  StreamTap files carry
    # no tag and store the session stop moment in their file name instead,
    # and the file mtime (the file-close time) is only a last fallback.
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
    # It marks when the recording STARTED: for the Windows Sound Recorder
    # recordings checked, the file mtime equals creation_time plus the
    # media duration (plus the brief file-close lag).  ffprobe emits a
    # null tags object for WAV files without tags, hence the `or {}`.
    creation = (fmt.get("tags") or {}).get("creation_time")
    if not creation:
        for stream in data.get("streams", []):
            creation = (stream.get("tags") or {}).get("creation_time")
            if creation:
                break
    if creation:
        meta.started_at = parse_creation_time(creation, tz)

    # Digital voice recorders write no tags either, but name their files
    # YYYYMMDDHHMMSS.WAV where the stamp is the moment the recording
    # STARTED (the mtime is start plus duration plus the file-close lag).
    if meta.started_at is None and meta.ended_at is None:
        recorder_start = recorder_start_time(path, tz)
        if recorder_start is not None:
            LOG.debug("Using voice recorder file name start time for %s: %s",
                      path.name, recorder_start)
            meta.started_at = recorder_start

    # StreamTap writes no tags, but its file names end with the moment the
    # recording session was stopped (the mtime is always slightly later and
    # therefore less exact): StreamTap_YYYYMMDD_HHMMSS[_partN].mp3.
    if meta.started_at is None and meta.ended_at is None:
        streamtap_end = streamtap_end_time(path, tz)
        if streamtap_end is not None:
            LOG.debug("Using StreamTap file name end time for %s: %s",
                      path.name, streamtap_end)
            meta.ended_at = streamtap_end

    # Fall back to the file modification time if there is no better source.
    if meta.started_at is None and meta.ended_at is None:
        LOG.debug("No usable creation_time in %s; using file modification time", path.name)
        meta.ended_at = datetime.fromtimestamp(
            path.stat().st_mtime, tz=timezone.utc
        ).astimezone(tz)

    # Derive whichever side the duration can fill in.
    if meta.duration is not None and meta.duration > 0:
        if meta.started_at is not None and meta.ended_at is None:
            meta.ended_at = meta.started_at + timedelta(seconds=meta.duration)
        elif meta.started_at is None and meta.ended_at is not None:
            meta.started_at = meta.ended_at - timedelta(seconds=meta.duration)
    else:
        LOG.debug("No duration for %s; treating the known time as start and end",
                  path.name)
        if meta.started_at is None and meta.ended_at is not None:
            meta.started_at = meta.ended_at
        elif meta.ended_at is None and meta.started_at is not None:
            meta.ended_at = meta.started_at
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


_STREAMTAP_RE = re.compile(
    r"^StreamTap_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})(?:_part(\d+))?\.mp3$",
    re.IGNORECASE,
)


def streamtap_end_time(path: Path, tz: ZoneInfo) -> datetime | None:
    """End time of a StreamTap recording from its file name.

    StreamTap names files `StreamTap_YYYYMMDD_HHMMSS.mp3` (or
    `..._partN.mp3` for long sessions that were split across files), where
    the stamp is the moment the recording session was stopped.  The stamp is
    therefore the END time of the session; for split sessions each part ends
    before the stamp by the total duration of the later parts, so the parts
    tile the session back to back.
    """
    match = _STREAMTAP_RE.match(path.name)
    if not match:
        return None
    year, month, day, hour, minute, second = (
        int(match.group(i)) for i in range(1, 7))
    try:
        session_end = datetime(year, month, day, hour, minute, second,
                               tzinfo=tz)
    except ValueError:
        LOG.warning("StreamTap file name has an invalid date: %s", path.name)
        return None
    part = int(match.group(7) or 1)
    if part == 1:
        return session_end
    # A later part of a split session: subtract the durations of the parts
    # recorded after this one (they tile the session back to back).
    base = path.name[:path.name.lower().index("_part")]
    later_parts = sorted(
        p for p in path.parent.glob(f"{base}_part*.mp3")
        if (m := _STREAMTAP_RE.match(p.name)) and int(m.group(7) or 1) > part
    )
    remaining = 0.0
    for sibling in later_parts:
        duration = _ffprobe_duration(sibling)
        if duration is None:
            return session_end  # cannot reconstruct; use the session end
        remaining += duration
    return session_end - timedelta(seconds=remaining)


_RECORDER_STAMP_RE = re.compile(
    r"^(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})\.wav$", re.IGNORECASE)


def recorder_start_time(path: Path, tz: ZoneInfo) -> datetime | None:
    """Start time of a voice recorder recording from its file name.

    Digital voice recorders name their recordings ``YYYYMMDDHHMMSS.WAV``
    where the stamp (in the device's local time) is the moment the
    recording started; the file modification time is start plus duration
    plus the brief file-close lag, so the file name is the more exact end
    of the two bounds.
    """
    match = _RECORDER_STAMP_RE.match(path.name)
    if not match:
        return None
    try:
        return datetime(*(int(group) for group in match.groups()), tzinfo=tz)
    except ValueError:
        LOG.warning("Voice recorder file name has an invalid date: %s",
                    path.name)
        return None


def _ffprobe_duration(path: Path) -> float | None:
    """Duration of an audio file in seconds, or None if it cannot be read."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout
        return float(out.strip())
    except (subprocess.SubprocessError, OSError, ValueError):
        return None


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


def note_sizes_by_source(dest: Path) -> dict[str, set[int]]:
    """Map of recording source file name -> recording byte sizes in notes.

    Used to decide whether a device recording still needs to be pulled:
    recorders may reuse file names (e.g. after the device is wiped), so a
    source name alone does not prove a note describes the same recording.
    """
    sizes: dict[str, set[int]] = {}
    if dest.is_dir():
        for note in dest.glob(f"{NOTE_PREFIX}*.md"):
            source = note_source(note)
            if not source:
                continue
            match = re.search(
                r'^recording_size_bytes:\s*"?(\d+)"?\s*$',
                note.read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
            if match:
                sizes.setdefault(source, set()).add(int(match.group(1)))
    return sizes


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

    Time codes give the summarizer (and readers) orientation: with
    `--timestamps` each paragraph starts with its `[H:MM:SS]` start time;
    whenever diarization labelled the speakers, each speaker paragraph
    starts with its `[H:MM:SS-H:MM:SS]` time range even without
    `--timestamps`.
    """
    parts: list[str] = []
    buffer: list[str] = []
    last_end = 0.0
    last_speaker: str | None = None
    has_speakers = any(seg.get("speaker") for seg in segments)
    paragraph: dict = {"start": None, "end": None, "speaker": None,
                       "timing_unreliable": False, "words": 0}

    def flush() -> None:
        if not buffer:
            return
        text = " ".join(part.strip() for part in buffer).strip()
        if text:
            start = paragraph["start"]
            end = paragraph["end"]
            if paragraph["timing_unreliable"]:
                prefix = ""
            elif timestamps and start is not None:
                prefix = f"[{format_duration(start)}] "
            elif paragraph["speaker"] and start is not None:
                prefix = (f"[{format_duration(start)}-{format_duration(end)}] "
                          if end is not None and end >= start else "")
            else:
                prefix = ""
            parts.append(prefix + text)
        buffer.clear()
        paragraph["start"] = paragraph["end"] = paragraph["speaker"] = None
        paragraph["timing_unreliable"] = False
        paragraph["words"] = 0

    for count, seg in enumerate(segments, 1):
        speaker = seg.get("speaker") or ("Unknown speaker" if has_speakers else None)
        sentence_ended = bool(buffer and re.search(r'[.!?][»"’”)]?$', buffer[-1]))
        long_paragraph = (paragraph["words"] >= 100 and sentence_ended)
        if buffer and (seg["start"] - last_end > PARAGRAPH_GAP
                       or (speaker and speaker != last_speaker) or long_paragraph):
            flush()
        if not seg.get("timing_unreliable"):
            if paragraph["start"] is None:
                paragraph["start"] = seg["start"]
            paragraph["end"] = seg["end"]
        elif seg.get("speaker_assignment") != "context":
            paragraph["timing_unreliable"] = True
        if speaker:
            paragraph["speaker"] = speaker
        label = f"**{speaker}:** " if speaker and not buffer else ""
        buffer.append(f"{label}{seg['text']}")
        paragraph["words"] += len(seg["text"].split())
        last_end = seg["end"]
        last_speaker = speaker
        LOG.debug("Segment %s: %.1fs-%.1fs (speaker=%s)",
                  count, seg["start"], seg["end"], speaker or "-")
    flush()
    return "\n\n".join(parts).strip()


def apply_diarization(path: str, segments: list[dict],
                        enabled: bool, progress=None, *,
                        min_speakers: int = 1,
                        max_speakers: int = 8,
                        details: dict | None = None) -> tuple[list[dict], int | None]:
    """Attach speaker labels to segments using the local diarization module.

    Returns the segments and the number of identified speakers (None when
    diarization is disabled or failed; the module itself degrades
    gracefully and then simply returns the segments unchanged).
    """
    if not enabled:
        return segments, None
    if not any(not s.get("timing_unreliable") for s in segments):
        LOG.warning("No reliable word times; withholding speaker attribution")
        return segments, None
    try:
        import diarize
    except ImportError as exc:
        LOG.warning("Diarization unavailable: %s", exc)
        return segments, None
    started = time.monotonic()
    options = {"min_speakers": min_speakers, "max_speakers": max_speakers}
    if details is not None:
        options["details"] = details
    if progress:
        options["progress"] = progress
    labeled = diarize.assign_speakers(path, segments, **options)
    count = diarize.count_speakers(labeled)
    if count:
        LOG.debug("Diarization: %s speaker(s) in %.1fs", count,
                  time.monotonic() - started)
        log(f"  speakers: {count}")
    else:
        LOG.warning("Diarization produced no speaker labels "
                    "(see debug log for the reason)")
    return labeled, (count or None)


def _split_sentences(text: str) -> list[str]:
    """Split text at sentence enders (keeps the punctuation)."""
    return [p for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]


def split_text_over_speech(audio_path: str | Path,
                           segments: list[dict]) -> list[dict]:
    """Legacy approximate partitioning; NOT used for speaker attribution.

    The KIT endpoint returns the transcript as one plain-text blob without
    timestamps. To still get paragraphs, time codes and speaker labels, the
    text is spread over the speech regions found by the local VAD: each
    region receives text proportional to its speech duration, with cuts
    snapped to sentence boundaries. The resulting per-segment timing is
    therefore approximate — it shows roughly when something was said, not
    exactly.

    Falls back to the input segments when speech detection is unavailable
    (no VAD, unreadable audio) or there is no text to distribute.
    """
    text = " ".join(seg.get("text", "") for seg in segments).strip()
    if not text:
        return segments
    try:
        import diarize  # deferred: heavy imports stay out of unit tests

        audio = diarize._load_audio(str(audio_path))
        chunks = diarize._detect_speech(audio)
    except Exception as exc:
        LOG.debug("Speech region detection failed; keeping text as one "
                  "segment: %s", exc)
        return segments
    weights = [end - start for start, end in chunks]
    total_weight = sum(weights)
    if not chunks or total_weight <= 0:
        return segments

    tokens = _split_sentences(text)
    if len(tokens) < 2:
        tokens = text.split()  # no punctuation at all: split by words
    sizes = [len(t) for t in tokens]
    total_size = sum(sizes) + len(tokens) - 1  # approximate with spaces

    # Per-chunk character targets (cumulative shares, then differences).
    cumulative = [total_size * sum(weights[:i + 1]) / total_weight
                  for i in range(len(chunks))]
    targets = [cumulative[0]] + [
        cumulative[i] - cumulative[i - 1] for i in range(1, len(chunks))]

    pieces: list[str] = []
    idx = 0
    for i, target in enumerate(targets):
        piece: list[str] = []
        used = 0
        while idx < len(tokens):
            cost = len(tokens[idx]) + (1 if piece else 0)
            # The last chunk takes the remainder; earlier chunks must not
            # exceed their target once they have any text at all.
            if piece and i < len(chunks) - 1 and used + cost > target:
                break
            piece.append(tokens[idx])
            used += cost
            idx += 1
        if piece:
            pieces.append((" ".join(piece)).strip())
    if not pieces:
        return segments
    return [
        {"start": start, "end": end, "text": piece}
        for (start, end), piece in zip(chunks, pieces)
    ]


def transcribe(path: Path, model_name: str, language: str | None,
               timestamps: bool, engine: str,
               diarization: bool = True,
               duration: float | None = None,
               progress=None, *, preprocessing=None,
               diarization_settings=None,
               details: dict | None = None) -> tuple[str, str, str, int | None]:
    """Transcribe an audio file.

    Returns (markdown text, detected language, speech model label,
    participant count or None).
    """
    details = details if details is not None else {}
    if preprocessing is None:
        return _transcribe_audio(path, path, model_name, language, timestamps,
                                 engine, diarization, duration, progress,
                                 diarization_settings, details)

    from audio_preprocess import prepare_audio

    def preparation_progress(phase, fraction=0, **fields):
        if progress:
            progress(phase, progress=.08 * fraction, **fields)

    def recognition_progress(phase, **fields):
        if progress:
            fields["progress"] = .08 + .92 * fields.get("progress", 0)
            progress(phase, **fields)

    with prepare_audio(path, preprocessing, progress=preparation_progress) as prepared:
        details["preprocessing"] = prepared.report
        return _transcribe_audio(
            prepared.path, path, model_name, language, timestamps, engine,
            diarization, duration, recognition_progress, diarization_settings,
            details)


def _transcribe_audio(path: Path, original_path: Path, model_name: str,
                      language: str | None, timestamps: bool, engine: str,
                      diarization: bool, duration: float | None, progress,
                      diarization_settings, details: dict
                      ) -> tuple[str, str, str, int | None]:
    def report(phase, overall, fraction=None, **fields):
        if progress:
            progress(phase, progress=overall, phase_progress=fraction, **fields)

    if engine == "kit":
        import engine_kit  # deferred: local engine stays independent

        LOG.debug("Transcribing via KIT toolbox API: %s", path)
        report("uploading / waiting for KIT", .02, engine=engine,
               audio_seconds=duration, upload_bytes=path.stat().st_size
               if path.is_file() else None)
        kit = engine_kit.transcribe_kit(str(path), language=language,
                                        duration=duration)
        segments = kit["segments"]
        detected = kit.get("language") or "unknown"
        log(f"  detected language: {detected}")
        label = f"kit/{kit.get('model') or 'unknown'}"
    else:
        report("loading Whisper model", .02, engine=engine, model=model_name)
        from faster_whisper import WhisperModel  # deferred: slow import

        started = time.monotonic()
        LOG.debug("Loading Whisper model=%s; device=cpu; compute_type=int8",
                  model_name)
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        LOG.debug("Whisper model loaded in %.1fs; transcribing %s (language=%s)",
                  time.monotonic() - started, path, language or "auto")

        report("detecting language / speech", .04)
        raw_segments, info = model.transcribe(
            str(path), language=language, vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            word_timestamps=diarization or timestamps,
        )
        detected = info.language or "unknown"
        log(f"  detected language: {detected} "
            f"(probability {info.language_probability:.2f})")
        segments = []
        last_report = 0
        audio_duration = duration or getattr(info, "duration", None)
        for seg in raw_segments:
            entry = {"start": seg.start, "end": seg.end, "text": seg.text}
            if getattr(seg, "words", None):
                entry["words"] = [
                    {"word": w.word, "start": w.start, "end": w.end}
                    for w in seg.words]
            segments.append(entry)
            if time.monotonic() - last_report >= .5:
                fraction = min(1, seg.end / audio_duration) if audio_duration else None
                recognition_span = .53 if diarization or timestamps else .73
                report("recognizing speech", .05 + recognition_span * (fraction or 0), fraction,
                       audio_position_seconds=seg.end, audio_seconds=audio_duration,
                       segments=len(segments))
                last_report = time.monotonic()
        LOG.debug("Whisper finished: %s segments; %.1fs elapsed",
                  len(segments), time.monotonic() - started)
        label = f"local/{model_name}"

    if diarization or timestamps:
        from word_alignment import align_transcript, engine_words, untimed_segments
        if getattr(diarization_settings, "align_words", True):
            aligned = align_transcript(
                path, segments, language or detected, model_name=model_name,
                duration=duration,
                progress=lambda phase, fraction: report(
                    phase, .60 + .18 * fraction, fraction))
            segments = aligned.segments
            details["timing"] = aligned.report()
            if detected == "unknown" and aligned.language != "unknown":
                detected = aligned.language
        else:
            words = engine_words(segments, duration)
            segments = words if words is not None else untimed_segments(segments)
            details["timing"] = {
                "method": "engine_words" if words is not None else "disabled",
                "warnings": [] if words is not None else [
                    "Word alignment disabled; speaker attribution withheld"]}

    def diarization_progress(phase, fraction, **fields):
        report(phase, .8 + .17 * fraction, fraction, **fields)

    report("diarization" if diarization else "formatting transcript", .8,
           segments=len(segments), detected_language=detected, speech_model=label)
    segments, participants = apply_diarization(
        str(original_path), segments, diarization,
        progress=diarization_progress if progress and diarization else None,
        min_speakers=getattr(diarization_settings, "min_speakers", 1),
        max_speakers=getattr(diarization_settings, "max_speakers", 8),
        details=details.setdefault("diarization", {}))
    if participants and getattr(diarization_settings, "speaker_profiles", True):
        try:
            from speaker_profiles import measure_speakers
            report("measuring speaker acoustics", .975)
            details["speaker_profiles"] = measure_speakers(original_path, segments)
        except Exception:
            LOG.warning("Speaker measurements unavailable; transcript retained",
                        exc_info=VERBOSE)
    details["segments"] = segments
    report("formatting transcript", .98, speakers=participants)
    return segments_to_markdown(segments, timestamps), detected, label, participants


# ---------------------------------------------------------------------------
# Note writing
# ---------------------------------------------------------------------------


def build_note(title: str, body: str, src: Path, recorder: str,
               started: datetime | None, ended: datetime | None,
               transcribed_str: str, dur_str: str, version_str: str,
               speech_model: str, language: str | None,
               participants: int | None = None,
               recording_sha256: str | None = None,
               recording_size_bytes: int | None = None,
               recording_duration_seconds: float | None = None,
               speaker_profiles: list[dict] | None = None,
               processing_info: dict | None = None) -> str:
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
    if recording_sha256 is not None:
        lines.append(f'recording_sha256: "{recording_sha256}"')
    if recording_size_bytes is not None:
        lines.append(f"recording_size_bytes: {recording_size_bytes}")
    if recording_duration_seconds is not None:
        lines.append(f"recording_duration_seconds: {recording_duration_seconds}")
    if started is not None:
        lines.append(f'recording_started_at: "{started.isoformat()}"')
    if ended is not None:
        lines.append(f'recording_ended_at: "{ended.isoformat()}"')
    processing_info = processing_info or {}
    timing = processing_info.get("timing", {})
    if timing.get("method"):
        lines.append(f'word_timing: {json.dumps(timing["method"])}')
    diarization = processing_info.get("diarization", {})
    if diarization.get("model"):
        lines.append(f'diarization_model: {json.dumps(diarization["model"])}')
        lines.append(f'diarization_revision: {json.dumps(diarization["revision"])}')
    if "attributed_word_fraction" in diarization:
        lines.append(f'speaker_attributed_word_fraction: '
                     f'{diarization["attributed_word_fraction"]:.4f}')
        lines.append(f'speaker_contextual_words: {diarization["contextual_words"]}')
    preparation = processing_info.get("preprocessing", {})
    if preparation:
        state = ("off" if preparation.get("mode") == "off" else
                 "applied" if preparation.get("output", {}).get("written") else
                 preparation.get("status", "passthrough"))
        lines.append(f'audio_preprocessing: {json.dumps(str(state))}')
        filters = sorted(name for name, count in preparation.get("applied", {}).items()
                         if count)
        if filters:
            lines.append(f'audio_filters: {json.dumps(", ".join(filters))}')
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
    if timing.get("warnings"):
        lines.append("> Timing warning: " + " ".join(timing["warnings"]))
        lines.append("")
    if diarization.get("warnings"):
        lines.append("> Diarization warning: " + " ".join(diarization["warnings"]))
        lines.append("")
    if speaker_profiles:
        lines.extend([
            "## Speaker measurements",
            "",
            "Measurements describe sampled audio, not demographic attributes. "
            "Pitch is reported only for detected voiced frames; speaking rate "
            "uses the measured speech intervals.",
            "",
            "| Speaker | Speech (s) | Sampled (s) | Median pitch (Hz) | "
            "Pitch P10–P90 (Hz) | Voiced fraction | Words/min |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])

        def number(value, digits=1):
            try:
                return f"{float(value):.{digits}f}" if math.isfinite(float(value)) else "—"
            except (TypeError, ValueError):
                return "—"

        for profile in speaker_profiles:
            pitch_range = "—"
            if (profile.get("pitch_p10_hz") is not None
                    and profile.get("pitch_p90_hz") is not None):
                pitch_range = (number(profile["pitch_p10_hz"]) + "–"
                               + number(profile["pitch_p90_hz"]))
            speaker = re.sub(r"[|\r\n]", "", str(profile.get("speaker", "")))
            lines.append(
                f"| {speaker} | {number(profile.get('speech_seconds'))} | "
                f"{number(profile.get('sampled_seconds'))} | "
                f"{number(profile.get('pitch_median_hz'))} | {pitch_range} | "
                f"{number(profile.get('voiced_fraction'), 2)} | "
                f"{number(profile.get('words_per_minute'))} |")
        lines.extend(["", "## Transcript", ""])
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
                    "user-config YAML with environment overrides (see README).")
    p.add_argument("--model", default=None,
                   help="override TRANSCRIBER_MODEL")
    p.add_argument("--config", type=Path, help="use this YAML configuration file")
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
    p.add_argument("--speakers", type=int, choices=range(1, 17), metavar="N",
                   help="known speaker count for this run only (1–16)")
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
    from config import ConfigError, configured_environment
    try:
        with configured_environment(args.config) as cfg:
            return _main(args, cfg)
    except ConfigError as exc:
        print(f"error: configuration: {exc}", file=sys.stderr)
        return 2


def _main(args: argparse.Namespace, cfg) -> int:
    global VERBOSE
    VERBOSE = args.verbose
    configure(verbose=args.verbose, quiet=args.quiet)

    dest = Path(resolve(None, "TRANSCRIPTS_DIR", required=True))
    model_name = resolve(args.model, "TRANSCRIBER_MODEL", required=True)
    engine = (resolve(args.engine, "TRANSCRIBER_ENGINE") or "kit").lower()
    if engine not in ("local", "kit"):
        die(f"unknown transcription engine: {engine} (use local or kit)")
    LOG.debug("Engine: %s", engine)
    tz_name = resolve(args.tz, "TRANSCRIBER_TZ", required=True)
    language = resolve(args.language, "TRANSCRIBER_LANGUAGE")

    # YAML preserves paths containing colons, including native Windows paths.
    configured = cfg.recording_sources(os.environ)
    if not configured:
        die("no recording folders configured in config.yaml sources or TRANSCRIBER_SOURCE")
    if not args.dry_run:
        dest.mkdir(parents=True, exist_ok=True)
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        die(f"unknown time zone: {tz_name}")

    notes = existing_notes(dest)
    sources_done = set(notes.values())
    note_sizes = note_sizes_by_source(dest)

    recordings: list[tuple[Path, str]] = []
    recording_sources: dict[Path, object] = {}
    device_copies: set[Path] = set()
    # Names whose existing transcript does not cover the device file's size
    # (e.g. the recorder re-used a file name after a wipe): re-transcribe.
    device_retranscribe: set[str] = set()
    dry_run_listings: list[str] = []
    for source in configured:
        if source.discover:
            # The recorder is found by signature, not by drive letter; its
            # recordings are pulled one by one into the scratch directory.
            try:
                device = recorder.discover_recorder()
            except Exception as exc:
                die(f"voice recorder discovery failed: {redact(str(exc))}")
            if device is None:
                log("voice recorder not plugged in; skipping that source")
                continue
            LOG.info("Recorder found: %s", device.name)
            if not args.dry_run:
                shutil.rmtree(recorder.TEMP_DIR, ignore_errors=True)  # crashed-run leftovers
                recorder.TEMP_DIR.mkdir(parents=True, exist_ok=True)
            pulled = skipped_done = 0
            for rec in recorder.list_recordings(device):
                if rec.still_recording():
                    log(f"still recording on the device, skipped for now: {rec.name}")
                    continue
                if not args.force and rec.size in note_sizes.get(rec.name, ()):
                    skipped_done += 1
                    LOG.debug("%s: an existing transcript already covers this size", rec.name)
                    continue
                if rec.name in sources_done:
                    device_retranscribe.add(rec.name)  # same name, new content
                if args.dry_run:
                    dry_run_listings.append(rec.name)
                    log(f"  would transcribe: {rec.name} (from {device.name})")
                    continue
                try:
                    temp = recorder.copy_recording(rec)
                except Exception as exc:
                    die(f"copying {rec.name} from {device.name} failed: "
                        f"{redact(str(exc))}")
                device_copies.add(temp)
                recordings.append((temp, recorder.LABEL))
                recording_sources[temp] = source
                pulled += 1
                LOG.debug("Fetched from %s: %s (%s bytes)", device.name, rec.name, rec.size)
            if pulled == 0 and skipped_done:
                log(f"voice recorder: {skipped_done} recording(s), "
                    "all already transcribed")
            continue
        src_dir = source.path
        LOG.debug("Scanning source folder: %s", src_dir)
        if not src_dir.is_dir():
            LOG.warning("Recordings folder not found, skipping: %s", src_dir)
            continue
        app = recorder_name(src_dir)
        for f in sorted(src_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS:
                recordings.append((f, app))
                recording_sources[f] = source
                LOG.debug("Found recording: %s (%s, %s bytes)", f, app, f.stat().st_size)
    recordings.sort(key=lambda item: item[0])
    if not recordings:
        if dry_run_listings:
            result(f"transcripts: {len(dry_run_listings)} (dry run)")
            return 0
        if not args.dry_run:
            status.step_started("transcribe", {"total": 0})
            status.step_finished("transcribe", ok=True)
        log("no audio files found in recordings folder(s)")
        result("transcripts: 0")
        return 0

    sources_done = set(notes.values())
    for f, _ in recordings:
        LOG.debug("%s: %s", f.name,
                  "forced" if args.force else "skip (existing transcript source matches)"
                  if f.name in sources_done else "pending (no transcript source matches)")
    pending = [(f, app) for f, app in recordings
               if args.force or f.name not in sources_done
               or f.name in device_retranscribe]
    log(f"{len(pending)} of {len(recordings)} recording(s) to transcribe")
    if args.dry_run:
        for f, app in pending:
            log(f"  would transcribe: {f.name} ({app})")
        result(f"transcripts: {len(pending) + len(dry_run_listings)} (dry run)")
        return 0

    if not pending:
        status.step_started("transcribe", {"total": 0})
        status.step_finished("transcribe", ok=True, extra={"total": 0})
        result("transcripts: 0")
        return 0

    taken = set(notes)
    version_str = version()
    transcribed = 0
    failed = 0
    status.step_started("transcribe", {
        "total": len(pending), "engine": engine, "model": model_name,
        "phase": "probing recording durations", "weight_unit": "audio seconds",
    })
    # Weight long recordings appropriately instead of treating a 10 s clip
    # and a 2 h meeting as equal work. Metadata probes are cached for the loop.
    metadata = {}
    for f, _ in pending:
        try:
            metadata[f] = probe_metadata(f, tz)
        except Exception:
            pass  # report the error per file in the normal loop
    weights = {f: max(1, metadata[f].duration or 1) if f in metadata else 1
               for f, _ in pending}
    status.update({"transcribe": {"total_weight": sum(weights.values()),
                                  "phase": "processing recordings"}})
    for f, app in pending:
        status.item_started("transcribe", f.name, weight=weights[f],
                            timing_key=f"transcribe:{engine}:{model_name}",
                            input_bytes=f.stat().st_size, recorder=app)
        started = time.monotonic()
        log(f"transcribing: {f.name} ({app})")
        try:
            from audio_check import check_audio
            status.item_progress("transcribe", "checking for empty audio", progress=0)
            empty_reason = check_audio(f)
            if empty_reason:
                raise RuntimeError(f"Empty recording: {empty_reason}; "
                                   "transcription skipped; no note was written")
            meta = metadata.get(f) or probe_metadata(f, tz)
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
            original = fingerprint(f.stat())
            status.item_progress("transcribe", "hashing recording", progress=.01)
            recording_hash = sha256_file(f)
            source = recording_sources[f]
            preprocessing = source.preprocessing or cfg.preprocessing
            diarization_settings = source.diarization or cfg.diarization
            if args.speakers is not None:
                diarization_settings = replace(
                    diarization_settings, min_speakers=args.speakers,
                    max_speakers=args.speakers)
            processing_info: dict = {}
            body, detected, speech_model, participants = transcribe(
                f, model_name, language,
                args.timestamps or os.environ.get("TRANSCRIBER_TIMESTAMPS", "0") == "1", engine,
                diarization=not args.no_diarization
                and os.environ.get("TRANSCRIBER_DIARIZATION", "1") != "0",
                duration=meta.duration,
                preprocessing=preprocessing,
                diarization_settings=diarization_settings,
                details=processing_info,
                progress=lambda phase, **fields: status.item_progress(
                    "transcribe", phase, **fields))
            if not body.strip():
                raise RuntimeError("No transcript text was produced; no note was written")
            status.item_progress("transcribe", "verifying recording unchanged", progress=.985)
            if (fingerprint(f.stat()) != original
                    or sha256_file(f) != recording_hash):
                raise RuntimeError("Recording changed during transcription; no note was written")
            status.item_progress("transcribe", "writing transcript", progress=.99,
                                 output=str(dest_path), speakers=participants)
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
                recording_sha256=recording_hash,
                recording_size_bytes=original[2],
                recording_duration_seconds=meta.duration,
                speaker_profiles=processing_info.get("speaker_profiles"),
                processing_info=processing_info,
            )

            tmp = dest_path.with_suffix(".md.tmp")
            tmp.write_text(note, encoding="utf-8")
            tmp.replace(dest_path)

            notes[dest_path.name] = f.name
            transcribed += 1
            status.item_finished("transcribe", ok=True, written=1)
            log(f"  wrote: {dest_path} ({time.monotonic() - started:.1f}s)")
            if f in device_copies:
                f.unlink(missing_ok=True)  # scratch copy; the device keeps the original
                device_copies.discard(f)
        except KeyboardInterrupt:
            status.add_step_error("transcribe", f.name, "interrupted")
            raise
        except Exception as exc:
            # One broken recording must not stop the others; the failure is
            # reported and recorded in the status for the monitoring tools.
            failed += 1
            message = redact(str(exc) or exc.__class__.__name__)
            LOG.error("Error transcribing %s after %.1fs: %s", f.name,
                      time.monotonic() - started, message, exc_info=VERBOSE)
            log(f"  failed: {f.name} ({message})")
            status.add_step_error("transcribe", f.name, message)
            status.item_finished("transcribe", ok=False)
            continue
    status.step_finished("transcribe", ok=not failed,
                         extra={"total": len(pending), "done": transcribed,
                                "failed": failed})
    log(f"done: {transcribed} note(s) written"
        + (f", {failed} failed" if failed else ""))
    result(f"transcripts: {transcribed}")
    if failed:
        LOG.error("%s transcription(s) failed; failed recordings are "
                  "retried on the next run", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        LOG.error("Interrupted")
        sys.exit(130)
    except Exception as exc:
        LOG.error("Transcriber failed: %s", redact(str(exc)), exc_info=VERBOSE)
        sys.exit(1)
