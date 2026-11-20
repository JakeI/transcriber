"""Neutral per-recording acoustic speaker measurements.

``measure_speakers`` summarizes each speaker of one transcript from that
recording's own audio: how much verified speech they had, how many words,
their speaking rate, and basic pitch statistics (F0 percentiles over the
voiced frames of sampled single-speaker audio).

Scope guards, deliberately:

* **No demographic classification.** Nothing infers or labels age, gender,
  names or any personal category; the ``speaker`` field is the transcript's
  own first-appearance number ("Speaker 3" → ``3``), and the measurements
  are neutral acoustic quantities.
* **No persistent identity.** The profile is computed per recording, on
  demand, from the recording's audio; nothing is stored or matched across
  recordings.
* **No guessing.** Measurements that cannot be supported by enough reliable
  speech (pitch on noise or on sub-second samples, a rate on a span too
  short to be meaningful) are omitted from the profile rather than
  estimated. Profiles are plain JSON-compatible scalars.
* **Failure isolation.** An unreadable recording or a failing pitch
  estimator degrades to the statistics that did work (and a warning on
  ``recordings.speaker_profiles``); it never raises and never touches the
  transcript itself.

Input segments are the transcript's word-level segments, each with
``start``/``end`` in seconds, ``text`` and a ``speaker`` label (``"Speaker
N"`` or a positive integer). Segments marked ``timing_unreliable``, with
zero/negative or non-finite duration, or without a usable speaker label are
ignored: pitch is sampled only from audio intervals a single speaker is
verified to occupy, and a speaker's word runs are merged only across very
small word gaps that no other speaker occupies — never over someone else's
voice.
"""

from __future__ import annotations

import logging
import math
import re
import warnings
from typing import Any

import numpy as np

logger = logging.getLogger("recordings.speaker_profiles")

#: F0 search range for voiced speech (Hz); deliberately wide and neutral.
_PITCH_FMIN = 65.0
_PITCH_FMAX = 500.0
#: pyin frame length in samples (1024 = 64 ms at 16 kHz; short enough for
#: word-sized sampling pieces).
_FRAME_LENGTH = 1024
#: A pitch statistic needs at least this many voiced frames (~0.5 s of
#: voiced audio at the 32 ms default hop); below that it is omitted.
_MIN_VOICED_FRAMES = 16
#: Sampling pieces shorter than this give pyin too few frames to say
#: anything; such pieces are not analysed (runs are selected so pieces are
#: comfortably above this floor, preferably ≥ 1 s).
_MIN_PIECE_S = 0.5
#: Word runs of one speaker are merged across gaps up to this length —
#: typical inter-word pauses inside one utterance — but only when no other
#: speaker occupies the gap. Larger pauses, or a gap someone else was
#: talking in, split the runs.
_MAX_MERGE_GAP_S = 0.3
#: words_per_minute is omitted when a speaker's verified speech is shorter
#: than this: a rate over a shorter span is noise, not a measurement.
_MIN_SPEECH_SECONDS_FOR_WPM = 1.0

_SPEAKER_RE = re.compile(r"^Speaker (\d+)$")


def _speaker_number(value: Any) -> int | None:
    """The transcript's own speaker number, or None when unusable.

    Accepts ``"Speaker 3"`` and the positive integer ``3``; anything else
    (missing, ``"Unknown speaker"``, zero/negative numbers, free-form
    labels) is rejected — profiles are keyed by the diarization's stable
    first-appearance numbering only, which starts at 1.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        match = _SPEAKER_RE.match(value.strip())
        if match:
            number = int(match.group(1))
            return number if number > 0 else None
    return None


def _reliable_speech(segments: list) -> dict[int, list[tuple[float, float, str]]]:
    """Group reliable segments per speaker as ``(start, end, text)``.

    Skips non-dict entries, unusable speakers, ``timing_unreliable``
    segments and zero/negative durations; input is never mutated.
    """
    by_speaker: dict[int, list[tuple[float, float, str]]] = {}
    for segment in segments or []:
        if not isinstance(segment, dict):
            continue
        speaker = _speaker_number(segment.get("speaker"))
        if (speaker is None or segment.get("timing_unreliable")
                or segment.get("speaker_assignment") == "context"
                or len(segment.get("overlap_speakers", [])) > 1):
            continue
        try:
            start = float(segment.get("start", 0.0))
            end = float(segment.get("end", 0.0))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(start) and math.isfinite(end)) or not (
            0.0 <= start < end
        ):
            continue
        text = str(segment.get("text") or "")
        by_speaker.setdefault(speaker, []).append((start, end, text))
    return by_speaker


def _merge_runs(
    intervals: list[tuple[float, float]],
    blocked: list[tuple[float, float]] = (),
    max_gap: float = 0.0,
) -> list[tuple[float, float]]:
    """Merge a speaker's word intervals into speech runs.

    Touching/overlapping intervals always merge. Intervals separated by a
    gap merge only when the gap is at most ``max_gap`` seconds (with
    ``max_gap=0`` only touching/overlapping ones merge) and no ``blocked``
    interval overlaps the gap — a speaker's words on either side of another
    speaker's utterance stay separate runs, so pitch is never sampled over
    someone else's voice. The input is never mutated.
    """
    runs: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if runs and start - runs[-1][1] <= max_gap + 1e-9:
            gap_start, gap_end = runs[-1][1], start
            if (
                gap_end - gap_start <= 1e-9
                or not any(
                    other_start < gap_end and other_end > gap_start
                    for other_start, other_end in blocked
                )
            ):
                runs[-1] = (runs[-1][0], max(runs[-1][1], end))
                continue
        runs.append((start, end))
    return runs


def _sampling_pieces(
    runs: list[tuple[float, float]], budget: float
) -> list[tuple[float, float]]:
    """Pick audio pieces for pitch analysis from a speaker's runs.

    Runs are taken longest-first, so each analysed piece is a
    representative uninterrupted stretch of this speaker's speech and the
    per-speaker budget is not frittered away on sub-frame fragments: a
    piece is taken only when it is at least ``_MIN_PIECE_S`` long (long
    runs are preferred, ≥ 1 s where available), and selection stops when
    less than ``_MIN_PIECE_S`` of budget remains. The total never exceeds
    ``budget``.
    """
    pieces: list[tuple[float, float]] = []
    remaining = float(budget)
    for start, end in sorted(runs, key=lambda run: (-(run[1] - run[0]), run[0])):
        if remaining < _MIN_PIECE_S:
            break
        length = min(end - start, remaining)
        if length < _MIN_PIECE_S:
            continue
        pieces.append((start, start + length))
        remaining -= length
    return pieces


def _pitch_stats(
    pieces: list[np.ndarray], sr: int
) -> tuple[float, float, float, float, float] | None:
    """F0 statistics over the voiced frames of ``pieces`` (mono, same sr).

    Uses ``librosa.pyin`` per piece with voiced validity (the voiced flag
    plus a finite, positive f0). Returns ``(median_hz, p10_hz, p90_hz,
    voiced_fraction, sampled_seconds)`` or None when fewer than
    ``_MIN_VOICED_FRAMES`` frames are voiced (noise, too little speech) or
    the estimator is unavailable — callers then omit the pitch fields.
    """
    if not pieces:
        return None
    min_samples = _FRAME_LENGTH
    all_f0: list[np.ndarray] = []
    voiced_frames = 0
    total_frames = 0
    sampled_seconds = 0.0
    try:
        import librosa  # deferred: heavy import stays out of unit tests
    except ImportError:
        logger.warning("librosa unavailable; pitch measurements omitted")
        return None
    for piece in pieces:
        if piece.size < min_samples:
            continue
        sampled_seconds += piece.size / sr
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            try:
                f0, voiced_flag, _prob = librosa.pyin(
                    piece.astype(np.float32),
                    fmin=_PITCH_FMIN,
                    fmax=_PITCH_FMAX,
                    sr=sr,
                    frame_length=_FRAME_LENGTH,
                )
            except Exception:
                logger.warning("pyin failed on one sampling piece; piece skipped",
                               exc_info=True)
                continue
        f0 = np.asarray(f0, dtype=np.float64)
        voiced = np.asarray(voiced_flag, dtype=bool) & np.isfinite(f0) & (f0 > 0.0)
        voiced_frames += int(voiced.sum())
        total_frames += int(voiced.size)
        if voiced.any():
            all_f0.append(f0[voiced])
    if voiced_frames < _MIN_VOICED_FRAMES or total_frames == 0:
        return None
    values = np.concatenate(all_f0)
    return (
        float(np.median(values)),
        float(np.percentile(values, 10)),
        float(np.percentile(values, 90)),
        float(voiced_frames / total_frames),
        float(sampled_seconds),
    )


def measure_speakers(
    audio_path: Any,
    segments: list,
    *,
    max_seconds_per_speaker: float = 15.0,
) -> list[dict]:
    """Measure every transcript speaker from the recording's own audio.

    Parameters
    ----------
    audio_path : str or Path
        The recording the segments were transcribed from. Profile
        measurement never modifies it.
    segments : list of dict
        Word-level segments with ``start``/``end`` seconds, ``text`` and a
        ``speaker`` label. Unreliable/unlabelled/zero-duration entries are
        ignored.
    max_seconds_per_speaker : float
        Upper bound on audio seconds analysed per speaker for pitch
        (F0 estimation is the expensive part). Speech-time and word counts
        always cover the speaker's whole reliable transcript.

    Returns
    -------
    list of dict, one per speaker in ascending speaker order, with:

    - ``speaker``: **int** — the transcript's own first-appearance speaker
      number (from ``"Speaker N"`` / a positive integer); callers format
      the display name themselves.
    - ``speech_seconds``: union duration of the speaker's reliable segments
      (overlapping words counted once).
    - ``word_count``: whitespace-separated tokens across those segments.
    - ``words_per_minute``: ``word_count`` per minute of ``speech_seconds``
      — the duration basis is the labelled speech time, never wall-clock
      time and never the (usually much smaller) sampled audio time;
      omitted when ``speech_seconds`` < 1 s.
    - ``pitch_median_hz``, ``pitch_p10_hz``, ``pitch_p90_hz``: F0 statistics
      over voiced frames sampled from the speaker's own single-speaker
      intervals (librosa pyin, 65–500 Hz); omitted when fewer than ~0.5 s
      of frames are voiced (e.g. noise or too little speech).
    - ``voiced_fraction``: voiced share of the analysed frames.
    - ``sampled_seconds``: seconds of audio actually analysed for pitch.

    Returns ``[]`` when no segment carries a usable speaker label. Unreadable
    audio degrades to transcript-side statistics (a warning is logged);
    failures never propagate to the caller.
    """
    by_speaker = _reliable_speech(segments)
    if not by_speaker:
        return []

    audio = None
    sr = None
    try:
        import diarize as _diarize  # deferred: keeps unit tests light

        audio = _diarize._load_audio(audio_path)
        sr = int(_diarize.SAMPLE_RATE)
    except Exception as exc:
        logger.warning("Speaker profile pitch skipped (audio unavailable): %s", exc)

    profiles: list[dict] = []
    for speaker in sorted(by_speaker):
        entries = by_speaker[speaker]
        # speech_seconds is the union of this speaker's own labelled time —
        # overlapping words are counted once, never double-counted.
        union = _merge_runs([(start, end) for start, end, _text in entries])
        speech_seconds = sum(end - start for start, end in union)
        word_count = sum(len(text.split()) for _start, _end, text in entries)
        profile: dict = {
            "speaker": int(speaker),
            "speech_seconds": round(speech_seconds, 3),
            "word_count": int(word_count),
        }
        if speech_seconds >= _MIN_SPEECH_SECONDS_FOR_WPM:
            profile["words_per_minute"] = round(word_count * 60.0 / speech_seconds, 1)
        if audio is not None and sr:
            try:
                duration = audio.size / sr
                blocked = [
                    (start, end)
                    for other, other_entries in by_speaker.items()
                    if other != speaker
                    for start, end, _text in other_entries
                ]
                runs = _merge_runs(
                    [(start, end) for start, end, _text in entries],
                    blocked=blocked,
                    max_gap=_MAX_MERGE_GAP_S,
                )
                pieces = []
                for start, end in _sampling_pieces(
                    runs, float(max_seconds_per_speaker)
                ):
                    start = max(0.0, min(start, duration))
                    end = max(0.0, min(end, duration))
                    if end - start >= _MIN_PIECE_S:
                        piece = audio[int(start * sr):int(end * sr)]
                        if piece.size:
                            pieces.append(piece)
                stats = _pitch_stats(pieces, sr)
                if stats:
                    (pitch_median, pitch_p10, pitch_p90,
                     voiced_fraction, sampled_seconds) = stats
                    profile.update({
                        "pitch_median_hz": round(pitch_median, 1),
                        "pitch_p10_hz": round(pitch_p10, 1),
                        "pitch_p90_hz": round(pitch_p90, 1),
                        "voiced_fraction": round(voiced_fraction, 3),
                        "sampled_seconds": round(sampled_seconds, 3),
                    })
            except Exception as exc:
                logger.warning("Speaker profile pitch failed for speaker %s: %s",
                               speaker, exc)
        profiles.append(profile)
    return profiles
