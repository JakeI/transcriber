"""Neural speaker diarization and conservative word/turn reconciliation.

The pretrained library pipeline in speaker_backend owns all acoustic work.
This module only translates its results into the transcriber's stable
Speaker N labels and joins word times to exclusive turns. No voice encoder,
window budget, pairwise clustering, or speaker-count threshold is maintained
here.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
import logging
import math
from typing import Any

import numpy as np

from speaker_backend import SAMPLE_RATE, predict

logger = logging.getLogger("recordings.diarize")
UNKNOWN_SPEAKER = "Unknown speaker"
BOUNDARY_TOLERANCE = .2
CONTEXT_MAX_SECONDS = 1.0
CONTEXT_MAX_WORDS = 3


def _load_audio(audio_path: Any) -> np.ndarray:
    from faster_whisper.audio import decode_audio

    return np.asarray(decode_audio(audio_path, sampling_rate=SAMPLE_RATE),
                      dtype=np.float32)


def _detect_speech(audio: np.ndarray) -> list[tuple[float, float]]:
    """Compatibility helper for legacy paragraph partitioning, NOT diarization."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    return [(t["start"] / SAMPLE_RATE, t["end"] / SAMPLE_RATE)
            for t in get_speech_timestamps(audio, VadOptions(),
                                           sampling_rate=SAMPLE_RATE)]


def count_speakers(segments: list[dict]) -> int:
    return len({s["speaker"] for s in segments
                if s.get("speaker") and s["speaker"] != UNKNOWN_SPEAKER})


def _without_speaker(segment):
    return {k: v for k, v in segment.items()
            if k not in {"speaker", "speaker_assignment", "overlap_speakers"}}


def _bounds(segment):
    try:
        start, end = float(segment["start"]), float(segment["end"])
        if math.isfinite(start) and math.isfinite(end) and 0 <= start < end:
            return start, end
    except (KeyError, ValueError, TypeError):
        pass
    return None


class TurnIndex:
    """Sorted interval lookup, also safe for overlapping input turns."""

    def __init__(self, turns):
        self.turns = sorted((dict(t) for t in turns if _bounds(t)),
                            key=lambda t: (t["start"], t["end"], t["speaker"]))
        self.ends = list(np.maximum.accumulate([t["end"] for t in self.turns]))

    def overlaps(self, start, end):
        for index in range(bisect_right(self.ends, start), len(self.turns)):
            turn = self.turns[index]
            if turn["start"] >= end:
                break
            overlap = min(end, turn["end"]) - max(start, turn["start"])
            if overlap > 0:
                yield turn, overlap


def _map_segments_to_speakers(segments, turns):
    """Word overlap wins; only bounded timestamp jitter may use a nearby turn.

    Exclusive turns avoid the old near-tie -> Unknown rule. On an exact
    boundary tie, use the speaker active at the word midpoint (as opposed
    to creating a new Unknown paragraph for a 10 ms timing difference).
    Invalid times never acquire an acoustic speaker assignment.
    """
    index = TurnIndex(turns)
    mapped = []
    for original in segments:
        segment = _without_speaker(original)
        bounds = _bounds(segment)
        if bounds and not segment.get("timing_unreliable"):
            start, end = bounds
            support = defaultdict(float)
            for turn, overlap in index.overlaps(start, end):
                support[turn["speaker"]] += overlap
            if support:
                midpoint = (start + end) / 2
                at_midpoint = {t["speaker"] for t, _ in
                               index.overlaps(midpoint, midpoint + 1e-9)}
                segment["speaker"] = max(
                    support, key=lambda s: (support[s], s in at_midpoint, s))
                segment["speaker_assignment"] = "overlap"
            else:
                nearby = defaultdict(float)
                for turn, overlap in index.overlaps(
                        max(0, start - BOUNDARY_TOLERANCE),
                        end + BOUNDARY_TOLERANCE):
                    nearby[turn["speaker"]] += overlap
                # A boundary correction is safe only when the local acoustic
                # evidence agrees. Never jump across silence or between voices.
                if len(nearby) == 1:
                    segment["speaker"] = next(iter(nearby))
                    segment["speaker_assignment"] = "boundary"
        mapped.append(segment)
    return mapped


def _fill_context(segments, turns):
    """Reconcile <=3 untimed tokens enclosed by the SAME acoustic speaker.

    This is explicitly contextual, not a claimed word timestamp. Do not bridge
    a speaker change, a long gap, or an acoustic interjection by another voice.
    The timing_unreliable flag stays set and measurements exclude these words.
    """
    index = TurnIndex(turns)
    result = [dict(s) for s in segments]
    cursor = 0
    while cursor < len(result):
        if result[cursor].get("speaker"):
            cursor += 1
            continue
        first = cursor
        while cursor < len(result) and not result[cursor].get("speaker"):
            cursor += 1
        if first == 0 or cursor == len(result):
            continue
        left, right = result[first - 1], result[cursor]
        words = sum(len(s.get("text", "").split()) for s in result[first:cursor])
        if (words > CONTEXT_MAX_WORDS or left["speaker"] != right["speaker"]
                or left.get("speaker_assignment") == "context"
                or right.get("speaker_assignment") == "context"
                or not _bounds(left) or not _bounds(right)):
            continue
        gap = right["start"] - left["end"]
        if not 0 <= gap <= CONTEXT_MAX_SECONDS:
            continue
        if any(t["speaker"] != left["speaker"]
               for t, _ in index.overlaps(left["end"], right["start"])):
            continue
        for segment in result[first:cursor]:
            segment["speaker"] = left["speaker"]
            segment["speaker_assignment"] = "context"
    return result


def _named_turns(overlapping, exclusive):
    order = {}
    for turn in sorted(overlapping + exclusive, key=lambda t: t["start"]):
        order.setdefault(turn["speaker"], f"Speaker {len(order) + 1}")

    def rename(turns):
        return [{**t, "speaker": order[t["speaker"]]} for t in turns]
    return rename(overlapping), rename(exclusive)


def _predict_turns(audio_path, min_speakers, max_speakers, progress):
    if not 1 <= min_speakers <= max_speakers <= 8:
        raise ValueError("Neural diarization supports speaker bounds from 1 to 8")
    audio = _load_audio(audio_path)
    overlapping, exclusive, metadata = predict(
        audio, max_speakers=max_speakers, progress=progress)
    overlapping, exclusive = _named_turns(overlapping, exclusive)
    count = count_speakers(overlapping)
    metadata = {**metadata, "detected_speakers": count, "warnings": []}
    if count < min_speakers:
        metadata["warnings"].append(
            f"Requested at least {min_speakers} speakers; acoustic model found "
            f"{count}. Additional speakers were not fabricated.")
    return overlapping, exclusive, metadata


def diarize_turns(audio_path: Any, *, min_speakers=1, max_speakers=8,
                  progress=None, exclusive=False, details=None) -> list[dict]:
    """Recording-wide turns, including overlap unless exclusive=True."""
    try:
        overlapping, single, metadata = _predict_turns(
            audio_path, min_speakers, max_speakers, progress)
        if details is not None:
            details.update(metadata)
        return single if exclusive else overlapping
    except Exception as exc:
        logger.warning("Neural speaker diarization unavailable (%s)",
                       type(exc).__name__)
        logger.debug("Diarization failure", exc_info=True)
        if details is not None:
            details.update(backend="unavailable", warnings=[
                "Neural diarization unavailable; speaker labels withheld. "
                "See the debug log; no legacy clustering fallback was used."])
        return []


def assign_speakers(audio_path: Any, segments: list[dict], *,
                     min_speakers=1, max_speakers=8,
                     progress=None, details=None) -> list[dict]:
    """New segment dictionaries, original order/text, stable recording-wide IDs."""
    segments = list(segments)
    if not segments:
        return []
    report = {}
    turns = diarize_turns(
        audio_path, min_speakers=min_speakers, max_speakers=max_speakers,
        progress=progress, exclusive=True, details=report)
    mapped = _fill_context(_map_segments_to_speakers(segments, turns), turns)
    words = sum(len(s.get("text", "").split()) for s in mapped)
    unknown = sum(len(s.get("text", "").split()) for s in mapped
                  if not s.get("speaker"))
    contextual = sum(len(s.get("text", "").split()) for s in mapped
                     if s.get("speaker_assignment") == "context")
    report.update(words=words, unattributed_words=unknown,
                  contextual_words=contextual,
                  attributed_word_fraction=(words - unknown) / words if words else 0)
    if details is not None:
        details.update(report)
    return mapped
