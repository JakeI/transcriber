"""Time an existing transcript without replacing its words with local ASR.

KIT's native endpoint supplies text, not word times. German and English use
Wav2Vec2 + ctc-segmentation; stable-ts is a compatibility fallback for other
languages or unavailable CTC models. Neither aligner replaces the reference
text. Proportional placement over VAD regions is never speaker evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import logging
import math
from pathlib import Path
import re
import unicodedata

LOG = logging.getLogger("recordings.alignment")


@dataclass
class AlignmentResult:
    segments: list[dict]
    language: str
    method: str
    warnings: list[str] = field(default_factory=list)

    def report(self) -> dict:
        words = sum(len(s.get("text", "").split()) for s in self.segments)
        unreliable = sum(len(s.get("text", "").split()) for s in self.segments
                         if s.get("timing_unreliable"))
        return {"method": self.method, "language": self.language,
                "words": words, "unreliable_words": unreliable,
                "warnings": self.warnings}


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def untimed_segments(segments: list[dict]) -> list[dict]:
    """Keep complete text, explicitly withholding unverified timestamps/labels."""
    return [{**s, "speaker": None, "timing_unreliable": True} for s in segments]


def _reference_words(text: str, aligned_words: list[dict],
                     duration: float | None = None) -> list[dict]:
    """Transfer estimates to ORIGINAL tokens, allowing punctuation regrouping.

    An encoder/tokenizer round trip may change whitespace or group punctuation
    differently.  It must not remove, substitute or duplicate reference text.
    If it does, reject the estimate instead of silently accepting edited ASR.
    """
    source = list(re.finditer(r"\S+", text))
    estimates = []
    offset = 0
    for word in aligned_words:
        content = _compact(str(word.get("word", word.get("text", ""))))
        if not content:
            continue
        estimates.append((offset, offset + len(content), word))
        offset += len(content)
    original = "".join(_compact(m.group()) for m in source)
    actual = "".join(_compact(str(w.get("word", w.get("text", ""))))
                     for w in aligned_words)
    if original != actual:
        raise ValueError("Aligner changed the reference text; estimates rejected")

    result = []
    offset = 0
    cursor = 0
    previous_end = 0.0
    for match in source:
        end_offset = offset + len(_compact(match.group()))
        while cursor < len(estimates) and estimates[cursor][1] <= offset:
            cursor += 1
        overlapping = []
        index = cursor
        while index < len(estimates) and estimates[index][0] < end_offset:
            overlapping.append(estimates[index][2])
            index += 1
        entry = {"text": match.group(), "start": previous_end,
                 "end": previous_end, "timing_unreliable": True}
        try:
            # Punctuation has no acoustic duration. A separately tokenized
            # zero-duration comma must not invalidate an otherwise timed word.
            spoken = [w for w in overlapping
                      if any(c.isalnum() for c in str(w.get("word", w.get("text", ""))))]
            timed = [w for w in overlapping if w in spoken or
                     (math.isfinite(float(w.get("start", 0)))
                      and math.isfinite(float(w.get("end", 0)))
                      and float(w.get("start", 0)) < float(w.get("end", 0)))]
            timed = timed or overlapping
            start = float(timed[0]["start"])
            end = float(timed[-1]["end"])
            valid = (math.isfinite(start) and math.isfinite(end)
                     and 0 <= start < end and start >= previous_end - .02
                     and end - start <= 3.0
                     and (duration is None or end <= duration + .02))
            for word in timed:
                ws, we = float(word["start"]), float(word["end"])
                valid &= math.isfinite(ws) and math.isfinite(we) and ws < we
                valid &= not word.get("timing_unreliable", False)
            if valid:
                entry.update(start=max(start, previous_end), end=end,
                             timing_unreliable=False)
                previous_end = end
            scores = [w["alignment_score"] for w in timed if "alignment_score" in w]
            if scores:
                entry["alignment_score"] = min(scores)
        except (IndexError, KeyError, TypeError, ValueError):
            pass
        result.append(entry)
        offset = end_offset
    return result


def engine_words(segments: list[dict],
                 duration: float | None = None) -> list[dict] | None:
    """Use engine word timestamps only when they preserve ALL segment text."""
    if not segments or not all(s.get("words") for s in segments if s.get("text", "").strip()):
        return None
    words = []
    for segment in segments:
        for word in segment.get("words", []):
            if isinstance(word, dict):
                words.append(word)
            else:
                words.append({"word": word.word, "start": word.start,
                              "end": word.end})
    text = " ".join(s.get("text", "") for s in segments).strip()
    try:
        return _reference_words(text, words, duration)
    except ValueError:
        return None


@lru_cache(maxsize=1)
def _load_model(model_name: str):
    import stable_whisper

    # Reuses the normal faster-whisper cache; never uses a remote ASR service.
    return stable_whisper.load_faster_whisper(
        model_name, device="cpu", compute_type="int8")


def _detect_language(model, audio_path: Path) -> str:
    from faster_whisper.audio import decode_audio

    audio = decode_audio(str(audio_path), sampling_rate=16000)
    language, probability, _ = model.detect_language(audio=audio, vad_filter=True)
    if not language or not math.isfinite(probability) or probability < .5:
        raise ValueError("Audio language could not be established for alignment")
    return language


def align_transcript(path: Path, segments: list[dict], language: str | None,
                      *, model_name: str = "small",
                      duration: float | None = None, progress=None,
                      backend: str = "ctc") -> AlignmentResult:
    """Return word segments or an explicitly UNTIMED, complete fallback."""
    existing = engine_words(segments, duration)
    if existing is not None:
        return AlignmentResult(existing, language or "unknown", "engine_words")
    text = " ".join(s.get("text", "") for s in segments).strip()
    if not text:
        return AlignmentResult([], language or "unknown", "empty")
    try:
        if not path.is_file():
            raise ValueError("Audio unavailable for word alignment")
        code = (language or "").strip().lower()
        if code in {"", "auto", "unknown"}:
            code = _detect_language(_load_model(model_name), path)
        elif len(code) > 3:
            from stable_whisper.whisper_compatibility import TO_LANGUAGE_CODE
            code = TO_LANGUAGE_CODE.get(code, code)
        if backend == "ctc":
            try:
                from ctc_alignment import MODELS, align
            except Exception:
                # A broken CTC stack (e.g. a binary extension that no longer
                # matches the installed NumPy) must fall back, not give up.
                LOG.warning("CTC alignment module unavailable; trying stable-ts",
                            exc_info=False)
            else:
                if code in MODELS:
                    try:
                        words = align(path, text, code, progress)
                        timed = _reference_words(text, words, duration)
                        warnings = (["Some words have uncertain CTC timing"]
                                    if any(w["timing_unreliable"] for w in timed) else [])
                        return AlignmentResult(timed, code, "ctc_forced_alignment",
                                               warnings)
                    except Exception:
                        LOG.warning("CTC alignment unavailable; trying stable-ts",
                                    exc_info=False)
                        LOG.debug("CTC alignment failure", exc_info=True)
        if progress:
            progress("loading word alignment model", 0)
        model = _load_model(model_name)
        if progress:
            progress("aligning transcript words", .05)
        result = model.align(
            str(path), text, language=code, verbose=None,
            # Fast mode drifted badly on the real multi-speaker meeting.
            # These settings substantially improved its alignment coverage
            # without changing reference text or downloading a larger model.
            remove_instant_words=False, fast_mode=False, token_step=200,
            regroup=False, suppress_silence=True,
            progress_callback=(
                (lambda done, total: progress(
                    "aligning transcript words", min(.99, done / total)))
                if progress else None))
        if result is None:
            raise ValueError("Aligner returned no word estimates")
        data = result.to_dict()
        words = [word for segment in data.get("segments", [])
                 for word in segment.get("words", [])]
        timed = _reference_words(text, words, duration)
        if not timed:
            raise ValueError("Aligner returned no words")
        if progress:
            progress("aligned transcript words", 1)
        warnings = (["Some words could not be timed reliably; speaker withheld"]
                    if any(w["timing_unreliable"] for w in timed) else [])
        return AlignmentResult(timed, code, "forced_alignment", warnings)
    except Exception as exc:
        # Alignment is optional, but uncertainty must never look like success.
        warning = f"Word alignment unavailable ({type(exc).__name__}); text retained without speaker attribution"
        LOG.warning("%s", warning)
        LOG.debug("Alignment failure", exc_info=True)
        return AlignmentResult(untimed_segments(segments), language or "unknown",
                               "unavailable", [warning])
