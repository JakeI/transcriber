"""Speaker diarization ("who spoke when") for the transcriber.

Adds a ``"speaker"`` label (``"Speaker 1"``, ``"Speaker 2"``, ...) to each
transcript segment, using only freely downloadable components and **no
Hugging Face token**:

* Speech activity detection: the Silero VAD that ships bundled inside
  ``faster-whisper`` (no network access needed).
* Speaker embeddings: ``resemblyzer``'s ``VoiceEncoder``. Its pretrained
  weights are fetched once from a GitHub release (not gated by any account).
* Clustering: threshold-based average-linkage agglomerative clustering on
  cosine similarity, implemented with numpy only (no scipy). The default
  similarity threshold is 0.68 — embeddings of the same speaker are usually
  more similar than ~0.7 while different speakers fall below ~0.6, so any
  value in the 0.6–0.75 range works; the threshold is nudged automatically
  to honour ``min_speakers`` / ``max_speakers``.
* Mapping: each transcript segment gets the speaker of the speech window with
  the largest time overlap (ties/holes broken by nearest window midpoint).

Every step degrades gracefully: if a component is missing, the weights cannot
be downloaded, or the audio cannot be read, a warning is logged on
``recordings.diarize`` and the segments are returned unchanged (no speaker
keys). The input list and its dicts are never mutated or reordered.

For better-quality diarization see ``QUALITY_UPGRADES`` below.
"""

from __future__ import annotations

import logging
import math
import time
import warnings
from contextlib import contextmanager
from typing import Any

import numpy as np

logger = logging.getLogger("recordings.diarize")


@contextmanager
def quiet_pkg_resources():
    """Silence the pkg_resources deprecation warning at import time.

    resemblyzer imports webrtcvad, which imports pkg_resources; that emits
    a UserWarning on every import. Only this one warning is silenced —
    anything else is still surfaced.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
        yield

#: Public list of higher-quality diarization options that were *not* enabled
#: here, as ``(name, description)`` pairs. Surfaced in the README.
QUALITY_UPGRADES: list[tuple[str, str]] = [
    (
        "pyannote/speaker-diarization-3.1",
        "State-of-the-art end-to-end diarization pipeline; needs a free "
        "Hugging Face account, an access token, and accepting the model's "
        "user conditions (it is a gated model), which is why it is not the "
        "default here.",
    ),
    (
        "NVIDIA NeMo",
        "NVIDIA NeMo diarization (MSDD / Sortformer) recipes; very accurate "
        "but a heavyweight GPU stack with models hosted on Hugging Face / "
        "NGC.",
    ),
    (
        "3D-Speaker",
        "Alibaba's 3D-Speaker toolkit (ERes2NetV2 embeddings + clustering); "
        "freely downloadable weights on ModelScope/GitHub, no token needed.",
    ),
    (
        "whisperX",
        "WhisperX wraps Whisper with word-level alignment plus pyannote "
        "diarization in one CLI; convenient, but the diarization part still "
        "requires the pyannote Hugging Face token.",
    ),
]

SAMPLE_RATE = 16000

# Cosine-similarity threshold for "same speaker". Same-speaker resemblyzer
# embeddings typically score ~0.7+, different speakers ~0.4–0.6; anything in
# the 0.6–0.75 range is reasonable.
SIMILARITY_THRESHOLD = 0.68
#: How far the threshold may be nudged to honour min/max speaker counts.
_THRESHOLD_FLOOR = 0.30
_THRESHOLD_CEILING = 0.95
_THRESHOLD_STEP = 0.05

# Speech windows are cut to at most this length before embedding (shorter
# windows keep each embedding single-speaker); long files thin the windows
# out so clustering stays cheap.
_MAX_WINDOW_S = 2.5
_MIN_WINDOW_S = 0.4
_MIN_EMBED_S = 0.4
_MAX_WINDOWS = 300


def assign_speakers(
    audio_path: Any,
    segments: list[dict],
    *,
    min_speakers: int = 1,
    max_speakers: int = 8,
    progress=None,
) -> list[dict]:
    """Return a new list of segments, each with a ``"speaker"`` key added.

    ``segments`` items must at least contain ``"start"``/``"end"`` in seconds.
    The input list and its dicts are never mutated; labels are ordered by
    first appearance. On any failure a warning is logged on
    ``recordings.diarize`` and the segments are returned unchanged (without
    speaker keys).
    """
    segments = list(segments)
    try:
        return _diarize(audio_path, segments, min_speakers, max_speakers, progress)
    except Exception:
        logger.warning(
            "Speaker diarization failed; returning segments without speaker "
            "labels",
            exc_info=True,
        )
        return [dict(segment) for segment in segments]


def count_speakers(segments: list[dict]) -> int:
    """Return the number of distinct speakers in ``segments`` (0 if none)."""
    return len(
        {
            segment["speaker"]
            for segment in segments
            if isinstance(segment, dict) and segment.get("speaker")
        }
    )


# ---------------------------------------------------------------------------
# Pipeline steps. Kept as module-level functions so tests can fake them.


def _load_audio(audio_path: Any) -> np.ndarray:
    """Load ``audio_path`` as mono 16 kHz float32 numpy audio."""
    from faster_whisper.audio import decode_audio

    audio = decode_audio(audio_path, sampling_rate=SAMPLE_RATE)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:  # defensive: decode_audio already returns mono
        audio = audio.mean(axis=-1).astype(np.float32)
    return audio


def _detect_speech(audio: np.ndarray) -> list[tuple[float, float]]:
    """Return speech ``(start, end)`` windows in seconds via Silero VAD.

    Falls back to uniform windows over the whole file when the VAD finds
    nothing (or fails), so diarization still works on synthetic audio.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(
        threshold=0.5,
        min_speech_duration_ms=300,
        min_silence_duration_ms=500,
        speech_pad_ms=100,
    )
    timestamps = get_speech_timestamps(
        audio, options, sampling_rate=SAMPLE_RATE
    )
    chunks = [
        (float(t["start"]) / SAMPLE_RATE, float(t["end"]) / SAMPLE_RATE)
        for t in timestamps
    ]
    chunks = _merge_overlapping(chunks)
    if not chunks:
        logger.warning("VAD found no speech; using uniform windows instead")
        duration = len(audio) / SAMPLE_RATE
        chunks = [
            (float(t), min(t + 5.0, duration)) for t in _arange(0.0, duration, 5.0)
        ]
    return chunks


def _arange(start: float, stop: float, step: float) -> list[float]:
    if stop <= start:
        return []
    return [start + i * step for i in range(max(1, math.ceil((stop - start) / step)))]


def _merge_overlapping(chunks: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sort by start and clamp overlaps (speech_pad can make windows touch)."""
    merged: list[tuple[float, float]] = []
    for start, end in sorted(chunks):
        if end - start <= 0:
            continue
        if merged and start < merged[-1][1]:
            prev_start, prev_end = merged[-1]
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _split_windows(chunks: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Split speech chunks into embedding windows of at most ``_MAX_WINDOW_S``."""
    total = sum(end - start for start, end in chunks)
    window = max(_MAX_WINDOW_S, total / _MAX_WINDOWS)
    windows: list[tuple[float, float]] = []
    for start, end in chunks:
        t = start
        while end - t >= window + _MIN_WINDOW_S:
            windows.append((t, t + window))
            t += window
        if end - t >= _MIN_WINDOW_S:
            windows.append((t, end))
        elif windows:
            # Tuck tiny remainders into the previous window.
            prev_start, _ = windows[-1]
            windows[-1] = (prev_start, end)
    return windows


def _build_encoder() -> Any:
    """Create a resemblyzer VoiceEncoder (downloads weights on first use)."""
    with quiet_pkg_resources():
        from resemblyzer import VoiceEncoder

    return VoiceEncoder(verbose=False)


def _embed_chunks(
    encoder: Any, audio: np.ndarray, windows: list[tuple[float, float]],
    progress=None,
) -> list[dict]:
    """Embed each speech window; returns ``{start, end, embedding}`` dicts."""
    with quiet_pkg_resources():
        from resemblyzer import preprocess_wav
    embedded: list[dict] = []
    min_samples = int(_MIN_EMBED_S * SAMPLE_RATE)
    last_report = 0
    for index, (start, end) in enumerate(windows, 1):
        if progress and (time.monotonic() - last_report >= .5 or index == len(windows)):
            progress("speaker embeddings", .15 + .7 * (index - 1) / len(windows),
                     windows_done=index - 1, windows_total=len(windows))
            last_report = time.monotonic()
        piece = audio[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]
        if piece.size < min_samples:
            continue
        try:
            piece = preprocess_wav(piece, source_sr=SAMPLE_RATE)
        except Exception:
            logger.warning("preprocess_wav failed on one window; using raw audio")
        if piece.size < min_samples:
            continue
        embedding = np.asarray(encoder.embed_utterance(piece), dtype=np.float64)
        embedded.append({"start": start, "end": end, "embedding": embedding})
    return embedded


def _agglomerative_cluster(
    embeddings: np.ndarray, similarity_threshold: float
) -> list[int]:
    """Average-linkage agglomerative clustering on cosine similarity.

    Merges clusters while their average pairwise cosine similarity is at least
    ``similarity_threshold``. Returns one cluster label per embedding row.
    """
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if embeddings.ndim == 1:
        embeddings = embeddings[None, :]
    n = embeddings.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [0]

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = embeddings / norms
    cross = unit @ unit.T  # cross[i, j] = summed sim between clusters i and j
    np.fill_diagonal(cross, 0.0)

    sizes = np.ones(n)
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    labels = list(range(n))
    active = list(range(n))

    while len(active) > 1:
        idx = np.asarray(active)
        denom = np.outer(sizes[idx], sizes[idx])
        avg = cross[np.ix_(idx, idx)] / np.maximum(denom, 1e-12)
        r = np.arange(len(active))
        avg[r, r] = -np.inf
        flat = int(np.argmax(avg))
        i_rel, j_rel = divmod(flat, len(active))
        if avg[i_rel, j_rel] < similarity_threshold:
            break
        i, j = int(idx[i_rel]), int(idx[j_rel])
        merged = members.pop(j)
        members[i].extend(merged)
        for m in merged:
            labels[m] = i
        sizes[i] += sizes[j]
        cross[i, :] += cross[j, :]
        cross[:, i] += cross[:, j]
        cross[i, i] = 0.0
        active.remove(j)
    return labels


def _cluster_labels(
    embeddings: np.ndarray, min_speakers: int, max_speakers: int
) -> list[int]:
    """Cluster embeddings, nudging the threshold to honour speaker bounds.

    A higher threshold fragments more (more clusters), a lower one merges
    more (fewer clusters).
    """
    min_speakers = max(1, int(min_speakers))
    max_speakers = max(min_speakers, int(max_speakers))
    threshold = SIMILARITY_THRESHOLD
    labels = _agglomerative_cluster(embeddings, threshold)

    def count(lbs: list[int]) -> int:
        return len(set(lbs))

    while count(labels) < min_speakers and threshold < _THRESHOLD_CEILING:
        threshold += _THRESHOLD_STEP
        labels = _agglomerative_cluster(embeddings, threshold)
    while count(labels) > max_speakers and threshold > _THRESHOLD_FLOOR:
        threshold -= _THRESHOLD_STEP
        labels = _agglomerative_cluster(embeddings, threshold)
    return labels


def _name_speakers(chunks: list[dict], labels: list[int]) -> None:
    """Set ``chunks[i]["speaker"]`` ordered by first appearance."""
    order: dict[int, int] = {}
    for chunk, label in sorted(zip(chunks, labels), key=lambda pair: pair[0]["start"]):
        if label not in order:
            order[label] = len(order) + 1
    for chunk, label in zip(chunks, labels):
        chunk["speaker"] = f"Speaker {order[label]}"


def _map_segments_to_speakers(
    segments: list[dict], chunks: list[dict]
) -> list[dict]:
    """Attach the dominant-overlap speaker of each chunk to every segment."""
    mapped: list[dict] = []
    for segment in segments:
        segment = dict(segment)
        start = float(segment.get("start", 0.0))
        end = float(segment.get("end", 0.0))
        best_label: str | None = None
        best_overlap = 0.0
        nearest_label: str | None = None
        nearest_dist = math.inf
        for chunk in chunks:
            overlap = min(end, chunk["end"]) - max(start, chunk["start"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_label = chunk["speaker"]
            dist = abs(
                (start + end) / 2 - (chunk["start"] + chunk["end"]) / 2
            )
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_label = chunk["speaker"]
        label = best_label or nearest_label
        if label:
            segment["speaker"] = label
        mapped.append(segment)
    return mapped


def _diarize(
    audio_path: Any, segments: list[dict], min_speakers: int, max_speakers: int,
    progress=None,
) -> list[dict]:
    if not segments:
        return []
    if progress:
        progress("decoding audio", 0)
    audio = _load_audio(audio_path)
    if progress:
        progress("detecting speech", .05)
    speech = _detect_speech(audio)
    windows = _split_windows(speech)
    if progress:
        progress("loading speaker encoder", .1, windows_total=len(windows))
    encoder = _build_encoder()
    embedded = (_embed_chunks(encoder, audio, windows, progress)
                if progress else _embed_chunks(encoder, audio, windows))
    if not embedded:
        raise RuntimeError("no embeddable speech windows were found")
    if progress:
        progress("clustering speakers", .9, windows_done=len(embedded),
                 windows_total=len(windows))
    labels = _cluster_labels(
        np.stack([chunk["embedding"] for chunk in embedded]),
        min_speakers,
        max_speakers,
    )
    _name_speakers(embedded, labels)
    if progress:
        progress("mapping speaker turns", 1, speakers=len(set(labels)))
    return _map_segments_to_speakers(segments, embedded)
