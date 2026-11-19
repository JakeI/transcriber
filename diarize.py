"""Speaker diarization ("who spoke when") for the transcriber.

Adds a ``"speaker"`` label (``"Speaker 1"``, ``"Speaker 2"``, ...) to each
transcript segment, using only freely downloadable components and **no
Hugging Face token**:

* Speech activity detection: the Silero VAD that ships bundled inside
  ``faster-whisper`` (no network access needed).
* Speaker embeddings: ``resemblyzer``'s ``VoiceEncoder``. Its pretrained
  weights are fetched once from a GitHub release (not gated by any account).
* Clustering: threshold-based average-linkage agglomerative clustering on
  cosine similarity via scipy's ``linkage``/``fcluster`` (a hard runtime
  dependency). Pairwise distances are condensed blockwise so memory stays
  bounded, and a single dendrogram is built and re-cut for the threshold
  search. The default similarity threshold is 0.68 — embeddings of the same
  speaker are usually more similar than ~0.7 while different speakers fall
  below ~0.6, so any value in the 0.6–0.75 range works; the threshold is
  nudged automatically to honour ``min_speakers`` / ``max_speakers``, and
  when both pin the same count (and there are enough samples) a
  deterministic exact ``maxclust`` cut is used instead. A pure-numpy
  fallback exists only for small inputs.
* Mapping: each transcript segment gets the speaker with the largest total
  overlap across that speaker's turn spans (aggregated per speaker, not won
  by whichever equal-sized window happened to come first).

Window policy (fixed short windows, bounded budget):

* Speech is embedded in windows of at most 2.5 s that advance in 1.25 s
  steps, so neighbouring windows overlap and the *whole* recording gets the
  same window resolution. Long recordings no longer get longer — and hence
  more blurred — windows; rapid turn-taking inside one window is what the
  overlap is there to catch.
* The number of windows is bounded (``_MAX_WINDOWS`` = 6000 — roughly two
  hours of continuous speech, so a 32-minute meeting's ~1550 windows are
  all embedded and the meeting is fully covered). Only a truly huge
  recording exceeds the budget; when one does, windows are thinned
  deterministically (every k-th window) and the uncovered speech stays
  uncovered: mapping leaves segments there without a speaker label. Windows
  are never lengthened to keep the count down, and a trailing piece of
  speech shorter than the minimum window is dropped instead of being glued
  onto the previous window across whatever silence follows it.

Attribution policy (uncertainty stays uncertain):

* Segments marked ``timing_unreliable`` and zero-duration words are never
  labelled.
* A segment that overlaps no embedded turn span (silence, or speech beyond
  the embedding budget) gets no speaker — there is deliberately no
  "nearest window" fallback across long silence.
* When the two best speakers' overlaps are near-equal, attribution is
  counted mixed and the segment gets ``UNKNOWN_SPEAKER`` instead of a
  guess; ``Unknown speaker`` is excluded from ``count_speakers``.
* Speaker numbers are assigned once per recording, ordered by first
  appearance, so they stay stable across the whole note.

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

# Speech is embedded in windows of at most this length, advancing in
# ``_HOP_S`` steps so neighbouring windows overlap (~50 %). Fixed short
# windows everywhere: window length never grows with the recording.
_MAX_WINDOW_S = 2.5
_HOP_S = 1.25
_MIN_WINDOW_S = 0.4
_MIN_EMBED_S = 0.4
#: Embedding budget, sized for full coverage of real meetings: at 2.5 s
#: windows on a 1.25 s hop (~0.8 windows per second of speech) a 32-minute
#: meeting needs ~1550 windows and two hours of continuous speech ~5760 —
#: all within budget. Only truly huge recordings exceed it; they get every
#: k-th window (deterministic thinning) and the uncovered speech is left
#: unlabelled rather than embedded with longer, more blurred windows. The
#: scipy clustering path keeps the cost bounded at this scale (blockwise
#: condensed distances, one dendrogram, ~144 MB of condensed float64 at
#: 6000 windows).
_MAX_WINDOWS = 6000
#: Above this many embeddings, clustering without scipy raises instead of
#: running the O(n³) pure-numpy fallback (scipy is a hard runtime
#: dependency; the failure degrades gracefully in ``assign_speakers``).
_NUMPY_FALLBACK_MAX_EMBEDDINGS = 500

#: Label for mixed/uncertain attribution; excluded from ``count_speakers``.
UNKNOWN_SPEAKER = "Unknown speaker"
#: A segment whose runner-up speaker overlap reaches this fraction of the
#: best speaker's overlap is treated as mixed attribution.
_MIXED_RATIO = 0.9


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
    Segments marked ``timing_unreliable`` and zero-duration segments are
    returned without a speaker key. The input list and its dicts are never
    mutated; labels are ordered by first appearance. Segments whose time does
    not overlap any identified turn span, and segments whose attribution is
    mixed (two speakers with near-equal overlap), get ``UNKNOWN_SPEAKER``
    instead of a guess. On any failure a warning is logged on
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


def diarize_turns(
    audio_path: Any,
    *,
    min_speakers: int = 1,
    max_speakers: int = 8,
    progress=None,
) -> list[dict]:
    """Return the recording's speaker turns as ``{"start", "end", "speaker"}``.

    Turns are merged from the overlapping embedding windows: consecutive
    windows of the same speaker form one span; when the speaker changes, the
    boundary is the midpoint of the overlap between the last window of the
    old and the first window of the new speaker (window overlap makes exact
    boundaries ambiguous; the midpoint splits the difference). Speaker
    numbers follow global first appearance, so they match the labels
    :func:`assign_speakers` produces for the same recording. On any failure a
    warning is logged and an empty list is returned.
    """
    try:
        chunks = _diarize_windows(audio_path, min_speakers, max_speakers, progress)
    except Exception:
        logger.warning(
            "Speaker diarization failed; returning no turns", exc_info=True
        )
        return []
    return _merge_turns(chunks)


def count_speakers(segments: list[dict]) -> int:
    """Return the number of distinct speakers in ``segments`` (0 if none).

    ``UNKNOWN_SPEAKER`` entries (mixed/uncertain attribution) are excluded.
    """
    return len(
        {
            segment["speaker"]
            for segment in segments
            if isinstance(segment, dict) and segment.get("speaker")
            and segment["speaker"] != UNKNOWN_SPEAKER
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

    No detected speech means no speaker evidence. Never fabricate uniform
    speech windows merely to obtain labels on silence or noise.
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
        logger.warning("VAD found no speech; speaker attribution withheld")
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
    """Cut speech chunks into fixed short embedding windows.

    Windows are at most ``_MAX_WINDOW_S`` long and advance in ``_HOP_S``
    steps, so neighbouring windows overlap and every part of the recording
    gets the same window resolution — long recordings do not get longer
    (more blurred) windows. A window that would not extend past the previous
    window's end is skipped, and a trailing piece of speech shorter than
    ``_MIN_WINDOW_S`` is dropped rather than glued onto the previous window
    across the silence that follows it. When the whole recording needs more
    than ``_MAX_WINDOWS`` windows, they are thinned deterministically (every
    k-th window is kept) and a warning is logged: the uncovered speech stays
    uncovered, and mapping will leave segments there unlabelled.
    """
    windows: list[tuple[float, float]] = []
    for start, end in chunks:
        covered = start - 1.0
        t = start
        while end - t >= _MIN_WINDOW_S:
            window_end = min(t + _MAX_WINDOW_S, end)
            if window_end > covered:
                windows.append((t, window_end))
                covered = window_end
            t += _HOP_S
    if len(windows) > _MAX_WINDOWS:
        keep = np.unique(
            np.linspace(0, len(windows) - 1, _MAX_WINDOWS).astype(int)
        )
        logger.warning(
            "Diarization embedding budget exceeded: %d windows needed, "
            "keeping %d; speech between the kept windows will be left "
            "without a speaker label", len(windows), len(keep))
        windows = [windows[i] for i in keep]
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


def _condensed_cosine_distances(embeddings: np.ndarray) -> np.ndarray:
    """Upper-triangular cosine distances in scipy's condensed form.

    Computed in row blocks so the peak memory is the condensed array itself
    (n·(n−1)/2 float64 ≈ 144 MB at the 6000-window budget) plus one
    block×n similarity tile — never the full n×n matrix.
    """
    embeddings = np.asarray(embeddings, dtype=np.float64)
    n = embeddings.shape[0]
    condensed = np.empty(n * (n - 1) // 2, dtype=np.float64)
    if n < 2:
        return condensed
    unit = embeddings / np.maximum(
        np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12
    )
    block = 256
    for i0 in range(0, n - 1, block):
        i1 = min(i0 + block, n)
        similarity = unit[i0:i1] @ unit.T
        distance = np.clip(1.0 - similarity, 0.0, 2.0)
        for local in range(i1 - i0):
            i = i0 + local
            offset = i * n - i * (i + 1) // 2
            condensed[offset : offset + (n - i - 1)] = distance[local, i + 1 :]
    return condensed


def _cut_linkage(condensed: np.ndarray, similarity_threshold: float) -> list[int]:
    """Build one average-linkage dendrogram and cut it at ``1 - threshold``."""
    from scipy.cluster.hierarchy import fcluster, linkage

    tree = linkage(condensed, method="average")
    cut = max(1e-12, 1.0 - similarity_threshold)
    return [int(label) for label in fcluster(tree, t=cut, criterion="distance")]


def _agglomerative_cluster(
    embeddings: np.ndarray, similarity_threshold: float
) -> list[int]:
    """Average-linkage agglomerative clustering on cosine similarity.

    Merges clusters while their average pairwise cosine similarity is at
    least ``similarity_threshold`` — equivalent to cutting the average-
    linkage dendrogram at the distance ``1 - similarity_threshold``. The
    scipy path computes condensed pairwise distances blockwise and clusters
    in O(n²) time and memory; the pure-numpy
    ``_agglomerative_cluster_numpy`` is used only for small inputs when
    scipy is unavailable — at real-recording scale it raises instead of
    silently running an O(n³) Python loop. Returns one cluster label per
    embedding row.
    """
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if embeddings.ndim == 1:
        embeddings = embeddings[None, :]
    n = embeddings.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [0]

    try:
        import scipy.cluster.hierarchy  # noqa: F401  (availability probe)
    except ImportError:
        if n > _NUMPY_FALLBACK_MAX_EMBEDDINGS:
            raise RuntimeError(
                f"scipy is required to cluster {n} speaker embeddings; the "
                "pure-numpy fallback is limited to small inputs"
            ) from None
        return _agglomerative_cluster_numpy(embeddings, similarity_threshold)
    return _cut_linkage(
        _condensed_cosine_distances(embeddings), similarity_threshold
    )


def _agglomerative_cluster_numpy(
    embeddings: np.ndarray, similarity_threshold: float
) -> list[int]:
    """Average-linkage agglomerative clustering, pure numpy (scipy fallback).

    Same merge rule as :func:`_agglomerative_cluster`: merge while the
    average pairwise cosine similarity between two clusters is at least
    ``similarity_threshold``.
    """
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if embeddings.ndim == 1:
        embeddings = embeddings[None, :]
    n = embeddings.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [0]

    unit = embeddings / np.maximum(
        np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12
    )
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
    """Cluster embeddings, honouring the speaker bounds.

    A higher threshold fragments more (more clusters), a lower one merges
    more (fewer clusters). Exactly one dendrogram is built; the threshold
    search only re-cuts it, so honouring the bounds never costs a second
    O(n²) linkage build. When ``min_speakers == max_speakers`` and there
    are enough samples, a deterministic exact ``maxclust`` cut pins the
    count — no threshold search that could overshoot the requested number.
    (With perfectly identical embeddings all merge heights tie and no
    horizontal cut can split them; the cut then honours ``max_speakers``
    without fabricating speakers from identical audio.)
    """
    min_speakers = max(1, int(min_speakers))
    max_speakers = max(min_speakers, int(max_speakers))
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if embeddings.ndim == 1:
        embeddings = embeddings[None, :]
    n = embeddings.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [0]

    try:
        from scipy.cluster.hierarchy import fcluster, linkage
    except ImportError:
        if n > _NUMPY_FALLBACK_MAX_EMBEDDINGS:
            raise RuntimeError(
                f"scipy is required to cluster {n} speaker embeddings; the "
                "pure-numpy fallback is limited to small inputs"
            ) from None

        def cluster(threshold: float) -> list[int]:
            return _agglomerative_cluster_numpy(embeddings, threshold)

    else:
        tree = linkage(_condensed_cosine_distances(embeddings), method="average")

        if min_speakers == max_speakers and n >= min_speakers:
            return [
                int(label)
                for label in fcluster(tree, t=min_speakers, criterion="maxclust")
            ]

        def cluster(threshold: float) -> list[int]:
            cut = max(1e-12, 1.0 - threshold)
            return [
                int(label)
                for label in fcluster(tree, t=cut, criterion="distance")
            ]

    threshold = SIMILARITY_THRESHOLD
    labels = cluster(threshold)

    def count(lbs: list[int]) -> int:
        return len(set(lbs))

    while count(labels) < min_speakers and threshold < _THRESHOLD_CEILING:
        threshold += _THRESHOLD_STEP
        labels = cluster(threshold)
    while count(labels) > max_speakers and threshold > _THRESHOLD_FLOOR:
        threshold -= _THRESHOLD_STEP
        labels = cluster(threshold)
    return labels


def _name_speakers(chunks: list[dict], labels: list[int]) -> None:
    """Set ``chunks[i]["speaker"]`` ordered by first appearance."""
    order: dict[int, int] = {}
    for chunk, label in sorted(zip(chunks, labels), key=lambda pair: pair[0]["start"]):
        if label not in order:
            order[label] = len(order) + 1
    for chunk, label in zip(chunks, labels):
        chunk["speaker"] = f"Speaker {order[label]}"


def _merge_turns(chunks: list[dict]) -> list[dict]:
    """Merge embedded windows into non-overlapping per-speaker turn spans.

    Only touching or overlapping windows of the same speaker merge into one
    span. A gap between two windows — even of the same speaker — stays a
    gap: speech that was never embedded is never silently claimed by the
    surrounding turns, and nothing is attributed inside it. When the
    speaker changes within the touching/overlap region of two windows, the
    boundary is the midpoint of that region and the previous speaker's
    span end is reduced to it, so the ambiguous part is split between the
    speakers instead of being given to both.
    """
    turns: list[dict] = []
    for chunk in sorted(chunks, key=lambda c: (c["start"], c["end"])):
        speaker = chunk["speaker"]
        start, end = chunk["start"], chunk["end"]
        if turns and start <= turns[-1]["end"] + 1e-9:
            previous = turns[-1]
            if speaker == previous["speaker"]:
                previous["end"] = max(previous["end"], end)
                continue
            boundary = (previous["end"] + start) / 2.0
            previous["end"] = min(previous["end"], boundary)
            if boundary < end:
                turns.append(
                    {"start": boundary, "end": end, "speaker": speaker}
                )
            continue
        turns.append({"start": start, "end": end, "speaker": speaker})
    return turns


def _map_segments_to_speakers(
    segments: list[dict], turns: list[dict]
) -> list[dict]:
    """Attach a speaker to every segment based on per-speaker overlap sums.

    Each speaker's overlap with the segment is aggregated across all of that
    speaker's turn spans — a single window/span can no longer win merely by
    being encountered first among equal-sized windows. Any ``speaker`` key
    already present on a segment is removed first: labels are recomputed
    from the turn spans alone, so stale labels can never survive — segments
    that end up unlabelled (``timing_unreliable``, zero/negative or
    non-finite times, no overlapping span) stay unlabelled. A near-tie
    between the two best speakers counts as mixed attribution and gets
    ``UNKNOWN_SPEAKER`` rather than a guess. The input list and its dicts
    are never mutated.
    """
    mapped: list[dict] = []
    for segment in segments:
        segment = dict(segment)
        segment.pop("speaker", None)  # never keep a label from upstream
        try:
            start = float(segment.get("start", 0.0))
            end = float(segment.get("end", 0.0))
        except (TypeError, ValueError):
            mapped.append(segment)
            continue
        if (
            not segment.get("timing_unreliable")
            and math.isfinite(start)
            and math.isfinite(end)
            and 0.0 <= start < end
        ):
            overlap_by_speaker: dict[str, float] = {}
            for turn in turns:
                overlap = min(end, turn["end"]) - max(start, turn["start"])
                if overlap > 0.0:
                    speaker = turn["speaker"]
                    overlap_by_speaker[speaker] = (
                        overlap_by_speaker.get(speaker, 0.0) + overlap
                    )
            if overlap_by_speaker:
                ranked = sorted(
                    overlap_by_speaker.items(), key=lambda kv: (-kv[1], kv[0])
                )
                if len(ranked) > 1 and ranked[1][1] >= _MIXED_RATIO * ranked[0][1]:
                    segment["speaker"] = UNKNOWN_SPEAKER
                else:
                    segment["speaker"] = ranked[0][0]
        mapped.append(segment)
    return mapped


def _diarize_windows(
    audio_path: Any, min_speakers: int, max_speakers: int, progress=None,
) -> list[dict]:
    """Decode, detect speech, embed, cluster and name; return named windows."""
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
    return embedded


def _diarize(
    audio_path: Any, segments: list[dict], min_speakers: int, max_speakers: int,
    progress=None,
) -> list[dict]:
    if not segments:
        return []
    embedded = _diarize_windows(audio_path, min_speakers, max_speakers, progress)
    turns = _merge_turns(embedded)
    return _map_segments_to_speakers(segments, turns)
