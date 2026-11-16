#!/usr/bin/env python3
"""Cheap empty-recording pre-check that runs before ASR.

`check_audio` answers a single question: does this file contain any audio at
all?  It returns a precise reason string when a recording is provably empty,
and `None` in every other case — both "it has audio" and "cannot tell".
Callers therefore treat `None` as "proceed with normal ASR", which guarantees
that a missing, corrupt or otherwise undecodable file is never silently
misclassified as empty.

Design:

- Uses PyAV (the same decoder stack the transcription pipeline already
  ships), imported lazily so that importing this module stays cheap.  No ASR,
  VAD or diarization imports, no network access, no cache or state files.
- Streams frame by frame: peak memory is one audio frame, never the whole
  file.  Decoding stops at the first non-silent sample.
- No amplitude threshold: a single sample that deviates from exact digital
  silence counts as audio, however quiet.  Digital silence is exact zero for
  signed-integer and float formats, and the midpoint 128 for unsigned 8-bit
  PCM.
- Samples are inspected in place via `frame.to_ndarray()`; all channels are
  checked before any (in fact: no) downmixing, so stereo channels recorded in
  opposite phase are still detected.  Packet padding is never read.
"""

from __future__ import annotations

import logging
from pathlib import Path

LOG = logging.getLogger("recordings.audio_check")

__all__ = ["check_audio"]

# Digital silence for unsigned 8-bit PCM is the midpoint of the sample range,
# not zero (0 would be full negative amplitude).
_UNSIGNED_8BIT_SILENCE = 128


def check_audio(path: Path) -> str | None:
    """Return why `path` is a provably empty recording, or `None`.

    Returned reason strings (empty recording):
      - the file is zero bytes;
      - the container has a valid audio stream that decodes to no samples;
      - every decoded sample of the audio stream is exactly digital silence
        (exact zero, or the midpoint 128 for unsigned 8-bit PCM).

    Returns `None` — meaning "has audio, or unknown, proceed with normal
    ASR" — when:
      - any decoded sample deviates from digital silence by even one step
        (decoding stops immediately, and no downmixing can hide it);
      - the file is missing or unreadable;
      - the container cannot be opened or the stream cannot be decoded
        (corrupt or unsupported input);
      - there is no audio stream at all.

    Unknown outcomes are logged at DEBUG level; they are deliberately not
    errors, because the subsequent ASR run will surface the real problem.
    """
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError as exc:
        LOG.debug("audio check: cannot stat %s (%s); treating as unknown", path, exc)
        return None
    if size == 0:
        return "file is zero bytes (0 bytes)"

    import av  # deferred: keeps `import audio_check` cheap and lets tests mock PyAV

    try:
        with av.open(str(path)) as container:
            streams = container.streams.audio
            if not streams:
                LOG.debug(
                    "audio check: %s has no audio stream; treating as unknown", path
                )
                return None
            samples_seen = 0
            unsigned_8bit = False
            signed_or_float = False
            # A container can have several audio tracks as well as channels.
            # Silence on its first track must not hide speech on another one.
            for frame in container.decode(streams):
                # Hold exactly one frame of samples at a time.
                samples = frame.to_ndarray()
                is_unsigned = samples.dtype.name == "uint8"
                unsigned_8bit |= is_unsigned
                signed_or_float |= not is_unsigned
                silence = _UNSIGNED_8BIT_SILENCE if is_unsigned else 0
                # Elementwise over every channel of the frame — no downmix,
                # so opposite-phase stereo cannot cancel out.
                if (samples != silence).any():
                    # Real audio (possibly extremely quiet).  Stop decoding now.
                    return None
                samples_seen += samples.size
    except Exception as exc:  # noqa: BLE001 - any decoder failure must read as "unknown"
        LOG.debug(
            "audio check: could not decode %s (%s: %s); treating as unknown",
            path,
            type(exc).__name__,
            exc,
        )
        return None

    if samples_seen == 0:
        return "audio stream decoded but contains no samples (0 samples)"
    if unsigned_8bit and signed_or_float:
        return (f"all {samples_seen} decoded samples are digital silence "
                "(exactly zero, or midpoint 128 for unsigned 8-bit PCM)")
    if unsigned_8bit:
        return (
            f"all {samples_seen} decoded samples are exactly "
            f"{_UNSIGNED_8BIT_SILENCE} (digital silence in unsigned 8-bit PCM)"
        )
    return f"all {samples_seen} decoded samples are exactly zero (digital silence)"
