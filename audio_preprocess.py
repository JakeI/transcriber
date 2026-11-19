"""Conservative adaptive audio preparation for transcription.

Analyses a recording in overlapping sections and, only where the analysis is
confident, applies bounded corrective filters before transcription. Designed
for the transcriber pipeline's sources (16 kHz recorder WAV, StreamTap MP3,
Sound Recorder M4A).

Design rules (all deliberate):

* ``mode="off"`` returns the original path untouched; nothing is decoded,
  analysed or filtered.
* ``filters=()`` (the default) means *analyse only*: the file is decoded
  read-only for the report, but the ORIGINAL path is yielded — no re-encode.
* Speech/non-speech decisions use the bundled Silero VAD (via
  faster-whisper, per channel, resampled with scipy when needed) with
  conservative padding around speech. Only VAD-confirmed speech counts;
  quiet speech near the noise floor is part of the protected speech mask and
  never feeds a noise estimate. If the VAD is unavailable, or confirms no
  speech at all, nothing is filtered — there is no amplitude-based fallback
  guessing.
* Every filter is applied per section and per channel, only where the
  analysis is confident. Sections without enough confirmed speech pass
  through unfiltered *in the waveform*; note that whenever any filter ran,
  the whole scratch copy is re-encoded to PCM16 WAV, so untouched sections
  are waveform-passthrough, not bit-identical to the lossy source encoding.
  Byte identity with the original file holds only when the ORIGINAL path is
  yielded — i.e. whenever no filter was applied anywhere (mode off, analyse
  only, VAD unavailable/no speech, or nothing reliably supported).
* Filter chain per section: highpass first; when both highpass and denoise
  run, the noise spectrum is RE-estimated from the already-highpassed
  samples under the same VAD mask, then bounded spectral subtraction is
  applied. The suppression floor is ``max_noise_reduction_db``.
* The output always has the same sample rate, channel count and sample count
  as the input. No trimming, no silence deletion, no time stretch. Channels
  are never downmixed (anti-phase stereo is safe); analysis never sums
  channels.
* A section whose processed candidate would exceed full scale is rejected
  and left untouched (bounded gain plus the headroom guard make this rare).
  There is no global downscaling of the recording or of clean sections.
* Clipping is detected and reported but never "repaired": clipped samples
  cannot be restored, so the report warns and gain is withheld instead of
  inventing declipping.
* On unavailable or failed analysis the original path is returned with a
  warning and reason in the report. ASR errors are never touched or hidden —
  this module only prepares audio.
* Intermediates live in a unique scratch directory under ``/tmp/opencode``
  and are removed when the context exits (success, error or caller
  exception).
* The report is JSON-serialisable with finite scalars, bounded (aggregated
  counts and metrics, fixed reason vocabulary) and contains no transcript
  text or secrets.

Filters (allow-list) and their thresholds
-----------------------------------------

``highpass``
    Fourth-order Butterworth (24 dB/oct) high-pass at a fixed conservative
    corner of 70 Hz (male F0 starts around 85 Hz; the corner only trims
    rumble and mains hum). Applied to a section only when a reliable VAD
    non-speech reference exists (enough non-speech STFT columns, floor above
    the silence floor) AND that independently measured spectrum shows rumble
    (20–65 Hz band within 8 dB of the 300–1500 Hz band) or mains hum (peak
    at 45–65 Hz or 90–130 Hz at least 8 dB above the 20–300 Hz median).
    No speech-level or SNR gate on purpose: a dominant constant hum can mask
    amplitude spread while VAD still confirms speech, and gating the hum
    filter on SNR would leave humdified recordings untouched.

``gain``
    Boost-only level correction. Applied to a section only when VAD-confirmed
    speech is present (the level comes from VAD-masked frames only), its
    90th-percentile level is below −23 dBFS (target −20 dBFS plus 3 dB
    hysteresis), the section peak is at or below −6 dBFS (headroom guard),
    and the required gain is at least 1 dB. Clamped to ``max_gain_db``
    (default 6 dB). Gain never attenuates and has no SNR gate — a quiet
    remote voice matters exactly as much as a loud one.

``denoise``
    Bounded spectral subtraction (scipy STFT, per section and channel). The
    noise spectrum is the median power over VAD-non-speech STFT columns —
    columns overlapping speech by at most 2 %, so quiet speech can never be
    used as a noise reference. Applied only when the section has confirmed
    speech, enough non-speech columns, a noise floor above −70 dBFS (below
    that is silence — nothing to improve) and an estimated SNR ≥ 15 dB.
    This is the one filter that keeps a conservative SNR gate, because wrong
    spectral subtraction damages speech audibly. Suppression is floored at
    ``max_noise_reduction_db`` (default 6 dB).

Public API::

    with prepare_audio(path, settings, progress) as prepared:
        transcribe(prepared.path)      # prepared.path, prepared.report
"""

from __future__ import annotations

import logging
import math
import shutil
import tempfile
import warnings
import wave
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
from scipy import signal as sp_signal

# The config owner owns the policy class (defaults, validation and per-source
# overrides are merged there); re-exported here as the single source of truth.
from config import PreprocessingSettings

__all__ = ["PreprocessingSettings", "PreparedAudio", "prepare_audio"]

logger = logging.getLogger("recordings.audio_preprocess")

_SCRATCH_ROOT = "/tmp/opencode"
_SCRATCH_PREFIX = "audio_preprocess-"

#: Filter allow-list. Anything else in ``settings.filters`` is ignored with a
#: warning (no third-party denoisers or models are used).
_FILTERS: tuple[str, ...] = ("highpass", "denoise", "gain")

# --- speech reference (Silero VAD) ------------------------------------------
_VAD_SR = 16000          # Silero's native rate; channels are resampled to it
_VAD_PAD_S = 0.25        # conservative padding around every speech region
_MIN_SPEECH_COVERAGE = 0.2   # window share of VAD speech to act at all

# --- level gates ------------------------------------------------------------
_SILENCE_FLOOR_DB = -70.0    # noise floor below this = silence, leave alone
_MIN_SNR_DB = 15.0           # speech↔floor gap needed for denoise
_GAIN_TARGET_DBFS = -20.0
_GAIN_MARGIN_DB = 3.0
_GAIN_PEAK_GUARD_DBFS = -6.0
_GAIN_MIN_DB = 1.0
_FULL_SCALE = 0.999

# --- spectral analysis ------------------------------------------------------
_MIN_NOISE_FRACTION = 0.05   # minimum share of non-speech STFT columns
_COL_SPEECH_MAX = 0.02       # column speech overlap to count as non-speech
_HIGHPASS_CORNER_HZ = 70.0
_HIGHPASS_ORDER = 4
_MIN_HIGHPASS_SR = 2000
_RUMBLE_TOLERANCE_DB = 8.0
_HUM_PROMINENCE_DB = 8.0
_HUM_BANDS_HZ: tuple[tuple[float, float], ...] = ((45.0, 65.0), (90.0, 130.0))
_LOW_BAND_HZ = (20.0, 65.0)
_MID_BAND_HZ = (300.0, 1500.0)

# --- misc -------------------------------------------------------------------
_FRAME_SEC = 0.025
_FRAME_HOP_SEC = 0.010
_CLIPPING_THRESHOLD = 0.999
_CLIPPING_RUN = 3
_MAX_WARNINGS = 12

# Fixed vocabulary for the bounded report (never free-form section dumps).
_R_VAD_UNAVAILABLE = "VAD unavailable; no filtering performed"
_R_VAD_NO_SPEECH = "VAD confirmed no speech; nothing filtered"
_R_NO_SPEECH = "section: too little VAD-confirmed speech, left untouched"
_R_HP_SR = "highpass: sample rate too low"
_R_HP_NO_NOISE = "highpass: no reliable non-speech estimate"
_R_HP_NO_LF = "highpass: no low-frequency excess in noise estimate"
_R_DN_SHORT = "denoise: section too short for spectral analysis"
_R_DN_NO_NOISE = "denoise: no reliable non-speech estimate"
_R_DN_FAILED = "denoise: reconstruction failed, section left untouched"
_R_GAIN_LEVEL = "gain: speech level already adequate"
_R_GAIN_HEADROOM = "gain: insufficient peak headroom"
_R_GAIN_SMALL = "gain: required gain below 1 dB minimum"
_R_PEAK = "section: processed candidate would clip, left untouched"


# ---------------------------------------------------------------------------
# Result type and settings validation
# ---------------------------------------------------------------------------

@dataclass
class PreparedAudio:
    """Audio ready for transcription: path plus a bounded JSON report."""

    path: Path
    report: dict


def _validated(settings: Any) -> tuple[str, tuple[str, ...], float, float, float]:
    """Validate settings fields; NaN/invalid ceilings reject safely.

    Returns ``(mode, filters, window_seconds, max_gain_db,
    max_noise_reduction_db)``. Raises ``ValueError`` so the caller degrades
    to the original audio with a warning instead of processing.
    """
    if settings is None:
        settings = PreprocessingSettings()
    mode = str(getattr(settings, "mode", "adaptive"))
    if mode not in ("adaptive", "off"):
        raise ValueError(f"unsupported preprocessing mode: {mode!r}")
    filters = tuple(str(f) for f in (getattr(settings, "filters", ()) or ()))
    window = float(getattr(settings, "window_seconds", 20.0))
    max_gain = float(getattr(settings, "max_gain_db", 6.0))
    max_nr = float(getattr(settings, "max_noise_reduction_db", 6.0))
    if not math.isfinite(window) or window <= 0.0:
        raise ValueError("window_seconds must be finite and positive")
    if not math.isfinite(max_gain) or max_gain < 0.0:
        raise ValueError("max_gain_db must be finite and non-negative")
    if not math.isfinite(max_nr) or max_nr < 0.0:
        raise ValueError("max_noise_reduction_db must be finite and non-negative")
    return mode, filters, window, max_gain, max_nr


def _r(value: float, digits: int = 1) -> float:
    """Round for the JSON report; non-finite values become 0.0."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return round(value, digits)


def _db(rms: float) -> float:
    return 20.0 * math.log10(max(float(rms), 1e-12))


# ---------------------------------------------------------------------------
# Decoding (read-only) and writing
# ---------------------------------------------------------------------------

def _decode_channels(path: Path) -> tuple[list[np.ndarray], int]:
    """Decode any container to per-channel float arrays at the native rate.

    Channel-preserving on purpose: faster-whisper's ``decode_audio`` forces a
    mono/stereo layout (a downmix would cancel anti-phase stereo), so this
    uses PyAV with a float-planar resampler that keeps layout and rate.
    """
    import av  # deferred: slow import, only needed for real preparation

    with av.open(str(path), mode="r", metadata_errors="ignore") as container:
        stream = container.streams.audio[0]
        sr = int(stream.codec_context.sample_rate)
        channels_n = int(getattr(stream, "channels", 0) or
                         stream.codec_context.layout.nb_channels)
        if sr <= 0 or channels_n <= 0:
            raise ValueError("unsupported audio stream (no sample rate/channels)")
        resampler = av.audio.resampler.AudioResampler(
            format="fltp", rate=None, layout=None)
        planes: list[list[np.ndarray]] = [[] for _ in range(channels_n)]
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                arr = np.atleast_2d(out.to_ndarray())
                for i in range(min(channels_n, arr.shape[0])):
                    planes[i].append(np.asarray(arr[i], dtype=np.float64))
    if not planes or not planes[0]:
        raise ValueError("no audio frames decoded")
    channels = [np.concatenate(p) if len(p) > 1 else p[0] for p in planes]
    n = channels[0].size
    channels = [c[:n] for c in channels]  # planar frames are equal length
    if n == 0:
        raise ValueError("decoded audio is empty")
    return channels, sr


def _write_wav(path: Path, channels: list[np.ndarray], sr: int) -> None:
    """Write channels (float, -1..1) as a PCM16 WAV; sample count preserved."""
    data = (np.stack(channels, axis=1) if len(channels) > 1
            else channels[0][:, None])
    data = np.clip(data, -1.0, 1.0)
    pcm = np.round(data * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(len(channels))
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())


# ---------------------------------------------------------------------------
# Speech reference (bundled Silero VAD, per channel)
# ---------------------------------------------------------------------------

def _vad_speech_regions(x: np.ndarray, sr: int) -> list[tuple[int, int]] | None:
    """Silero VAD speech regions for one channel as (start, end) sample pairs
    at the channel's own rate, conservatively padded.

    Returns None when the VAD is unavailable (missing weights, runtime
    failure) — callers must then not filter at all; there is deliberately no
    energy-based fallback.
    """
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        if sr == _VAD_SR:
            x16 = x
        else:
            x16 = sp_signal.resample_poly(np.asarray(x, dtype=np.float64),
                                          _VAD_SR, sr)
        audio = np.clip(np.asarray(x16, dtype=np.float32), -1.0, 1.0)
        stamps = get_speech_timestamps(
            audio, VadOptions(min_silence_duration_ms=500),
            sampling_rate=_VAD_SR)
    except Exception as exc:  # noqa: BLE001 - degrade to passthrough
        logger.info("Silero VAD unavailable: %s", exc)
        return None
    scale = sr / float(_VAD_SR)
    pad = int(_VAD_PAD_S * sr)
    regions: list[tuple[int, int]] = []
    for stamp in stamps:
        start = max(0, int(stamp["start"] * scale) - pad)
        end = min(x.size, int(stamp["end"] * scale) + pad)
        if end > start:
            regions.append((start, end))
    return regions


def _speech_mask(regions: list[tuple[int, int]], size: int) -> np.ndarray:
    mask = np.zeros(size, dtype=bool)
    for start, end in regions:
        mask[max(0, start):min(size, end)] = True
    return mask


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def _frame_db(x: np.ndarray, sr: int) -> np.ndarray:
    """Per-frame RMS level in dBFS (25 ms frames, 10 ms hop)."""
    frame = max(1, int(_FRAME_SEC * sr))
    hop = max(1, int(_FRAME_HOP_SEC * sr))
    if x.size <= frame:
        return np.array([_db(math.sqrt(np.mean(x ** 2)) if x.size else 0.0)])
    windows = np.lib.stride_tricks.sliding_window_view(x, frame)[::hop]
    return 20.0 * np.log10(np.sqrt(np.mean(windows ** 2, axis=1)) + 1e-12)


def _level_stats(xw: np.ndarray, sr: int, speech_mask: np.ndarray
                 ) -> tuple[float | None, float | None]:
    """(speech level, noise floor) in dBFS from VAD-masked frames.

    The speech level is the 90th percentile over mostly-speech frames; the
    floor is the 90th percentile over VAD-non-speech frames (deliberately the
    upper part of the noise distribution — a conservative, slightly high
    floor lowers the SNR estimate and gates denoising more strictly).
    """
    frame = max(1, int(_FRAME_SEC * sr))
    hop = max(1, int(_FRAME_HOP_SEC * sr))
    frames_db = _frame_db(xw, sr)
    if xw.size <= frame:
        coverage = np.array([float(np.mean(speech_mask))])
    else:
        mwindows = np.lib.stride_tricks.sliding_window_view(
            speech_mask, frame)[::hop]
        coverage = mwindows.mean(axis=1)
    speech = coverage >= 0.5
    noise = coverage < _COL_SPEECH_MAX
    speech_db = (float(np.percentile(frames_db[speech], 90))
                 if speech.sum() >= 5 else None)
    floor_db = (float(np.percentile(frames_db[noise], 90))
                if noise.sum() >= 5 else None)
    return speech_db, floor_db


def _band_db(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float | None:
    mask = (freqs >= lo) & (freqs < hi)
    if not mask.any():
        return None
    return 10.0 * float(np.log10(np.sum(psd[mask]) + 1e-30))


def _spectral_analysis(xw: np.ndarray, sr: int, speech_mask: np.ndarray
                       ) -> dict | None:
    """STFT statistics for one section, guarded by the VAD speech mask.

    The STFT is computed on a copy padded by ``nperseg`` on both sides so the
    subsequent reconstruction cannot spike at section edges (scipy's istft
    normalises its first/last frames with a near-zero window sum when the
    STFT was made without boundary extension); the corrupted margins are
    cropped after filtering. Non-speech columns overlap speech by at most
    ``_COL_SPEECH_MAX``, so quiet speech never enters the noise reference.
    """
    size = xw.size
    nperseg = max(64, min(1024, 1 << max(3, int(math.log2(max(1, sr // 8))))))
    hop_s = nperseg // 4
    if size < 2 * nperseg:
        return None
    pad_right = nperseg + (-(size + nperseg) % hop_s)
    xp = np.pad(xw, (nperseg, pad_right))
    mask_p = np.pad(speech_mask, (nperseg, pad_right))
    freqs, _, Z = sp_signal.stft(
        xp, fs=sr, nperseg=nperseg, noverlap=nperseg - hop_s,
        boundary=None, padded=False)
    power = np.abs(Z) ** 2
    cum = np.concatenate(([0], np.cumsum(mask_p)))
    idx = np.arange(power.shape[1]) * hop_s
    speech_frac = (cum[idx + nperseg] - cum[idx]) / nperseg
    noise_cols = speech_frac <= _COL_SPEECH_MAX
    reliable_cols = bool(noise_cols.sum() >=
                         max(5, _MIN_NOISE_FRACTION * power.shape[1]))
    noise_psd = (np.median(power[:, noise_cols], axis=1)
                 if noise_cols.any() else None)
    rumble = hum = False
    if noise_psd is not None:
        low = _band_db(freqs, noise_psd, *_LOW_BAND_HZ)
        mid = _band_db(freqs, noise_psd, *_MID_BAND_HZ)
        rumble = (low is not None and mid is not None
                  and low >= mid - _RUMBLE_TOLERANCE_DB)
        ref_mask = (freqs >= 20.0) & (freqs < 300.0)
        if ref_mask.any():
            ref_db = 10.0 * np.log10(noise_psd[ref_mask] + 1e-30)
            for lo, hi in _HUM_BANDS_HZ:
                mask = (freqs >= lo) & (freqs < hi)
                if mask.any():
                    peak_db = 10.0 * float(np.max(np.log10(noise_psd[mask] + 1e-30)))
                    if peak_db - float(np.median(ref_db)) >= _HUM_PROMINENCE_DB:
                        hum = True
                        break
    return {
        "size": size, "freqs": freqs, "Z": Z, "power": power,
        "noise_cols": noise_cols, "noise_psd": noise_psd,
        "reliable_cols": reliable_cols, "rumble": rumble, "hum": hum,
        "nperseg": nperseg, "hop_s": hop_s, "pad_right": pad_right,
    }


def _clipping_stats(x: np.ndarray) -> tuple[int, int]:
    """Count clipped samples and sustained clipped runs (never repaired)."""
    mask = np.abs(x) >= _CLIPPING_THRESHOLD
    count = int(mask.sum())
    runs = 0
    if count:
        starts = mask & ~np.concatenate(([False], mask[:-1]))
        for s in np.flatnonzero(starts):
            end = s
            while end + 1 < mask.size and mask[end + 1]:
                end += 1
            if end - s + 1 >= _CLIPPING_RUN:
                runs += 1
    return count, runs


# ---------------------------------------------------------------------------
# Filter applications (length-preserving)
# ---------------------------------------------------------------------------

def _spectral_denoise(spec: dict, sr: int, max_nr_db: float) -> np.ndarray | None:
    """Bounded spectral subtraction on the section's padded STFT.

    The per-bin gain never goes below ``10**(-max_nr_db/20)``, so suppression
    is capped at ``max_noise_reduction_db``. Returns None when reconstruction
    is unsafe.
    """
    try:
        size = spec["size"]
        nperseg, hop_s = spec["nperseg"], spec["hop_s"]
        g_floor = 10.0 ** (-max(0.0, max_nr_db) / 20.0)
        power = spec["power"]
        noise = spec["noise_psd"][:, None]
        gain = np.sqrt(np.maximum(power - noise, 0.0) / np.maximum(power, 1e-20))
        gain = np.maximum(gain, g_floor)
        with warnings.catch_warnings():
            # Edge normalisation inside istft; the affected margins are
            # cropped (the analysis STFT was padded for exactly this).
            warnings.simplefilter("ignore")
            _, y = sp_signal.istft(
                spec["Z"] * gain, fs=sr, nperseg=nperseg,
                noverlap=nperseg - hop_s, boundary=False)
        y = np.asarray(y, dtype=np.float64)
        if y.size < size + nperseg + spec["pad_right"]:
            return None
        y = y[nperseg:nperseg + size]
        if not np.all(np.isfinite(y)):
            return None
        return y
    except Exception as exc:  # noqa: BLE001 - never break the pipeline here
        logger.debug("spectral denoise failed: %s", exc)
        return None


def _apply_highpass(xw: np.ndarray, sr: int) -> np.ndarray:
    sos = sp_signal.butter(_HIGHPASS_ORDER, _HIGHPASS_CORNER_HZ,
                           btype="highpass", fs=sr, output="sos")
    return sp_signal.sosfiltfilt(sos, xw)


# ---------------------------------------------------------------------------
# Section plan and per-section processing
# ---------------------------------------------------------------------------

def _window_plan(size: int, sr: int, window_seconds: float) -> list[tuple[int, int]]:
    """(start, length) pairs: ``window_seconds`` long, 50 % overlap, full cover."""
    hop = max(1, int(window_seconds * sr / 2))
    wlen = 2 * hop
    return [(start, min(wlen, size - start)) for start in range(0, size, hop)]


def _section_weights(start: int, length: int, size: int, hop: int) -> np.ndarray:
    """Linear crossfade ramps so overlapping sections sum to ~1 (smooth edges)."""
    w = np.ones(length)
    ramp = min(hop, length // 2)
    if ramp:
        if start > 0:
            w[:ramp] = (np.arange(ramp) + 1) / (ramp + 1)
        if start + length < size:
            w[length - ramp:] = (np.arange(ramp, 0, -1)) / (ramp + 1)
    return w


def _process_sections(channels: list[np.ndarray], masks: list[np.ndarray],
                      sr: int, filters: tuple[str, ...], settings: tuple,
                      report: dict, progress: Callable | None
                      ) -> list[np.ndarray] | None:
    """Analyse and conditionally filter per section and channel.

    ``settings`` is the validated ``(window, max_gain, max_nr)`` tuple.
    Returns the processed channels, or None when nothing was applied (the
    caller then passes the original through). Every path preserves sample
    rate, channel count and sample count; no global downscaling exists.
    """
    window, max_gain, max_nr = settings
    size = channels[0].size
    plan = _window_plan(size, sr, window)
    hop = max(1, int(window * sr / 2))
    acc = [np.zeros(size) for _ in channels]
    wsum = np.zeros(size)
    applied = {"highpass": 0, "denoise": 0, "gain": 0}
    skipped: dict[str, int] = {}
    peak_rejects = 0
    speech_windows = quiet_windows = changed_windows = 0

    def _skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    for wi, (start, length) in enumerate(plan):
        if progress:
            _notify(progress, "preparing sections", (wi + 1) / len(plan),
                    section=wi + 1, sections=len(plan))
        weights = _section_weights(start, length, size, hop)
        window_speechy = False
        window_changed = False
        for ci, x in enumerate(channels):
            xw = x[start:start + length].astype(np.float64)
            coverage = float(masks[ci][start:start + length].mean())
            speechy = coverage >= _MIN_SPEECH_COVERAGE
            window_speechy = window_speechy or speechy
            yw = xw
            changed = False
            if not speechy:
                _skip(_R_NO_SPEECH)
            else:
                m = masks[ci][start:start + length]
                spec = (_spectral_analysis(xw, sr, m)
                        if ("denoise" in filters or "highpass" in filters)
                        else None)
                speech_db, floor_db = _level_stats(xw, sr, m)
                # A reliable non-speech reference: enough VAD-non-speech STFT
                # columns with the floor above digital silence. Deliberately
                # INDEPENDENT of speech level or SNR — a dominant constant hum
                # can mask amplitude spread while VAD still confirms speech,
                # and rumble/hum are measured in the non-speech spectrum only.
                noise_ref = bool(
                    spec is not None and spec["reliable_cols"]
                    and floor_db is not None and floor_db >= _SILENCE_FLOOR_DB)
                if "highpass" in filters:
                    if sr < _MIN_HIGHPASS_SR:
                        _skip(_R_HP_SR)
                    elif not noise_ref:
                        _skip(_R_HP_NO_NOISE)
                    elif not (spec["rumble"] or spec["hum"]):
                        _skip(_R_HP_NO_LF)
                    else:
                        yw = _apply_highpass(yw, sr)
                        changed = True
                        applied["highpass"] += 1
                        if "denoise" in filters or "gain" in filters:
                            # Re-estimate from the current, already-highpassed
                            # samples under the same VAD mask (the highpass
                            # changed both the noise spectrum and the levels).
                            spec = _spectral_analysis(yw, sr, m)
                            speech_db, floor_db = _level_stats(yw, sr, m)
                if "denoise" in filters:
                    reliable_dn = bool(
                        spec is not None and spec["reliable_cols"]
                        and floor_db is not None and speech_db is not None
                        and floor_db >= _SILENCE_FLOOR_DB
                        and speech_db - floor_db >= _MIN_SNR_DB)
                    if spec is None:
                        _skip(_R_DN_SHORT)
                    elif not reliable_dn:
                        _skip(_R_DN_NO_NOISE)
                    else:
                        yd = _spectral_denoise(spec, sr, max_nr)
                        if yd is None or yd.shape != yw.shape:
                            _skip(_R_DN_FAILED)
                        else:
                            yw = yd
                            changed = True
                            applied["denoise"] += 1
                if "gain" in filters:
                    want_db = (_GAIN_TARGET_DBFS - speech_db
                               if speech_db is not None else 0.0)
                    peak_db = _db(np.max(np.abs(yw)) if yw.size else 0.0)
                    if want_db < _GAIN_MIN_DB:
                        _skip(_R_GAIN_LEVEL)
                    elif peak_db > _GAIN_PEAK_GUARD_DBFS:
                        _skip(_R_GAIN_HEADROOM)
                    else:
                        gain_db = min(max_gain, want_db)
                        if gain_db < _GAIN_MIN_DB:
                            _skip(_R_GAIN_SMALL)
                        else:
                            yw = yw * (10.0 ** (gain_db / 20.0))
                            changed = True
                            applied["gain"] += 1
            # Per-section full-scale guard: reject an unsafe candidate instead
            # of scaling the whole recording down later.
            if changed:
                if (not np.all(np.isfinite(yw))
                        or np.max(np.abs(yw)) > _FULL_SCALE):
                    yw = xw
                    changed = False
                    peak_rejects += 1
                    _skip(_R_PEAK)
            window_changed = window_changed or changed
            acc[ci][start:start + length] += yw * weights
        wsum[start:start + length] += weights
        speech_windows += 1 if window_speechy else 0
        quiet_windows += 0 if window_speechy else 1
        changed_windows += 1 if window_changed else 0

    report["analysis"]["windows_total"] = len(plan)
    report["analysis"]["speech_windows"] = speech_windows
    report["analysis"]["quiet_windows"] = quiet_windows
    report["skipped"] = dict(sorted(skipped.items()))
    report["sections_with_changes"] = changed_windows
    if peak_rejects:
        _add_warning(report,
                     f"{peak_rejects} section candidate(s) would have exceeded "
                     "full scale and were left untouched (no global "
                     "downscaling applied)")
    if not any(applied.values()):
        report["applied"] = {}  # contract: only applied filters appear
        return None
    report["applied"] = {k: v for k, v in applied.items() if v}
    out: list[np.ndarray] = []
    for ci, x in enumerate(channels):
        y = np.empty(x.size, dtype=np.float64)
        ok = wsum > 1e-9
        np.divide(acc[ci], wsum, out=y, where=ok)
        y[~ok] = x[~ok]
        out.append(y)
    return out


def _add_warning(report: dict, text: str) -> None:
    warnings_list = report.setdefault("warnings", [])
    if len(warnings_list) < _MAX_WARNINGS:
        warnings_list.append(text)


def _notify(progress: Callable, phase: str, fraction: float | None,
            **details: Any) -> None:
    try:
        progress(phase, fraction, **details)
    except Exception:  # noqa: BLE001 - progress must never break preparation
        logger.debug("progress callback failed", exc_info=True)


# ---------------------------------------------------------------------------
# Global analysis (shared by analyse-only and full preparation)
# ---------------------------------------------------------------------------

def _global_analysis(channels: list[np.ndarray], sr: int, report: dict,
                     window_seconds: float) -> None:
    size = channels[0].size
    per_channel = []
    clipped_total = runs_total = 0
    for x in channels:
        rms_db = _db(math.sqrt(np.mean(x ** 2)))
        peak_db = _db(np.max(np.abs(x)))
        count, runs = _clipping_stats(x)
        clipped_total += count
        runs_total += runs
        per_channel.append({"rms_dbfs": _r(rms_db), "peak_dbfs": _r(peak_db)})
    if clipped_total:
        _add_warning(report,
                     f"clipping detected ({clipped_total} samples in "
                     f"{runs_total} sustained runs); clipped audio cannot be "
                     "restored — no declipping is attempted")
    report["analysis"] = {
        "duration_s": _r(size / sr, 2),
        "sample_rate": int(sr),
        "channels": len(channels),
        "per_channel": per_channel,
        "clipped_samples": clipped_total,
        "clipped_runs": runs_total,
        "windows_total": len(_window_plan(size, sr, window_seconds)),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@contextmanager
def prepare_audio(path: Path, settings: Any = None,
                  progress: Callable | None = None) -> Iterator[PreparedAudio]:
    """Yield ``PreparedAudio(path, report)`` with conservative conditioning.

    ``prepared.path`` is the ORIGINAL path unless analysis was confident and
    at least one requested filter was applied somewhere, in which case it is
    a length-preserving PCM16 WAV inside a scratch directory that is removed
    when the context exits (success, error or caller exception). Failures
    degrade to the original path with a warning in the report; they are
    never raised past the caller and never mask downstream ASR errors.
    """
    original = Path(path)
    state: dict[str, Any] = {"path": original, "tmpdir": None,
                             "report": {"source": original.name,
                                        "applied": {}, "skipped": {}}}
    try:
        _run_prepare(original, state, settings, progress)
    except Exception as exc:  # noqa: BLE001 - degrade to original, never raise
        logger.warning("audio preparation failed for %s: %s", original, exc,
                       exc_info=True)
        _add_warning(state["report"],
                     f"preparation failed ({type(exc).__name__}); original "
                     "audio returned unchanged")
        state["report"]["output"] = {
            "written": False, "reason": "preparation failed; original returned",
        }
        state["path"] = original
    try:
        yield PreparedAudio(state["path"], state["report"])
    finally:
        tmpdir = state.get("tmpdir")
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)


def _run_prepare(original: Path, state: dict, settings: Any,
                 progress: Callable | None) -> None:
    report = state["report"]
    mode, filters, window, max_gain, max_nr = _validated(settings)
    report["mode"] = mode
    report["settings"] = {
        "filters_requested": list(filters),
        "window_seconds": _r(window, 2),
        "max_gain_db": _r(max_gain),
        "max_noise_reduction_db": _r(max_nr),
    }
    if mode == "off":
        # Nothing at all: no decode, no analysis, no filters.
        report["output"] = {"written": False, "reason": "mode 'off'; passthrough"}
        return

    unknown = [f for f in filters if f not in _FILTERS]
    filters = tuple(f for f in filters if f in _FILTERS)
    if unknown:
        _add_warning(report,
                     f"ignored unsupported filter(s): {', '.join(unknown)}; "
                     f"allow-list: {', '.join(_FILTERS)}")

    if progress:
        _notify(progress, "analysing audio", 0.05)
    channels, sr = _decode_channels(original)
    _global_analysis(channels, sr, report, window)

    if not filters:
        # Analyse only: report metrics, yield the original bytes untouched.
        report["output"] = {
            "written": False,
            "reason": "no filters requested (analyse only); original returned",
        }
        return

    # Speech reference: bundled Silero VAD per channel. Without it there is
    # no filtering — no energy-based fallback guessing.
    masks: list[np.ndarray] = []
    for x in channels:
        regions = _vad_speech_regions(x, sr)
        if regions is None:
            _add_warning(report,
                         "Silero VAD unavailable; original audio returned "
                         "unchanged (no filtering without a speech reference)")
            report["output"] = {"written": False, "reason": _R_VAD_UNAVAILABLE}
            return
        masks.append(_speech_mask(regions, x.size))
    if not any(m.any() for m in masks):
        _add_warning(report,
                     "Silero VAD confirmed no speech; original audio returned "
                     "unchanged")
        report["output"] = {"written": False, "reason": _R_VAD_NO_SPEECH}
        return

    processed = _process_sections(channels, masks, sr, filters,
                                  (window, max_gain, max_nr), report, progress)
    if processed is None:
        report["output"] = {
            "written": False,
            "reason": ("analysis found no section where a requested filter was "
                       "reliably supported; original returned"),
        }
        return

    if progress:
        _notify(progress, "writing prepared audio", 0.95)
    tmpdir = tempfile.mkdtemp(prefix=_SCRATCH_PREFIX, dir=_SCRATCH_ROOT)
    state["tmpdir"] = tmpdir
    out_path = Path(tmpdir) / f"{original.stem}-prepared.wav"
    _write_wav(out_path, processed, sr)
    report["output"] = {
        "written": True,
        "path": out_path.name,
        "format": "wav pcm_s16",
        "reason": "sections processed where analysis was confident",
    }
    state["path"] = out_path
