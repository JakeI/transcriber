"""Tests for audio_preprocess.py — synthetic audio only, no network/devices.

The bundled Silero VAD is mocked with fixture speech intervals derived from
the synthetic bursts, so decisions are deterministic and offline. Waveform
assertions (band powers, levels, anti-phase) stay unconditional; only the
speech/non-speech reference is replaced.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
import wave
from glob import glob
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import signal as sp_signal

import audio_preprocess
from audio_preprocess import PreprocessingSettings, prepare_audio

SCRATCH_ROOT = Path("/tmp/opencode")
SCRATCH_GLOB = str(SCRATCH_ROOT / "audio_preprocess-*")
SR = 16000


# ---------------------------------------------------------------------------
# Synthetic audio helpers
# ---------------------------------------------------------------------------

def _write_wav(path: Path, channels: list[np.ndarray], sr: int = SR) -> None:
    data = (np.stack(channels, axis=1) if len(channels) > 1
            else channels[0][:, None])
    pcm = np.round(np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(data.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _read_wav(path: Path) -> tuple[list[np.ndarray], int]:
    with wave.open(str(path), "rb") as w:
        sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        raw = np.frombuffer(w.readframes(n), dtype=np.int16)
    data = raw.astype(np.float64).reshape(-1, ch) / 32767.0
    return [data[:, i].copy() for i in range(ch)], sr


def _bandpassed(sr: int, dur: float, band: tuple[float, float],
                rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal(int(sr * dur))
    sos = sp_signal.butter(4, list(band), "bandpass", fs=sr, output="sos")
    return sp_signal.sosfiltfilt(sos, noise)


def _speechish(sr: int, dur: float, bursts: list[tuple[float, float]],
               rng: np.random.Generator, level_dbfs: float = -20.0,
               band: tuple[float, float] = (300.0, 3000.0)
               ) -> tuple[np.ndarray, np.ndarray]:
    """Band-limited noise bursts with raised-cosine edges (speech stand-in).

    Returns (signal, active_mask) where the mask marks full-level samples.
    """
    x = _bandpassed(sr, dur, band, rng)
    env = np.zeros(int(sr * dur))
    edge = int(0.1 * sr)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(edge) / edge)
    for a, b in bursts:
        a, b = int(a * sr), min(int(b * sr), int(sr * dur))
        env[a:b] = 1.0
        env[a:a + edge] *= ramp
        env[b - edge:b] *= ramp[::-1]
    x *= env
    core = env > 0.9
    rms = np.sqrt(np.mean(x[core] ** 2))
    x *= (10.0 ** (level_dbfs / 20.0)) / max(rms, 1e-12)
    return x, core


def _white(sr: int, dur: float, level_dbfs: float,
           rng: np.random.Generator, until: float | None = None) -> np.ndarray:
    n = int(sr * dur)
    x = rng.standard_normal(n)
    x *= 10.0 ** (level_dbfs / 20.0) / np.sqrt(np.mean(x ** 2))
    if until is not None:
        x[int(until * sr):] = 0.0
    return x


def _hum(sr: int, dur: float, freq: float, level_dbfs: float | None) -> np.ndarray:
    t = np.arange(int(sr * dur)) / sr
    if level_dbfs is None:
        return np.zeros_like(t)
    return np.sin(2 * np.pi * freq * t) * 10.0 ** (level_dbfs / 20.0)


def _band_power(x: np.ndarray, sr: int, lo: float, hi: float) -> float:
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(x.size, d=1.0 / sr)
    mask = (f >= lo) & (f < hi)
    return float(np.sum(np.abs(X[mask]) ** 2))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(bursts: list[tuple[float, float]]):
    """Mock the VAD with fixture speech intervals (seconds -> samples)."""
    regions = [(int(a * SR), int(b * SR)) for a, b in bursts]
    return mock.patch.object(audio_preprocess, "_vad_speech_regions",
                             side_effect=lambda x, sr: regions)


def _settings(filters, window_seconds=4.0, **kwargs) -> PreprocessingSettings:
    return PreprocessingSettings(mode="adaptive", filters=tuple(filters),
                                 window_seconds=window_seconds, **kwargs)


# HUM/BURSTS layout: bursts land inside every 4 s analysis window; the gaps
# give ~1 s pauses at the noise floor inside processed sections.
BURSTS_12S = [(0.5, 2.0), (3.0, 4.5), (5.5, 7.0), (8.0, 9.5), (10.5, 12.0)]
BURSTS_8S = [(0.25, 1.75), (2.25, 3.75), (4.25, 5.75), (6.25, 7.75)]
BURSTS_12S_LOUD = [(0.5, 1.5), (3.5, 4.5), (6.5, 7.5), (9.5, 10.5)]


def _hum_noise_signal(rng: np.random.Generator, dur: float,
                      bursts: list[tuple[float, float]],
                      noise_db: float = -44.0, hum_db: float | None = -45.0,
                      noise_until: float | None = None) -> np.ndarray:
    speech, _ = _speechish(SR, dur, bursts, rng, -19.0)
    return (speech + _white(SR, dur, noise_db, rng, until=noise_until)
            + _hum(SR, dur, 50.0, hum_db))


class AudioPreprocessTestBase(unittest.TestCase):
    def setUp(self) -> None:
        SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="aptest-", dir=str(SCRATCH_ROOT)))
        self.rng = np.random.default_rng(20261119)
        # Cleanup assertions are scoped to THIS test: other concurrent jobs
        # may own their own scratch dirs.
        self._pre_existing = set(glob(SCRATCH_GLOB))

    def _new_scratch_dirs(self) -> set[str]:
        return set(glob(SCRATCH_GLOB)) - self._pre_existing

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)
        self.assertEqual(self._new_scratch_dirs(), set(),
                         "scratch dirs leaked by this test")

    def _track_original(self, path: Path) -> dict:
        st = path.stat()
        return {"sha": _sha256(path), "size": st.st_size,
                "mtime_ns": st.st_mtime_ns}

    def _assert_original_unchanged(self, path: Path, before: dict) -> None:
        st = path.stat()
        self.assertEqual(_sha256(path), before["sha"])
        self.assertEqual((st.st_size, st.st_mtime_ns),
                         (before["size"], before["mtime_ns"]))


# ---------------------------------------------------------------------------
# Mode and identity behaviour
# ---------------------------------------------------------------------------

class ModeOffTest(AudioPreprocessTestBase):
    def test_mode_off_yields_original_and_never_decodes(self) -> None:
        wav = self.tmp / "clip.wav"
        speech, _ = _speechish(SR, 4.0, [(0.5, 2.0)], self.rng, -20.0)
        _write_wav(wav, [speech])
        before = self._track_original(wav)
        settings = PreprocessingSettings(mode="off", filters=("gain",))
        with mock.patch.object(audio_preprocess, "_decode_channels",
                               side_effect=AssertionError("decoder ran")):
            with prepare_audio(wav, settings) as prepared:
                self.assertEqual(prepared.path, wav)
                self.assertEqual(prepared.report["mode"], "off")
                self.assertFalse(prepared.report["output"]["written"])
        self._assert_original_unchanged(wav, before)


class AnalyseOnlyIdentityTest(AudioPreprocessTestBase):
    def test_default_no_filters_yields_original_after_analysis(self) -> None:
        wav = self.tmp / "meeting.wav"
        speech, _ = _speechish(SR, 4.0, [(0.5, 2.0)], self.rng, -20.0)
        _write_wav(wav, [speech, -speech])
        before = self._track_original(wav)
        with prepare_audio(wav, _settings(())) as prepared:
            self.assertEqual(prepared.path, wav)
            report = prepared.report
            self.assertFalse(report["output"]["written"])
            self.assertIn("analyse only", report["output"]["reason"])
            analysis = report["analysis"]
            self.assertEqual(analysis["sample_rate"], SR)
            self.assertEqual(analysis["channels"], 2)
            self.assertAlmostEqual(analysis["duration_s"], 4.0, delta=0.01)
            self.assertEqual(len(analysis["per_channel"]), 2)
            self.assertEqual(analysis["clipped_samples"], 0)
        self._assert_original_unchanged(wav, before)


class CleanSignalUntouchedTest(AudioPreprocessTestBase):
    def test_clean_loud_speech_gets_no_filters(self) -> None:
        # Speech at -20 dBFS with digitally silent gaps: the non-speech part
        # is silence (nothing to denoise), the level is adequate (no gain)
        # and there is no low-frequency excess (no highpass).
        wav = self.tmp / "clean.wav"
        speech, _ = _speechish(SR, 8.0, BURSTS_8S, self.rng, -20.0)
        _write_wav(wav, [speech])
        before = self._track_original(wav)
        with _fixture(BURSTS_8S):
            with prepare_audio(wav, _settings(("highpass", "denoise", "gain"))
                               ) as prepared:
                self.assertEqual(prepared.path, wav)
                report = prepared.report
                self.assertFalse(report["output"]["written"])
                self.assertEqual(report["applied"], {})
                self.assertEqual(report["sections_with_changes"], 0)
        self._assert_original_unchanged(wav, before)


# ---------------------------------------------------------------------------
# Conditional filtering on synthetic hum/noise
# ---------------------------------------------------------------------------

class HumNoiseConditionedTest(AudioPreprocessTestBase):
    def test_hum_and_noise_processed_conditionally(self) -> None:
        wav = self.tmp / "hum.wav"
        x = _hum_noise_signal(self.rng, 12.0, BURSTS_12S)
        _write_wav(wav, [x])
        before = self._track_original(wav)
        with _fixture(BURSTS_12S):
            with prepare_audio(wav, _settings(("highpass", "denoise", "gain"))
                               ) as prepared:
                out_path = prepared.path
                report = prepared.report
                self.assertNotEqual(out_path, wav)
                self.assertTrue(report["output"]["written"])
                self.assertGreaterEqual(report["applied"].get("highpass", 0), 4)
                self.assertGreaterEqual(report["applied"].get("denoise", 0), 4)
                self.assertNotIn("gain", report["applied"])  # level already fine
                self.assertEqual(report["analysis"]["clipped_samples"], 0)
                # Serialisable with finite scalars only (allow_nan=False).
                encoded = json.dumps(report, allow_nan=False)
                self.assertLess(len(encoded), 5000)  # bounded
                # Consume the prepared file inside the context: the scratch
                # dir is removed on exit.
                channels, sr = _read_wav(out_path)
                self.assertEqual((len(channels), sr), (1, SR))
                self.assertEqual(channels[0].size, int(12.0 * SR))
                self.assertLessEqual(np.max(np.abs(channels[0])), 0.999)
                out = channels[0]
                # 50 Hz hum strongly reduced (band power around the hum).
                ratio = (_band_power(out, SR, 40.0, 60.0)
                         / _band_power(x, SR, 40.0, 60.0))
                self.assertLessEqual(ratio, 0.5)
                # Speech band in active regions essentially untouched (not
                # blindly attenuated).
                speech_mask = np.zeros(x.size, dtype=bool)
                for a, b in BURSTS_12S:
                    speech_mask[int((a + 0.2) * SR):int((b - 0.2) * SR)] = True
                num = _band_power(out[speech_mask], SR, 300.0, 3000.0)
                den = _band_power(x[speech_mask], SR, 300.0, 3000.0)
                self.assertGreaterEqual(num / den, 0.85)
                self.assertLessEqual(num / den, 1.15)
                # Noise-only pause is quieter but bounded (6 dB suppression
                # cap plus hum removal — no over-suppression).
                pause = slice(int(2.1 * SR), int(2.9 * SR))
                pause_ratio = _rms(out[pause]) / _rms(x[pause])
                self.assertLessEqual(pause_ratio, 0.7)
                self.assertGreaterEqual(pause_ratio, 0.1)
        self._assert_original_unchanged(wav, before)


class GainBoundedTest(AudioPreprocessTestBase):
    def test_quiet_speech_boosted_up_to_max_gain(self) -> None:
        wav = self.tmp / "quiet.wav"
        speech, active = _speechish(SR, 8.0, BURSTS_8S, self.rng, -34.0)
        _write_wav(wav, [speech])
        with _fixture(BURSTS_8S):
            with prepare_audio(wav, _settings(("gain",), max_gain_db=6.0)
                               ) as prepared:
                self.assertTrue(prepared.report["output"]["written"])
                self.assertEqual(prepared.report["applied"].get("gain", 0), 4)
                channels, _ = _read_wav(prepared.path)
                out_level = 20.0 * np.log10(_rms(channels[0][active]))
                # +6 dB requested and capped at max_gain_db (target -20 would
                # allow 14 dB).
                self.assertGreaterEqual(out_level, -31.0)
                self.assertLessEqual(out_level, -25.0)


class PerSectionAdaptivityTest(AudioPreprocessTestBase):
    def test_noise_only_in_early_sections_is_processed_selectively(self) -> None:
        wav = self.tmp / "mixed.wav"
        # Noise stops at t=8 s; later sections must stay untouched.
        x = _hum_noise_signal(self.rng, 12.0, BURSTS_12S, noise_db=-42.0,
                              hum_db=None, noise_until=8.0)
        _write_wav(wav, [x])
        with _fixture(BURSTS_12S):
            with prepare_audio(wav, _settings(("denoise",))) as prepared:
                report = prepared.report
                self.assertTrue(report["output"]["written"])
                applied = report["applied"].get("denoise", 0)
                total = report["analysis"]["windows_total"]
                self.assertGreater(applied, 0)
                self.assertLess(applied, total)
                self.assertEqual(report["sections_with_changes"], applied)


class DominantHumQuietVoiceTest(AudioPreprocessTestBase):
    def test_dominant_hum_does_not_block_highpass_and_gain(self) -> None:
        # A dominant constant 50 Hz hum masks the amplitude spread between the
        # quiet speech (−34 dBFS) and the noise pad, so the speech↔floor SNR
        # stays far below the denoise gate — but VAD confirms speech and the
        # hum is independently measured in the non-speech pads. Highpass and
        # gain must still engage; the conservative denoise stays off.
        wav = self.tmp / "humdom.wav"
        speech, active = _speechish(SR, 8.0, BURSTS_8S, self.rng, -34.0)
        x = (speech + _hum(SR, 8.0, 50.0, -30.0)
             + _white(SR, 8.0, -46.0, self.rng))
        _write_wav(wav, [x])
        with _fixture(BURSTS_8S):
            with prepare_audio(wav, _settings(("highpass", "denoise", "gain"))
                               ) as prepared:
                self.assertTrue(prepared.report["output"]["written"])
                applied = prepared.report["applied"]
                self.assertGreater(applied.get("highpass", 0), 0)
                self.assertGreater(applied.get("gain", 0), 0)
                self.assertNotIn("denoise", applied)  # SNR gate held it off
                self.assertTrue(any("denoise" in reason
                                    for reason in prepared.report["skipped"]))
                channels, _ = _read_wav(prepared.path)
                out = channels[0]
                self.assertEqual(out.size, x.size)  # length preserved
                hum_ratio = (_band_power(out, SR, 40.0, 60.0)
                             / _band_power(x, SR, 40.0, 60.0))
                self.assertLessEqual(hum_ratio, 0.5)
                out_level = 20.0 * np.log10(_rms(out[active]))
                self.assertGreaterEqual(out_level, -31.0)  # boosted
                self.assertLessEqual(out_level, -22.0)     # capped at max_gain


class StereoAntiPhaseTest(AudioPreprocessTestBase):
    def test_antiphase_stereo_not_cancelled(self) -> None:
        wav = self.tmp / "antiphase.wav"
        ch1 = _hum_noise_signal(self.rng, 8.0, BURSTS_8S[:3])
        _write_wav(wav, [ch1, -ch1])
        with _fixture(BURSTS_8S[:3]):
            with prepare_audio(wav, _settings(("highpass",))) as prepared:
                self.assertTrue(prepared.report["output"]["written"])
                channels, _ = _read_wav(prepared.path)
                out1, out2 = channels
                # Per-channel processing preserves the exact mirror (no mono
                # downmix anywhere in analysis or processing).
                self.assertLess(float(np.max(np.abs(out1 + out2))), 1e-9)
                # No cancellation: output level stays close to the input.
                ratio = _rms(out1) / _rms(ch1)
                self.assertGreater(ratio, 0.8)
                self.assertLess(ratio, 1.05)
                self.assertGreater(np.max(np.abs(out1)), 0.5 * np.max(np.abs(ch1)))


class QuietSpeechProtectionTest(AudioPreprocessTestBase):
    def test_quiet_speech_near_floor_never_feeds_noise_estimate(self) -> None:
        # Same recording, two speech references: with the quiet speech
        # (−38 dBFS, just above the −44 dBFS noise) VAD-marked as speech it
        # must survive denoise; if it were treated as non-speech it dominates
        # the noise spectrum and is suppressed.
        wav = self.tmp / "quietspeech.wav"
        loud_bursts = BURSTS_12S_LOUD
        loud, _ = _speechish(SR, 12.0, loud_bursts, self.rng, -19.0)
        quiet_spans = [(1.75, 3.25), (4.75, 6.25), (7.75, 9.25)]
        quiet, _ = _speechish(SR, 12.0, quiet_spans, self.rng, -38.0)
        x = loud + quiet + _white(SR, 12.0, -44.0, self.rng) \
            + _hum(SR, 12.0, 50.0, -45.0)
        _write_wav(wav, [x])
        probe = slice(int(2.0 * SR), int(3.0 * SR))

        def band_ratio(prepared_path: Path) -> float:
            channels, _ = _read_wav(prepared_path)
            out = channels[0]
            return (_band_power(out[probe], SR, 300.0, 3000.0)
                    / _band_power(x[probe], SR, 300.0, 3000.0))

        with _fixture(list(BURSTS_12S_LOUD) + quiet_spans):
            # Quiet speech protected as speech; denoise only engages where a
            # true-noise reference exists, so protected spans pass through.
            with prepare_audio(wav, _settings(("denoise",))) as prepared:
                self.assertTrue(prepared.report["output"]["written"])
                protected = band_ratio(prepared.path)
        with _fixture(list(BURSTS_12S_LOUD)):  # VAD unaware of quiet speech
            with prepare_audio(wav, _settings(("denoise",))) as prepared:
                self.assertTrue(prepared.report["output"]["written"])
                unprotected = band_ratio(prepared.path)
        self.assertGreaterEqual(protected, 0.85)
        # Unprotected quiet speech inflates the noise reference and gets
        # suppressed (bounded: median estimate + 6 dB cap keep this modest).
        self.assertLessEqual(unprotected, 0.8)
        self.assertGreater(protected - unprotected, 0.1)


class ClippingReportedTest(AudioPreprocessTestBase):
    def test_clipping_reported_and_gain_withheld(self) -> None:
        wav = self.tmp / "clipped.wav"
        t = np.arange(int(6.0 * SR)) / SR
        x = np.clip(2.2 * 0.9 * np.sin(2 * np.pi * 440.0 * t), -1.0, 1.0)
        _write_wav(wav, [x])
        before = self._track_original(wav)
        with _fixture([(0.0, 6.0)]):
            with prepare_audio(wav, _settings(("gain",))) as prepared:
                report = prepared.report
                self.assertGreater(report["analysis"]["clipped_samples"], 0)
                self.assertTrue(any("cannot be restored" in w
                                    for w in report["warnings"]))
                # Headroom guard: no gain on already-clipping audio, nothing
                # written (no invented declipping).
                self.assertNotIn("gain", report["applied"])
                self.assertEqual(prepared.path, wav)
                self.assertFalse(report["output"]["written"])
        self._assert_original_unchanged(wav, before)


class UnsupportedFilterTest(AudioPreprocessTestBase):
    def test_non_allowlisted_filter_ignored_with_warning(self) -> None:
        wav = self.tmp / "hum2.wav"
        x = _hum_noise_signal(self.rng, 6.0, [(0.5, 2.0), (3.0, 4.5)])
        _write_wav(wav, [x])
        with _fixture([(0.5, 2.0), (3.0, 4.5)]):
            with prepare_audio(wav, _settings(("loudnorm", "highpass"))
                               ) as prepared:
                report = prepared.report
                self.assertTrue(any("loudnorm" in w for w in report["warnings"]))
                self.assertNotIn("loudnorm", report["applied"])
                self.assertGreater(report["applied"].get("highpass", 0), 0)
                self.assertTrue(report["output"]["written"])


# ---------------------------------------------------------------------------
# Speech reference (VAD) availability
# ---------------------------------------------------------------------------

class VadReferenceTest(AudioPreprocessTestBase):
    def test_vad_failure_prevents_all_filtering(self) -> None:
        wav = self.tmp / "vadfail.wav"
        x = _hum_noise_signal(self.rng, 6.0, [(0.5, 2.0), (3.0, 4.5)])
        _write_wav(wav, [x])
        before = self._track_original(wav)
        with mock.patch.object(audio_preprocess, "_vad_speech_regions",
                               side_effect=lambda x, sr: None):
            with prepare_audio(wav, _settings(("highpass", "denoise", "gain"))
                               ) as prepared:
                self.assertEqual(prepared.path, wav)
                self.assertFalse(prepared.report["output"]["written"])
                self.assertTrue(any("VAD unavailable" in w
                                    for w in prepared.report["warnings"]))
        self._assert_original_unchanged(wav, before)

    def test_vad_finding_no_speech_means_passthrough(self) -> None:
        wav = self.tmp / "nospeech.wav"
        x = _hum_noise_signal(self.rng, 6.0, [(0.5, 2.0), (3.0, 4.5)])
        _write_wav(wav, [x])
        with _fixture([]):
            with prepare_audio(wav, _settings(("denoise",))) as prepared:
                self.assertEqual(prepared.path, wav)
                self.assertFalse(prepared.report["output"]["written"])
                self.assertIn("no speech",
                              prepared.report["output"]["reason"])


# ---------------------------------------------------------------------------
# Failure handling and cleanup
# ---------------------------------------------------------------------------

class FailureDegradeTest(AudioPreprocessTestBase):
    def test_corrupt_file_returns_original_with_warning(self) -> None:
        wav = self.tmp / "broken.wav"
        wav.write_bytes(b"this is not audio at all")
        before = self._track_original(wav)
        with prepare_audio(wav, _settings(("highpass", "gain"))) as prepared:
            self.assertEqual(prepared.path, wav)
            self.assertFalse(prepared.report["output"]["written"])
            self.assertTrue(prepared.report["warnings"])
            self.assertIn("preparation failed",
                          prepared.report["output"]["reason"])
        self._assert_original_unchanged(wav, before)

    def test_invalid_settings_degrade_to_original(self) -> None:
        wav = self.tmp / "clip2.wav"
        speech, _ = _speechish(SR, 2.0, [(0.25, 1.0)], self.rng, -20.0)
        _write_wav(wav, [speech])
        before = self._track_original(wav)
        with prepare_audio(wav, _settings(("gain",), window_seconds=0.0)
                           ) as prepared:
            self.assertEqual(prepared.path, wav)
            self.assertTrue(prepared.report["warnings"])
        self._assert_original_unchanged(wav, before)

    def test_nan_ceiling_degrades_to_original(self) -> None:
        wav = self.tmp / "clip3.wav"
        speech, _ = _speechish(SR, 2.0, [(0.25, 1.0)], self.rng, -20.0)
        _write_wav(wav, [speech])
        before = self._track_original(wav)
        settings = _settings(("gain",), max_gain_db=float("nan"))
        with prepare_audio(wav, settings) as prepared:
            self.assertEqual(prepared.path, wav)
            self.assertFalse(prepared.report["output"]["written"])
            self.assertTrue(prepared.report["warnings"])
        self._assert_original_unchanged(wav, before)


class ScratchCleanupTest(AudioPreprocessTestBase):
    def test_scratch_dir_removed_after_context(self) -> None:
        wav = self.tmp / "quiet2.wav"
        speech, _ = _speechish(SR, 4.0, BURSTS_8S[:2], self.rng, -34.0)
        _write_wav(wav, [speech])
        with _fixture(BURSTS_8S[:2]):
            with prepare_audio(wav, _settings(("gain",))) as prepared:
                self.assertTrue(prepared.report["output"]["written"])
                self.assertEqual(len(self._new_scratch_dirs()), 1)
                self.assertTrue(prepared.path.exists())
        self.assertEqual(self._new_scratch_dirs(), set())
        self.assertFalse(prepared.path.exists())

    def test_context_body_exception_still_cleans_scratch(self) -> None:
        wav = self.tmp / "quiet3.wav"
        speech, _ = _speechish(SR, 4.0, BURSTS_8S[:2], self.rng, -34.0)
        _write_wav(wav, [speech])
        prepared_path = None
        with self.assertRaises(RuntimeError):
            with _fixture(BURSTS_8S[:2]):
                with prepare_audio(wav, _settings(("gain",))) as prepared:
                    prepared_path = prepared.path
                    self.assertTrue(prepared_path.exists())
                    raise RuntimeError("caller failure inside the context")
        self.assertEqual(self._new_scratch_dirs(), set())
        self.assertIsNotNone(prepared_path)
        self.assertFalse(prepared_path.exists())

    def test_scratch_cleaned_after_preparation_failure(self) -> None:
        wav = self.tmp / "broken2.wav"
        wav.write_bytes(b"not audio")
        with prepare_audio(wav, _settings(("gain", "denoise"))) as prepared:
            self.assertEqual(prepared.path, wav)
        self.assertEqual(self._new_scratch_dirs(), set())


if __name__ == "__main__":
    unittest.main()
