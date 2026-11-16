"""Tests for audio_check.

Every fixture is synthetic and written under /tmp/opencode; no real
recordings, vault notes or credentials are touched.  Encoded MP3 fixtures are
generated with ffmpeg when it is available and the related tests skip
otherwise.
"""

import array
import gc
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import wave
import weakref
from pathlib import Path
from unittest.mock import patch

import numpy as np

from audio_check import check_audio

FIXTURE_ROOT = Path("/tmp/opencode")
FFMPEG = shutil.which("ffmpeg")
FRAMERATE = 8000


def _pcm(values, typecode="h"):
    """Pack a flat sequence of integer samples into raw PCM bytes."""
    return array.array(typecode, values).tobytes()


def _write_wav(path, channels, sampwidth, frames, framerate=FRAMERATE):
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sampwidth)
        handle.setframerate(framerate)
        handle.writeframes(frames)
    return path


class _FakeFrame:
    def __init__(self, samples_array, sample_count=None):
        self._array = samples_array
        self.samples = (
            samples_array.shape[-1] if sample_count is None else sample_count
        )

    def to_ndarray(self):
        return self._array


class _FakeContainer:
    """Minimal stand-in for av.container.InputContainer."""

    def __init__(self, frames, has_audio_stream=True, fail_after=None):
        self.frames = frames
        self.has_audio_stream = has_audio_stream
        self.fail_after = fail_after  # raise after this many frames were decoded
        self.consumed = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    @property
    def streams(self):
        audio = [object()] if self.has_audio_stream else []
        return types.SimpleNamespace(audio=audio)

    def decode(self, stream=None):
        for index, frame in enumerate(self.frames):
            if self.fail_after is not None and index >= self.fail_after:
                raise RuntimeError("simulated decoder failure")
            self.consumed += 1
            yield frame


class _FakeAvTest(unittest.TestCase):
    """Base for tests that swap in a fake `av` module."""

    def setUp(self):
        # The path must exist so the cheap stat() pre-check passes and the
        # fake decoder is actually reached.
        self.temp = Path(tempfile.mkdtemp(dir=FIXTURE_ROOT))
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)
        self.existing = self.temp / "synthetic.wav"
        self.existing.write_bytes(b"\x00" * 64)

    def run_check(self, container, frames=None):
        if frames is not None:
            container.frames = frames
        fake_av = types.ModuleType("av")
        fake_av.open = lambda *args, **kwargs: container
        with patch.dict(sys.modules, {"av": fake_av}):
            return check_audio(self.existing)


class AudioCheckRealFilesTest(unittest.TestCase):
    """Tests against real (synthetic) WAV/MP3 files decoded by PyAV."""

    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(dir=FIXTURE_ROOT))
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)

    def test_zero_byte_file(self):
        path = self.temp / "empty.wav"
        path.write_bytes(b"")
        reason = check_audio(path)
        self.assertIsNotNone(reason)
        self.assertIn("zero bytes", reason)

    def test_missing_file_is_unknown_not_empty(self):
        reason = check_audio(self.temp / "does_not_exist.wav")
        self.assertIsNone(reason)

    def test_silent_s16_wav_all_zero(self):
        samples = 8000
        path = _write_wav(
            self.temp / "silence.wav", 1, 2, _pcm([0] * samples)
        )
        reason = check_audio(path)
        self.assertIsNotNone(reason)
        self.assertIn("exactly zero", reason)
        self.assertIn(str(samples), reason)

    def test_single_quiet_sample_is_audio(self):
        values = [0] * 8000
        values[-1] = 1  # the quietest possible deviation from silence
        path = _write_wav(self.temp / "one_sample.wav", 1, 2, _pcm(values))
        self.assertIsNone(check_audio(path))

    def test_all_very_quiet_samples_are_audio(self):
        path = _write_wav(
            self.temp / "quiet.wav", 1, 2, _pcm([1] * 4000)
        )
        self.assertIsNone(check_audio(path))

    def test_leading_silence_then_late_nonzero(self):
        values = [0] * 4000 + [0] * 3999 + [2]
        path = _write_wav(self.temp / "late.wav", 1, 2, _pcm(values))
        self.assertIsNone(check_audio(path))

    def test_stereo_opposite_phase_is_audio(self):
        # A downmix (e.g. averaging channels) would cancel these to zero;
        # per-channel inspection must not.
        frame = [1000, -1000] * 2000
        path = _write_wav(self.temp / "phase.wav", 2, 2, _pcm(frame))
        self.assertIsNone(check_audio(path))

    def test_u8_midpoint_silence(self):
        path = _write_wav(
            self.temp / "u8_silence.wav", 1, 1, _pcm([128] * 8000, "B")
        )
        reason = check_audio(path)
        self.assertIsNotNone(reason)
        self.assertIn("128", reason)

    def test_u8_quiet_nonzero_is_audio(self):
        values = [128] * 7999 + [129]
        path = _write_wav(self.temp / "u8_quiet.wav", 1, 1, _pcm(values, "B"))
        self.assertIsNone(check_audio(path))

    def test_wav_without_samples(self):
        path = _write_wav(self.temp / "nosamples.wav", 1, 2, b"")
        reason = check_audio(path)
        self.assertIsNotNone(reason)
        self.assertIn("no samples", reason)

    def test_garbage_file_is_unknown_not_empty(self):
        path = self.temp / "garbage.bin"
        path.write_bytes(b"definitely not an audio file " * 100)
        self.assertIsNone(check_audio(path))

    def test_truncated_wav_header_is_unknown(self):
        # A structurally broken header must fail to open, never read as empty.
        path = _write_wav(
            self.temp / "ok.wav", 1, 2, _pcm([0] * 100)
        )
        broken = self.temp / "broken.wav"
        broken.write_bytes(path.read_bytes()[:20])
        self.assertIsNone(check_audio(broken))

    def test_no_audio_stream_is_unknown(self):
        # Bytes that form no container at all plus a file-like trick: reuse a
        # directory, which stat()s fine but cannot be opened as media.
        self.assertIsNone(check_audio(self.temp))


@unittest.skipUnless(FFMPEG, "ffmpeg not available")
class AudioCheckMp3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = Path(tempfile.mkdtemp(dir=FIXTURE_ROOT))
        for name, args in (
            ("silence.mp3", ["-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono",
                             "-t", "0.3", "-q:a", "9"]),
            ("quiet.mp3", ["-f", "lavfi", "-i",
                           "sine=frequency=440:sample_rate=8000:duration=0.3",
                           "-af", "volume=0.01", "-q:a", "0"]),
        ):
            subprocess.run(
                ["ffmpeg", "-loglevel", "error", *args, str(cls.temp / name)],
                check=True,
            )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp, ignore_errors=True)

    def test_silent_mp3_all_zero(self):
        reason = check_audio(self.temp / "silence.mp3")
        self.assertIsNotNone(reason)
        self.assertIn("exactly zero", reason)

    def test_very_quiet_mp3_is_audio(self):
        self.assertIsNone(check_audio(self.temp / "quiet.mp3"))

    def test_silent_first_track_does_not_hide_audio_on_another_track(self):
        path = self.temp / "multiple-audio-tracks.mka"
        subprocess.run(
            [FFMPEG, "-loglevel", "error",
             "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono",
             "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=8000",
             "-t", "0.1", "-map", "0:a", "-map", "1:a",
             "-c:a", "pcm_s16le", str(path)], check=True)
        self.assertIsNone(check_audio(path))

    def test_truncated_mp3_is_unknown_not_empty(self):
        data = (self.temp / "quiet.mp3").read_bytes()
        broken = self.temp / "truncated.mp3"
        broken.write_bytes(data[:40])
        self.assertIsNone(check_audio(broken))


class MockedAvEarlyExitTest(_FakeAvTest):
    def test_decoding_stops_at_first_nonzero_sample(self):
        container = _FakeContainer(frames=[])
        created = []

        def make_frames(specs):
            for value in specs:
                created.append(1)
                yield _FakeFrame(
                    np.full((1, 64), value, dtype=np.int16), sample_count=64
                )

        # 2000 frames total, first non-silent value in frame 3.
        specs = [0, 0, 5] + [0] * 1997
        result = self.run_check(container, frames=make_frames(specs))
        self.assertIsNone(result)
        self.assertEqual(container.consumed, 3)
        self.assertEqual(len(created), 3)

    def test_all_silent_frames_are_scanned_without_retention(self):
        container = _FakeContainer(frames=[])
        total_frames = 2000
        weakrefs = []

        def make_frames(count):
            for _ in range(count):
                yield _FakeFrame(np.zeros((1, 64), dtype=np.int16), sample_count=64)

        # Track every array handed out by to_ndarray: after check_audio
        # returns, none of them may still be alive (only the current frame is
        # ever held, so memory stays bounded no matter how long the file is).
        class TrackingFrame(_FakeFrame):
            def to_ndarray(self):
                array_ = np.zeros((1, 64), dtype=np.int16)
                weakrefs.append(weakref.ref(array_))
                return array_

        container.frames = (TrackingFrame(None, sample_count=64) for _ in range(total_frames))
        reason = self.run_check(container)
        self.assertIsNotNone(reason)
        self.assertIn("exactly zero", reason)
        self.assertEqual(container.consumed, total_frames)
        gc.collect()
        self.assertTrue(all(ref() is None for ref in weakrefs))
        self.assertEqual(len(weakrefs), total_frames)

    def test_decode_error_after_silent_frames_is_unknown(self):
        container = _FakeContainer(
            frames=[_FakeFrame(np.zeros((1, 64), dtype=np.int16), sample_count=64)
                    for _ in range(5)],
            fail_after=3,
        )
        reason = self.run_check(container)
        self.assertIsNone(reason)

    def test_open_failure_is_unknown(self):
        class BrokenContainer:
            def __enter__(self):
                raise RuntimeError("simulated open failure")

            def __exit__(self, *exc_info):
                return False

        self.assertIsNone(self.run_check(BrokenContainer()))

    def test_no_audio_stream_is_unknown(self):
        container = _FakeContainer(frames=[], has_audio_stream=False)
        self.assertIsNone(self.run_check(container))

    def test_to_ndarray_failure_is_unknown(self):
        class ExplodingFrame(_FakeFrame):
            def to_ndarray(self):
                raise ValueError("unsupported format")

        container = _FakeContainer(
            frames=[ExplodingFrame(None, sample_count=64)]
        )
        self.assertIsNone(self.run_check(container))


if __name__ == "__main__":
    unittest.main()
