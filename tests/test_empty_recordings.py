"""Silent recordings never reach hashing, speech models or API uploads."""

import contextlib
from datetime import datetime, timedelta, timezone
import io
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import wave

import status
import transcriber


class EmptyRecordingPipelineTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "recordings"
        self.notes = self.root / "notes"
        self.source.mkdir()
        self.env = {
            "HOME": str(self.root),
            "XDG_CONFIG_HOME": str(self.root / "config"),
            "TRANSCRIBER_SOURCE": str(self.source),
            "TRANSCRIPTS_DIR": str(self.notes),
            "TRANSCRIBER_MODEL": "small",
            "TRANSCRIBER_TZ": "UTC",
            "TRANSCRIBER_STATUS_FILE": str(self.root / "status.json"),
        }
        self.end = datetime(2026, 11, 1, 12, tzinfo=timezone.utc)

    def wav(self, samples):
        audio = self.source / "fixture.wav"
        with wave.open(str(audio), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(struct.pack("<" + "h" * len(samples), *samples))
        return audio

    def run_main(self, engine="local", output=None):
        output = output or ("Quiet valid speech.", "en", "fixture/model", None)
        with patch.dict(os.environ, self.env, clear=True), \
             patch.object(transcriber, "probe_metadata",
                          return_value=transcriber.Meta(1, self.end - timedelta(seconds=1), self.end)), \
             patch.object(transcriber, "version", return_value="test"), \
             patch.object(transcriber, "transcribe", return_value=output) as model, \
             contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            code = transcriber.main(["--engine", engine, "--quiet"])
        return code, model, status.read(self.root / "status.json")

    def test_silent_audio_is_rejected_before_local_or_remote_processing(self):
        self.wav([0] * 16000)
        for engine in ("local", "kit"):
            with self.subTest(engine=engine), patch.object(transcriber, "sha256_file") as hashed:
                code, model, data = self.run_main(engine)
                self.assertEqual(code, 1)  # preserve existing error/exit semantics
                model.assert_not_called()
                hashed.assert_not_called()
                self.assertEqual(list(self.notes.glob("*.md")), [])
                message = data["transcribe"]["errors"][0]["error"]
                self.assertIn("Empty recording", message)
                self.assertIn("zero", message.lower())
                self.assertIn("no note was written", message)

    def test_zero_byte_recording_has_a_specific_reason(self):
        (self.source / "empty.mp3").write_bytes(b"")
        code, model, data = self.run_main("kit")
        self.assertEqual(code, 1)
        model.assert_not_called()
        self.assertIn("Empty recording", data["transcribe"]["errors"][0]["error"])
        self.assertIn("byte", data["transcribe"]["errors"][0]["error"].lower())

    def test_quiet_nonzero_sample_is_not_discarded(self):
        self.wav([0] * 15999 + [1])
        code, model, _ = self.run_main()
        self.assertEqual(code, 0)
        model.assert_called_once()
        self.assertEqual(len(list(self.notes.glob("*.md"))), 1)

    def test_nonzero_audio_without_asr_text_keeps_the_distinct_failure(self):
        self.wav([1] * 16000)
        code, model, data = self.run_main(output=("", "en", "fixture/model", None))
        self.assertEqual(code, 1)
        model.assert_called_once()
        message = data["transcribe"]["errors"][0]["error"]
        self.assertIn("No transcript text", message)
        self.assertNotIn("Empty recording", message)

    def test_dry_run_does_not_decode_or_call_a_model(self):
        self.wav([0] * 16000)
        with patch.dict(os.environ, self.env, clear=True), \
             patch("audio_check.check_audio") as checker, \
             patch.object(transcriber, "transcribe") as model, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(transcriber.main(["--dry-run", "--quiet"]), 0)
        checker.assert_not_called()
        model.assert_not_called()
        self.assertFalse(self.notes.exists())
