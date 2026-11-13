"""Hashes use synthetic fixtures only; no recordings or vault notes are touched."""

import contextlib
import datetime as dt
import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from recording_identity import sha256_file
import transcriber


class RecordingIdentityTest(unittest.TestCase):
    def test_streamed_sha256_matches_bytes(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temp:
            path = Path(temp) / "synthetic.mp3"
            content = b"synthetic recording" * 200000
            path.write_bytes(content)
            progress = []
            result = sha256_file(path, lambda done, total: progress.append((done, total)))
            self.assertEqual(result, hashlib.sha256(content).hexdigest())
            self.assertGreater(len(progress), 1)
            self.assertEqual(progress[-1], (len(content), len(content)))

    def test_hash_rejects_concurrent_modification(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temp:
            path = Path(temp) / "synthetic.mp3"
            path.write_bytes(b"original")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                sha256_file(path, lambda *_: path.write_bytes(b"different content"))

    def test_note_records_hash_size_and_exact_times(self):
        started = dt.datetime(2026, 11, 1, 9, 0, tzinfo=dt.timezone.utc)
        note = transcriber.build_note(
            "Synthetic", "Text.", Path("synthetic.mp3"), "fixture",
            started, started + dt.timedelta(seconds=12.5), "2026-11-13 10:00",
            "00:00:12", "test", "kit/test", "en",
            recording_sha256="a" * 64, recording_size_bytes=100,
            recording_duration_seconds=12.5)
        self.assertIn(f'recording_sha256: "{"a" * 64}"', note)
        self.assertIn("recording_size_bytes: 100", note)
        self.assertIn("recording_duration_seconds: 12.5", note)
        self.assertIn('recording_ended_at: "2026-11-01T09:00:12.500000+00:00"', note)

    def test_main_does_not_write_note_if_recording_changes(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temp:
            root = Path(temp)
            recordings = root / "recordings"
            recordings.mkdir()
            audio = recordings / "synthetic.mp3"
            audio.write_bytes(b"original")
            env = {
                "TRANSCRIBER_SOURCE": str(recordings), "TRANSCRIPTS_DIR": str(root / "notes"),
                "TRANSCRIBER_MODEL": "tiny", "TRANSCRIBER_TZ": "UTC",
                "TRANSCRIBER_STATUS_FILE": str(root / "status.json"),
            }
            moment = dt.datetime(2026, 11, 1, tzinfo=dt.timezone.utc)
            meta = transcriber.Meta(12, moment, moment + dt.timedelta(seconds=12))

            def mutate(*args, **kwargs):
                audio.write_bytes(b"different")
                return "Synthetic text.", "en", "kit/test", None

            with patch.dict(os.environ, env), \
                 patch.object(transcriber, "probe_metadata", return_value=meta), \
                 patch.object(transcriber, "transcribe", side_effect=mutate), \
                 patch.object(transcriber, "version", return_value="test"), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(transcriber.main(["--engine", "kit", "--quiet"]), 1)
            self.assertEqual(list((root / "notes").glob("*.md")), [])
