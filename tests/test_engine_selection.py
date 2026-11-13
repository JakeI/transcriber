"""Tests for transcription engine selection and segment formatting."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import transcriber

PROJECT = Path(__file__).resolve().parents[1]


class SegmentFormattingTest(unittest.TestCase):
    def test_paragraphs_split_on_silence_gap(self) -> None:
        segments = [
            {"start": 0.0, "end": 2.0, "text": "Hello there."},
            {"start": 2.5, "end": 4.0, "text": "Still talking."},
            {"start": 10.0, "end": 12.0, "text": "Later topic."},
        ]
        self.assertEqual(
            transcriber.segments_to_markdown(segments, timestamps=False),
            "Hello there. Still talking.\n\nLater topic.")

    def test_speaker_change_starts_new_paragraph(self) -> None:
        segments = [
            {"start": 0.0, "end": 2.0, "text": "My point is A.",
             "speaker": "Speaker 1"},
            {"start": 2.1, "end": 4.0, "text": "And I answer B.",
             "speaker": "Speaker 2"},
            {"start": 4.2, "end": 6.0, "text": "Continuing.",
             "speaker": "Speaker 2"},
        ]
        self.assertEqual(
            transcriber.segments_to_markdown(segments, timestamps=False),
            "**Speaker 1:** My point is A.\n\n"
            "**Speaker 2:** And I answer B. Continuing.")

    def test_timestamps_are_prefixed(self) -> None:
        segments = [{"start": 65.0, "end": 67.0, "text": "One minute in."}]
        self.assertEqual(
            transcriber.segments_to_markdown(segments, timestamps=True),
            "[00:01:05] One minute in.")


class EngineKitTest(unittest.TestCase):
    def test_kit_engine_uses_module_and_labels_model(self) -> None:
        import engine_kit

        segments = [
            {"start": 0.0, "end": 3.0, "text": "Remote text."},
            {"start": 3.0, "end": 6.0, "text": "More."},
        ]
        with patch.object(engine_kit, "transcribe_kit",
                          return_value={"segments": segments,
                                        "language": "de",
                                        "model": "whisper-1",
                                        "duration": 6.0}) as mock:
            body, detected, label, _participants = transcriber.transcribe(
                Path("fake.m4a"), "small", None, False, "kit",
                diarization=False)
        mock.assert_called_once()
        self.assertEqual(detected, "de")
        self.assertEqual(label, "kit/whisper-1")
        self.assertEqual(body, "Remote text. More.")

    def test_kit_engine_errors_propagate(self) -> None:
        import engine_kit

        with patch.object(engine_kit, "transcribe_kit",
                          side_effect=RuntimeError("HTTP 401")):
            with self.assertRaises(RuntimeError):
                transcriber.transcribe(Path("fake.m4a"), "small", None,
                                       False, "kit")


class DiarizationIntegrationTest(unittest.TestCase):
    def test_speakers_are_attached_and_counted(self) -> None:
        import engine_kit
        import diarize

        segments = [{"start": 0.0, "end": 3.0, "text": "Hello."},
                    {"start": 3.5, "end": 6.0, "text": "Hi."}]

        def fake_assign(_path, segs, **kwargs):
            return [dict(s, speaker=f"Speaker {i + 1}")
                    for i, s in enumerate(segs)]

        with patch.object(engine_kit, "transcribe_kit",
                          return_value={"segments": segments,
                                        "language": "de",
                                        "model": "whisper-1",
                                        "duration": 6.0}), \
             patch.object(diarize, "assign_speakers",
                          side_effect=fake_assign):
            body, _detected, _label, participants = transcriber.transcribe(
                Path("fake.m4a"), "small", None, False, "kit",
                diarization=True)
        self.assertEqual(participants, 2)
        self.assertIn("**Speaker 1:** Hello.", body)
        self.assertIn("**Speaker 2:** Hi.", body)

    def test_diarization_can_be_disabled(self) -> None:
        import engine_kit

        with patch.object(engine_kit, "transcribe_kit",
                          return_value={"segments":
                                        [{"start": 0.0, "end": 1.0,
                                          "text": "Only me."}],
                                        "language": "de",
                                        "model": "whisper-1",
                                        "duration": 1.0}):
            _body, _detected, _label, participants = transcriber.transcribe(
                Path("fake.m4a"), "small", None, False, "kit",
                diarization=False)
        self.assertIsNone(participants)

    def test_failed_diarization_omits_participants(self) -> None:
        import engine_kit
        import diarize

        with patch.object(engine_kit, "transcribe_kit",
                          return_value={"segments":
                                        [{"start": 0.0, "end": 1.0,
                                          "text": "Only me."}],
                                        "language": "de",
                                        "model": "whisper-1",
                                        "duration": 1.0}), \
             patch.object(diarize, "assign_speakers",
                          return_value=[{"start": 0.0, "end": 1.0,
                                         "text": "Only me."}]):
            _body, _detected, _label, participants = transcriber.transcribe(
                Path("fake.m4a"), "small", None, False, "kit",
                diarization=True)
        self.assertIsNone(participants)


class CliForwardingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="engine-test-",
                                                dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "rec"
        self.source.mkdir()
        (self.source / "a.m4a").write_bytes(b"not audio")
        self.env = {
            "PATH": "/usr/bin:/bin", "HOME": "/home/dm5635",
            "TRANSCRIBER_SOURCE": str(self.source),
            "TRANSCRIPTS_DIR": str(self.root / "out"),
            "VAULT_DIR": str(self.root / "vault"),
            "TRANSCRIBER_MODEL": "tiny", "TRANSCRIBER_TZ": "Europe/Berlin",
        }

    def test_engine_flag_is_forwarded(self) -> None:
        result = subprocess.run(
            [sys.executable, str(PROJECT / "run.py"), "--step", "transcribe",
             "--dry-run", "--verbose", "--engine", "kit"],
            cwd=self.root, env=self.env, capture_output=True, text=True,
            timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--engine kit", result.stdout + result.stderr)
        self.assertIn("Engine: kit", result.stdout)

    def test_invalid_engine_fails(self) -> None:
        result = subprocess.run(
            [sys.executable, str(PROJECT / "transcriber.py"), "--engine",
             "bogus", "--dry-run"],
            cwd=self.root, env=self.env, capture_output=True, text=True,
            timeout=60)
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
