"""Tests for transcription engine selection and segment formatting."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import transcriber
from word_alignment import AlignmentResult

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
            "[00:00:00-00:00:02] **Speaker 1:** My point is A.\n\n"
            "[00:00:02-00:00:06] **Speaker 2:** And I answer B. Continuing.")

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

    def test_kit_plain_text_uses_word_alignment_not_proportional_timing(self) -> None:
        import engine_kit
        import types

        fake = types.ModuleType("diarize")
        fake._load_audio = lambda path: b"audio"
        fake._detect_speech = lambda audio: [(0.0, 10.0), (13.0, 20.0)]
        segments = [{"start": 0.0, "end": 0.0,
                     "text": "Erster Satz. Zweiter Satz."}]
        with patch.object(
                engine_kit, "transcribe_kit",
                return_value={"segments": segments, "language": "de",
                              "model": "whisper-1", "duration": 20.0}), \
              patch.dict(sys.modules, {"diarize": fake}), \
              patch("word_alignment.align_transcript", return_value=AlignmentResult(
                  [{"start": 0.0, "end": 1.0, "text": "Erster Satz."},
                   {"start": 13.0, "end": 14.0, "text": "Zweiter Satz."}],
                  "de", "forced_alignment")):
            body, detected, label, _participants = transcriber.transcribe(
                Path("fake.mp3"), "small", None, True, "kit",
                diarization=False)
        # Word timing, not a VAD duration share, determines these positions.
        self.assertEqual(body,
                         "[00:00:00] Erster Satz.\n\n[00:00:13] Zweiter Satz.")
        self.assertEqual(label, "kit/whisper-1")


class SplitTextOverSpeechTest(unittest.TestCase):
    """Kit engine text reconstruction over locally detected speech."""

    @staticmethod
    def _fake_diarize(chunks: list[tuple[float, float]]):
        import types

        fake = types.ModuleType("diarize")
        fake._load_audio = lambda path: b"audio"
        fake._detect_speech = lambda audio: chunks
        return fake

    def test_sentences_follow_speech_regions(self) -> None:
        segments = [{"start": 0.0, "end": 0.0,
                     "text": "Erster Satz. Zweiter Satz. Dritter Satz."}]
        fake = self._fake_diarize([(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)])
        with patch.dict(sys.modules, {"diarize": fake}):
            result = transcriber.split_text_over_speech("x.mp3", segments)
        self.assertEqual([s["text"] for s in result],
                         ["Erster Satz.", "Zweiter Satz.", "Dritter Satz."])
        self.assertEqual([s["start"] for s in result], [0.0, 10.0, 20.0])
        self.assertEqual([s["end"] for s in result], [10.0, 20.0, 30.0])

    def test_proportional_distribution(self) -> None:
        # Two chunks of equal duration, four sentences: two each.
        segments = [{"start": 0.0, "end": 0.0,
                     "text": "A eins. B zwei. C drei. D vier."}]
        fake = self._fake_diarize([(0.0, 10.0), (10.0, 20.0)])
        with patch.dict(sys.modules, {"diarize": fake}):
            result = transcriber.split_text_over_speech("x.mp3", segments)
        self.assertEqual(result[0]["text"], "A eins. B zwei.")
        self.assertEqual(result[1]["text"], "C drei. D vier.")

    def test_remainder_goes_to_last_chunk(self) -> None:
        segments = [{"start": 0.0, "end": 0.0,
                     "text": "Eins. Zwei. Drei. Vier."}]
        fake = self._fake_diarize([(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)])
        with patch.dict(sys.modules, {"diarize": fake}):
            result = transcriber.split_text_over_speech("x.mp3", segments)
        # Equal shares: the last chunk takes whatever is left over.
        self.assertEqual([s["text"] for s in result],
                         ["Eins.", "Zwei.", "Drei. Vier."])

    def test_no_punctuation_splits_by_words(self) -> None:
        segments = [{"start": 0.0, "end": 0.0,
                     "text": "eins zwei drei"}]
        fake = self._fake_diarize([(0.0, 10.0), (10.0, 20.0)])
        with patch.dict(sys.modules, {"diarize": fake}):
            result = transcriber.split_text_over_speech("x.mp3", segments)
        self.assertEqual(result[0]["text"], "eins")
        self.assertEqual(result[1]["text"], "zwei drei")

    def test_tiny_region_still_receives_its_first_sentence(self) -> None:
        # Every speech region receives at least one token so no text is
        # lost, even when a region is far too small to earn a full share;
        # the last region takes whatever remains.
        segments = [{"start": 0.0, "end": 0.0,
                     "text": "Eins. Zwei. Drei. Vier."}]
        fake = self._fake_diarize([(0.0, 30.0), (30.0, 31.0), (31.0, 60.0)])
        with patch.dict(sys.modules, {"diarize": fake}):
            result = transcriber.split_text_over_speech("x.mp3", segments)
        self.assertEqual([s["text"] for s in result],
                         ["Eins. Zwei.", "Drei.", "Vier."])
        self.assertEqual(result[1]["start"], 30.0)
        self.assertEqual(result[1]["end"], 31.0)

    def test_single_chunk_covers_the_whole_speech(self) -> None:
        segments = [{"start": 0.0, "end": 0.0, "text": "Nur ein Satz."}]
        fake = self._fake_diarize([(5.0, 25.0)])
        with patch.dict(sys.modules, {"diarize": fake}):
            result = transcriber.split_text_over_speech("x.mp3", segments)
        self.assertEqual(result,
                         [{"start": 5.0, "end": 25.0, "text": "Nur ein Satz."}])

    def test_falls_back_without_vad(self) -> None:
        segments = [{"start": 0.0, "end": 0.0, "text": "Text."}]
        # A None entry makes `import diarize` raise ImportError.
        with patch.dict(sys.modules, {"diarize": None}):
            result = transcriber.split_text_over_speech("x.mp3", segments)
        self.assertEqual(result, segments)

    def test_empty_text_is_returned_as_is(self) -> None:
        segments: list[dict] = []
        fake = self._fake_diarize([(0.0, 10.0)])
        with patch.dict(sys.modules, {"diarize": fake}):
            result = transcriber.split_text_over_speech("x.mp3", segments)
        self.assertEqual(result, segments)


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
                           side_effect=fake_assign), \
              patch("word_alignment.align_transcript", return_value=AlignmentResult(
                  segments, "de", "forced_alignment")):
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
                                          "text": "Only me."}]), \
              patch("word_alignment.align_transcript", return_value=AlignmentResult(
                  [{"start": 0.0, "end": 1.0, "text": "Only me."}],
                  "de", "forced_alignment")):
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
            "XDG_CONFIG_HOME": str(self.root / "config"),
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

    def test_speaker_hint_is_forwarded(self) -> None:
        result = subprocess.run(
            [sys.executable, str(PROJECT / "run.py"), "--step", "transcribe",
             "--dry-run", "--verbose", "--speakers", "4"],
            cwd=self.root, env=self.env, capture_output=True, text=True,
            timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--speakers 4", result.stdout + result.stderr)

    def test_invalid_speaker_hint_fails(self) -> None:
        for count in ("0", "17", "four"):
            result = subprocess.run(
                [sys.executable, str(PROJECT / "transcriber.py"),
                 "--speakers", count, "--dry-run"],
                cwd=self.root, env=self.env, capture_output=True, text=True,
                timeout=60)
            self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
