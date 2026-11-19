"""Audio processing integration: fake models, synthetic files, no real vault."""

from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timedelta, timezone
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cleanup
import engine_kit
import transcriber
from word_alignment import AlignmentResult


class PreparedPipelineTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.original = self.root / "original.wav"
        self.original.write_bytes(b"original immutable recording")
        self.prepared = self.root / "prepared.wav"
        self.prepared.write_bytes(b"separate prepared audio")
        self.text = "First words. Other person."
        self.words = [
            {"start": 0, "end": .5, "text": "First"},
            {"start": .5, "end": 1, "text": "words."},
            {"start": 1, "end": 1.5, "text": "Other"},
            {"start": 1.5, "end": 2, "text": "person."},
        ]
        self.preprocessing = ModuleType("audio_preprocess")
        self.profiles = ModuleType("speaker_profiles")
        self.profiles.measure_speakers = Mock(return_value=[])

        @contextmanager
        def prepare(path, settings=None, progress=None):
            yield SimpleNamespace(path=self.prepared,
                                  report={"status": "applied"})
        self.preprocessing.prepare_audio = prepare
        self.modules = patch.dict(sys.modules, {
            "audio_preprocess": self.preprocessing,
            "speaker_profiles": self.profiles})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_asr_uses_prepared_audio_but_speaker_work_uses_original(self):
        labeled = [dict(w, speaker=f"Speaker {1 if i < 2 else 2}")
                   for i, w in enumerate(self.words)]
        details = {}
        with patch.object(engine_kit, "transcribe_kit", return_value={
                "segments": [{"start": 0, "end": 2, "text": self.text}],
                "model": "whisper-1", "language": "unknown"}) as asr, \
             patch("word_alignment.align_transcript", return_value=AlignmentResult(
                 self.words, "de", "forced_alignment")) as align, \
             patch.object(transcriber, "apply_diarization",
                          return_value=(labeled, 2)) as diarization:
            body, language, model, count = transcriber.transcribe(
                self.original, "small", None, False, "kit",
                preprocessing=SimpleNamespace(mode="adaptive"), details=details)
        self.assertEqual(asr.call_args.args[0], str(self.prepared))
        self.assertEqual(align.call_args.args[0], self.prepared)
        self.assertEqual(diarization.call_args.args[0], str(self.original))
        self.assertEqual(self.profiles.measure_speakers.call_args.args[0],
                         self.original)
        self.assertEqual((language, model, count), ("de", "kit/whisper-1", 2))
        self.assertIn("**Speaker 1:** First words.", body)
        self.assertIn("**Speaker 2:** Other person.", body)
        self.assertEqual(details["preprocessing"]["status"], "applied")
        self.assertEqual(self.original.read_bytes(), b"original immutable recording")

    def test_failed_alignment_does_not_claim_one_speaker_for_whole_blob(self):
        details = {}
        with patch.object(engine_kit, "transcribe_kit", return_value={
                "segments": [{"start": 0, "end": 200, "text": self.text}],
                "model": "whisper-1", "language": "de"}):
            body, _, _, count = transcriber.transcribe(
                Path("missing.wav"), "small", None, True, "kit", details=details)
        self.assertEqual(body, self.text)
        self.assertIsNone(count)
        self.assertNotIn("[", body)
        self.assertEqual(details["timing"]["method"], "unavailable")

    def test_hints_forwarded_and_profiles_can_be_disabled(self):
        settings = SimpleNamespace(min_speakers=4, max_speakers=4,
                                   align_words=True, speaker_profiles=False)
        with patch.object(engine_kit, "transcribe_kit", return_value={
                "segments": [{"start": 0, "end": 2, "text": self.text}],
                "model": "whisper-1", "language": "de"}), \
             patch("word_alignment.align_transcript", return_value=AlignmentResult(
                 self.words, "de", "forced_alignment")), \
             patch.object(transcriber, "apply_diarization",
                          return_value=(self.words, 4)) as diarization:
            transcriber.transcribe(self.original, "small", None, False, "kit",
                                   diarization_settings=settings)
        self.assertEqual(diarization.call_args.kwargs["min_speakers"], 4)
        self.assertEqual(diarization.call_args.kwargs["max_speakers"], 4)
        self.profiles.measure_speakers.assert_not_called()

    def test_unknown_words_do_not_borrow_previous_speaker_in_markdown(self):
        segments = [
            {"start": 0, "end": 1, "text": "Known.", "speaker": "Speaker 1"},
            {"start": 1, "end": 1, "text": "Uncertain.",
             "timing_unreliable": True},
            {"start": 2, "end": 3, "text": "Other.", "speaker": "Speaker 2"}]
        body = transcriber.segments_to_markdown(segments, False)
        self.assertIn("**Unknown speaker:** Uncertain.", body)
        self.assertIn("**Speaker 2:** Other.", body)


class SourceIntegrationTest(unittest.TestCase):
    def test_per_source_settings_and_original_identity_reach_note(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            root = Path(tmp)
            sources = [root / "one", root / "two"]
            for index, source in enumerate(sources):
                source.mkdir()
                (source / f"clip{index}.wav").write_bytes(b"original " + bytes([index]))
            config = root / "config.yaml"
            config.write_text(
                f"sources:\n  - path: {sources[0]}\n"
                "    preprocessing:\n      max_gain_db: 2\n"
                f"  - path: {sources[1]}\n"
                "    preprocessing:\n      mode: off\n"
                f"transcripts_dir: {root / 'notes'}\n"
                f"status_file: {root / 'status.json'}\n"
                "transcribe:\n  engine: kit\n", encoding="utf-8")
            now = datetime(2026, 1, 1, tzinfo=timezone.utc)
            meta = transcriber.Meta(2, now, now + timedelta(seconds=2))
            calls = []

            def fake_transcribe(path, *args, **kwargs):
                calls.append(kwargs)
                kwargs["details"].update(
                    timing={"method": "forced_alignment"},
                    speaker_profiles=[{"speaker": "Speaker 1",
                                       "pitch_median_hz": 150.0}])
                return "Words.", "de", "kit/whisper-1", 1

            env = {"TRANSCRIBER_ENGINE": "kit",
                   "TRANSCRIBER_STATUS_FILE": str(root / "status.json")}
            # Do not inherit a legacy source/vault override from the caller.
            with patch.dict(os.environ, env), \
                 patch.object(transcriber, "probe_metadata", return_value=meta), \
                 patch("audio_check.check_audio", return_value=None), \
                 patch.object(transcriber, "transcribe", side_effect=fake_transcribe), \
                 patch.object(transcriber, "version", return_value="test"), \
                 redirect_stdout(io.StringIO()):
                for key in ("TRANSCRIBER_SOURCE", "TRANSCRIPTS_DIR"):
                    os.environ.pop(key, None)
                code = transcriber.main(["--config", str(config), "--speakers", "4"])
            self.assertEqual(code, 0)
            self.assertEqual(calls[0]["preprocessing"].max_gain_db, 2)
            self.assertEqual(calls[1]["preprocessing"].mode, "off")
            self.assertTrue(all(c["diarization_settings"].min_speakers == 4
                                for c in calls))
            notes = list((root / "notes").glob("*.md"))
            self.assertEqual(len(notes), 2)
            for note in notes:
                parsed = cleanup.load_note(note)
                self.assertIsNotNone(parsed)  # metadata remains cleanup-compatible
                source = next(p for folder in sources for p in folder.glob("*.wav")
                              if p.name == parsed.meta["source"])
                self.assertEqual(parsed.meta["recording_sha256"],
                                 hashlib.sha256(source.read_bytes()).hexdigest())
                self.assertEqual(int(parsed.meta["recording_size_bytes"]), source.stat().st_size)
                self.assertIn("## Speaker measurements", parsed.body)
                self.assertNotIn("gender", parsed.body.lower())
                self.assertNotIn("age", parsed.meta)


if __name__ == "__main__":
    unittest.main()
