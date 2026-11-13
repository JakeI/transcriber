"""Synthetic-only progress and failure regressions (no models or real vault)."""

import contextlib
import datetime as dt
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import status
import summarizer
import transcriber


class PipelineProgressTest(unittest.TestCase):
    def test_local_whisper_reports_measured_audio_position(self):
        info = types.SimpleNamespace(language="en", language_probability=1, duration=100)
        segment = types.SimpleNamespace(start=0, end=25, text="Synthetic speech.")

        class Model:
            def __init__(self, *args, **kwargs):
                pass

            def transcribe(self, *args, **kwargs):
                return iter([segment]), info

        fake = types.ModuleType("faster_whisper")
        fake.WhisperModel = Model
        events = []
        with patch.dict(sys.modules, {"faster_whisper": fake}):
            body, language, model, _ = transcriber.transcribe(
                Path("synthetic.mp3"), "tiny", None, False, "local",
                diarization=False, duration=100,
                progress=lambda phase, **fields: events.append((phase, fields)))
        recognition = next(fields for phase, fields in events if phase == "recognizing speech")
        self.assertEqual(recognition["audio_position_seconds"], 25)
        self.assertEqual(recognition["phase_progress"], .25)
        self.assertEqual(body, "Synthetic speech.")

    def test_broken_recording_is_recorded_and_other_files_continue(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            root = Path(tmp)
            recordings, notes = root / "recordings", root / "notes"
            recordings.mkdir()
            for name in ("broken.mp3", "good.mp3"):
                (recordings / name).write_bytes(b"synthetic fixture")
            env = {"TRANSCRIBER_SOURCE": str(recordings),
                   "TRANSCRIPTS_DIR": str(notes), "TRANSCRIBER_MODEL": "tiny",
                   "TRANSCRIBER_TZ": "UTC", "TRANSCRIBER_STATUS_FILE": str(root / "status.json")}
            now = dt.datetime(2026, 11, 13, tzinfo=dt.timezone.utc)
            meta = transcriber.Meta(duration=100, started_at=now, ended_at=now + dt.timedelta(seconds=100))
            with patch.dict(os.environ, env), \
                 patch.object(transcriber, "probe_metadata", return_value=meta), \
                 patch.object(transcriber, "version", return_value="test"), \
                 patch.object(transcriber, "transcribe", side_effect=[
                     RuntimeError("synthetic decode failure"), ("Good text.", "en", "kit/test", None)]), \
                 contextlib.redirect_stdout(io.StringIO()):
                code = transcriber.main(["--engine", "kit", "--quiet"])
            self.assertEqual(code, 1)
            data = status.read(root / "status.json")["transcribe"]
            self.assertEqual(data["completed"], 2)
            self.assertEqual(data["done"], 1)
            self.assertEqual(data["failed"], 1)
            self.assertEqual(data["progress_percent"], 100)
            self.assertEqual(data["errors"][0]["item"], "broken.mp3")
            self.assertEqual(len(list(notes.glob("*.md"))), 1)

    def test_json_events_exclude_tool_content_and_publish_counters(self):
        events = [
            {"type": "step_start", "part": {}},
            {"type": "tool_use", "part": {"tool": "read", "state": {
                "output": "PRIVATE_TOOL_RESULT_MUST_NOT_BECOME_SUMMARY"}}},
            {"type": "text", "part": {"text": "# Synthetic summary\nLANGUAGE: en"}},
            {"type": "step_finish", "part": {"tokens": {"input": 100, "output": 15}}},
        ]
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp, \
             patch.dict(os.environ, {"TRANSCRIBER_STATUS_FILE": str(Path(tmp) / "status.json")}):
            status.step_started("summarize", {"total": 1})
            status.item_started("summarize", "synthetic.md")
            output = summarizer.parse_opencode_events("\n".join(map(json.dumps, events)))
            self.assertTrue(output.startswith("# Synthetic summary"))
            data = status.read()["summarize"]["item"]
            self.assertEqual(data["tokens"]["output"], 15)
            self.assertEqual(data["last_tool"], "read")
            self.assertEqual(data["model_steps"], 1)
            self.assertNotIn("PRIVATE_TOOL_RESULT", json.dumps(status.read()))

    def test_json_error_is_not_returned_as_summary(self):
        with self.assertRaisesRegex(RuntimeError, "permission"):
            summarizer.parse_opencode_events(
                '{"error":{"type":"permission.rejected","message":"Permission denied"}}')

    def test_only_final_assistant_turn_becomes_summary(self):
        events = [
            {"type": "step_start"},
            {"type": "text", "part": {"text": "I will check a vault note."}},
            {"type": "step_finish", "part": {"reason": "tool-calls"}},
            {"type": "step_start"},
            {"type": "text", "part": {"text": "# Final summary"}},
            {"type": "step_finish", "part": {"reason": "stop"}},
        ]
        with patch.object(status, "item_progress"):
            self.assertEqual(summarizer.parse_opencode_events(
                "\n".join(map(json.dumps, events))), "# Final summary")
