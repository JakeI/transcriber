"""Unit tests for the note format: timestamps, version, frontmatter fields."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import unittest
from unittest.mock import patch

import transcriber
from pathlib import Path

BERLIN = dt.timezone(dt.timedelta(hours=1), "Europe/Berlin-stand-in")


def run_mocker(outputs: list[subprocess.CompletedProcess]):
    """subprocess.run replacement yielding the given results in order."""
    calls = {"n": 0}

    def fake(args, **kwargs):
        index = min(calls["n"], len(outputs) - 1)
        calls["n"] += 1
        result = outputs[index]
        if isinstance(result, Exception):
            raise result
        return result

    return fake, calls


class VersionTest(unittest.TestCase):
    def setUp(self) -> None:
        transcriber._VERSION = None

    def tearDown(self) -> None:
        transcriber._VERSION = None

    def test_tag_is_preferred(self) -> None:
        outputs = [
            subprocess.CompletedProcess([], 0, stdout="v0.3\n", stderr=""),
            subprocess.CompletedProcess([], 0, stdout="abc1234\n", stderr=""),
        ]
        fake, calls = run_mocker(outputs)
        with patch.object(transcriber.subprocess, "run", fake):
            self.assertEqual(transcriber.version(), "v0.3")
        self.assertEqual(calls["n"], 1)

    def test_short_hash_without_tag(self) -> None:
        outputs = [
            subprocess.CompletedProcess([], 1, stdout="", stderr=""),
            subprocess.CompletedProcess([], 0, stdout="abc1234\n", stderr=""),
        ]
        fake, _ = run_mocker(outputs)
        with patch.object(transcriber.subprocess, "run", fake):
            self.assertEqual(transcriber.version(), "abc1234")

    def test_unknown_outside_git(self) -> None:
        fake, _ = run_mocker([subprocess.CompletedProcess([], 128, stdout="",
                                                             stderr="no git")])
        with patch.object(transcriber.subprocess, "run", fake):
            self.assertEqual(transcriber.version(), "unknown")


class TimestampsTest(unittest.TestCase):
    def test_creation_time_is_end_and_start_is_computed(self) -> None:
        # creation_time 10:07Z, duration 1:36:17 -> start 08:30:43Z.
        data = {
            "format": {
                "duration": "5777.0",
                "tags": {"creation_time": "2026-11-05T10:07:00Z"},
            },
            "streams": [],
        }
        fake, _ = run_mocker([
            subprocess.CompletedProcess([], 0, stdout=json.dumps(data), stderr=""),
        ])
        tz = dt.timezone.utc
        with patch.object(transcriber.subprocess, "run", fake):
            meta = transcriber.probe_metadata(Path("x.m4a"), tz)
        self.assertEqual(meta.ended_at, dt.datetime(2026, 11, 5, 10, 7, tzinfo=tz))
        self.assertEqual(meta.started_at,
                         dt.datetime(2026, 11, 5, 8, 30, 43, tzinfo=tz))

    def test_without_duration_end_is_used_as_start(self) -> None:
        data = {
            "format": {"tags": {"creation_time": "2026-11-05T10:07:00Z"}},
            "streams": [],
        }
        fake, _ = run_mocker([
            subprocess.CompletedProcess([], 0, stdout=json.dumps(data), stderr=""),
        ])
        tz = dt.timezone.utc
        with patch.object(transcriber.subprocess, "run", fake):
            meta = transcriber.probe_metadata(Path("x.m4a"), tz)
        self.assertEqual(meta.started_at, meta.ended_at)


class TitleAndStemTest(unittest.TestCase):
    def test_title_uses_readable_colons(self) -> None:
        started = dt.datetime(2026, 11, 5, 9, 30)
        transcribed = dt.datetime(2026, 11, 5, 18, 43)
        self.assertEqual(
            transcriber.note_title(started, 5777.0, transcribed),
            "Transcript from 2026-11-05 09:30 + 01:36:17")

    def test_title_fallback_without_recording_time(self) -> None:
        transcribed = dt.datetime(2026, 11, 5, 18, 43)
        self.assertEqual(
            transcriber.note_title(None, None, transcribed),
            "Transcript transcribed on 2026-11-05 18:43 + 00:00:00")

    def test_stem_is_compact_without_separators(self) -> None:
        started = dt.datetime(2026, 11, 5, 9, 30)
        self.assertEqual(
            transcriber.note_stem(started, 5777.0, started),
            "Transcript from 2026-11-05 0930 + 013617")


class NoteFormatTest(unittest.TestCase):
    def build(self) -> str:
        started = dt.datetime(2026, 11, 5, 9, 30)
        ended = dt.datetime(2026, 11, 5, 11, 7)
        return transcriber.build_note(
            title=transcriber.note_title(started, 5777.0, started),
            body="Hello.",
            src=Path("Aufzeichnung (3).m4a"),
            recorder="Windows Sound Recorder",
            started=started, ended=ended,
            transcribed_str="2026-11-05 18:43",
            dur_str="01:36:17",
            version_str="v0.3",
            speech_model="local/small",
            language="de",
            participants=3,
        )

    def test_frontmatter_contains_new_fields(self) -> None:
        note = self.build()
        for expected in (
            "recorded: 2026-11-05 09:30",
            "start_time: 09:30",
            "end_time: 11:07",
            "participants: 3",
            "duration: \"01:36:17\"",
            "transcriber_version: v0.3",
            "speech_model: \"local/small\"",
            "language: de",
        ):
            self.assertIn(expected, note)

    def test_body_sentence_mentions_start_and_end(self) -> None:
        note = self.build()
        self.assertIn("Recorded on [[2026-11-05]] from 09:30 to 11:07 (01:36:17).",
                      note)
        self.assertIn("# Transcript from 2026-11-05 09:30 + 01:36:17", note)

    def test_participants_omitted_when_unknown(self) -> None:
        started = dt.datetime(2026, 11, 5, 9, 30)
        note = transcriber.build_note(
            title="t", body="", src=Path("a.m4a"),
            recorder="r", started=started, ended=None,
            transcribed_str="2026-11-05 18:43", dur_str="00:00:00",
            version_str="v0.3", speech_model="local/small", language="en",
        )
        self.assertNotIn("participants:", note)
        self.assertNotIn("end_time:", note)


if __name__ == "__main__":
    unittest.main()
