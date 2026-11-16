"""Unit tests for the note format: timestamps, version, frontmatter fields."""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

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
    def test_creation_time_is_start_and_end_is_computed(self) -> None:
        # creation_time 08:30:43Z, duration 1:36:17 -> end 10:07:00Z.
        data = {
            "format": {
                "duration": "5777.0",
                "tags": {"creation_time": "2026-11-05T08:30:43Z"},
            },
            "streams": [],
        }
        fake, _ = run_mocker([
            subprocess.CompletedProcess([], 0, stdout=json.dumps(data), stderr=""),
        ])
        tz = dt.timezone.utc
        with patch.object(transcriber.subprocess, "run", fake):
            meta = transcriber.probe_metadata(Path("x.m4a"), tz)
        self.assertEqual(meta.started_at,
                         dt.datetime(2026, 11, 5, 8, 30, 43, tzinfo=tz))
        self.assertEqual(meta.ended_at, dt.datetime(2026, 11, 5, 10, 7, tzinfo=tz))

    def test_stream_tap_style_end_stamp_is_not_mistaken_for_a_start(self) -> None:
        # Real regression: Sound Recorder m4a files whose mtime equals
        # creation_time plus duration must keep creation_time as the start,
        # not treat it as the end (which shifted notes by the duration).
        data = {
            "format": {
                "duration": "6689.771875",
                "tags": {"creation_time": "2026-11-16T12:08:33.000000Z"},
            },
            "streams": [],
        }
        fake, _ = run_mocker([
            subprocess.CompletedProcess([], 0, stdout=json.dumps(data), stderr=""),
        ])
        tz = ZoneInfo("Europe/Berlin")
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temp:
            path = Path(temp) / "Aufzeichnung (10).m4a"
            path.write_bytes(b"synthetic")
            # mtime = 15:00:04 local = 14:00:04Z = creation + duration + lag.
            stamp = dt.datetime(2026, 11, 16, 14, 0, 4,
                                tzinfo=dt.timezone.utc).timestamp()
            os.utime(path, (stamp, stamp))
            with patch.object(transcriber.subprocess, "run", fake):
                meta = transcriber.probe_metadata(path, tz)
        self.assertEqual(meta.started_at,
                         dt.datetime(2026, 11, 16, 13, 8, 33, tzinfo=tz))
        self.assertAlmostEqual(meta.ended_at.timestamp(),
                               stamp - 1.2, delta=2.0)

    def test_without_duration_start_is_used_as_end(self) -> None:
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


class StreamTapFilenameTest(unittest.TestCase):
    """StreamTap writes no tags; its file name ends with the session stop."""

    def probe(self, outputs, name, tmp: Path) -> transcriber.Meta:
        data = {
            "format": {"duration": "2312.76", "tags": {}},
            "streams": [],
        }
        all_outputs = [
            subprocess.CompletedProcess([], 0, stdout=json.dumps(data),
                                        stderr="")
        ] + list(outputs)
        fake, _ = run_mocker(all_outputs)
        tz = dt.timezone.utc
        with patch.object(transcriber.subprocess, "run", fake):
            return transcriber.probe_metadata(tmp / name, tz)

    def test_single_file_end_comes_from_filename(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temp:
            meta = self.probe([], "StreamTap_20261112_143958.mp3", Path(temp))
        self.assertEqual(meta.ended_at,
                         dt.datetime(2026, 11, 12, 14, 39, 58,
                                     tzinfo=dt.timezone.utc))
        self.assertAlmostEqual(
            (meta.ended_at - meta.started_at).total_seconds(), 2312.76, places=1)

    def test_later_part_ends_before_session_stop(self) -> None:
        # StreamTap_..._partN: the stamp is the session end; part 2 ends
        # there, part 1 ends part-2-duration before it.
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temp:
            tmp = Path(temp)
            (tmp / "StreamTap_20261109_153747_part1.mp3").write_bytes(b"x")
            duration = subprocess.CompletedProcess([], 0, stdout="5660.0\n",
                                                   stderr="")
            meta = self.probe([duration],
                              "StreamTap_20261109_153747_part2.mp3", tmp)
        self.assertEqual(meta.ended_at,
                         dt.datetime(2026, 11, 9, 15, 37, 47,
                                     tzinfo=dt.timezone.utc))

    def test_first_part_is_the_session_end(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temp:
            meta = self.probe([], "StreamTap_20261109_153747_part1.mp3",
                              Path(temp))
        self.assertEqual(meta.ended_at,
                         dt.datetime(2026, 11, 9, 15, 37, 47,
                                     tzinfo=dt.timezone.utc))

    def test_other_filenames_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temp:
            tmp = Path(temp)
            (tmp / "other.mp3").write_bytes(b"x")
            data = {"format": {"duration": "10", "tags": {}}, "streams": []}
            fake, _ = run_mocker([
                subprocess.CompletedProcess([], 0, stdout=json.dumps(data),
                                            stderr=""),
            ])
            tz = dt.timezone.utc
            with patch.object(transcriber.subprocess, "run", fake):
                meta = transcriber.probe_metadata(tmp / "other.mp3", tz)
            # No filename stamp and no tags: the mtime fallback applies.
            self.assertIsNotNone(meta.ended_at)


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
