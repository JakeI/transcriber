"""Recycling safety tests: synthetic /tmp files, mocked Windows boundary only."""

import contextlib
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import cleanup
import status
import summarizer
import transcriber
import windows_trash

NOW = datetime(2026, 11, 13, 12, tzinfo=timezone.utc)
END = NOW - timedelta(days=12)


class CleanupSafetyTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode", prefix="cleanup-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.recordings = self.root / "recordings"
        self.notes = self.root / "vault" / "transcriptions"
        self.recordings.mkdir()
        self.notes.mkdir(parents=True)
        self.audio = self.recordings / "synthetic.mp3"
        self.audio.write_bytes(b"synthetic recording bytes")
        os.utime(self.audio, (END.timestamp(), END.timestamp()))
        self.meta = transcriber.Meta(60, END - timedelta(seconds=60), END)
        stem = transcriber.note_stem(self.meta.started_at, 60, END)
        self.transcript = self.notes / (stem + ".md")
        self.transcript.write_text(transcriber.build_note(
            "Synthetic recording", "Synthetic transcript content.", self.audio,
            "fixture", self.meta.started_at, self.meta.ended_at, "2026-11-13 12:00",
            "00:01:00", "test", "kit/test", "en",
            recording_sha256=hashlib.sha256(self.audio.read_bytes()).hexdigest(),
            recording_size_bytes=self.audio.stat().st_size,
            recording_duration_seconds=60))
        self.summary = self.notes / "Summary from synthetic meeting.md"
        self.summary.write_text(summarizer.build_summary_note(
            "# Synthetic meeting\n\nA valid summary.", self.transcript,
            END.strftime("%Y-%m-%d"), ["en"], "kit/test"))
        self.env = patch.dict(os.environ, {"TRANSCRIBER_STATUS_FILE": str(self.root / "status.json")})
        self.env.start()
        self.addCleanup(self.env.stop)

    def evaluate(self):
        transcripts, summaries = cleanup.index_notes(self.notes)
        with patch.object(cleanup, "probe_metadata", return_value=self.meta):
            return cleanup.evaluate(self.audio, transcripts, summaries,
                                    ZoneInfo("UTC"), NOW - cleanup.AGE,
                                    self.notes.parent)

    def change_meta(self, path, key, value):
        text = path.read_text()
        lines = text.splitlines()
        lines = [line for line in lines if not line.startswith(key + ":")]
        if value is not None:
            lines.insert(1, f"{key}: {value}")
        path.write_text("\n".join(lines) + "\n")

    def clean(self, dry_run=False):
        with patch.object(cleanup, "probe_metadata", return_value=self.meta), \
             contextlib.redirect_stdout(io.StringIO()):
            return cleanup.clean_recordings(
                [self.recordings], self.notes, ZoneInfo("UTC"),
                vault=self.notes.parent, now=NOW, dry_run=dry_run)

    def test_valid_proof_requires_all_checks(self):
        decision = self.evaluate()
        self.assertEqual(decision.action, "eligible")
        self.assertTrue(all(decision.checks.values()))
        self.assertEqual(decision.transcript.path, self.transcript)
        self.assertEqual([n.path for n in decision.summaries], [self.summary])
        self.assertTrue(cleanup.evidence_unchanged(decision))

    def test_recent_modification_is_a_cheap_veto(self):
        os.utime(self.audio, (NOW.timestamp(), NOW.timestamp()))
        with patch.object(cleanup, "sha256_file") as hashed, \
             patch.object(cleanup, "probe_metadata") as probed:
            self.assertEqual(self.evaluate().code, "too_recent")
        hashed.assert_not_called()
        probed.assert_not_called()

    def test_exactly_seven_days_is_not_old_enough(self):
        boundary = (NOW - cleanup.AGE).timestamp()
        os.utime(self.audio, (boundary, boundary))
        self.assertEqual(self.evaluate().code, "too_recent")

    def test_recent_recording_end_is_kept_even_with_old_mtime(self):
        self.meta = transcriber.Meta(60, NOW - timedelta(seconds=60), NOW)
        with patch.object(cleanup, "sha256_file") as hashed:
            self.assertEqual(self.evaluate().code, "too_recent")
        hashed.assert_not_called()

    def test_no_transcript_never_hashes_or_recycles(self):
        self.transcript.unlink()
        with patch.object(cleanup, "sha256_file") as hashed:
            self.assertEqual(self.evaluate().code, "no_transcript")
        hashed.assert_not_called()

    def test_time_mismatch_precedes_hash(self):
        self.change_meta(self.transcript, "recorded", "2026-01-01 10:00")
        with patch.object(cleanup, "sha256_file") as hashed:
            self.assertEqual(self.evaluate().code, "times_mismatch")
        hashed.assert_not_called()

    def test_wrong_transcript_filename_is_kept_even_with_matching_hash(self):
        self.transcript.rename(self.notes / "Transcript from wrong time.md")
        self.assertEqual(self.evaluate().code, "times_mismatch")

    def test_exact_timestamp_mismatch_is_kept(self):
        self.change_meta(self.transcript, "recording_ended_at", '"2026-11-01T13:00:00+00:00"')
        self.assertEqual(self.evaluate().code, "times_mismatch")

    def test_missing_hash_is_not_backfilled(self):
        self.change_meta(self.transcript, "recording_sha256", None)
        original = self.transcript.read_bytes()
        with patch.object(cleanup, "sha256_file") as hashed:
            self.assertEqual(self.evaluate().code, "missing_hash")
        hashed.assert_not_called()
        self.assertEqual(self.transcript.read_bytes(), original)

    def test_hash_mismatch_is_a_veto(self):
        self.change_meta(self.transcript, "recording_sha256", '"' + "0" * 64 + '"')
        self.assertEqual(self.evaluate().code, "hash_mismatch")

    def test_wrong_size_is_a_cheap_veto(self):
        self.change_meta(self.transcript, "recording_size_bytes", "1234567")
        with patch.object(cleanup, "sha256_file") as hashed:
            self.assertEqual(self.evaluate().code, "size_mismatch")
        hashed.assert_not_called()

    def test_summary_requires_source_and_prev_link(self):
        for key, value in (("source", '"wrong transcript.md"'), ("prev", '"[[Wrong note]]"')):
            with self.subTest(key=key):
                original = self.summary.read_text()
                self.change_meta(self.summary, key, value)
                self.assertEqual(self.evaluate().code, "no_summary")
                self.summary.write_text(original)

    def test_one_valid_linked_summary_is_sufficient_for_split_meetings(self):
        good = self.notes / "Summary from second meeting.md"
        good.write_bytes(self.summary.read_bytes())
        self.change_meta(self.summary, "prev", '"[[Wrong note]]"')
        decision = self.evaluate()
        self.assertEqual(decision.action, "eligible")
        self.assertEqual([n.path for n in decision.summaries], [good])

    def test_folder_qualified_wikilink_and_alias_are_accepted(self):
        self.change_meta(self.summary, "prev", f'"[[transcriptions/{self.transcript.stem}|Meeting]]"')
        self.assertEqual(self.evaluate().action, "eligible")

    def test_empty_summary_body_is_not_proof(self):
        meta = self.summary.read_text().split("\n---\n", 1)[0]
        self.summary.write_text(meta + "\n---\n\n# Empty summary\n")
        self.assertEqual(self.evaluate().code, "no_summary")

    def test_duplicate_frontmatter_is_ambiguous_and_kept(self):
        self.transcript.write_text(self.transcript.read_text().replace(
            "type: recording/transcript", "type: recording/transcript\ntype: recording/transcript"))
        self.assertEqual(self.evaluate().code, "no_transcript")

    def test_symlink_recording_is_kept(self):
        other = self.recordings / "real-fixture.mp3"
        self.audio.rename(other)
        self.audio.symlink_to(other)
        self.assertEqual(self.evaluate().code, "symlink")

    def test_unavailable_or_nonfinite_metadata_is_kept(self):
        for duration in (None, float("nan"), float("inf"), 0):
            with self.subTest(duration=duration):
                self.meta.duration = duration
                self.assertEqual(self.evaluate().code, "metadata_unavailable")

    def test_evidence_is_rechecked_after_hashing(self):
        decision = self.evaluate()
        self.summary.write_text(self.summary.read_text() + "\nManually edited.\n")
        self.assertFalse(cleanup.evidence_unchanged(decision))

    def test_changed_evidence_prevents_recycling(self):
        with patch.object(cleanup, "evidence_unchanged", return_value=False), \
             patch.object(cleanup, "recycle_recording") as recycle:
            self.assertEqual(self.clean(), 0)
        recycle.assert_not_called()
        self.assertTrue(self.audio.exists())
        self.assertEqual(status.read()["cleanup"]["decisions"][0]["reason_code"], "changed")

    def test_dry_run_verifies_without_writes_or_recycle_calls(self):
        before = {p: p.read_bytes() for p in (self.audio, self.transcript, self.summary)}
        with patch.object(cleanup, "recycle_recording") as recycle:
            self.assertEqual(self.clean(dry_run=True), 0)
        recycle.assert_not_called()
        self.assertFalse((self.root / "status.json").exists())
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_success_is_logged_without_modifying_notes(self):
        before = {p: p.read_bytes() for p in (self.transcript, self.summary)}
        # Native operation is mocked; no real recycling, even for fixtures.
        with patch.object(cleanup, "recycle_recording") as recycle:
            self.assertEqual(self.clean(), 0)
        recycle.assert_called_once()
        data = status.read()["cleanup"]
        self.assertEqual(data["recycled"], 1)
        self.assertEqual(data["bytes_recycled"], self.audio.stat().st_size)
        self.assertEqual(data["decisions"][0]["action"], "recycled")
        self.assertEqual(data["decisions"][0]["summaries"], [str(self.summary)])
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_recycle_failure_keeps_recording_and_reports_error(self):
        with patch.object(cleanup, "recycle_recording", side_effect=RuntimeError("Recycle Bin unavailable")):
            self.assertEqual(self.clean(), 1)
        self.assertTrue(self.audio.exists())
        data = status.read()["cleanup"]
        self.assertEqual(data["recycled"], 0)
        self.assertEqual(data["failed"], 1)
        self.assertIn("Recycle Bin unavailable", data["errors"][0]["error"])


class WindowsTrashBoundaryTest(unittest.TestCase):
    def test_linux_path_is_refused_without_any_subprocess(self):
        with patch.object(windows_trash.subprocess, "run") as called:
            with self.assertRaisesRegex(RuntimeError, "Windows drive"):
                windows_trash.windows_path(Path("/tmp/opencode/not-a-windows-recording.mp3"))
        called.assert_not_called()

    def test_exact_unicode_path_is_sent_as_json_not_powershell_code(self):
        path = MagicMock(spec=Path)
        path.is_symlink.return_value = False
        path.exists.return_value = False
        target = "C:\\synthetic\\O'Brien Ω ; not a command.mp3"
        with patch.object(windows_trash, "windows_path", side_effect=[target, r"D:\fixture\recycle_windows.ps1"]), \
             patch.object(windows_trash.shutil, "which", return_value="powershell.exe"), \
             patch.object(windows_trash.subprocess, "run",
                          return_value=subprocess.CompletedProcess([], 0, '{"recycled":true}', "")) as called:
            windows_trash.recycle_recording(path, "a" * 64, 123, NOW)
        args, kwargs = called.call_args
        self.assertNotIn(target, args[0])
        self.assertEqual(json.loads(kwargs["input"])["path"], target)
        self.assertEqual(json.loads(kwargs["input"])["sha256"], "a" * 64)
        self.assertIn("-NonInteractive", args[0])

    def test_native_error_or_missing_confirmation_never_falls_back(self):
        for code, output in ((1, ""), (0, "{}"), (0, "[]"), (0, '{"recycled":"true"}')):
            with self.subTest(code=code, output=output):
                path = MagicMock(spec=Path)
                path.is_symlink.return_value = False
                with patch.object(windows_trash, "windows_path", return_value=r"C:\fixture.mp3"), \
                     patch.object(windows_trash.shutil, "which", return_value="powershell.exe"), \
                     patch.object(windows_trash.subprocess, "run",
                                  return_value=subprocess.CompletedProcess([], code, output, "not recycled")) as called:
                    with self.assertRaises(RuntimeError):
                        windows_trash.recycle_recording(path, "a" * 64, 123, NOW)
                self.assertEqual(called.call_count, 1)
                path.unlink.assert_not_called()
