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
import config
import status
import summarizer
import transcriber
import windows_trash

NOW = datetime(2026, 11, 13, 12, tzinfo=timezone.utc)
END = NOW - timedelta(days=12)


def build_recording_fixture(root: Path) -> dict:
    """Create one synthetic recording with a verified transcript and summary."""
    recordings = root / "recordings"
    notes = root / "vault" / "transcriptions"
    recordings.mkdir()
    notes.mkdir(parents=True)
    audio = recordings / "synthetic.mp3"
    audio.write_bytes(b"synthetic recording bytes")
    os.utime(audio, (END.timestamp(), END.timestamp()))
    meta = transcriber.Meta(60, END - timedelta(seconds=60), END)
    stem = transcriber.note_stem(meta.started_at, 60, END)
    transcript = notes / (stem + ".md")
    transcript.write_text(transcriber.build_note(
        "Synthetic recording", "Synthetic transcript content.", audio,
        "fixture", meta.started_at, meta.ended_at, "2026-11-13 12:00",
        "00:01:00", "test", "kit/test", "en",
        recording_sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),
        recording_size_bytes=audio.stat().st_size,
        recording_duration_seconds=60))
    summary = notes / "Summary from synthetic meeting.md"
    summary.write_text(summarizer.build_summary_note(
        "# Synthetic meeting\n\nA valid summary.", transcript,
        END.strftime("%Y-%m-%d"), ["en"], "kit/test"))
    return {"recordings": recordings, "notes": notes, "audio": audio,
            "meta": meta, "transcript": transcript, "summary": summary}


class CleanupSafetyTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode", prefix="cleanup-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture = build_recording_fixture(self.root)
        self.recordings = fixture["recordings"]
        self.notes = fixture["notes"]
        self.audio = fixture["audio"]
        self.meta = fixture["meta"]
        self.transcript = fixture["transcript"]
        self.summary = fixture["summary"]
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
        # Explicit retention: legacy plain Path sources are disabled by
        # default now, so the safety tests configure the 7-day window (AGE)
        # themselves.
        with patch.object(cleanup, "probe_metadata", return_value=self.meta), \
             contextlib.redirect_stdout(io.StringIO()):
            return cleanup.clean_recordings(
                [config.RecordingSource(self.recordings,
                                        cleanup.AGE / timedelta(days=1))],
                self.notes, ZoneInfo("UTC"),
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


class PerSourceRetentionTest(unittest.TestCase):
    """Per-source retention: policies, duplicates, disabled sources, bad ages."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode", prefix="cleanup-policy-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture = build_recording_fixture(self.root)
        self.recordings = fixture["recordings"]
        self.notes = fixture["notes"]
        self.audio = fixture["audio"]
        self.meta = fixture["meta"]
        self.transcript = fixture["transcript"]
        self.summary = fixture["summary"]
        self.env = patch.dict(os.environ, {"TRANSCRIBER_STATUS_FILE": str(self.root / "status.json")})
        self.env.start()
        self.addCleanup(self.env.stop)

    def clean(self, sources, dry_run=False):
        with patch.object(cleanup, "probe_metadata", return_value=self.meta), \
             contextlib.redirect_stdout(io.StringIO()):
            return cleanup.clean_recordings(sources, self.notes, ZoneInfo("UTC"),
                                            vault=self.notes.parent, now=NOW,
                                            dry_run=dry_run)

    def test_policy_resolution_rules(self):
        folder = Path("/tmp/opencode/policy-folder")
        legacy = cleanup.source_policies([folder])[folder]
        # Legacy plain Path sources have no configured policy: recycling is
        # disabled (strictly opt-in).
        self.assertEqual(legacy.trash_after_days, cleanup.DEFAULT_RETENTION_DAYS)
        self.assertIsNone(legacy.trash_after_days)
        self.assertEqual(legacy.path, folder.absolute())
        for sources, expected in (
            ((config.RecordingSource(folder, 3.0), config.RecordingSource(folder, 30.0)), 30.0),
            ((config.RecordingSource(folder, 30.0), config.RecordingSource(folder, 3.0)), 30.0),
            ((config.RecordingSource(folder, 3.0), config.RecordingSource(folder, None)), None),
            ((config.RecordingSource(folder, None), config.RecordingSource(folder, 3.0)), None),
            # A disabled legacy Path entry wins over any configured retention.
            ((folder, config.RecordingSource(folder, 3.0)), None),
            ((folder, config.RecordingSource(folder, None)), None),
        ):
            with self.subTest(sources=repr(sources)):
                policy = cleanup.source_policies(list(sources))[folder]
                self.assertEqual(policy.trash_after_days, expected)

    def test_longer_retention_keeps_file_that_default_age_would_recycle(self):
        with patch.object(cleanup, "recycle_recording") as recycle:
            self.assertEqual(self.clean([config.RecordingSource(self.recordings, 30.0)]), 0)
        recycle.assert_not_called()
        self.assertTrue(self.audio.exists())
        data = status.read()["cleanup"]
        self.assertEqual(data["kept"], 1)
        decision = data["decisions"][0]
        self.assertEqual(decision["reason_code"], "too_recent")
        self.assertEqual(decision["retention_days"], 30.0)
        self.assertEqual(decision["source"], str(self.recordings))
        self.assertEqual(decision["cutoff"], (NOW - timedelta(days=30)).isoformat())

    def test_shorter_retention_recycles_with_per_file_native_cutoff(self):
        with patch.object(cleanup, "recycle_recording") as recycle:
            self.assertEqual(self.clean([config.RecordingSource(self.recordings, 10.0)]), 0)
        recycle.assert_called_once()
        path, digest, size, cutoff = recycle.call_args.args
        self.assertEqual(path, self.audio)
        self.assertEqual(cutoff, NOW - timedelta(days=10))
        data = status.read()["cleanup"]
        self.assertEqual(data["recycled"], 1)
        self.assertEqual(data["decisions"][0]["retention_days"], 10.0)
        self.assertEqual(data["decisions"][0]["cutoff"], (NOW - timedelta(days=10)).isoformat())

    def test_disabled_source_stays_scanned_but_never_probed_hashed_or_recycled(self):
        with patch.object(cleanup, "recycle_recording") as recycle, \
             patch.object(cleanup, "probe_metadata") as probed, \
             patch.object(cleanup, "sha256_file") as hashed:
            self.assertEqual(self.clean([config.RecordingSource(self.recordings, None)]), 0)
        for mock in (recycle, probed, hashed):
            mock.assert_not_called()
        self.assertTrue(self.audio.exists())
        data = status.read()["cleanup"]
        self.assertEqual(data["kept"], 1)
        decision = data["decisions"][0]
        self.assertEqual(decision["action"], "kept")
        self.assertEqual(decision["reason_code"], "retention_disabled")
        self.assertIsNone(decision["retention_days"])
        self.assertIsNone(decision["cutoff"])

    def test_disabled_policy_wins_over_conflicting_duplicates(self):
        for order in ([config.RecordingSource(self.recordings, 1.0),
                       config.RecordingSource(self.recordings, None)],
                      [config.RecordingSource(self.recordings, None),
                       config.RecordingSource(self.recordings, 1.0)]):
            with self.subTest(order=[s.trash_after_days for s in order]):
                with patch.object(cleanup, "recycle_recording") as recycle, \
                     patch.object(cleanup, "probe_metadata") as probed:
                    self.assertEqual(self.clean(order), 0)
                recycle.assert_not_called()
                probed.assert_not_called()
                self.assertEqual(status.read()["cleanup"]["decisions"][0]["reason_code"],
                                 "retention_disabled")

    def test_longest_retention_wins_over_conflicting_duplicates(self):
        for order in ([config.RecordingSource(self.recordings, 1.0),
                       config.RecordingSource(self.recordings, 30.0)],
                      [config.RecordingSource(self.recordings, 30.0),
                       config.RecordingSource(self.recordings, 1.0)]):
            with self.subTest(order=[s.trash_after_days for s in order]):
                with patch.object(cleanup, "recycle_recording") as recycle:
                    self.assertEqual(self.clean(order), 0)
                recycle.assert_not_called()
                self.assertEqual(status.read()["cleanup"]["decisions"][0]["retention_days"], 30.0)

    def test_legacy_path_entries_are_disabled_by_default(self):
        # Legacy plain Path sources have no configured policy: nothing is
        # recycled, hashed or probed.
        with patch.object(cleanup, "recycle_recording") as recycle, \
             patch.object(cleanup, "probe_metadata") as probed, \
             patch.object(cleanup, "sha256_file") as hashed:
            self.assertEqual(self.clean([self.recordings]), 0)
        for mock in (recycle, probed, hashed):
            mock.assert_not_called()
        self.assertTrue(self.audio.exists())
        decision = status.read()["cleanup"]["decisions"][0]
        self.assertEqual(decision["action"], "kept")
        self.assertEqual(decision["reason_code"], "retention_disabled")
        self.assertIsNone(decision["retention_days"])
        self.assertIsNone(decision["cutoff"])

    def test_legacy_path_and_configured_duplicate_are_resolved_conservatively(self):
        # The same folder as a legacy Path (no policy: disabled) and a 3-day
        # policy: the disabled one wins, so deduplication cannot re-enable
        # recycling.
        with patch.object(cleanup, "recycle_recording") as recycle, \
             patch.object(cleanup, "probe_metadata") as probed:
            self.assertEqual(self.clean([self.recordings,
                                         config.RecordingSource(self.recordings, 3.0)]), 0)
        recycle.assert_not_called()
        probed.assert_not_called()
        self.assertTrue(self.audio.exists())
        decision = status.read()["cleanup"]["decisions"][0]
        self.assertEqual(decision["reason_code"], "retention_disabled")
        self.assertIsNone(decision["retention_days"])

    def test_invalid_retention_fails_closed_without_any_action(self):
        for bad in (0, -3, "ten", True, float("nan"), float("inf"), float("-inf"), 10 ** 300):
            with self.subTest(bad=bad):
                with patch.object(cleanup, "recycle_recording") as recycle, \
                     patch.object(cleanup, "probe_metadata") as probed:
                    with self.assertRaises(ValueError):
                        self.clean([config.RecordingSource(self.recordings, bad)])
                recycle.assert_not_called()
                probed.assert_not_called()
                self.assertFalse((self.root / "status.json").exists())
                self.assertTrue(self.audio.exists())


class CleanupConfigCliTest(unittest.TestCase):
    """Direct cleanup.py runs driven by --config (YAML sources and retention)."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode", prefix="cleanup-config-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture = build_recording_fixture(self.root)
        self.recordings = fixture["recordings"]
        self.notes = fixture["notes"]
        self.audio = fixture["audio"]
        self.meta = fixture["meta"]
        self.transcript = fixture["transcript"]
        self.summary = fixture["summary"]
        self.status_file = self.root / "status.json"
        self.env = patch.dict(os.environ, {"TRANSCRIBER_CONFIG": ""}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def write_config(self, retention="trash_after_days: 10", extra=""):
        config_path = self.root / "config.yaml"
        config_path.write_text(f"""
sources:
  - path: {self.recordings}
    {retention}
transcripts_dir: {self.notes}
vault_dir: {self.notes.parent}
timezone: UTC
status_file: {self.status_file}
{extra}
""")
        return config_path

    def main(self, config_path, *args):
        with patch.object(cleanup, "recycle_recording") as recycle, \
             patch.object(cleanup, "probe_metadata", return_value=self.meta), \
             contextlib.redirect_stdout(io.StringIO()):
            cleanup.main(["--config", str(config_path), *args])
            data = status.read() if self.status_file.exists() else None
        return recycle, data

    def test_configured_retention_drives_recycling_and_report(self):
        recycle, data = self.main(self.write_config())
        recycle.assert_called_once()
        cutoff = recycle.call_args.args[3]
        expected = datetime.now(timezone.utc) - timedelta(days=10)
        self.assertLess(abs((cutoff - expected).total_seconds()), 60)
        decision = data["cleanup"]["decisions"][0]
        self.assertEqual(decision["action"], "recycled")
        self.assertEqual(decision["retention_days"], 10.0)
        self.assertEqual(decision["source"], str(self.recordings))

    def test_disabled_source_via_yaml_false_and_off_never_recycles(self):
        for retention in ("trash_after_days: false", "trash_after_days: 'off'"):
            with self.subTest(retention=retention):
                recycle, data = self.main(self.write_config(retention=retention))
                recycle.assert_not_called()
                self.assertEqual(data["cleanup"]["kept"], 1)
                self.assertEqual(data["cleanup"]["decisions"][0]["reason_code"],
                                 "retention_disabled")

    def test_omitted_or_null_retention_disables_recycling(self):
        # Retention is strictly opt-in: an omitted or null trash_after_days
        # never recycles, hashes or probes.
        for retention in ("", "trash_after_days: null"):
            with self.subTest(retention=retention or "omitted"):
                with patch.object(cleanup, "sha256_file") as hashed:
                    recycle, data = self.main(self.write_config(retention=retention))
                recycle.assert_not_called()
                hashed.assert_not_called()
                self.assertTrue(self.audio.exists())
                self.assertEqual(data["cleanup"]["kept"], 1)
                self.assertEqual(data["cleanup"]["decisions"][0]["reason_code"],
                                 "retention_disabled")
                self.assertIsNone(data["cleanup"]["decisions"][0]["retention_days"])

    def test_dry_run_never_writes_status_or_recycles(self):
        before = {p: p.read_bytes() for p in (self.audio, self.transcript, self.summary)}
        recycle, _ = self.main(self.write_config(), "--dry-run")
        recycle.assert_not_called()
        self.assertFalse(self.status_file.exists())
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_global_cleanup_off_is_respected_by_direct_runs(self):
        with patch.object(cleanup, "recycle_recording") as recycle, \
             patch.object(cleanup, "probe_metadata") as probed, \
             contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cleanup.main(["--config", str(
                self.write_config(extra="run:\n  cleanup: false"))]), 0)
        recycle.assert_not_called()
        probed.assert_not_called()
        self.assertIn("disabled by configuration", out.getvalue())
        self.assertFalse(self.status_file.exists())
        self.assertTrue(self.audio.exists())

    def test_unknown_or_invalid_config_fails_with_no_actions(self):
        unknown = self.root / "unknown.yaml"
        unknown.write_text(f"""
sources:
  - path: {self.recordings}
    trash_after_days: 10
transcripts_dir: {self.notes}
timezone: UTC
status_file: {self.status_file}
bogus_key: 1
""")
        invalid = self.root / "invalid.yaml"
        invalid.write_text(f"""
sources:
  - path: {self.recordings}
    trash_after_days: true
transcripts_dir: {self.notes}
timezone: UTC
status_file: {self.status_file}
""")
        for bad in (unknown, invalid):
            with self.subTest(config=bad.name):
                with patch.object(cleanup, "recycle_recording") as recycle, \
                     contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        cleanup.main(["--config", str(bad)])
                recycle.assert_not_called()
                self.assertFalse(self.status_file.exists())
                self.assertTrue(self.audio.exists())

    def test_legacy_source_env_override_inherits_matched_configured_policy(self):
        with patch.object(cleanup, "recycle_recording") as recycle, \
             patch.object(cleanup, "probe_metadata", return_value=self.meta), \
             patch.dict(os.environ, {"TRANSCRIBER_SOURCE": str(self.recordings)}, clear=True), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cleanup.main(["--config", str(self.write_config())]), 0)
            # The legacy entry matches the configured source, so it keeps the
            # configured 10-day retention instead of falling back to 7 days.
            recycle.assert_called_once()
            decision = status.read()["cleanup"]["decisions"][0]
        self.assertEqual(decision["retention_days"], 10.0)
