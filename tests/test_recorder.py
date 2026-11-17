"""Tests for the USB voice recorder integration (recorder.py and its hooks).

Windows-side effects (PowerShell, robocopy, Recycle Bin) are always mocked;
real files live under /tmp/opencode and real ffprobe runs on local copies.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

import cleanup
import config
import recorder
import summarizer
import transcriber
import windows_trash

NOW = dt.datetime(2026, 11, 13, 12, tzinfo=dt.timezone.utc)
END = NOW - dt.timedelta(days=12)
BERLIN = ZoneInfo("Europe/Berlin")
DEVICE_NAME = "20251108234820.WAV"
DEVICE_PATH = rf"H:\RECORD\{DEVICE_NAME}"


def _completed(stdout: str = "", returncode: int = 0):
    return subprocess.CompletedProcess([], returncode, stdout=stdout, stderr="")


def _write_wav(path: Path, seconds: float = 1.0, rate: int = 8000) -> None:
    """A real (silent) PCM WAV so ffprobe can read duration and channels."""
    import wave

    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(struct.pack(f"<{int(rate * seconds)}h", *([0] * int(rate * seconds))))


class RecorderDiscoveryTest(unittest.TestCase):
    """discover_recorder: signature search over removable drives."""

    def run_discovery(self, json_output: str):
        with patch.object(recorder.subprocess, "run",
                          return_value=_completed(json_output)) as run:
            device = recorder.discover_recorder()
        return device, run

    def test_no_removable_drives_is_none(self):
        device, _ = self.run_discovery("")
        self.assertIsNone(device)

    def test_recorder_is_found_by_signature(self):
        device, run = self.run_discovery(json.dumps(
            {"drive": "H", "label": "USB-DISK", "sample": "20251108234820.WAV"}))
        self.assertEqual(device.letter, "H")
        self.assertEqual(device.label, "USB-DISK")
        self.assertEqual(device.name, "digital voice recorder on H:")
        script = run.call_args[0][0][-1]
        self.assertIn("DriveType -eq 2", script)  # removable drives only
        self.assertIn(recorder.RECORD_DIR, script)

    def test_empty_card_readers_are_ignored(self):
        # A RECORD-less removable drive never reaches the JSON output; an
        # empty result means "not plugged in", not an error.
        device, _ = self.run_discovery("")
        self.assertIsNone(device)

    def test_several_matches_fail_hard(self):
        with self.assertRaisesRegex(RuntimeError, "several drives"):
            self.run_discovery(json.dumps([
                {"drive": "H", "label": "", "sample": "a.WAV"},
                {"drive": "I", "label": "", "sample": "b.WAV"},
            ]))

    def test_powershell_failure_fails_hard(self):
        with patch.object(recorder.subprocess, "run",
                          return_value=_completed("boom", returncode=1)):
            with self.assertRaisesRegex(RuntimeError, "PowerShell failed"):
                recorder.discover_recorder()


class RecorderListingTest(unittest.TestCase):
    def test_listing_parses_single_object(self):
        script_output = json.dumps(
            {"name": DEVICE_NAME, "length": 422400, "mtime": 1762642106.0})
        with patch.object(recorder.subprocess, "run",
                          return_value=_completed(script_output)):
            recordings = recorder.list_recordings(
                recorder.RecorderDevice("H", "USB-DISK", DEVICE_NAME))
        self.assertEqual(len(recordings), 1)
        self.assertEqual(recordings[0].name, DEVICE_NAME)
        self.assertEqual(recordings[0].size, 422400)
        self.assertEqual(recordings[0].windows_path, DEVICE_PATH)
        self.assertFalse(recordings[0].still_recording(now=1762642106.0 + 120))

    def test_non_wav_entries_are_dropped(self):
        script_output = json.dumps([
            {"name": "MUSIC.LIB", "length": 1, "mtime": 0},
            {"name": "note.txt", "length": 1, "mtime": 0},
            {"name": DEVICE_NAME, "length": 5, "mtime": 0},
        ])
        with patch.object(recorder.subprocess, "run",
                          return_value=_completed(script_output)):
            recordings = recorder.list_recordings(
                recorder.RecorderDevice("H", "", DEVICE_NAME))
        self.assertEqual([r.name for r in recordings], [DEVICE_NAME])


class StillRecordingTest(unittest.TestCase):
    """A file modified within the last minute may still be written."""

    def recording(self, mtime: float) -> recorder.DeviceRecording:
        return recorder.DeviceRecording(DEVICE_NAME, 1, mtime, DEVICE_PATH)

    def test_within_one_minute_is_still_recording(self):
        self.assertTrue(self.recording(dt.datetime.now(dt.timezone.utc)
                                       .timestamp() - 30).still_recording())

    def test_older_than_one_minute_is_complete(self):
        self.assertFalse(self.recording(dt.datetime.now(dt.timezone.utc)
                                        .timestamp() - 61).still_recording())

    def test_threshold_is_exactly_one_minute(self):
        self.assertEqual(recorder.STILL_RECORDING_SECONDS, 60.0)


class CopyRecordingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.dest = Path(self.temp.name) / "scratch"
        self.recording = recorder.DeviceRecording(
            DEVICE_NAME, 5, 0.0, DEVICE_PATH)
        # Map the \\wsl.localhost UNC path back to the plain directory so
        # the fake robocopy can write where copy_recording expects it.
        unc = patch.object(recorder, "_wsl_unc_path",
                           lambda directory: str(Path(directory).absolute()))
        self.unc_patch = unc
        unc.start()
        self.addCleanup(unc.stop)

    def fake_robocopy(self, returncode: int = 1, content: bytes = b"12345"):
        def run(args, **kwargs):
            if returncode <= 7:  # simulate a successful copy
                (Path(args[2]) / args[3]).write_bytes(content)
            return _completed("", returncode)
        return run

    def test_copy_uses_robocopy_with_single_file(self):
        with patch.object(recorder.subprocess, "run",
                          side_effect=self.fake_robocopy()) as run:
            copied = recorder.copy_recording(self.recording, self.dest)
        self.assertEqual(copied.read_bytes(), b"12345")
        args = run.call_args[0][0]
        self.assertEqual(args[0], recorder._ROBOCOPY)
        self.assertEqual(args[1], r"H:\RECORD")
        self.assertEqual(args[3], DEVICE_NAME)

    def test_scratch_destination_is_the_wsl_unc_path(self):
        self.unc_patch.stop()
        self.addCleanup(self.unc_patch.start)
        with patch.dict(os.environ, {"WSL_DISTRO_NAME": "Ubuntu"}):
            unc = recorder._wsl_unc_path(Path("/tmp/transcriber-recorder"))
        self.assertEqual(unc, r"\\wsl.localhost\Ubuntu\tmp\transcriber-recorder")
        with patch.dict(os.environ, {"WSL_DISTRO_NAME": ""}, clear=False):
            os.environ.pop("WSL_DISTRO_NAME", None)
            with self.assertRaisesRegex(RuntimeError, "WSL_DISTRO_NAME"):
                recorder._wsl_unc_path(Path("/tmp/x"))

    def test_size_mismatch_fails(self):
        with patch.object(recorder.subprocess, "run",
                          side_effect=self.fake_robocopy(content=b"1234")):
            with self.assertRaisesRegex(RuntimeError, "bytes"):
                recorder.copy_recording(self.recording, self.dest)

    def test_robocopy_error_fails(self):
        with patch.object(recorder.subprocess, "run",
                          side_effect=self.fake_robocopy(returncode=8)):
            with self.assertRaisesRegex(RuntimeError, "exit code 8"):
                recorder.copy_recording(self.recording, self.dest)

    def test_missing_copy_fails(self):
        with patch.object(recorder.subprocess, "run",
                          return_value=_completed("", returncode=0)):
            with self.assertRaisesRegex(RuntimeError, "was not copied"):
                recorder.copy_recording(self.recording, self.dest)


class RecorderConfigTest(unittest.TestCase):
    """YAML sources may declare a discover entry instead of a path."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def load(self, text: str):
        path = self.root / "config.yaml"
        path.write_text(text, encoding="utf-8")
        return config.load_config(path=path, environ={"HOME": str(self.root)})

    def test_discover_source_is_parsed(self):
        cfg = self.load("sources:\n"
                        "  - path: /tmp/opencode/folder\n"
                        "    trash_after_days: 7\n"
                        "  - discover: voice-recorder\n"
                        "    trash_after_days: 7\n")
        folder, device = cfg.sources
        self.assertEqual(str(folder.path), "/tmp/opencode/folder")
        self.assertIsNone(device.path)
        self.assertEqual(device.discover, "voice-recorder")
        self.assertEqual(device.trash_after_days, 7)

    def test_path_and_discover_are_exclusive(self):
        with self.assertRaises(config.ConfigError):
            self.load("sources:\n"
                      "  - path: /tmp/opencode/folder\n"
                      "    discover: voice-recorder\n")

    def test_one_of_path_or_discover_is_required(self):
        with self.assertRaises(config.ConfigError):
            self.load("sources:\n  - trash_after_days: 7\n")

    def test_unknown_discovery_kind_is_rejected(self):
        with self.assertRaises(config.ConfigError):
            self.load("sources:\n  - discover: dictaphone\n")

    def test_retention_false_disables_device_recycling(self):
        cfg = self.load("sources:\n  - discover: voice-recorder\n"
                        "    trash_after_days: false\n")
        self.assertIsNone(cfg.sources[0].trash_after_days)

    def test_legacy_source_override_drops_discover_sources(self):
        cfg = self.load("sources:\n  - discover: voice-recorder\n")
        effective = cfg.recording_sources(
            {"TRANSCRIBER_SOURCE": str(self.root / "elsewhere")})
        self.assertEqual([source.path for source in effective],
                         [self.root / "elsewhere"])


class RecorderTimestampTest(unittest.TestCase):
    """probe_metadata reads the recorder's YYYYMMDDHHMMSS file name stamp."""

    def probe(self, name: str, ffprobe_output: str, mtime: float = 0.0):
        temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / name
        path.write_bytes(b"synthetic")
        os.utime(path, (mtime, mtime))
        with patch.object(transcriber.subprocess, "run",
                          return_value=_completed(ffprobe_output)):
            return transcriber.probe_metadata(path, BERLIN)

    def test_file_name_stamp_is_the_recording_start(self):
        # Dummy measured on the real device: name 23:48:20, mtime 23:48:26,
        # duration 6.592 s -> start from the name, end = start + duration.
        meta = self.probe(DEVICE_NAME, json.dumps({
            "format": {"duration": "6.592", "tags": None}, "streams": [],
        }), mtime=dt.datetime(2025, 11, 8, 23, 48, 26,
                              tzinfo=BERLIN).timestamp())
        self.assertEqual(meta.started_at,
                         dt.datetime(2025, 11, 8, 23, 48, 20, tzinfo=BERLIN))
        self.assertEqual(meta.ended_at,
                         dt.datetime(2025, 11, 8, 23, 48, 26, 592000,
                                     tzinfo=BERLIN))

    def test_creation_tag_still_wins_over_the_file_name(self):
        meta = self.probe(DEVICE_NAME, json.dumps({
            "format": {"duration": "6.592",
                       "tags": {"creation_time": "2025-11-08T22:00:00Z"}},
            "streams": [],
        }))
        self.assertEqual(meta.started_at,
                         dt.datetime(2025, 11, 8, 23, 0, 0, tzinfo=BERLIN))

    def test_other_file_names_keep_the_mtime_fallback(self):
        mtime = dt.datetime(2025, 11, 8, 23, 48, 26, tzinfo=BERLIN).timestamp()
        meta = self.probe("Aufzeichnung (1).m4a", json.dumps({
            "format": {"duration": "6.592"}, "streams": [],
        }), mtime=mtime)
        self.assertEqual(meta.started_at,
                         dt.datetime(2025, 11, 8, 23, 48, 19, 408000,
                                     tzinfo=BERLIN))
        self.assertEqual(meta.ended_at,
                         dt.datetime(2025, 11, 8, 23, 48, 26, tzinfo=BERLIN))

    def test_invalid_stamp_falls_back_to_mtime(self):
        mtime = dt.datetime(2025, 11, 8, 23, 48, 26, tzinfo=BERLIN).timestamp()
        meta = self.probe("20251308234820.WAV", json.dumps({
            "format": {"duration": "6.592"}, "streams": [],
        }), mtime=mtime)
        self.assertEqual(meta.started_at,
                         dt.datetime(2025, 11, 8, 23, 48, 19, 408000,
                                     tzinfo=BERLIN))


class DeviceCleanupTest(unittest.TestCase):
    """Device recycling: cheap note checks first, one copy, native recycle."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode",
                                                prefix="recorder-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.notes = self.root / "vault" / "transcriptions"
        self.notes.mkdir(parents=True)
        self.scratch = self.root / "scratch"
        self.env = patch.dict(os.environ, {
            "TRANSCRIBER_STATUS_FILE": str(self.root / "status.json")})
        self.env.start()
        self.addCleanup(self.env.stop)

        # The "device" file: a real WAV that the mocked robocopy copies from.
        self.original = self.root / "device" / DEVICE_NAME
        self.original.parent.mkdir()
        _write_wav(self.original, seconds=1.0)
        old = END.timestamp()
        os.utime(self.original, (old, old))
        self.recording = recorder.DeviceRecording(
            DEVICE_NAME, self.original.stat().st_size, old, DEVICE_PATH)

        started = dt.datetime(2025, 11, 8, 23, 48, 20, tzinfo=ZoneInfo("UTC"))
        self.meta = transcriber.Meta(1.0, started,
                                     started + dt.timedelta(seconds=1))
        stem = transcriber.note_stem(started, 1.0, started)
        self.transcript = self.notes / (stem + ".md")
        self.transcript.write_text(transcriber.build_note(
            "Synthetic device recording", "Synthetic transcript content.",
            self.original, "digital voice recorder", started, self.meta.ended_at,
            "2026-11-13 12:00", transcriber.format_duration(1.0), "test",
            "kit/test", "en",
            recording_sha256=hashlib.sha256(self.original.read_bytes()).hexdigest(),
            recording_size_bytes=self.original.stat().st_size,
            recording_duration_seconds=1.0))
        self.summary = self.notes / "Summary from synthetic device meeting.md"
        self.summary.write_text(summarizer.build_summary_note(
            "# Synthetic meeting\n\nA valid summary.", self.transcript,
            "2025-11-08", ["en"], "kit/test"))

        self.copies = []

        def fake_copy(recording, dest_dir=None, **kwargs):
            dest_dir = Path(dest_dir or recorder.TEMP_DIR / "verify")
            dest_dir.mkdir(parents=True, exist_ok=True)
            copied = dest_dir / recording.name
            shutil.copy2(self.original, copied)
            self.copies.append(copied)
            return copied

        self.copy_patch = patch.object(cleanup.recorder_device, "copy_recording",
                                       side_effect=fake_copy)
        self.copy_patch.start()
        self.addCleanup(self.copy_patch.stop)

        self.deleted: list[tuple] = []
        self.delete_patch = patch.object(
            cleanup, "delete_windows_file",
            side_effect=lambda *args: self.deleted.append(args))
        self.delete_patch.start()
        self.addCleanup(self.delete_patch.stop)

    def index(self):
        return cleanup.index_notes(self.notes)

    def source(self, days=7):
        return config.RecordingSource(path=None, trash_after_days=days,
                                      discover="voice-recorder")

    def device(self):
        return recorder.RecorderDevice("H", "USB-DISK", DEVICE_NAME)

    def evaluate_recording(self, recording=None, days=7):
        transcripts, summaries = self.index()
        return cleanup.evaluate_device_recording(
            recording or self.recording, transcripts, summaries,
            ZoneInfo("UTC"), NOW - dt.timedelta(days=days), self.notes.parent,
            retention_days=days, source=Path(self.device().name))

    def clean(self, dry_run=False, days=7):
        # Never let the tests talk to a real recorder: the device, its
        # listing and the native recycle are all replaced.
        with patch.object(cleanup.recorder_device, "discover_recorder",
                          return_value=self.device()), \
             patch.object(cleanup.recorder_device, "list_recordings",
                          return_value=[self.recording]), \
             contextlib.redirect_stdout(io.StringIO()):
            return cleanup.clean_recordings(
                [self.source(days)], self.notes, ZoneInfo("UTC"),
                vault=self.notes.parent, now=NOW, dry_run=dry_run)

    def test_verified_recording_is_recycled_from_the_device(self):
        decision = self.evaluate_recording()
        self.assertEqual(decision.action, "eligible")
        self.assertEqual(decision.digest,
                         hashlib.sha256(self.original.read_bytes()).hexdigest())
        self.assertEqual(decision.name, DEVICE_NAME)
        self.assertTrue(decision.checks["copied_for_verification"])
        # exactly one copy was made for verification, and it is gone again
        self.assertEqual(len(self.copies), 1)
        self.assertFalse(any(copy.exists() for copy in self.copies))

        exit_code = self.clean()
        self.assertEqual(exit_code, 0)
        self.assertEqual(len(self.deleted), 1)
        target, digest, size, cutoff = self.deleted[0]
        self.assertEqual(target, DEVICE_PATH)
        self.assertEqual(digest, decision.digest)
        self.assertEqual(size, self.recording.size)
        self.assertTrue(self.original.exists())  # mocked delete: no real removal
        # the probe read the file name stamp: started 23:48:20, +1 s duration
        self.assertEqual(decision.transcript.path.stem,
                         transcriber.note_stem(self.meta.started_at, 1.0,
                                               self.meta.started_at))

    def test_dry_run_verifies_but_does_not_recycle(self):
        exit_code = self.clean(dry_run=True)
        self.assertEqual(exit_code, 0)
        self.assertEqual(self.deleted, [])
        self.assertFalse(any(copy.exists() for copy in self.copies))

    def test_young_recording_is_kept_without_reading_the_device(self):
        fresh = recorder.DeviceRecording(DEVICE_NAME, self.recording.size,
                                         NOW.timestamp() - 3600, DEVICE_PATH)
        decision = self.evaluate_recording(fresh)
        self.assertEqual(decision.code, "too_recent")
        self.assertEqual(self.copies, [])

    def test_recording_without_transcript_is_kept_without_copying(self):
        os.remove(self.transcript)
        decision = self.evaluate_recording()
        self.assertEqual(decision.code, "no_transcript")
        self.assertEqual(self.copies, [])
        self.assertEqual(self.deleted, [])

    def test_size_mismatch_is_a_cheap_veto(self):
        tiny = recorder.DeviceRecording(DEVICE_NAME, 3, END.timestamp(),
                                        DEVICE_PATH)
        decision = self.evaluate_recording(tiny)
        self.assertEqual(decision.code, "size_mismatch")
        self.assertEqual(self.copies, [])

    def test_missing_hash_is_a_cheap_veto(self):
        self.change_meta("recording_sha256", None)
        decision = self.evaluate_recording()
        self.assertEqual(decision.code, "missing_hash")
        self.assertEqual(self.copies, [])

    def test_no_summary_is_a_cheap_veto(self):
        os.remove(self.summary)
        decision = self.evaluate_recording()
        self.assertEqual(decision.code, "no_summary")
        self.assertEqual(self.copies, [])

    def test_hash_or_time_mismatch_after_the_copy_keeps_the_recording(self):
        # Same size, different content: the cheap checks pass, the copy is
        # made and hashed, and only then the mismatch is found.
        with patch.object(cleanup, "probe_metadata", return_value=transcriber.Meta(
                2.0, self.meta.started_at, self.meta.ended_at)):
            decision = self.evaluate_recording()
        self.assertEqual(decision.code, "times_mismatch")
        self.assertEqual(len(self.copies), 1)
        self.assertEqual(self.deleted, [])

    def change_meta(self, key, value):
        text = self.transcript.read_text()
        lines = [line for line in text.splitlines()
                 if not line.startswith(key + ":")]
        if value is not None:
            lines.insert(1, f"{key}: {value}")
        self.transcript.write_text("\n".join(lines) + "\n")

    def test_retention_disabled_never_evaluates_or_copies(self):
        exit_code = self.clean(days=None)
        self.assertEqual(exit_code, 0)
        self.assertEqual(self.deleted, [])
        self.assertEqual(self.copies, [])

    def test_full_run_skips_device_when_not_plugged_in(self):
        with patch.object(cleanup.recorder_device, "discover_recorder",
                          return_value=None), \
             contextlib.redirect_stdout(io.StringIO()):
            exit_code = cleanup.clean_recordings(
                [self.source()], self.notes, ZoneInfo("UTC"),
                vault=self.notes.parent, now=NOW, dry_run=False)
        self.assertEqual(exit_code, 0)
        self.assertEqual(self.deleted, [])


class WindowsTrashBridgeTest(unittest.TestCase):
    def test_windows_path_is_required_for_device_delete(self):
        with self.assertRaisesRegex(RuntimeError, "Windows drive path"):
            windows_trash.delete_windows_file(
                "/mnt/h/RECORD/x.WAV", "a" * 64, 1, NOW)
        with self.assertRaisesRegex(RuntimeError, "Windows drive path"):
            windows_trash.delete_windows_file(
                "RECORD/x.WAV", "a" * 64, 1, NOW)

    def test_recycle_recording_still_converts_wsl_paths(self):
        with patch.object(windows_trash, "windows_path",
                          side_effect=RuntimeError("Not a local Windows drive path")):
            with self.assertRaisesRegex(RuntimeError, "Windows drive path"):
                windows_trash.recycle_recording(
                    Path("/tmp/opencode/x.wav"), "a" * 64, 1, NOW)

    def test_recycle_script_offers_the_recycle_bin_on_removable_drives(self):
        # Regression: without FOF_ALLOWUNDO an aborted recycle on a
        # removable drive silently and permanently deletes the file; the
        # flag makes the shell abort cleanly instead (verified live).
        script = Path(windows_trash.__file__).with_name("recycle_windows.ps1")
        flags = script.read_text(encoding="utf-8")
        self.assertIn("SetOperationFlags", flags)
        self.assertIn("0x40);", flags)  # FOF_ALLOWUNDO


if __name__ == "__main__":
    unittest.main()
