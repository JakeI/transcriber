"""Tests for the monitoring status file, --status display and monitor.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import monitor
import status

PROJECT = Path(__file__).resolve().parents[1]


class StatusFileTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="status-test-",
                                                dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "status.json"

    def test_update_merges_and_is_atomic(self) -> None:
        first = status.update({"run": {"state": "running", "pid": 1}},
                              path=self.path)
        self.assertEqual(first["run"]["pid"], 1)
        second = status.update({"run": {"state": "finished"},
                                "transcribe": {"state": "done"}},
                               path=self.path)
        # Deep merge: earlier keys survive.
        self.assertEqual(second["run"]["pid"], 1)
        self.assertEqual(second["run"]["state"], "finished")
        self.assertEqual(second["transcribe"]["state"], "done")
        self.assertIn("updated", second)
        # No temporary files left behind.
        self.assertEqual(sorted(p.name for p in self.path.parent.iterdir()
                                if p.name != "status.json" and
                                not p.name.endswith(".lock")),
                         [])
        self.assertEqual(status.read(self.path), second)

    def test_read_handles_missing_and_corrupt_files(self) -> None:
        self.assertEqual(status.read(self.path), {})
        self.path.write_text("{not json", encoding="utf-8")
        self.assertEqual(status.read(self.path), {})

    def test_helpers_write_expected_shape(self) -> None:
        status.run_started("all", total={"transcribe": 3}, path=self.path)
        status.step_progress("transcribe", current="a.m4a", done=1, total=3,
                             path=self.path)
        current = status.read(self.path)
        self.assertEqual(current["run"]["state"], "running")
        self.assertEqual(current["transcribe"]["current"], "a.m4a")
        self.assertEqual(current["transcribe"]["done"], 1)
        self.assertEqual(current["transcribe"]["total"], 3)
        status.run_finished(0, path=self.path)
        final = status.read(self.path)
        self.assertEqual(final["run"]["state"], "finished")
        self.assertEqual(final["run"]["exit"], 0)
        # Step states survive the run level update.
        self.assertEqual(final["transcribe"]["current"], "a.m4a")

    def test_step_finished_failure(self) -> None:
        status.run_started("all", path=self.path)
        status.step_finished("summarize", ok=False, extra={"error": "boom"},
                             path=self.path)
        self.assertEqual(status.read(self.path)["summarize"]["state"], "failed")

    def test_default_path_uses_requested_filename(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(status.status_file(), Path("/tmp/transcrber-status.json"))

    def test_new_run_clears_old_failures_and_metrics_but_keeps_timing(self) -> None:
        status.update({"transcribe": {"errors": [{"error": "old failure"}]},
                       "resources": {"history": [1]},
                       "timing": {"transcribe:local:tiny": {"samples": 1}}},
                      self.path)
        status.run_started("all", path=self.path)
        data = status.read(self.path)
        self.assertNotIn("errors", data["transcribe"])
        self.assertNotIn("resources", data)
        self.assertEqual(data["timing"]["transcribe:local:tiny"]["samples"], 1)

    def test_weighted_progress_uses_audio_not_just_file_count(self) -> None:
        with patch.dict(os.environ, {"TRANSCRIBER_STATUS_FILE": str(self.path)}):
            status.run_started("transcribe")
            status.step_started("transcribe", {"total": 2, "total_weight": 100})
            status.item_started("transcribe", "short.mp3", weight=10)
            status.item_finished("transcribe", ok=True, written=1)
            status.item_started("transcribe", "long.mp3", weight=90)
            status.item_progress("transcribe", "recognizing speech", progress=.5, phase_progress=.5)
            info = status.read()["transcribe"]
            self.assertEqual(info["progress_percent"], 55)
            self.assertEqual(info["completed"], 1)
            self.assertEqual(info["written"], 1)

    def test_failures_advance_queue_but_do_not_learn_successful_timings(self) -> None:
        with patch.dict(os.environ, {"TRANSCRIBER_STATUS_FILE": str(self.path)}):
            status.run_started("summarize")
            status.step_started("summarize", {"total": 1, "total_weight": 20})
            status.item_started("summarize", "x.md", weight=20, timing_key="summarize:test")
            status.add_step_error("summarize", "x.md", "Authorization: Bearer PRIVATE_VALUE")
            status.item_finished("summarize", ok=False)
            status.step_finished("summarize", ok=False)
            data = status.read()
            self.assertEqual(data["summarize"]["progress_percent"], 100)
            self.assertEqual(data["summarize"]["failed"], 1)
            self.assertNotIn("summarize:test", data["timing"])
            self.assertNotIn("PRIVATE_VALUE", self.path.read_text())

    def test_split_summary_counts_inputs_separately_from_written_notes(self) -> None:
        with patch.dict(os.environ, {"TRANSCRIBER_STATUS_FILE": str(self.path)}):
            status.step_started("summarize", {"total": 1})
            status.item_started("summarize", "x.md")
            status.item_finished("summarize", ok=True, written=3)
            info = status.read()["summarize"]
            self.assertEqual(info["done"], 1)
            self.assertEqual(info["completed"], 1)
            self.assertEqual(info["written"], 3)

    def test_eta_is_unknown_without_evidence_and_learns_from_history(self) -> None:
        data = {"run": {"steps": ["transcribe"]}, "transcribe": {
            "state": "running", "total": 1, "item": {
                "name": "x.mp3", "started_at": 100, "phase_started_at": 100,
                "progress": .02, "phase_progress": None, "weight": 1,
            }}}
        first = status.snapshot(data, now=110)
        self.assertIsNone(first["transcribe"]["item"]["eta_seconds"])
        data["transcribe"]["item"]["expected_seconds"] = 100
        second = status.snapshot(data, now=150)
        self.assertEqual(second["transcribe"]["item"]["progress_percent"], 50)
        self.assertEqual(second["transcribe"]["eta_seconds"], 50)
        self.assertIn("estimate", second["transcribe"]["item"]["estimate_basis"])

    def test_history_is_bounded_and_peaks_survive_drops(self) -> None:
        for rss in (1000, 100):
            status.refresh({"process": {"rss_bytes": rss, "cpu_percent": 200}}, self.path)
        resources = status.read(self.path)["resources"]
        self.assertEqual(resources["peak_rss_bytes"], 1000)
        self.assertEqual(resources["process"]["rss_bytes"], 100)
        self.assertEqual(len(resources["history"]), 2)


class ShowStatusTest(unittest.TestCase):
    def test_human_and_json_output(self) -> None:
        import contextlib
        import io

        import run

        with tempfile.TemporaryDirectory(prefix="status-test-",
                                         dir="/tmp/opencode") as temp:
            path = Path(temp) / "status.json"
            status.run_started("all", total={"transcribe": 2}, path=path)
            status.step_progress("transcribe", current="a.m4a", done=1,
                                 total=2, path=path)
            buffer = io.StringIO()
            with patch.dict(os.environ,
                            {"TRANSCRIBER_STATUS_FILE": str(path)}), \
                 contextlib.redirect_stdout(buffer):
                self.assertEqual(run.show_status(), 0)
            human = buffer.getvalue()
            self.assertIn("transcribe: running (1/2 done, current: a.m4a)",
                          human)
            self.assertIn("run: running (step: all", human)
            # Raw JSON output goes to stdout as parseable JSON.
            buffer = io.StringIO()
            with patch.dict(os.environ,
                            {"TRANSCRIBER_STATUS_FILE": str(path)}), \
                 contextlib.redirect_stdout(buffer):
                run.show_status(raw=True)
            self.assertEqual(json.loads(buffer.getvalue())["transcribe"]["current"], "a.m4a")


class RunCliStatusTest(unittest.TestCase):
    def test_status_flag_prints_and_exits(self) -> None:
        with tempfile.TemporaryDirectory(prefix="status-test-",
                                         dir="/tmp/opencode") as temp:
            path = Path(temp) / "status.json"
            status.update({"run": {"state": "finished", "exit": 0}}, path=path)
            env = {"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"],
                   "TRANSCRIBER_STATUS_FILE": str(path)}
            result = subprocess.run(
                [sys.executable, str(PROJECT / "run.py"), "--status"],
                cwd=temp, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("run: finished", result.stdout)
            json_result = subprocess.run(
                [sys.executable, str(PROJECT / "run.py"), "--status",
                 "--status-json"],
                cwd=temp, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(json.loads(json_result.stdout)["run"]["exit"], 0)


class MonitorServerTest(unittest.TestCase):
    def test_dashboard_has_bars_resource_history_and_escaped_errors(self) -> None:
        data = {"run": {"state": "running", "steps": ["transcribe"]},
                "transcribe": {"state": "running", "current": "<file>.mp3",
                               "done": 1, "total": 2,
                               "errors": [{"item": "x.mp3", "error": "<script>oops</script>"}]},
                "resources": {"process": {"cpu_percent": 150, "rss_bytes": 12345},
                              "history": [{"cpu_percent": 100, "rss_bytes": 1000},
                                          {"cpu_percent": 150, "rss_bytes": 2000}]}}
        text = monitor.render_html(data, "status.json")
        self.assertIn("<progress", text)
        self.assertIn("<svg", text)
        self.assertIn("Pipeline CPU", text)
        self.assertIn("150.0%", text)
        self.assertIn("&lt;script&gt;oops", text)
        self.assertNotIn("<script>oops", text)
        self.assertIn("&lt;file&gt;.mp3", text)
        self.assertIn("setInterval(refresh, 2000)", text)

    def test_serves_html_and_json(self) -> None:
        with tempfile.TemporaryDirectory(prefix="status-test-",
                                         dir="/tmp/opencode") as temp:
            path = Path(temp) / "status.json"
            status.run_started("all", total={"transcribe": 1}, path=path)
            status.step_progress("transcribe", current="a.m4a", done=0,
                                 total=1, path=path)
            with patch.dict(os.environ,
                            {"TRANSCRIBER_STATUS_FILE": str(path)}):
                server = monitor.HTTPServer(("127.0.0.1", 0), monitor.Handler)
                monitor.Handler.status_path = str(path)
                thread = threading.Thread(target=server.serve_forever,
                                          daemon=True)
                thread.start()
                try:
                    port = server.server_address[1]
                    with urllib.request.urlopen(
                            f"http://127.0.0.1:{port}/", timeout=5) as page:
                        html_text = page.read().decode("utf-8")
                    self.assertIn("Transcriber status", html_text)
                    self.assertIn("a.m4a", html_text)
                    self.assertNotIn("{rows}", html_text)
                    with urllib.request.urlopen(
                            f"http://127.0.0.1:{port}/status.json",
                            timeout=5) as raw:
                        data = json.loads(raw.read().decode("utf-8"))
                    self.assertEqual(data["transcribe"]["current"], "a.m4a")
                    with self.assertRaises(urllib.error.HTTPError):
                        urllib.request.urlopen(
                            f"http://127.0.0.1:{port}/nope", timeout=5).read()
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
