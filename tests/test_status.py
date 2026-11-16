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
        current = status.read(self.path)
        self.assertEqual(current["run"]["parallel"], [])
        self.assertEqual(current["run"]["child_pids"], {})
        self.assertIsNone(current["run"]["nice"])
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
        self.assertIsNone(final["transcribe"]["current"])
        self.assertEqual(final["transcribe"]["state"], "done")
        self.assertEqual(final["run"]["progress_percent"], 100)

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

    def test_success_finalizes_stale_steps_and_freezes_elapsed(self) -> None:
        with patch.dict(os.environ, {"TRANSCRIBER_STATUS_FILE": str(self.path)}):
            status.run_started("all")
            status.step_started("transcribe", {"total": 2})
            status.item_started("transcribe", "synthetic.mp3")
            status.item_progress("transcribe", "recognizing speech", progress=.4)
            status.run_finished(0)
            data = status.read()
            self.assertEqual(data["run"]["reason"], "Completed successfully")
            self.assertIsNotNone(data["run"]["finished_at"])
            self.assertEqual(data["run"]["eta_seconds"], 0)
            self.assertEqual(data["run"]["progress_percent"], 100)
            for step in ("transcribe", "summarize"):
                self.assertEqual(data[step]["state"], "done")
                self.assertEqual(data[step]["progress_percent"], 100)
                self.assertIsNone(data[step]["item"])
            later = status.snapshot(data, now=data["run"]["finished_at"] + 1000)
            self.assertEqual(later["run"]["elapsed_seconds"], data["run"]["elapsed_seconds"])
            self.assertEqual(later["transcribe"]["elapsed_seconds"],
                             data["transcribe"]["elapsed_seconds"])

    def test_failure_records_reason_and_skips_unstarted_steps(self) -> None:
        with patch.dict(os.environ, {"TRANSCRIBER_STATUS_FILE": str(self.path)}):
            status.run_started("all")
            status.step_started("transcribe", {"total": 1})
            status.item_started("transcribe", "synthetic.mp3")
            status.item_progress("transcribe", "recognizing speech", progress=.4)
            status.run_finished(1, reason="Synthetic decoder crashed")
            data = status.read()
            self.assertEqual(data["run"]["reason"], "Synthetic decoder crashed")
            self.assertEqual(data["run"]["state"], "failed")
            self.assertEqual(data["transcribe"]["progress_percent"], 40)
            self.assertEqual(data["transcribe"]["last_item"]["name"], "synthetic.mp3")
            self.assertEqual(data["summarize"]["state"], "skipped")
            self.assertEqual(data["run"]["eta_seconds"], 0)

    def test_interruption_is_distinct_from_success(self) -> None:
        for code, name in ((130, "SIGINT"), (143, "SIGTERM")):
            with self.subTest(signal=name):
                status.run_started("summarize", path=self.path)
                status.step_started("summarize", path=self.path)
                status.run_finished(code, path=self.path)
                data = status.read(self.path)
                self.assertEqual(data["run"]["state"], "interrupted")
                self.assertEqual(data["summarize"]["state"], "interrupted")
                self.assertIn(name, data["run"]["reason"])

    def test_set_parallel_publishes_children_and_keeps_last_step(self) -> None:
        status.run_started("all", path=self.path)
        status.set_parallel(["cleanup", "transcribe"],
                            {"transcribe": 11, "cleanup": 22}, path=self.path)
        data = status.read(self.path)
        # Pipeline order, not alphabetical or insertion order.
        self.assertEqual(data["run"]["parallel"], ["transcribe", "cleanup"])
        self.assertEqual(data["run"]["child_pids"],
                         {"transcribe": 11, "cleanup": 22})
        self.assertEqual(data["run"]["child_pid"], 11)
        self.assertEqual(data["run"]["step"], "transcribe, cleanup")
        status.step_finished("transcribe", ok=True, path=self.path)
        status.set_parallel([], {}, path=self.path)
        data = status.read(self.path)
        self.assertEqual(data["run"]["parallel"], [])
        self.assertEqual(data["run"]["child_pids"], {})
        self.assertIsNone(data["run"]["child_pid"])
        self.assertEqual(data["run"]["step"], "transcribe")

    def test_run_finished_clears_parallel_children(self) -> None:
        status.run_started("all", path=self.path)
        status.set_parallel(["summarize"], {"summarize": 5}, path=self.path)
        status.run_finished(0, path=self.path)
        data = status.read(self.path)
        self.assertEqual(data["run"]["parallel"], [])
        self.assertEqual(data["run"]["child_pids"], {})
        self.assertIsNone(data["run"]["child_pid"])
        self.assertEqual(data["run"]["last_child_pids"], {"summarize": 5})
        self.assertEqual(data["run"]["last_child_pid"], 5)

    def test_inflight_recycle_is_marked_unconfirmed_when_run_dies(self) -> None:
        def inject(data):
            data.setdefault("cleanup", {})["decisions"] = [
                {"file": "old.mp3", "action": "recycling", "reason": "moving to Recycle Bin"},
                {"file": "new.mp3", "action": "kept", "reason": "too recent"}]
            return data

        with patch.dict(os.environ, {"TRANSCRIBER_STATUS_FILE": str(self.path)}):
            for exit_code, state in ((1, "failed"), (143, "interrupted"), (0, "finished")):
                with self.subTest(exit_code=exit_code):
                    status.run_started("all")
                    status.modify(inject)
                    status.run_finished(exit_code)
                    data = status.read()
                    self.assertEqual(data["run"]["state"], state)
                    in_flight, kept = data["cleanup"]["decisions"]
                    if exit_code:
                        self.assertEqual(in_flight["action"], "unconfirmed")
                        self.assertEqual(in_flight["reason_code"], "outcome_unconfirmed")
                        self.assertIn("Recycle Bin", in_flight["reason"])
                        self.assertEqual(kept["action"], "kept")
                    else:
                        self.assertEqual(in_flight["action"], "recycling")
                        self.assertEqual(kept["action"], "kept")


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

    def test_parallel_children_are_reported(self) -> None:
        import contextlib
        import io

        import run

        with tempfile.TemporaryDirectory(prefix="status-test-",
                                         dir="/tmp/opencode") as temp:
            path = Path(temp) / "status.json"
            status.run_started("all", path=path)
            status.set_parallel(["transcribe", "cleanup"],
                                {"transcribe": 111, "cleanup": 222}, path=path)
            buffer = io.StringIO()
            with patch.dict(os.environ,
                            {"TRANSCRIBER_STATUS_FILE": str(path)}), \
                 contextlib.redirect_stdout(buffer):
                self.assertEqual(run.show_status(), 0)
            human = buffer.getvalue()
            self.assertIn("running in parallel: transcribe + cleanup", human)
            self.assertIn("transcribe child pid: 111", human)
            self.assertIn("cleanup child pid: 222", human)


class RunCliStatusTest(unittest.TestCase):
    def test_status_flag_prints_and_exits(self) -> None:
        with tempfile.TemporaryDirectory(prefix="status-test-",
                                         dir="/tmp/opencode") as temp:
            path = Path(temp) / "status.json"
            status.update({"run": {"state": "finished", "exit": 0}}, path=path)
            env = {"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"],
                   "XDG_CONFIG_HOME": str(Path(temp) / "config"),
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
        self.assertIn("new EventSource('/events')", text)
        self.assertIn("detailsState", text)
        self.assertIn('id="run-details"', text)

    def test_pending_steps_show_a_static_bar_not_an_animation(self) -> None:
        data = {"run": {"state": "running", "steps": ["transcribe", "summarize", "cleanup"]},
                "transcribe": {"state": "running", "current": "x.mp4",
                               "progress_percent": None},
                "summarize": {"state": "pending", "current": None},
                "cleanup": {"state": "pending", "current": None}}
        text = monitor.render_html(data, "status.json")
        # A step that is doing something with an unknown percentage (e.g. the
        # KIT API) may animate...
        self.assertIn('<progress max="100" aria-label="transcribe queue progress">',
                      text)
        # ...but a queued step must render an empty, static bar instead.
        self.assertIn('value="0.0" aria-label="summarize queue progress"', text)
        self.assertIn('value="0.0" aria-label="cleanup queue progress"', text)
        self.assertIn("Waiting to start", text)

    def test_parallel_jobs_and_priority_are_visible(self) -> None:
        data = {"run": {"state": "running", "steps": ["transcribe", "summarize", "cleanup"],
                        "parallel": ["transcribe", "cleanup"],
                        "child_pids": {"transcribe": 111, "cleanup": 222},
                        "nice": 10},
                "transcribe": {"state": "running", "current": "x.mp4"},
                "cleanup": {"state": "running"},
                "summarize": {"state": "pending", "current": None}}
        text = monitor.render_html(data, "status.json")
        self.assertIn("Running in parallel: <strong>transcribe + cleanup</strong>", text)
        self.assertEqual(text.count('class="badge running">in parallel</span>'), 2)
        self.assertIn("transcribe 111, cleanup 222", text)
        self.assertIn("Priority (nice)", text)

    def test_final_result_and_summary_model_are_visible(self) -> None:
        data = {"run": {"state": "finished", "exit": 0,
                        "finished": "2026-11-13 15:00:00",
                        "reason": "Completed successfully",
                        "steps": ["summarize"], "summary_model": "kit/fixture-model"},
                "summarize": {"state": "done", "total": 1, "done": 1}}
        text = monitor.render_html(data, "status.json", stop_when_finished=True)
        self.assertIn('data-final="true"', text)
        self.assertIn("Completed successfully", text)
        self.assertIn("Finished 2026-11-13 15:00:00", text)
        self.assertIn('value="100.0" aria-label="Overall progress"', text)
        self.assertIn('<p class="summary-model">Summary model: <code>kit/fixture-model</code>', text)

    def test_live_stream_receives_terminal_result_before_shutdown(self) -> None:
        import run
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temp:
            path = Path(temp) / "status.json"
            with patch.dict(os.environ, {"TRANSCRIBER_STATUS_FILE": str(path)}):
                status.run_started("all")
                server = run.start_monitor(0)
                try:
                    with urllib.request.urlopen(
                            f"http://127.0.0.1:{server[2]}/events", timeout=5) as stream:
                        def receive():
                            while line := stream.readline():
                                if line.startswith(b"data: "):
                                    return json.loads(line[6:])
                            self.fail("event stream ended without an update")
                        self.assertFalse(receive()["final"])
                        status.run_finished(0)
                        # stop_monitor waits for the terminal event to be sent,
                        # rather than closing between periodic refreshes.
                        run.stop_monitor(server)
                        server = None
                        event = receive()
                        self.assertTrue(event["final"])
                        self.assertIn("Completed successfully", event["html"])
                        self.assertIn('value="100.0" aria-label="Overall progress"', event["html"])
                finally:
                    if server:
                        run.stop_monitor(server)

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
