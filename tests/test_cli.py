"""CLI regression tests. All notes/models are fixtures outside the real vault."""

from __future__ import annotations

import contextlib
import io
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import summarizer

PROJECT = Path(__file__).resolve().parents[1]

FAKE_OPENCODE = '''
import json
import os
import sys
import time
from pathlib import Path
if "--version" in sys.argv:
    print("opencode-test 1.0")
    sys.exit(0)
if sys.argv[1:4] == ["api", "post", "/api/session"]:
    if os.environ.get("FAKE_MODE") == "setup_failure":
        print('Error: Agent not found: "transcriber-summary"', file=sys.stderr)
        sys.exit(1)
    data = json.loads(sys.argv[sys.argv.index("--data") + 1])
    assert data["agent"] == "transcriber-summary"
    assert Path(data["location"]["directory"], ".opencode/agents/transcriber-summary.md").is_file()
    print(json.dumps({"data": {"id": "ses_fixture_summary"}}))
    sys.exit(0)
prompt = sys.stdin.read()
if any("<<<TRANSCRIPT" in arg for arg in sys.argv):
    print("prompt must be sent on stdin", file=sys.stderr)
    sys.exit(9)
Path(os.environ["FAKE_CALLED"]).write_text(str(len(prompt)))
time.sleep(float(os.environ.get("FAKE_DELAY", "0")))
mode = os.environ.get("FAKE_MODE", "success")
if mode == "failure" or "FAIL_THIS_REQUEST" in prompt:
    print("provider rejected request; Authorization: Bearer PRIVATE_CREDENTIAL", file=sys.stderr)
    sys.exit(7)
if mode == "stdout_error":
    print("> build · fake-model", file=sys.stderr)
    print("Error: model unavailable")
    sys.exit(0)
if mode == "empty":
    sys.exit(0)
if mode == "timeout":
    print("connected, waiting for model", file=sys.stderr, flush=True)
    time.sleep(30)
print("\\x1b[0m\\n> build · fake-model\\n# Fixture summary\\n\\nA short note.\\n\\nLANGUAGE: en")
'''


class CLITest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="transcriber-test-", dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.vault = self.root / "vault"
        self.notes = self.vault / "transcriptions"
        self.notes.mkdir(parents=True)
        self.source = self.root / "recordings"
        self.source.mkdir()
        self.called = self.root / "model-called"
        self.fake = self.root / "opencode"
        self.fake.write_text(f"#!{sys.executable}\n" + FAKE_OPENCODE, encoding="utf-8")
        self.fake.chmod(0o700)
        self.env = os.environ.copy()
        self.env.update(
            XDG_CONFIG_HOME=str(self.root / "config"),
            TRANSCRIBER_SOURCE=str(self.source), TRANSCRIPTS_DIR=str(self.notes),
            VAULT_DIR=str(self.vault), TRANSCRIBER_MODEL="tiny",
            TRANSCRIBER_TZ="Europe/Berlin", TRANSCRIBER_LANGUAGE="",
            SUMMARY_MODEL="kit/fake", SUMMARY_TIMEOUT="10",
            OPENCODE_WORKDIR=str(self.root / "workdir"), OPENCODE_BIN=str(self.fake),
            TRANSCRIBER_STATUS_FILE=str(self.root / "status.json"),
            TRANSCRIBER_MONITOR_PORT="18765",
            FAKE_CALLED=str(self.called), FAKE_MODE="success",
        )
        self.env.pop("TRANSCRIBER_CONFIG", None)

    def transcript(self, suffix: str = "00.00.21", body: str = "Private fixture content") -> Path:
        path = self.notes / f"Transcript from 2026-10-26 17.50 + {suffix}.md"
        path.write_text('---\nsource: "fixture.mp3"\nrecorded: 2026-10-26 17:50\n'
                        'language: en\n---\n\n# Recording\n\n' + body, encoding="utf-8")
        return path

    def summary_path(self, transcript: Path) -> Path:
        return transcript.with_name(transcript.name.replace("Transcript from ", "Summary from ", 1))

    def run_cli(self, *args: str, launcher: bool = False,
                monitor: bool = False, cleanup: bool = False) -> subprocess.CompletedProcess:
        command = ([str(PROJECT / "run.sh")] if launcher
                   else [sys.executable, str(PROJECT / "run.py")])
        # Tests assert exact output; the monitor website line is opt-in.
        if not monitor and "--status" not in args:
            args = ("--no-monitor", *args)
        if not cleanup:
            args = ("--no-cleanup", *args)
        return subprocess.run(command + list(args), cwd=self.root, env=self.env,
                              capture_output=True, text=True, timeout=30)

    def start_orchestrated_run(self, *args: str):
        """Run run.main in a thread with per-step controllable fake children.

        Every child only exits when its release event is set, so the test
        can inspect the status file between scheduling events. Returns
        (thread, result, releases, spawned).
        """
        import json
        import run

        releases: dict[str, threading.Event] = {}
        spawned: list[tuple[list, dict]] = []
        pids = iter(range(4242, 4342))

        class FakeChild:
            stdout = io.StringIO("")

            def __init__(self, event: threading.Event):
                self.release = event
                self.pid = next(pids)
                self.returncode = None

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                self.release.wait()
                self.returncode = 0
                return 0

        def fake_popen(args, *positional, **keyword):
            for name in ("transcriber.py", "summarizer.py", "cleanup.py"):
                if any(str(part).endswith(name) for part in args):
                    spawned.append((list(args), keyword))
                    return FakeChild(releases.setdefault(name, threading.Event()))
            if any("powershell" in str(part).lower() for part in args):
                # Telemetry's WSL host-memory probe: not a pipeline step.
                return real_popen(args, *positional, **keyword)
            raise AssertionError(f"unexpected spawn: {args}")

        result: dict = {}

        def target():
            with patch.dict(os.environ, self.env), \
                 patch.object(run.subprocess, "Popen", side_effect=fake_popen), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                result["code"] = run.main(list(args))

        thread = threading.Thread(target=target, name="orchestrated-run",
                                  daemon=True)
        thread.start()
        return thread, result, releases, spawned

    def wait_until(self, predicate, timeout: float = 10.0,
                   message: str = "condition not met") -> dict:
        """Poll the fixture status file until predicate(data) holds."""
        import json
        deadline = time.monotonic() + timeout
        last: dict = {}
        while time.monotonic() < deadline:
            try:
                last = json.loads(
                    (self.root / "status.json").read_text(encoding="utf-8"))
            except (FileNotFoundError, ValueError):
                last = {}
            if predicate(last):
                return last
            time.sleep(0.02)
        self.fail(f"{message}; last status: {last}")

    def shutdown_orchestrated(self, thread, releases) -> None:
        """Release every child (including late spawns) and stop the run.

        A summarize child may be spawned while the failure cleanup is
        already running, so a single release pass is not enough — the
        thread must exit for its Popen patch context to close.
        """
        for _ in range(5):
            for event in releases.values():
                event.set()
            thread.join(timeout=5)
            if not thread.is_alive():
                return
        self.fail("orchestrated run hung after cleanup")

    def release_all_and_join(self, thread, result: dict, releases) -> dict:
        import json
        # A released child may trigger one more spawn (summarize starts
        # after transcribe exits), whose release event only exists later.
        for _ in range(5):
            for event in releases.values():
                event.set()
            thread.join(timeout=5)
            if not thread.is_alive():
                break
        else:
            self.fail("orchestrated run hung")
        self.assertEqual(result.get("code"), 0, result)
        return json.loads((self.root / "status.json").read_text(encoding="utf-8"))

    def test_help(self) -> None:
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0)
        for option in ("--verbose", "--step", "--log-file", "--timeout", "--dry-run",
                       "--no-monitor", "--nice"):
            self.assertIn(option, result.stdout)
        self.assertFalse(self.called.exists())

    def test_monitor_starts_by_default_and_serves(self) -> None:
        import json

        self.transcript()
        result = self.run_cli("--step", "transcribe", monitor=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.splitlines()[0], "http://localhost:18765")
        self.assertIn("transcripts: 0", result.stdout)
        # The run state (including the monitor round trip) is recorded in
        # the status file next to the fixture; page rendering is covered in
        # test_status.
        data = json.loads((self.root / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(data["run"]["state"], "finished")
        self.assertEqual(data["run"]["exit"], 0)

    def test_quiet_counts_and_successful_summary(self) -> None:
        transcript = self.transcript()
        original = transcript.read_bytes()
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout, "transcripts: 0\nsummaries: 1\n")
        self.assertEqual(result.stderr, "")
        self.assertEqual(transcript.read_bytes(), original)
        summary = self.summary_path(transcript).read_text(encoding="utf-8")
        self.assertIn("type: recording/summary", summary)
        self.assertIn(f'prev: "[[{transcript.stem}]]"', summary)
        self.assertIn("languages: [en]", summary)

    def test_cleanup_runs_by_default_and_is_in_final_status(self) -> None:
        import json
        self.transcript()
        result = self.run_cli(cleanup=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # Cleanup runs in parallel now, so "recycled" may print before the
        # other step counts; only the machine-readable lines matter.
        self.assertEqual(sorted(result.stdout.splitlines()),
                         ["recycled: 0", "summaries: 1", "transcripts: 0"])
        data = json.loads((self.root / "status.json").read_text())
        self.assertEqual(data["run"]["steps"], ["transcribe", "summarize", "cleanup"])
        self.assertEqual(data["cleanup"]["state"], "done")
        self.assertEqual(data["cleanup"]["recycled"], 0)
        self.assertEqual(data["run"]["progress_percent"], 100)

    def test_cleanup_still_checks_safe_candidates_after_summary_failure(self) -> None:
        import json
        self.transcript()
        self.env["FAKE_MODE"] = "failure"
        result = self.run_cli(cleanup=True)
        self.assertEqual(result.returncode, 1)
        data = json.loads((self.root / "status.json").read_text())
        self.assertEqual(data["summarize"]["state"], "failed")
        self.assertEqual(data["cleanup"]["state"], "done")
        self.assertEqual(data["run"]["state"], "failed")

    def test_cleanup_only_dry_run_does_not_create_vault_helpers(self) -> None:
        self.transcript()
        before = set(self.vault.rglob("*"))
        result = self.run_cli("--step", "cleanup", "--dry-run", cleanup=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout, "recycled: 0 (dry run)\n")
        self.assertEqual(set(self.vault.rglob("*")), before)
        self.assertFalse(self.called.exists())

    def test_transcribe_and_cleanup_run_in_parallel(self) -> None:
        import json
        thread, result, releases, spawned = self.start_orchestrated_run("--no-monitor")
        try:
            data = self.wait_until(
                lambda d: set((d.get("run") or {}).get("parallel") or [])
                == {"transcribe", "cleanup"},
                message="transcribe and cleanup never ran in parallel")
            self.assertEqual(set(data["run"]["child_pids"]),
                             {"transcribe", "cleanup"})
            self.assertEqual(data["run"]["nice"], 10)  # default niceness
            self.assertTrue(all(kwargs.get("preexec_fn") is None
                                for _args, kwargs in spawned))
            for args, _kwargs in spawned:
                if any(str(part).endswith("cleanup.py") for part in args):
                    self.assertTrue(args[0].endswith("/ionice"), args[:2])
                    self.assertEqual(args[1:2], ["-c3"])
                    nice_index = 2  # nice sits inside the ionice wrapper
                else:
                    nice_index = 0
                self.assertTrue(args[nice_index].endswith("/nice"), args[:4])
                self.assertEqual(args[nice_index + 1:nice_index + 3], ["-n", "10"])
            releases["cleanup.py"].set()
            self.wait_until(
                lambda d: (d.get("run") or {}).get("parallel") == ["transcribe"],
                message="cleanup never finished while transcribe kept running")
            releases["transcriber.py"].set()
            self.wait_until(
                lambda d: (d.get("run") or {}).get("parallel") == ["summarize"],
                message="summarize did not start after transcribe exited")
            final = self.release_all_and_join(thread, result, releases)
            self.assertEqual(final["run"]["state"], "finished")
            self.assertEqual(final["run"]["parallel"], [])
            self.assertEqual(final["run"]["child_pids"], {})
            self.assertEqual(final["run"]["step"], "summarize")
        finally:
            self.shutdown_orchestrated(thread, releases)

    def test_summarize_starts_only_after_transcribe_finishes(self) -> None:
        import json
        thread, result, releases, _spawned = self.start_orchestrated_run("--no-monitor")
        try:
            self.wait_until(
                lambda d: set((d.get("run") or {}).get("parallel") or [])
                == {"transcribe", "cleanup"},
                message="transcribe and cleanup never ran in parallel")
            for _ in range(10):
                data = json.loads(
                    (self.root / "status.json").read_text(encoding="utf-8"))
                self.assertNotIn("summarize", data["run"]["parallel"])
                time.sleep(0.01)
            releases["cleanup.py"].set()
            data = self.wait_until(
                lambda d: (d.get("run") or {}).get("parallel") == ["transcribe"],
                message="cleanup never finished while transcribe kept running")
            self.assertNotIn("summarize", data["run"]["parallel"])
            releases["transcriber.py"].set()
            self.wait_until(
                lambda d: "summarize" in (d.get("run") or {}).get("parallel", []),
                message="summarize did not start after transcribe finished")
            self.release_all_and_join(thread, result, releases)
        finally:
            self.shutdown_orchestrated(thread, releases)

    def test_nice_zero_disables_the_priority_helper(self) -> None:
        import json
        thread, result, releases, spawned = self.start_orchestrated_run(
            "--nice", "0", "--no-monitor")
        try:
            self.wait_until(
                lambda d: set((d.get("run") or {}).get("parallel") or [])
                == {"transcribe", "cleanup"},
                message="transcribe and cleanup never ran in parallel")
            final = self.release_all_and_join(thread, result, releases)
            self.assertIsNone(final["run"]["nice"])
            self.assertTrue(all(kwargs.get("preexec_fn") is None
                                for _args, kwargs in spawned))
            self.assertTrue(all(not args[0].endswith("/nice")
                                for args, _kwargs in spawned))
            self.assertTrue(all(args[0].endswith(("python", "ionice"))
                                for args, _kwargs in spawned))
        finally:
            self.shutdown_orchestrated(thread, releases)

    def test_priority_wrapping_is_nice_inside_ionice(self) -> None:
        import run
        lookup = {"nice": "/bin/nice", "ionice": "/bin/ionice"}.get
        python = [sys.executable, "-u", "transcriber.py"]
        self.assertEqual(
            run.apply_priority(python, "cleanup", 10, lookup),
            ["/bin/ionice", "-c3", "/bin/nice", "-n", "10", *python])
        self.assertEqual(
            run.apply_priority(python, "transcriber", 10, lookup),
            ["/bin/nice", "-n", "10", *python])
        self.assertEqual(run.apply_priority(python, "transcriber", 0, lookup),
                         python)
        # Missing binaries degrade silently to the plain command.
        self.assertEqual(run.apply_priority(python, "cleanup", 5, lambda _: None),
                         python)

    def test_nice_is_recorded_in_status(self) -> None:
        import json
        self.transcript()
        result = self.run_cli("--nice", "3", "--step", "summarize")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        data = json.loads((self.root / "status.json").read_text())
        self.assertEqual(data["run"]["nice"], 3)

    def test_parallel_step_failure_lets_siblings_finish(self) -> None:
        import json
        import run
        self.transcript()
        self.env["FAKE_MODE"] = "failure"
        commands = []
        real_popen = subprocess.Popen

        def fake_popen(args, *positional, **keyword):
            commands.append(args)
            if any(str(part).endswith("transcriber.py") for part in args):
                raise OSError("synthetic transcriber spawn failure")
            return real_popen(args, *positional, **keyword)

        with patch.dict(os.environ, self.env), \
             patch.object(run.subprocess, "Popen", side_effect=fake_popen), \
             contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            code = run.main(["--no-monitor"])
        self.assertEqual(code, 1)
        data = json.loads((self.root / "status.json").read_text())
        self.assertEqual(data["run"]["state"], "failed")
        self.assertEqual(data["cleanup"]["state"], "done")
        self.assertEqual(data["summarize"]["state"], "failed")
        reason = data["run"]["reason"]
        self.assertIn("synthetic transcriber spawn failure", reason)
        self.assertIn("summarizer failed (exit 1)", reason)
        self.assertIn("; ", reason)

    def test_cancelled_child_terminates_parallel_siblings(self) -> None:
        import json
        import run
        self.transcript()
        commands = []
        real_popen = subprocess.Popen

        class CancelledChild:
            stdout = io.StringIO("")
            returncode = None

            def __init__(self):
                self.pid = 4242

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                self.returncode = 130
                return 130

        def fake_popen(args, *positional, **keyword):
            commands.append(args)
            if any(str(part).endswith("summarizer.py") for part in args):
                return CancelledChild()
            if any(str(part).endswith("cleanup.py") for part in args):
                # Keep the sibling busy so the cancellation must stop it.
                return real_popen(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    *positional, **keyword)
            return real_popen(args, *positional, **keyword)

        with patch.dict(os.environ, self.env), \
             patch.object(run.subprocess, "Popen", side_effect=fake_popen), \
             contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            code = run.main(["--step", "summarize", "--no-monitor"])
        self.assertEqual(code, 130)
        # Cleanup starts in parallel and must be terminated before finishing.
        self.assertTrue(any("cleanup.py" in str(part)
                            for call in commands for part in call))
        data = json.loads((self.root / "status.json").read_text())
        self.assertEqual(data["run"]["state"], "interrupted")
        self.assertEqual(data["run"]["exit"], 130)
        self.assertEqual(data["summarize"]["state"], "interrupted")
        self.assertIn(data["cleanup"]["state"], ("skipped", "interrupted"))
        self.assertNotEqual(data["cleanup"]["state"], "done")

    def test_runner_interrupt_terminates_all_parallel_children(self) -> None:
        import json
        import run
        self.transcript()
        self.env["FAKE_DELAY"] = "30"
        real_popen = subprocess.Popen

        def fake_popen(args, *positional, **keyword):
            if any(str(part).endswith("cleanup.py") for part in args):
                # Keep cleanup busy so the interrupt must terminate it.
                return real_popen(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    *positional, **keyword)
            return real_popen(args, *positional, **keyword)

        def interrupt_when_parallel():
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                try:
                    data = json.loads(
                        (self.root / "status.json").read_text(encoding="utf-8"))
                except (FileNotFoundError, ValueError):
                    data = {}
                if set((data.get("run") or {}).get("parallel") or []) >= \
                        {"summarize", "cleanup"}:
                    os.kill(os.getpid(), signal.SIGTERM)
                    return
                time.sleep(0.02)
            raise AssertionError("summarize and cleanup never ran in parallel")

        watcher = threading.Thread(target=interrupt_when_parallel,
                                   name="sigterm-watcher", daemon=True)
        watcher.start()
        # run.main stays in the main thread so the SIGTERM handler is armed.
        with patch.dict(os.environ, self.env), \
             patch.object(run.subprocess, "Popen", side_effect=fake_popen), \
             contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            code = run.main(["--step", "summarize", "--no-monitor"])
        watcher.join(timeout=20)
        self.assertEqual(code, 143)
        data = json.loads((self.root / "status.json").read_text())
        self.assertEqual(data["run"]["state"], "interrupted")
        self.assertEqual(data["run"]["reason"], "Interrupted by SIGTERM")
        self.assertIsNone(data["run"]["child_pid"])
        for step in ("summarize", "cleanup"):
            self.assertNotEqual(data[step]["state"], "done")

    def test_live_monitor_serves_progress_and_resources_during_run(self) -> None:
        import json
        import urllib.request
        self.transcript()
        self.env["FAKE_DELAY"] = "3"
        process = subprocess.Popen(
            [sys.executable, str(PROJECT / "run.py"), "--step", "summarize",
             "--monitor-port", "0", "--no-cleanup"], cwd=self.root, env=self.env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            url = process.stdout.readline().strip()
            self.assertRegex(url, r"^http://localhost:\d+$")
            with urllib.request.urlopen(url + "/status.json", timeout=5) as response:
                data = json.load(response)
            self.assertEqual(data["run"]["state"], "running")
            self.assertIn("resources", data)
            self.assertGreater(data["resources"]["process"]["rss_bytes"], 0)
            with urllib.request.urlopen(url, timeout=5) as response:
                self.assertIn("<progress", response.read().decode())
            with urllib.request.urlopen(url + "/events", timeout=10) as stream:
                stdout, stderr = process.communicate(timeout=20)
                events = [json.loads(line[6:]) for line in stream
                          if line.startswith(b"data: ")]
            self.assertTrue(events[-1]["final"])
            self.assertIn("Completed successfully", events[-1]["html"])
            self.assertIn('value="100.0" aria-label="Overall progress"', events[-1]["html"])
            self.assertIn("Summary model: <code>kit/fake</code>", events[-1]["html"])
            self.assertEqual(process.returncode, 0, stdout + stderr)
            data = json.loads((self.root / "status.json").read_text())
            self.assertEqual(data["run"]["progress_percent"], 100)
            self.assertGreater(data["resources"]["peak_rss_bytes"], 0)
            self.assertGreaterEqual(len(data["resources"]["history"]), 2)
            self.assertEqual(data["summarize"]["written"], 1)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()

    def test_missing_agent_setup_fails_without_unsafe_fallback(self) -> None:
        transcript = self.transcript()
        self.env["FAKE_MODE"] = "setup_failure"
        result = self.run_cli("--step", "summarize")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Cannot set up OpenCode agent", result.stdout)
        self.assertFalse(self.summary_path(transcript).exists())
        import json
        info = json.loads((self.root / "status.json").read_text())["summarize"]
        self.assertIn("Agent not found", info["errors"][0]["error"])

    def test_direct_summarizer_installs_default_agent(self) -> None:
        transcript = self.transcript()
        result = subprocess.run(
            [sys.executable, str(PROJECT / "summarizer.py"), "--quiet"],
            cwd=self.root, env=self.env, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.vault / ".opencode/agents/transcriber-summary.md").is_file())
        self.assertTrue(self.summary_path(transcript).exists())

    def test_verbose_is_accepted_after_other_options_and_hides_prompt(self) -> None:
        self.transcript(body="PRIVATE_TRANSCRIPT_NEVER_LOG_THIS")
        result = self.run_cli("--step", "summarize", "--verbose")
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        for diagnostic in ("DEBUG", "Pending", "Resolved OpenCode", "opencode-test 1.0",
                           "prompt supplied on stdin", "UTF-8 bytes", "exited 0", "cwd="):
            self.assertIn(diagnostic, output)
        self.assertNotIn("PRIVATE_TRANSCRIPT_NEVER_LOG_THIS", output)
        self.assertNotIn("Starting transcriber", output)

    def test_dry_run_covers_both_steps(self) -> None:
        transcript = self.transcript()
        (self.source / "new.mp3").write_bytes(b"Not real audio; dry-run must not decode it")
        before = set(self.vault.rglob("*"))
        result = self.run_cli("--dry-run", "--verbose")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("transcripts: 1 (dry run)", result.stdout)
        self.assertIn("summaries: 1 (dry run)", result.stdout)
        self.assertFalse(self.called.exists())
        self.assertFalse(self.summary_path(transcript).exists())
        self.assertEqual(set(self.vault.rglob("*")), before)

    def test_existing_summary_is_untouched_and_needs_no_opencode(self) -> None:
        transcript = self.transcript()
        summary = self.summary_path(transcript)
        original = b"Manually edited summary. DO NOT TOUCH.\n"
        summary.write_bytes(original)
        self.env["OPENCODE_BIN"] = str(self.root / "missing-opencode")
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout, "transcripts: 0\nsummaries: 0\n")
        self.assertEqual(summary.read_bytes(), original)
        self.assertFalse(self.called.exists())

    def test_missing_tool_fails_loudly(self) -> None:
        transcript = self.transcript()
        self.env["OPENCODE_BIN"] = str(self.root / "missing-opencode")
        result = self.run_cli("--step", "summarize")
        self.assertEqual(result.returncode, 1)
        self.assertIn("executable not found", result.stdout)
        self.assertIn("failed (exit 1)", result.stderr)
        self.assertNotIn("Traceback", result.stdout)
        self.assertFalse(self.summary_path(transcript).exists())

    def test_provider_failure_shows_traceback_and_redacts_credentials(self) -> None:
        transcript = self.transcript()
        self.env["FAKE_MODE"] = "failure"
        result = self.run_cli("--verbose")
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 1)
        self.assertIn("provider rejected request", output)
        self.assertIn("OpenCode exited with 7", output)
        self.assertIn("Traceback", output)
        self.assertIn("1 summary generation(s) failed", output)
        self.assertNotIn("PRIVATE_CREDENTIAL", output)
        self.assertFalse(self.summary_path(transcript).exists())
        import json
        data = json.loads((self.root / "status.json").read_text())
        self.assertEqual(data["run"]["state"], "failed")
        self.assertEqual(data["run"]["reason"], "summarizer failed (exit 1)")
        self.assertIsNotNone(data["run"]["finished_at"])

    def test_sigterm_saves_when_and_why_run_stopped(self) -> None:
        import json
        import urllib.request
        self.transcript()
        self.env["FAKE_DELAY"] = "30"
        process = subprocess.Popen(
            [sys.executable, str(PROJECT / "run.py"), "--step", "summarize",
             "--monitor-port", "0", "--no-cleanup"], cwd=self.root, env=self.env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            url = process.stdout.readline().strip()
            self.assertRegex(url, r"^http://localhost:\d+$")
            with urllib.request.urlopen(url + "/events", timeout=10) as stream:
                process.send_signal(signal.SIGTERM)
                stdout, stderr = process.communicate(timeout=15)
                events = [json.loads(line[6:]) for line in stream
                          if line.startswith(b"data: ")]
            self.assertTrue(events[-1]["final"])
            self.assertIn("Interrupted by SIGTERM", events[-1]["html"])
            self.assertEqual(process.returncode, 143, stdout + stderr)
            data = json.loads((self.root / "status.json").read_text())
            self.assertEqual(data["run"]["state"], "interrupted")
            self.assertEqual(data["run"]["reason"], "Interrupted by SIGTERM")
            self.assertIsNotNone(data["run"]["finished_at"])
            self.assertIsNone(data["run"]["child_pid"])
            self.assertTrue(all(data[step]["state"] != "running" for step in data["run"]["steps"]))
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()

    def test_unexpected_runner_exception_still_finalizes_status(self) -> None:
        import json
        import run
        with patch.dict(os.environ, self.env), \
             patch("telemetry.RuntimeTracker", side_effect=RuntimeError("synthetic startup failure")), \
             contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            code = run.main(["--step", "summarize", "--no-monitor", "--no-cleanup"])
        self.assertEqual(code, 1)
        data = json.loads((self.root / "status.json").read_text())
        self.assertEqual(data["run"]["state"], "failed")
        self.assertEqual(data["run"]["reason"], "RuntimeError: synthetic startup failure")
        self.assertIsNotNone(data["run"]["finished_at"])
        self.assertEqual(data["summarize"]["state"], "skipped")

    def test_invalid_or_empty_output_is_not_written_as_summary(self) -> None:
        transcript = self.transcript()
        for mode in ("stdout_error", "empty"):
            with self.subTest(mode=mode):
                self.env["FAKE_MODE"] = mode
                result = self.run_cli("--step", "summarize")
                self.assertEqual(result.returncode, 1)
                self.assertIn("No note was written", result.stdout)
                if mode == "stdout_error":
                    self.assertIn("model unavailable", result.stdout)
                self.assertFalse(self.summary_path(transcript).exists())

    def test_timeout_keeps_stderr_and_does_not_write_summary(self) -> None:
        transcript = self.transcript()
        self.env["FAKE_MODE"] = "timeout"
        started = time.monotonic()
        result = self.run_cli("--step", "summarize", "--timeout", "1", "--verbose")
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual(result.returncode, 1)
        self.assertIn("timed out after 1s", result.stdout)
        self.assertIn("connected, waiting for model", result.stdout)
        self.assertFalse(self.summary_path(transcript).exists())

    def test_large_prompt_uses_stdin(self) -> None:
        self.transcript(body="Private text. " * 30000)
        result = self.run_cli("--step", "summarize", "--verbose")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertGreater(int(self.called.read_text()), 400000)
        self.assertNotIn("Private text.", result.stdout + result.stderr)

    def test_limit_is_honored_in_dry_run_and_real_run(self) -> None:
        self.transcript("00.00.21")
        self.transcript("00.00.22")
        result = self.run_cli("--limit", "1", "--dry-run")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("summaries: 1 (dry run)", result.stdout)
        self.assertFalse(self.called.exists())
        result = self.run_cli("--limit", "1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(list(self.notes.glob("Summary*.md"))), 1)

    def test_partial_failure_returns_nonzero_but_continues_other_summaries(self) -> None:
        failed = self.transcript("00.00.21", "FAIL_THIS_REQUEST")
        successful = self.transcript("00.00.22", "A normal recording.")
        result = self.run_cli("--step", "summarize")
        self.assertEqual(result.returncode, 1)
        self.assertIn("summaries: 1", result.stdout)
        self.assertFalse(self.summary_path(failed).exists())
        self.assertTrue(self.summary_path(successful).exists())

    def test_log_captures_child_output_and_appends(self) -> None:
        self.transcript()
        path = self.root / "debug.log"
        path.write_text("previous run\n")
        result = self.run_cli("--verbose", "--log-file", str(path))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        output = path.read_text()
        self.assertTrue(output.startswith("previous run\n"))
        self.assertIn("DEBUG runner", output)
        self.assertIn("DEBUG   recordings.summarizer", output)
        self.assertIn("summaries: 1", output)

    def test_log_file_cannot_modify_vault(self) -> None:
        path = self.vault / "my-existing-note.md"
        path.write_text("Manual content")
        result = self.run_cli("--log-file", str(path))
        self.assertEqual(result.returncode, 2)
        self.assertEqual(path.read_text(), "Manual content")
        self.assertFalse(self.called.exists())

    def test_bare_wsl_environment_from_other_working_directory(self) -> None:
        self.transcript()
        self.env = {key: value for key, value in self.env.items()
                    if key.startswith(("TRANSCRIBER_", "OPENCODE_", "FAKE_"))
                     or key in ("HOME", "XDG_CONFIG_HOME", "TRANSCRIPTS_DIR", "VAULT_DIR",
                               "SUMMARY_MODEL", "SUMMARY_TIMEOUT")}
        self.env["PATH"] = "/usr/bin:/bin"
        result = self.run_cli(launcher=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout, "transcripts: 0\nsummaries: 1\n")

    def test_launcher_reads_summary_model_from_yaml(self) -> None:
        self.transcript()
        self.env.pop("SUMMARY_MODEL")
        config = self.root / "config.yaml"
        config.write_text("summary:\n  model: kit/alias.medium-local\n")
        self.env["TRANSCRIBER_CONFIG"] = str(config)
        result = self.run_cli("--step", "summarize", "--verbose", launcher=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("SUMMARY_MODEL=kit/alias.medium-local", result.stderr)
        self.assertIn("model=kit/alias.medium-local", result.stdout)

    def test_summary_model_cli_override_wins_over_environment(self) -> None:
        self.transcript()
        result = self.run_cli("--step", "summarize", "--verbose",
                              "--summary-model", "kit/another-local-model", launcher=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("SUMMARY_MODEL=kit/another-local-model", result.stderr)
        self.assertIn("model=kit/another-local-model", result.stdout)

    def test_concurrent_summary_is_not_overwritten(self) -> None:
        transcript = self.transcript()
        target = self.summary_path(transcript)

        def concurrent_note(*args, **kwargs):
            target.write_text("Created manually during generation")
            return "# Generated summary\nLANGUAGE: en"

        with patch.dict(os.environ, self.env), \
             patch.object(summarizer, "call_opencode", side_effect=concurrent_note), \
             patch.object(summarizer, "VERBOSE", False), \
             contextlib.redirect_stdout(io.StringIO()):
            code = summarizer.summarize_all(self.notes, self.vault, "kit/fake")
        self.assertEqual(code, 0)
        self.assertEqual(target.read_text(), "Created manually during generation")

    def test_unknown_flag_fails_before_processing(self) -> None:
        result = self.run_cli("--not-an-option")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unrecognized arguments", result.stderr)
        self.assertFalse(self.called.exists())


if __name__ == "__main__":
    unittest.main()
