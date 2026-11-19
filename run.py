#!/usr/bin/env python3
"""Command-line runner. User-config YAML supplies settings; run.sh bootstraps uv.

The transcriber and summarizer stay independent processes. Their output is
streamed, not held until the whole step finishes. Steps run in parallel
where they are independent: transcription and recycling start together,
and summarization starts as soon as the transcription child exits.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from config import ConfigError, configured_environment
from diagnostics import redact
import status
from summary_agent import AGENT_MD, NAME as SUMMARY_AGENT_NAME, ensure_agent

# Table of contents for the transcriptions folder.  Bases files contain
# only the view definition; Obsidian itself scans the file system and
# builds the rows dynamically, so the file never needs to be rewritten.
BASE_MD = """filters:
  and:
    - type == "recording/summary"
views:
  - type: table
    name: Meeting summaries
    order:
      - recorded
      - start_time
      - end_time
      - duration
      - participants
      - languages
      - prev
    sort:
      - property: recorded
        direction: DESC
"""


def ensure_vault_files(env: dict[str, str]) -> list[str]:
    """Create the vault agent config and the Bases table of contents.

    Both are created exclusively: if they already exist they are left
    untouched, so a manual edit is never overwritten.  Returns the paths
    that were created.
    """
    vault = env.get("VAULT_DIR")
    if not vault:
        return []
    created: list[str] = []
    agent_file = Path(vault).expanduser() / ".opencode" / "agents" / f"{SUMMARY_AGENT_NAME}.md"
    existed = agent_file.exists()
    ensure_agent(Path(vault).expanduser())
    if not existed:
        created.append(str(agent_file))
    notes = env.get("TRANSCRIPTS_DIR")
    if notes:
        base_file = Path(notes).expanduser() / "Summaries.base"
        base_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            with base_file.open("x", encoding="utf-8") as handle:
                handle.write(BASE_MD)
            created.append(str(base_file))
        except FileExistsError:
            pass
    return created


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run.sh",
        description="Transcribe, summarize, and recycle verified recordings according to each source's retention.",
        epilog="Settings come from the user config.yaml; CLI flags and environment variables override it.",
    )
    parser.add_argument("--config", type=Path, help="use this YAML configuration file")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("-v", "--verbose", action="store_true",
                        help="show timestamped debug output and error tracebacks")
    output.add_argument("-q", "--quiet", action="store_true",
                        help="only show counts and errors (the default)")
    parser.add_argument("--log-file", type=Path,
                        help="append a copy of all output to a file outside the vault")
    parser.add_argument("--step", choices=("all", "transcribe", "summarize", "cleanup"),
                        default="all", help="run only one step (default: all)")
    parser.add_argument("--dry-run", action="store_true",
                        help="preview all selected steps without writing notes, calling models or recycling")
    parser.add_argument("--no-cleanup", action="store_true",
                        help="leave recordings in place; do not run the automatic recycling step")
    parser.add_argument("--limit", type=positive_int,
                        help="summarize at most N pending transcripts")
    parser.add_argument("--summary-model", help="override SUMMARY_MODEL")
    parser.add_argument("--timeout", type=positive_int,
                        help="OpenCode timeout in seconds (overrides SUMMARY_TIMEOUT)")
    parser.add_argument("--nice", type=int, default=None, metavar="N",
                        help="run child steps at niceness N to stay background-friendly "
                             "(0 disables; default: 10)")
    transcriber = parser.add_argument_group("transcription options")
    transcriber.add_argument("--model", help="override TRANSCRIBER_MODEL")
    transcriber.add_argument("--engine", choices=("local", "kit"),
                             help="override TRANSCRIBER_ENGINE")
    transcriber.add_argument("--no-diarization", action="store_true",
                              help="skip speaker diarization for this run")
    transcriber.add_argument("--speakers", type=positive_int,
                              choices=range(1, 17), metavar="N",
                              help="known speaker count for this run (1–16)")
    transcriber.add_argument("--language", help="override TRANSCRIBER_LANGUAGE")
    transcriber.add_argument("--tz", help="override TRANSCRIBER_TZ")
    transcriber.add_argument("--timestamps", action="store_true",
                             help="include timestamps in transcripts")
    transcriber.add_argument("--force", action="store_true",
                             help="re-transcribe even existing notes (overwrites owned transcripts)")
    parser.add_argument("--status", action="store_true",
                        help="print the last run's monitoring status and exit")
    parser.add_argument("--status-json", action="store_true",
                        help="with --status: print the raw status JSON")
    parser.add_argument("--no-monitor", action="store_true",
                        help="do not serve the monitoring website during the run")
    parser.add_argument("--monitor-port", type=int, default=None,
                        help="first port for the monitoring website "
                             "(default TRANSCRIBER_MONITOR_PORT or 8765)")
    args = parser.parse_args(argv)
    if args.step == "cleanup" and args.no_cleanup:
        parser.error("--step cleanup and --no-cleanup cannot be combined")
    return args


def start_monitor(preferred_port: int) -> tuple | None:
    """Serve the monitoring website in a background thread.

    Tries `preferred_port` and the next few ports if one is busy. Returns
    (server, thread, port) or None when no port could be bound.
    """
    import monitor

    handler = type("RunMonitorHandler", (monitor.Handler,),
                   {"status_path": str(status.status_file())})
    if not 0 <= preferred_port <= 65535:
        raise ValueError("monitor port must be between 0 and 65535")
    for port in range(preferred_port, min(65536, preferred_port + 20)):
        try:
            server = monitor.HTTPServer(("127.0.0.1", port), handler)
        except OSError:
            continue
        server.stop_when_finished = True
        thread = threading.Thread(target=server.serve_forever, daemon=True,
                                  name="monitor-http")
        thread.start()
        return server, thread, server.server_address[1]
    return None


def stop_monitor(server: tuple | None) -> None:
    if not server:
        return
    monitor_server, thread, _port = server
    monitor_server.publish_final()
    monitor_server.shutdown()
    monitor_server.server_close()
    thread.join(timeout=5)


class RunInterrupted(Exception):
    def __init__(self, signum: int):
        self.signum = signum
        super().__init__(f"Interrupted by {signal.Signals(signum).name}")


@contextlib.contextmanager
def handle_interrupts():
    """Turn catchable termination signals into a saved terminal result."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def interrupt(signum, _frame):
        raise RunInterrupted(signum)

    previous = {sig: signal.signal(sig, interrupt)
                for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def terminate_worker(process) -> None:
    if process is None or process.poll() is not None:
        return
    # Workers have their own process group: terminate only this run's child
    # processes, not unrelated jobs or the shared OpenCode service.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def apply_priority(command: list[str], name: str, nice: int,
                   lookup=shutil.which) -> list[str]:
    """Wrap a child command in nice/ionice so steps stay background tasks.

    The runner spawns children while reader threads are active, so the
    priority is applied via exec wrappers instead of a preexec_fn (which is
    deadlock-prone in multi-threaded programs). Both binaries are optional:
    without them the plain command is returned. For cleanup the idle-I/O
    class is the outer wrapper so it covers the whole child process tree.
    """
    if nice:
        nice_binary = lookup("nice")
        if nice_binary:
            command = [nice_binary, "-n", str(nice), *command]
    if name == "cleanup":
        ionice = lookup("ionice")
        if ionice:
            command = [ionice, "-c3", *command]
    return command


class Child:
    """One spawned pipeline step plus the state of its streamed output."""

    def __init__(self, name: str, step: str, process: subprocess.Popen):
        self.name = name
        self.step = step
        self.process = process
        self.started = time.monotonic()
        self.exit_code: int | None = None
        self.recent_output: list[str] = []


def show_status(raw: bool = False) -> int:
    """Display the monitoring status file (for --status)."""
    data = status.snapshot(status.read())
    if raw:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0
    if not data:
        print("no status recorded yet")
        return 0
    run = data.get("run", {})
    print(f"last update: {data.get('updated', 'unknown')}")
    state = run.get("state", "unknown")
    print(f"run: {state} (step: {run.get('step', '?')}, "
          f"started: {run.get('started', '?')}, "
          f"finished: {run.get('finished', '-')}, "
          f"exit: {run.get('exit', '-')})")
    parallel = run.get("parallel") or []
    if len(parallel) > 1:
        print("running in parallel: " + " + ".join(parallel))
    for step_name, pid in (run.get("child_pids") or {}).items():
        print(f"  {step_name} child pid: {pid}")
    if run.get("reason"):
        print(f"result: {run['reason']}")
    if run.get("summary_model"):
        print(f"summary model: {run['summary_model']}")
    from monitor import duration, memory, percent
    print(f"progress: {percent(run.get('progress_percent'))}; "
          f"elapsed: {duration(run.get('elapsed_seconds'))}; "
          f"remaining (estimate): {duration(run.get('eta_seconds'))}")
    any_failed = bool(run.get("error"))
    if run.get("error"):
        print(f"  ERROR: {run['error']}")
    for step in run.get("steps", ["transcribe", "summarize", "cleanup"]):
        info = data.get(step)
        if not isinstance(info, dict):
            continue
        total = f"/{info['total']}" if info.get("total") is not None else ""
        line = (f"{step}: {info.get('state', '?')} "
                f"({info.get('done', 0)}{total} done")
        if info.get("failed"):
            line += f", {info['failed']} FAILED"
            any_failed = True
        if info.get("current"):
            line += f", current: {info['current']}"
        print(line + ")")
        if step == "cleanup":
            print(f"  Windows Recycle Bin: {info.get('recycled', 0)} recycled, "
                  f"{info.get('kept', 0)} kept")
            for decision in info.get("decisions", []):
                print(f"  {decision['action']}: {decision['file']} — {decision['reason']}")
        item = info.get("item") or {}
        if item:
            print(f"  {item.get('phase', '?')}: {percent(item.get('progress_percent'))}; "
                  f"elapsed {duration(item.get('elapsed_seconds'))}; "
                  f"remaining ≈ {duration(item.get('eta_seconds'))}")
        if info.get("error"):
            any_failed = True
            print(f"  ERROR: {info['error']}")
        for line in info.get("output_tail", []):
            print(f"    {line}")
        for entry in info.get("errors", []):
            any_failed = True
            print(f"  ERROR {entry.get('item', '?')}: "
                  f"{entry.get('error', '?')}")
    resources = data.get("resources", {})
    if resources:
        process = resources.get("process", {})
        system = resources.get("system", {})
        print(f"pipeline: CPU {percent(process.get('cpu_percent'))} (100% = one core), "
              f"RAM {memory(process.get('rss_bytes'))} "
              f"(peak {memory(resources.get('peak_rss_bytes'))})")
        print(f"host: CPU {percent(system.get('cpu_percent'))}, "
              f"RAM {memory(system.get('memory_used_bytes'))} / "
              f"{memory(system.get('memory_total_bytes'))}")
    if any_failed:
        print("debug with: ./run.sh --verbose --step "
              f"{run.get('step', 'all')} --log-file /tmp/opencode/transcriber-debug.log")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        with configured_environment(args.config):
            return _main(args)
    except ConfigError as exc:
        print(f"error: configuration: {exc}", file=sys.stderr)
        return 2


def _main(args: argparse.Namespace) -> int:
    if args.nice is None:
        args.nice = int(os.environ.get("TRANSCRIBER_NICE", "10"))
    if args.log_file is None and os.environ.get("TRANSCRIBER_LOG_FILE"):
        args.log_file = Path(os.environ["TRANSCRIBER_LOG_FILE"])
    if args.status:
        return show_status(raw=args.status_json)
    env = os.environ.copy()
    if args.summary_model:
        env["SUMMARY_MODEL"] = args.summary_model
    if args.timeout is not None:
        env["SUMMARY_TIMEOUT"] = str(args.timeout)

    project = Path(__file__).resolve().parent
    if args.log_file:
        args.log_file = args.log_file.expanduser().resolve()
        for key in ("VAULT_DIR", "TRANSCRIPTS_DIR"):
            if env.get(key) and args.log_file.is_relative_to(Path(env[key]).resolve()):
                print("error: --log-file must be outside the vault and notes folder",
                      file=sys.stderr)
                return 2

    try:
        log_context = (args.log_file.open("a", encoding="utf-8") if args.log_file
                       else contextlib.nullcontext(None))
    except OSError as exc:
        print(f"error: cannot open log file: {exc}", file=sys.stderr)
        return 1

    with log_context as log_file, contextlib.ExitStack() as cleanup:
        print_lock = threading.Lock()  # child reader threads emit concurrently

        def emit(message: str, *, error: bool = False) -> None:
            with print_lock:
                message = redact(message)
                print(message, file=sys.stderr if error else sys.stdout, flush=True)
                if log_file is not None:
                    log_file.write(message + "\n")
                    log_file.flush()

        def debug(message: str) -> None:
            if args.verbose:
                stamp = dt.datetime.now().isoformat(timespec="seconds")
                emit(f"{stamp} DEBUG runner: {message}", error=True)

        started = time.monotonic()
        debug(f"Python {sys.version.split()[0]} at {sys.executable}")
        debug(f"Working directory: {Path.cwd()}; project: {project}")
        debug(f"HOME={env.get('HOME', '(unset)')}; "
              f"XDG_CONFIG_HOME={env.get('XDG_CONFIG_HOME', '(default)')}")
        for tool in ("uv", "ffprobe", "opencode"):
            lookup = env.get("OPENCODE_BIN", tool) if tool == "opencode" else tool
            debug(f"{tool}: {shutil.which(lookup, path=env.get('PATH')) or 'NOT FOUND'}")
        # Deliberately do not dump the full environment, API keys, or prompts.
        for key in ("TRANSCRIBER_SOURCE", "TRANSCRIPTS_DIR", "VAULT_DIR",
                    "TRANSCRIBER_MODEL", "TRANSCRIBER_TZ", "TRANSCRIBER_LANGUAGE",
                    "SUMMARY_MODEL", "SUMMARY_TIMEOUT", "OPENCODE_WORKDIR"):
            debug(f"{key}={env.get(key) or '(unset/auto)'}")
        if args.log_file:
            debug(f"Log file (append): {args.log_file}")

        steps: list[tuple[str, list[str]]] = []
        mode = ["--verbose"] if args.verbose else ["--quiet"]
        common = mode + (["--dry-run"] if args.dry_run else [])
        if args.step in ("all", "transcribe"):
            options = common.copy()
            for name in ("model", "engine", "language", "tz", "speakers"):
                if getattr(args, name) is not None:
                    options += [f"--{name}", str(getattr(args, name))]
            for name in ("timestamps", "force"):
                if getattr(args, name):
                    options.append(f"--{name}")
            if args.no_diarization:
                options.append("--no-diarization")
            steps.append(("transcriber", options))
        if args.step in ("all", "summarize"):
            options = common.copy()
            if args.limit is not None:
                options += ["--limit", str(args.limit)]
            steps.append(("summarizer", options))
        if not args.no_cleanup and (args.step == "cleanup"
                                    or env.get("TRANSCRIBER_CLEANUP_ENABLED", "1") != "0"):
            options = common.copy()
            if args.tz is not None:
                options += ["--tz", args.tz]
            steps.append(("cleanup", options))
        step_names = {"transcriber": "transcribe", "summarizer": "summarize", "cleanup": "cleanup"}

        monitor_server = tracker = None
        exit_code = 1
        reason = "Runner stopped unexpectedly"
        if not args.dry_run:
            status.run_started(args.step, steps=[step_names[name] for name, _ in steps])
        cleanup.enter_context(handle_interrupts())

        # ---- parallel, dependency-aware scheduling -----------------------
        # Transcription and recycling are independent (cleanup only touches
        # old recordings that already have verified transcripts and
        # summaries) and start together. Summarization waits for the
        # transcribe child to exit — whatever its exit code — because it
        # only reads notes that already exist. Defined before the try block
        # so the interrupt handlers below can always reach them.
        selected = dict(steps)
        condition = threading.Condition()
        finished: list[Child] = []  # exited children awaiting finalization
        running: dict[str, Child] = {}  # step name -> running child
        reader_threads: list[threading.Thread] = []
        cancelled = False
        pending_summarize = "summarizer" in selected and "transcriber" in selected

        def stream_child(child: Child) -> None:
            """Stream one child's stdout, then publish its exit code."""
            try:
                assert child.process.stdout is not None
                with child.process.stdout as stream:
                    for line in stream:
                        emit(line.rstrip("\n"))
                        child.recent_output = (child.recent_output
                                               + [redact(line.rstrip("\n"))])[-30:]
            except (OSError, ValueError):
                terminate_worker(child.process)
            finally:
                try:
                    code = child.process.wait()
                except (OSError, ValueError):
                    code = child.process.poll()
                    code = 1 if code is None else code
                with condition:
                    child.exit_code = code
                    finished.append(child)
                    condition.notify_all()

        def publish_parallel() -> None:
            if not args.dry_run:
                status.set_parallel(
                    list(running),
                    {step: child.process.pid
                     for step, child in running.items()})

        def note_failure(failure: str) -> None:
            nonlocal reason
            reason = (failure if reason == "Completed successfully"
                      else reason + "; " + failure)

        def finish_child(child: Child, code: int) -> bool:
            """Apply the per-step exit handling; True on run cancellation."""
            nonlocal exit_code
            if cancelled:
                debug(f"{child.name} exited {code} during cancellation; "
                      "not a step failure")
                return False
            debug(f"{child.name} exited {code} after "
                  f"{time.monotonic() - child.started:.1f}s")
            if code == 0:
                return False
            failure = (f"{child.name} terminated by {signal.Signals(-code).name}"
                       if code < 0 else f"{child.name} failed (exit {code})")
            if code < 0 or code in (130, 143):
                exit_code = code if code > 0 else 128 - code  # cancellation wins
            elif not exit_code:
                exit_code = code
            note_failure(failure)
            emit(f"error: {failure}. Debug with: "
                 f"./run.sh --verbose --step {child.step}", error=True)
            if not args.dry_run:
                info = status.read().get(child.step, {})
                if info.get("state") != "failed":
                    status.step_finished(child.step, ok=False, extra={
                        "error": failure, "output_tail": list(child.recent_output),
                    })
                status.update({"run": {"error": reason}})
            return code < 0 or code in (130, 143)

        def start_child(name: str, options: list[str]) -> Child | None:
            nonlocal exit_code
            step = step_names[name]
            command = apply_priority(
                [sys.executable, "-u", str(project / f"{name}.py"), *options],
                name, args.nice,
                lookup=lambda binary: shutil.which(binary, path=env.get("PATH")))
            debug(f"Starting {name}: {shlex.join(command)}")
            try:
                process = subprocess.Popen(
                    command, cwd=project, env=env, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                    errors="replace", bufsize=1, start_new_session=True,
                )
            except OSError as exc:
                failure = redact(str(exc))
                exit_code = exit_code or 1
                note_failure(failure)
                if args.verbose:
                    emit(traceback.format_exc(), error=True)
                emit(f"error: {name}: {reason}", error=True)
                if not args.dry_run:
                    status.add_step_error(step, name, reason)
                    status.step_finished(step, ok=False, extra={"error": reason})
                return None
            child = Child(name, step, process)
            running[step] = child
            publish_parallel()
            thread = threading.Thread(target=stream_child, args=(child,),
                                      name=f"reader-{step}", daemon=True)
            reader_threads.append(thread)
            thread.start()
            return child

        def wait_for_finished() -> Child | None:
            with condition:
                while not finished:
                    if not running:
                        return None
                    condition.wait()
                return finished.pop(0)

        def terminate_running() -> None:
            for child in list(running.values()):
                terminate_worker(child.process)

        def join_readers(timeout: float = 5.0) -> None:
            for thread in reader_threads:
                thread.join(timeout=timeout)

        def launch(name: str) -> None:
            nonlocal pending_summarize
            if start_child(name, selected[name]) is None:
                if name == "transcriber" and "summarizer" in selected:
                    # A failed transcriber spawn must not block summarizing
                    # notes that already exist.
                    pending_summarize = False
                    start_child("summarizer", selected["summarizer"])

        try:
            if not args.dry_run:
                status.update({"run": {
                    "engine": args.engine or env.get("TRANSCRIBER_ENGINE", "kit"),
                    "transcription_model": args.model or env.get("TRANSCRIBER_MODEL"),
                    "summary_model": env.get("SUMMARY_MODEL"),
                    "nice": args.nice or None,
                    "log_file": str(args.log_file) if args.log_file else None,
                }})
                from telemetry import RuntimeTracker
                tracker = RuntimeTracker().start()
                if args.step != "cleanup":
                    try:
                        for created in ensure_vault_files(env):
                            debug(f"Created vault helper file: {created}")
                    except OSError as exc:
                        emit(f"warning: could not create vault helper files: {exc}", error=True)
                if not args.no_monitor and env.get("TRANSCRIBER_MONITOR_ENABLED", "1") != "0":
                    try:
                        preferred = (args.monitor_port if args.monitor_port is not None
                                     else int(env.get("TRANSCRIBER_MONITOR_PORT", "8765")))
                        monitor_server = start_monitor(preferred)
                    except Exception as exc:  # monitoring must never stop the run
                        emit(f"warning: monitor website not available: {exc}", error=True)
                    if monitor_server:
                        url = f"http://localhost:{monitor_server[2]}"
                        emit(url)
                        status.update({"run": {"monitor_url": url}})
                    else:
                        emit("warning: no free port for monitor website", error=True)

            exit_code = 0
            reason = "Completed successfully"

            if "transcriber" in selected:
                launch("transcriber")
            if "cleanup" in selected:
                start_child("cleanup", selected["cleanup"])
            if "summarizer" in selected and not pending_summarize:
                start_child("summarizer", selected["summarizer"])

            while True:
                child = wait_for_finished()
                if child is None:
                    break
                running.pop(child.step, None)
                publish_parallel()
                if finish_child(child, child.exit_code) and not cancelled:
                    cancelled = True
                    debug("Cancelling the run: terminating remaining children")
                    terminate_running()
                    publish_parallel()
                if child.name == "transcriber" and pending_summarize:
                    pending_summarize = False
                    if not cancelled:
                        start_child("summarizer", selected["summarizer"])
            join_readers()
        except (RunInterrupted, KeyboardInterrupt) as exc:
            signum = exc.signum if isinstance(exc, RunInterrupted) else signal.SIGINT
            exit_code = 128 + signum
            reason = f"Interrupted by {signal.Signals(signum).name}"
            terminate_running()
            running.clear()
            publish_parallel()
            join_readers()
            emit(f"error: {reason}", error=True)
        except Exception as exc:
            exit_code = 1
            reason = f"{type(exc).__name__}: {redact(str(exc))}"
            terminate_running()
            running.clear()
            publish_parallel()
            join_readers()
            if args.verbose:
                emit(traceback.format_exc(), error=True)
            emit(f"error: {reason}", error=True)
        finally:
            if not args.dry_run:
                try:
                    if tracker:
                        tracker.close()
                finally:
                    status.run_finished(exit_code, reason=reason)
                    stop_monitor(monitor_server)
        debug(f"Finished in {time.monotonic() - started:.1f}s")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
