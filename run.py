#!/usr/bin/env python3
"""Command-line runner. run.sh supplies configuration and the uv environment.

The transcriber and summarizer stay independent processes. Their output is
streamed, not held until the whole step finishes.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from diagnostics import redact
import status

SUMMARY_AGENT_NAME = "transcriber-summary"

# The vault agent for summary generation.  A deny-all base policy followed
# by explicit allows: the agent may read the vault (and search the web,
# including Zotero MCP tools) and may write only its own summary notes and
# the vault's agents/ folder.  Everything else — shell, questions, edits
# anywhere else, external directories — is denied, so `opencode run` never
# waits for user input.
AGENT_MD = f"""---
description: Generates meeting summaries for transcript notes (unattended, mostly read-only)
mode: all
permissions:
  - action: "*"
    resource: "*"
    effect: deny
  - action: read
    resource: "*"
    effect: allow
  - action: read
    resource: "*.env*"
    effect: deny
  - action: glob
    resource: "*"
    effect: allow
  - action: grep
    resource: "*"
    effect: allow
  - action: edit
    resource: "transcriptions/*"
    effect: allow
  - action: edit
    resource: "agents/*"
    effect: allow
  - action: webfetch
    resource: "*"
    effect: allow
  - action: websearch
    resource: "*"
    effect: allow
  - action: "zotero_*"
    resource: "*"
    effect: allow
---

You are the meeting-summary agent of this Obsidian vault.  The vault's
AGENTS.md applies to you:

- Everything except the summary notes you are currently producing and the
  `agents/` folder is read-only.  Do not create, modify or delete any other
  file, and do not work around this policy with shell commands.
- You run unattended.  Never ask questions (no one will answer); decide
  conservatively and document uncertainty in the summary instead.
- Never invent facts, people, links or citations.  Say "I am not sure"
  rather than guessing.

Your concrete task arrives in the user message along with the transcript;
it tells you what to output and where.  Keep vault pages, AGENTS.md rules
and the transcript's language in mind.
"""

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
    agents_dir = Path(vault).expanduser() / ".opencode" / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    agent_file = agents_dir / f"{SUMMARY_AGENT_NAME}.md"
    if not agent_file.exists():
        agent_file.write_text(AGENT_MD, encoding="utf-8")
        created.append(str(agent_file))
    notes = env.get("TRANSCRIPTS_DIR")
    if notes:
        base_file = Path(notes).expanduser() / "Summaries.base"
        if not base_file.exists():
            base_file.write_text(BASE_MD, encoding="utf-8")
            created.append(str(base_file))
    return created


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run.sh",
        description="Transcribe new recordings, then generate missing summaries.",
        epilog="Folder and model defaults come from environment variables set in run.sh.",
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("-v", "--verbose", action="store_true",
                        help="show timestamped debug output and error tracebacks")
    output.add_argument("-q", "--quiet", action="store_true",
                        help="only show counts and errors (the default)")
    parser.add_argument("--log-file", type=Path,
                        help="append a copy of all output to a file outside the vault")
    parser.add_argument("--step", choices=("all", "transcribe", "summarize"),
                        default="all", help="run only one step (default: all)")
    parser.add_argument("--dry-run", action="store_true",
                        help="check BOTH steps without writing notes or calling models")
    parser.add_argument("--limit", type=positive_int,
                        help="summarize at most N pending transcripts")
    parser.add_argument("--summary-model", help="override SUMMARY_MODEL")
    parser.add_argument("--timeout", type=positive_int,
                        help="OpenCode timeout in seconds (overrides SUMMARY_TIMEOUT)")
    transcriber = parser.add_argument_group("transcription options")
    transcriber.add_argument("--model", help="override TRANSCRIBER_MODEL")
    transcriber.add_argument("--engine", choices=("local", "kit"),
                             help="override TRANSCRIBER_ENGINE")
    transcriber.add_argument("--no-diarization", action="store_true",
                             help="skip speaker diarization for this run")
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
    return parser.parse_args(argv)


def start_monitor(preferred_port: int) -> tuple | None:
    """Serve the monitoring website in a background thread.

    Tries `preferred_port` and the next few ports if one is busy. Returns
    (server, thread, port) or None when no port could be bound.
    """
    import monitor

    monitor.Handler.status_path = str(status.status_file())
    for port in range(preferred_port, preferred_port + 20):
        try:
            server = monitor.HTTPServer(("127.0.0.1", port), monitor.Handler)
        except OSError:
            continue
        thread = threading.Thread(target=server.serve_forever, daemon=True,
                                  name="monitor-http")
        thread.start()
        return server, thread, port
    return None


def stop_monitor(server: tuple | None) -> None:
    if not server:
        return
    monitor_server, _thread, _port = server
    monitor_server.shutdown()
    monitor_server.server_close()


def show_status(raw: bool = False) -> int:
    """Display the monitoring status file (for --status)."""
    data = status.read()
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
    any_failed = False
    for step in ("transcribe", "summarize"):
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
        for entry in info.get("errors", []):
            any_failed = True
            print(f"  ERROR {entry.get('item', '?')}: "
                  f"{entry.get('error', '?')}")
    if any_failed:
        print("debug with: ./run.sh --verbose --step "
              f"{run.get('step', 'all')} --log-file /tmp/opencode/transcriber-debug.log")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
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

    with log_context as log_file:
        def emit(message: str, *, error: bool = False) -> None:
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

        if not args.dry_run:
            try:
                for created in ensure_vault_files(env):
                    debug(f"Created vault helper file: {created}")
            except OSError as exc:
                emit(f"warning: could not create vault helper files: {exc}",
                     error=True)

        steps: list[tuple[str, list[str]]] = []
        mode = ["--verbose"] if args.verbose else ["--quiet"]
        common = mode + (["--dry-run"] if args.dry_run else [])
        if args.step in ("all", "transcribe"):
            options = common.copy()
            for name in ("model", "engine", "language", "tz"):
                if getattr(args, name) is not None:
                    options += [f"--{name}", getattr(args, name)]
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

        monitor_server = None
        if not args.dry_run:
            status.run_started(args.step)
            if not args.no_monitor:
                preferred = (args.monitor_port
                             or int(env.get("TRANSCRIBER_MONITOR_PORT", "8765")))
                try:
                    monitor_server = start_monitor(preferred)
                except Exception as exc:  # monitoring must never stop the run
                    emit(f"warning: monitor website not available: {exc}",
                         error=True)
                if monitor_server:
                    emit(f"monitor: http://localhost:{monitor_server[2]} "
                         "(open in a browser; stops when the run finishes)")

        exit_code = 0
        for name, options in steps:
            command = [sys.executable, "-u", str(project / f"{name}.py"), *options]
            step_started = time.monotonic()
            debug(f"Starting {name}: {shlex.join(command)}")
            process = None
            try:
                process = subprocess.Popen(
                    command, cwd=project, env=env, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                    errors="replace", bufsize=1,
                )
                assert process.stdout is not None
                with process.stdout:
                    for line in process.stdout:
                        emit(line.rstrip("\n"))
                code = process.wait()
            except (KeyboardInterrupt, OSError) as exc:
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                if args.verbose and not isinstance(exc, KeyboardInterrupt):
                    emit(traceback.format_exc(), error=True)
                emit(f"error: {name} {'interrupted' if isinstance(exc, KeyboardInterrupt) else str(exc)}",
                     error=True)
                exit_code = 130 if isinstance(exc, KeyboardInterrupt) else 1
                break
            debug(f"{name} exited {code} after {time.monotonic() - step_started:.1f}s")
            if code:
                emit(f"error: {name} failed (exit {code}). "
                     f"Debug with: ./run.sh --verbose --step "
                     f"{'summarize' if name == 'summarizer' else 'transcribe'}",
                     error=True)
                exit_code = code if code > 0 else 128 - code
                break
        if not args.dry_run:
            status.run_finished(exit_code)
        stop_monitor(monitor_server)
        debug(f"Finished in {time.monotonic() - started:.1f}s")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
