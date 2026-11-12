#!/usr/bin/env python3
"""Command-line runner. run.sh supplies configuration and the uv environment.

The transcriber and summarizer stay independent processes. Their output is
streamed, not held until the whole step finishes.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import os
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from diagnostics import redact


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
    transcriber.add_argument("--language", help="override TRANSCRIBER_LANGUAGE")
    transcriber.add_argument("--tz", help="override TRANSCRIBER_TZ")
    transcriber.add_argument("--timestamps", action="store_true",
                             help="include timestamps in transcripts")
    transcriber.add_argument("--force", action="store_true",
                             help="re-transcribe even existing notes (overwrites owned transcripts)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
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

        steps: list[tuple[str, list[str]]] = []
        mode = ["--verbose"] if args.verbose else ["--quiet"]
        common = mode + (["--dry-run"] if args.dry_run else [])
        if args.step in ("all", "transcribe"):
            options = common.copy()
            for name in ("model", "language", "tz"):
                if getattr(args, name) is not None:
                    options += [f"--{name}", getattr(args, name)]
            for name in ("timestamps", "force"):
                if getattr(args, name):
                    options.append(f"--{name}")
            steps.append(("transcriber", options))
        if args.step in ("all", "summarize"):
            options = common.copy()
            if args.limit is not None:
                options += ["--limit", str(args.limit)]
            steps.append(("summarizer", options))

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
                return 130 if isinstance(exc, KeyboardInterrupt) else 1
            debug(f"{name} exited {code} after {time.monotonic() - step_started:.1f}s")
            if code:
                emit(f"error: {name} failed (exit {code}). "
                     f"Debug with: ./run.sh --verbose --step "
                     f"{'summarize' if name == 'summarizer' else 'transcribe'}",
                     error=True)
                return code if code > 0 else 128 - code
        debug(f"Finished in {time.monotonic() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
