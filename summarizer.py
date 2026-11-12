#!/usr/bin/env python3
"""Generate Obsidian summaries for transcript notes using OpenCode AI models.

Scans the transcripts folder for "Transcript from ..." notes that do not
yet have a matching "Summary from ..." note and generates the summary by
sending the transcript to an AI model through the `opencode` CLI.  There is
no state: each run inspects the file system only.

Safety rule: existing files are never modified or deleted.  A summary is
only ever written when the target file does not exist yet; anything already
in the vault is treated as read-only.

Configuration comes from environment variables (set in run.sh):
- TRANSCRIPTS_DIR  folder with the transcript notes
- VAULT_DIR        Obsidian vault, whose page names are given as link context
- SUMMARY_MODEL    opencode model in provider/model form
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from diagnostics import configure, redact

TRANSCRIPT_PREFIX = "Transcript from "
SUMMARY_PREFIX = "Summary from "
VAULT_EXCLUDE_DIRS = {".obsidian", ".trash", ".git", ".smart-env"}
MAX_VAULT_PAGES = 6000
LOG = logging.getLogger("recordings.summarizer")
VERBOSE = False


def log(msg: str) -> None:
    LOG.info(msg)


def result(msg: str) -> None:
    """Final count line; always printed, even in quiet mode."""
    print(msg, flush=True)


def err(msg: str) -> None:
    """Errors are always printed, even in quiet mode."""
    LOG.error(redact(msg))


def die(msg: str, code: int = 1) -> None:
    err(msg)
    sys.exit(code)


def env_path(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        die(f"missing configuration: set {name} (usually done in run.sh)")
    return Path(value)


# ---------------------------------------------------------------------------
# Vault context
# ---------------------------------------------------------------------------


def list_vault_pages(vault: Path) -> list[str]:
    """Relative file names of all markdown pages in the vault."""
    pages: list[str] = []
    if not vault.is_dir():
        LOG.warning("Vault folder not found: %s", vault)
        return pages
    for path in sorted(vault.rglob("*.md")):
        rel = path.relative_to(vault)
        if any(part in VAULT_EXCLUDE_DIRS or part.startswith(".")
               for part in rel.parts[:-1]):
            continue
        pages.append(str(rel.with_suffix("")))
        if len(pages) >= MAX_VAULT_PAGES:
            LOG.warning("Vault listing truncated at %s pages", MAX_VAULT_PAGES)
            break
    return pages


# ---------------------------------------------------------------------------
# Transcript parsing
# ---------------------------------------------------------------------------


def split_frontmatter(text: str) -> tuple[dict, str]:
    """Split a note into (frontmatter dict, body). Very small YAML subset."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    block = text[3:end].strip("\n")
    body = text[end + 4:].lstrip("\n")
    meta: dict[str, str] = {}
    for line in block.splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip().strip('"')
    return meta, body


def recorded_date(transcript_path: Path) -> str | None:
    """The YYYY-MM-DD the recording was made, from frontmatter."""
    meta, _ = split_frontmatter(
        transcript_path.read_text(encoding="utf-8"))
    for key in ("recorded", "transcribed"):
        value = meta.get(key, "")
        m = re.match(r"(\d{4}-\d{2}-\d{2})", value)
        if m:
            return m.group(1)
    return None


# ---------------------------------------------------------------------------
# Summary generation (opencode CLI)
# ---------------------------------------------------------------------------


def build_prompt(vault_pages: list[str], transcript_body: str) -> str:
    pages = "\n".join(f"- {p}" for p in vault_pages)
    return f"""You are turning a meeting transcript into an Obsidian markdown note.
Rules:
- Do not use any tools. Do not read, write or modify any files. Output text only.
- Write the summary in the same language as the transcript.
- Start your output directly with the "# ..." heading line. No preamble, no closing remarks, and do not wrap the note in a code fence.

The following structure is a suggestion, not a rigid template. Adapt it to
what the transcript actually contains and keep the note as short as the
content allows:
- `# <A descriptive title for the meeting>`
- `## Participants` - a markdown table with a "Participant" and a "Role / Notes" column. If a participant likely has a page in the vault, link them as [[First Last, Institution]] (matching the vault page list below, e.g. [[Jochen Illerhaus, IRS]]). If it can be distinguished, separate the people who actually took part from people who were only mentioned or discussed (e.g. two rows or a short note); do not present mentioned people as attendees. If no participants can be identified, omit the section.
- `## Summary` - a short overview, at most 3-5 sentences.
- `## Details` - the most important points as concise bullet points, grouped by topic. When a task, action item or responsibility comes up, only name a person if the transcript actually says who it is; it is fine to list a task without an assignee rather than inventing one.

Omit any section that does not make sense for the content instead of padding
it with filler or speculation. Never invent facts: if the transcript does not
say who attended a meeting, who is responsible for a task, or who a name
belongs to, leave it out or state the uncertainty briefly. A short note with
title and a few sentences is perfectly acceptable for trivial content.

Style: be short, direct and to the point. No filler phrases, no hedging, no
repetition, no concluding pleasantries. Prefer tight bullet points and structured
headings over prose.

Whatever sections you keep: every date you mention must use the Obsidian link
syntax [[YYYY-MM-DD]], and every person must be referenced as a wiki link
[[...]] (matching vault page names where possible), never as plain text.
Only include a mermaid diagram (```mermaid code block) if it genuinely adds value, e.g. a timeline for a meeting with many dates or deadlines.

End your output with exactly one last line in this format:
LANGUAGE: <comma-separated ISO 639-1 codes of every language spoken in the meeting, e.g. "de" or "de, en">

Vault pages available for [[...]] links (names only):
{pages}

Transcript to summarize:
<<<TRANSCRIPT
{transcript_body}
TRANSCRIPT>>>
"""


def linkify_vault_pages(text: str, vault_pages: list[str]) -> str:
    """Turn plain-text mentions of vault pages into [[wiki links]].

    Belt-and-suspenders in case the model outputs a person as plain text.
    Only pages that look like person/institution pages (contain whitespace)
    are linked, to avoid over-linking; text inside code fences is skipped.
    """
    linkable = sorted((p for p in vault_pages if " " in p and len(p) > 3),
                      key=len, reverse=True)
    if not linkable:
        return text
    segments = text.split("```")
    for i in range(0, len(segments), 2):  # even indices are outside code fences
        for page in linkable:
            pattern = re.compile(r"(?<!\[\[)(?<!\|)\b" + re.escape(page) + r"\b")
            segments[i] = pattern.sub(f"[[{page}]]", segments[i])
    return "```".join(segments)


def extract_languages(output: str) -> tuple[list[str], str]:
    """Pull the trailing 'LANGUAGE: de, en' line out of the model output."""
    lines = output.rstrip().splitlines()
    if lines and lines[-1].upper().startswith("LANGUAGE:"):
        codes = [c.strip().lower() for c in
                 lines[-1].split(":", 1)[1].split(",") if c.strip()]
        return sorted(set(codes)), "\n".join(lines[:-1]).rstrip()
    return [], output


def clean_output(raw: str) -> str:
    """Strip ANSI codes, progress lines and code fences from opencode output."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", raw)
    lines = text.splitlines()
    # Drop the 'run' banner lines like '> build · model-name'.
    while lines and (not lines[0].strip() or lines[0].lstrip().startswith(">")):
        lines.pop(0)
    text = "\n".join(lines).strip()
    # Remove one wrapping markdown fence, if the model added one.
    fence = re.match(r"^```[a-zA-Z]*\n(.*)\n```$", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    return text


def tool_error_output(stdout: str, stderr: str) -> str:
    """Keep both channels: the CLI may put its banner and error on different ones."""
    parts = []
    for name, output in (("stderr", stderr), ("stdout", stdout)):
        if output.strip():
            parts.append(f"{name}:\n{redact(output.strip())[-4000:]}")
    return "\n".join(parts) or "No output from OpenCode"


def call_opencode(prompt: str, model: str) -> str:
    binary = os.environ.get("OPENCODE_BIN") or "opencode"
    executable = shutil.which(binary)
    if executable is None:
        raise RuntimeError(f"OpenCode executable not found: {binary}. "
                           "Set OPENCODE_BIN or use run.sh to configure PATH.")
    try:
        timeout = float(os.environ.get("SUMMARY_TIMEOUT", ""))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError
    except ValueError:
        raise RuntimeError("SUMMARY_TIMEOUT must be a positive number of seconds "
                           "(set in run.sh, or use --timeout)") from None
    workdir = env_path("OPENCODE_WORKDIR").expanduser().resolve()
    for key in ("VAULT_DIR", "TRANSCRIPTS_DIR"):
        if os.environ.get(key) and workdir.is_relative_to(Path(os.environ[key]).resolve()):
            raise RuntimeError("OPENCODE_WORKDIR must be outside the vault")
    workdir.mkdir(parents=True, exist_ok=True)
    command = [executable, "run", "--model", model]
    LOG.debug("OpenCode command: %s (prompt supplied on stdin)", shlex.join(command))
    LOG.debug("OpenCode cwd=%s; timeout=%ss; prompt=%s UTF-8 bytes",
              workdir, timeout, len(prompt.encode("utf-8")))

    # Long transcripts + the vault listing can exceed Linux's per-argument
    # limit. OpenCode accepts stdin, so never put the prompt in argv or logs.
    started = time.monotonic()
    process = subprocess.Popen(
        command, cwd=workdir, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
    )
    first = True
    stderr_seen = 0
    try:
        while True:
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                process.kill()
                stdout, stderr = process.communicate()
                detail = redact(stderr.strip())[-8000:]
                LOG.debug("OpenCode timeout: stdout=%s chars; stderr=%s chars",
                          len(stdout), len(stderr))
                raise RuntimeError(f"OpenCode timed out after {timeout:g}s. "
                                   f"Try --timeout with a larger value.\n{detail}")
            try:
                stdout, stderr = process.communicate(
                    input=prompt if first else None, timeout=min(15, remaining),
                )
                break
            except subprocess.TimeoutExpired as exc:
                first = False
                partial = exc.stderr or b""
                if isinstance(partial, bytes):
                    partial = partial.decode("utf-8", errors="replace")
                if len(partial) > stderr_seen:
                    LOG.debug("OpenCode stderr: %s", redact(partial[stderr_seen:].strip()))
                    stderr_seen = len(partial)
                LOG.debug("Still waiting for OpenCode (%.1fs elapsed, %.1fs remaining)",
                          time.monotonic() - started,
                          max(0, timeout - (time.monotonic() - started)))
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()

    LOG.debug("OpenCode exited %s after %.1fs; stdout=%s chars; stderr=%s chars",
              process.returncode, time.monotonic() - started, len(stdout), len(stderr))
    if stderr[stderr_seen:].strip():
        LOG.debug("OpenCode stderr: %s", redact(stderr[stderr_seen:].strip()))
    if process.returncode != 0:
        # Some CLI/provider errors are printed to stdout instead of stderr.
        detail = tool_error_output(stdout, stderr)
        raise RuntimeError(f"OpenCode exited with {process.returncode}:\n{detail}")
    output = clean_output(stdout)
    if not re.match(r"^#\s+\S", output):
        detail = tool_error_output(output, stderr)
        raise RuntimeError("OpenCode returned no markdown summary (expected a # title). "
                           f"No note was written.\n{detail}")
    return output


# ---------------------------------------------------------------------------
# Note writing
# ---------------------------------------------------------------------------


def build_summary_note(summary_body: str, transcript: Path,
                       day: str | None, languages: list[str],
                       model: str) -> str:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    up = f'"[[{day}]]"' if day else ""
    prev = f'"[[{transcript.stem}]]"'
    lang_line = f'languages: [{", ".join(languages)}]' if languages else None
    lines = [
        "---",
        "type: recording/summary",
        f'source: "{transcript.name}"',
        f"recorded: {day}" if day else "recorded: unknown",
        f"up: {up}" if up else None,
        f"prev: {prev}",
        lang_line,
        "tags: transcripts/summary",
        f"generated: {now}",
        f"model: {model}",
        "---",
        "",
    ]
    return "\n".join(line for line in lines if line is not None) + summary_body + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate AI summaries for transcript notes via opencode. "
                    "Configuration comes from environment variables "
                    "(see module docstring).")
    p.add_argument("--limit", type=int, default=None,
                   help="only summarize the first N pending transcripts")
    p.add_argument("--dry-run", action="store_true",
                   help="only show what would be summarized")
    p.add_argument("--quiet", action="store_true",
                   help="suppress progress output; only print the final count")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="show debug diagnostics, tool errors, and tracebacks")
    p.add_argument("--timeout", type=float,
                   help="OpenCode timeout in seconds (overrides SUMMARY_TIMEOUT)")
    args = p.parse_args(argv)
    if args.quiet and args.verbose:
        p.error("--quiet and --verbose cannot be combined")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be at least 1")
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        p.error("--timeout must be positive and finite")
    return args


def summarize_all(transcripts_dir: Path, vault: Path, model: str,
                  limit: int | None = None, dry_run: bool = False) -> int:
    if not transcripts_dir.is_dir():
        err(f"Transcripts folder not found: {transcripts_dir}")
        return 1

    LOG.debug("Scanning %s; vault=%s; model=%s; limit=%s; dry_run=%s",
              transcripts_dir, vault, model, limit, dry_run)
    transcripts = sorted(p for p in transcripts_dir.glob("*.md")
                         if p.name.startswith(TRANSCRIPT_PREFIX))
    pending: list[tuple[Path, Path]] = []
    for t in transcripts:
        summary = transcripts_dir / (SUMMARY_PREFIX + t.name[len(TRANSCRIPT_PREFIX):])
        # Existing summaries are treated as read-only and never regenerated.
        if summary.exists():
            LOG.debug("Skip %s: summary already exists: %s", t.name, summary.name)
            continue
        LOG.debug("Pending %s: missing %s", t.name, summary.name)
        pending.append((t, summary))

    log(f"{len(pending)} of {len(transcripts)} transcript(s) need a summary")
    if limit is not None:
        pending = pending[:limit]
    if dry_run:
        for t, s in pending:
            log(f"  would summarize: {t.name} -> {s.name}")
        result(f"summaries: {len(pending)} (dry run)")
        return 0
    if not pending:
        result("summaries: 0")
        return 0

    vault_pages = list_vault_pages(vault)
    log(f"vault context: {len(vault_pages)} page names")

    if VERBOSE:
        binary = shutil.which(os.environ.get("OPENCODE_BIN") or "opencode")
        LOG.debug("Resolved OpenCode executable: %s", binary or "NOT FOUND")
        if binary:
            try:
                version = subprocess.run([binary, "--version"], capture_output=True,
                                         text=True, timeout=10)
                LOG.debug("OpenCode version (exit %s): %s", version.returncode,
                          redact((version.stdout or version.stderr).strip()))
            except (OSError, subprocess.SubprocessError) as exc:
                LOG.debug("Cannot read OpenCode version: %s", exc)

    done = 0
    failed = 0
    for t, summary in pending:
        started = time.monotonic()
        log(f"summarizing: {t.name}")
        try:
            meta, body = split_frontmatter(t.read_text(encoding="utf-8"))
            LOG.debug("Transcript body=%s chars; context=%s page names; destination=%s",
                      len(body), len(vault_pages), summary)
            day = None
            m = re.match(r"(\d{4}-\d{2}-\d{2})", meta.get("recorded", ""))
            if m:
                day = m.group(1)
            output = call_opencode(build_prompt(vault_pages, body), model)
            languages, output = extract_languages(output)
            output = linkify_vault_pages(output, vault_pages)
            if not languages:
                LOG.debug("No LANGUAGE line; using transcript language as fallback")
                detected = meta.get("language", "")
                if detected and detected != "auto":
                    languages = [detected]
            note = build_summary_note(output, t, day, languages, model)
            # Exclusive creation prevents a concurrent run or a manual note
            # appearing during generation from being overwritten.
            try:
                with summary.open("x", encoding="utf-8") as handle:
                    handle.write(note)
            except FileExistsError:
                log(f"  skipped: {summary.name} appeared in the meantime")
                continue
        except Exception as exc:
            failed += 1
            LOG.error("Error summarizing %s after %.1fs: %s", t.name,
                      time.monotonic() - started, redact(str(exc)), exc_info=VERBOSE)
            continue
        done += 1
        log(f"  wrote: {summary.name} ({time.monotonic() - started:.1f}s)")
    log(f"done: {done} summary note(s) written")
    result(f"summaries: {done}")
    if failed:
        err(f"{failed} summary generation(s) failed; missing summaries can be retried next run")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    global VERBOSE
    VERBOSE = args.verbose
    configure(verbose=args.verbose, quiet=args.quiet)
    if args.timeout is not None:
        os.environ["SUMMARY_TIMEOUT"] = str(args.timeout)
    return summarize_all(env_path("TRANSCRIPTS_DIR"), env_path("VAULT_DIR"),
                         os.environ.get("SUMMARY_MODEL") or
                         die("missing configuration: set SUMMARY_MODEL "
                             "(usually done in run.sh)"),
                         limit=args.limit, dry_run=args.dry_run)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        err("Interrupted")
        sys.exit(130)
    except Exception as exc:
        LOG.error("Summarizer failed: %s", redact(str(exc)), exc_info=VERBOSE)
        sys.exit(1)
