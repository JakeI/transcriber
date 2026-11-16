#!/usr/bin/env python3
"""Generate Obsidian summaries for transcript notes using OpenCode AI agents.

Scans the transcripts folder for "Transcript from ..." notes that do not
yet have a summary (a summary note whose frontmatter `source` names the
transcript) and generates the summary by running an opencode agent with
the vault as its working directory.  The agent can read vault pages for
context, consult Zotero (if the MCP server is configured) and search the
web; it returns the summary markdown on stdout and this script writes the
note file.  There is no state: each run inspects the file system only.

A recording may contain several distinct meetings (the recorder forgot to
stop between them).  The agent detects this and reports one summary per
meeting, separated by a <<<NEW-MEETING>>> marker; each part carries its
own inferred START/END metadata lines and becomes its own note.

Safety rule: existing files are never modified or deleted.  A summary is
only ever written when the target file does not exist yet; anything already
in the vault is treated as read-only.

Configuration comes from the user-config YAML; legacy environment overrides:
- TRANSCRIPTS_DIR  folder with the transcript notes
- VAULT_DIR        Obsidian vault; the agent runs with it as working directory
- SUMMARY_MODEL    opencode model in provider/model form
- SUMMARY_AGENT    opencode agent id to use (default transcriber-summary;
                    set SUMMARY_AGENT=0 for a default-agent session outside the vault)
- SUMMARY_ZOTERO   set to 0 to not advertise the Zotero MCP tools in the prompt
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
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
import status
from summary_agent import ensure_agent
from summary_checker import TOOL_NAME, ensure_checker
from summary_validation import check_summary, parse_meetings, parse_timestamp, validate_meetings

TRANSCRIPT_PREFIX = "Transcript from "
SUMMARY_PREFIX = "Summary from "
VAULT_EXCLUDE_DIRS = {".obsidian", ".trash", ".git", ".smart-env"}
MAX_VAULT_PAGES = 6000
MAX_VAULT_TAGS = 300
MEETING_SEPARATOR = "<<<NEW-MEETING>>>"
DEFAULT_AGENT = "transcriber-summary"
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
        die(f"missing configuration: set the corresponding config.yaml setting or {name}")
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


def _frontmatter_block(text: str) -> str:
    """The frontmatter of a note without the --- delimiters ('' if absent)."""
    if not text.startswith("---"):
        return ""
    end = text.find("\n---", 3)
    if end == -1:
        return ""
    return text[3:end]


_TAG_NAME = r"[A-Za-z][A-Za-z0-9_/-]*"
_TAG_NAME_RE = re.compile(_TAG_NAME)
_BODY_TAG_RE = re.compile(r"(?<![\w#])#(" + _TAG_NAME + r")")


def _add_tag(tags: set[str], value: str) -> None:
    """Add a tag value if it is syntactically valid (leading # allowed)."""
    tag = value.strip().strip("\"'").lstrip("#").strip()
    if _TAG_NAME_RE.fullmatch(tag):
        tags.add(tag)


def _frontmatter_tags(block: str) -> set[str]:
    """Tags from `tag:`/`tags:` frontmatter keys (single value or YAML list)."""
    tags: set[str] = set()
    lines = block.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"(?i)^\s*tags?:\s*(.*)$", line)
        if not m:
            continue
        value = m.group(1).strip()
        if value.startswith("[") and value.endswith("]"):
            for item in value[1:-1].split(","):
                _add_tag(tags, item)
        elif value:
            _add_tag(tags, value)
        else:  # YAML multiline list: "- tag" on the following lines
            for cont in lines[i + 1:]:
                item = re.match(r"^\s*-\s*(.+?)\s*$", cont)
                if item:
                    _add_tag(tags, item.group(1))
                elif cont.strip():
                    break
    return tags


def _body_tags(body: str) -> set[str]:
    """Body hashtags outside code fences (markdown headings cannot match)."""
    tags: set[str] = set()
    segments = body.split("```")
    for i in range(0, len(segments), 2):  # even indices are outside code fences
        tags.update(m.group(1) for m in _BODY_TAG_RE.finditer(segments[i]))
    return tags


def collect_vault_tags(vault: Path) -> dict[str, int]:
    """Map every tag in the vault to the number of notes using it.

    Counts body hashtags (not markdown headings, not inside code fences)
    and `tag:`/`tags:` frontmatter values.  Hidden directories are skipped;
    unreadable files are ignored.
    """
    counts: dict[str, int] = {}
    if not vault.is_dir():
        LOG.warning("Vault folder not found: %s", vault)
        return counts
    for path in sorted(vault.rglob("*.md")):
        rel = path.relative_to(vault)
        if any(part in VAULT_EXCLUDE_DIRS or part.startswith(".")
               for part in rel.parts[:-1]):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            LOG.debug("Skipping unreadable file while collecting tags: %s", path)
            continue
        note_tags = _frontmatter_tags(_frontmatter_block(text))
        note_tags |= _body_tags(split_frontmatter(text)[1])
        for tag in note_tags:
            counts[tag] = counts.get(tag, 0) + 1
    return counts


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


def _format_vault_tags(vault_tags: dict[str, int] | None) -> str:
    """Tag list for the prompt, most used first, capped at MAX_VAULT_TAGS."""
    if not vault_tags:
        return "- (none yet)"
    ordered = sorted(vault_tags, key=lambda tag: (-vault_tags[tag], tag.lower()))
    lines = [f"- {tag} ({vault_tags[tag]})" for tag in ordered[:MAX_VAULT_TAGS]]
    if len(ordered) > MAX_VAULT_TAGS:
        lines.append(f"- (list truncated; {len(ordered) - MAX_VAULT_TAGS} "
                     "more tags exist)")
    return "\n".join(lines)


def build_prompt(vault_pages: list[str], transcript_body: str,
                 transcript_meta: dict[str, str] | None = None,
                 zotero: bool = True,
                 vault_tags: dict[str, int] | None = None) -> str:
    """Build the agent prompt.

    The agent runs inside the vault with read access to its pages, web
    search and (if configured) the Zotero MCP tools.  It answers with the
    summary markdown on stdout; the caller writes the note file, so the
    agent must not create or modify any files itself.
    """
    meta = transcript_meta or {}
    pages = "\n".join(f"- {p}" for p in vault_pages)
    tags = _format_vault_tags(vault_tags)
    recording_info = "\n".join(
        f"- {key}: {meta[key]}" for key in
        ("recorded", "start_time", "end_time", "duration", "participants",
         "language", "speech_model")
        if meta.get(key))
    zotero_section = """
## Zotero
A Zotero MCP server may be available (tools named `zotero_*`).  If the
transcript references literature, authors or papers and the vault does not
resolve them, look them up in Zotero to get titles, authors and years right.
If Zotero is not reachable, continue without it and note the uncertainty.
""" if zotero else ""
    return f"""Turn the meeting transcript at the end into one (or, only when the
recording clearly contains several distinct meetings, several) Obsidian
markdown summaries.

You are an unattended agent running inside the vault.  The vault's
AGENTS.md applies to you: treat every existing file as read-only, never
invent anything, and never ask questions — no user will answer.  If you
are not sure about something, say so explicitly in the summary instead of
guessing.  A short, correct answer beats a long, impressive one with an
error.

## What you may use
- Read any page in this vault for context: check how names of people,
  institutions and projects are actually spelled in existing notes before
  you mention them, and link related notes where relevant.
- Web search (`websearch`) and web fetch (`webfetch`): use them sparingly
  and only when you genuinely expect them to clarify or verify something
  (an acronym, a publication, a public project).  Never put transcript
  text or private content into search queries — search for public facts
  only.  Link public, relevant websites as plain markdown links.
{zotero_section}
## Output format
Output ONLY the summary markdown on stdout.  The caller writes the note;
only temporary scratch files under /tmp may be created or modified.
Start directly with the
"# ..." heading line, no preamble, no closing remarks, no wrapping code
fence.

Before returning the final response, call {TOOL_NAME} with the complete
draft in its text argument. Fix the errors it reports (each has a reason,
meeting/line location and repair hint), then check again. This is a
read-only syntax checker, not a file-writing tool or a factual verifier.
Return the checked summary, not analysis about what you intend to write.

A single meeting (the normal case) is one summary with no separators and
no START/END lines.  ONLY if the transcript clearly contains more than one
distinct meeting — a change of location, entirely different participants
or topics — split it: end each meeting's summary with a line containing
exactly {MEETING_SEPARATOR} and begin the next one.  Every separated part
MUST begin with two metadata lines giving your best inference of that
meeting's real start and end (the recording ended at the time given below,
so earlier meetings started earlier):
START: YYYY-MM-DD HH:MM
END: YYYY-MM-DD HH:MM
Never split on a mere pause or a change of speaker; only split when it is
clearly two meetings.  When in doubt, produce one summary.  Split or not:
each summary must look exactly like the summary of a standalone meeting
with its own times — never write "Part 2" or similar.

## Content
The following structure is a suggestion, not a rigid template.  Adapt it
to what the transcript actually contains and keep the note as short as the
content allows:
- `# <A descriptive title for the meeting>`
- `## Participants` — a markdown table with "Participant" and "Role / Notes"
  columns.  Identify speakers only from what the transcript supports.  Link
  a participant as [[First Last, Institution]] ONLY when you are confident
  the person and page name are right (check the vault page list below and,
  if needed, vault pages); otherwise write the name as plain text or leave
  it out — never guess a link.  If it can be distinguished, separate the
  people who actually took part from people who were only mentioned or
  discussed; do not present mentioned people as attendees.  If no
  participants can be identified, omit the section.
- `## Summary` — a short overview, at most 3-5 sentences.
- `## Details` — the most important points as concise bullet points, grouped
  by topic.  Name a person as responsible for a task only if the transcript
  says so; a task without an assignee is better than an invented one.

Omit any section that does not make sense for the content instead of
padding it with filler or speculation.  Trivial recordings may need only a
title and a few sentences.

## Accuracy
- Preserve meaning, uncertainty, criticism, humor and nuances.  Never
  invent facts, attendees, task owners, names, affiliations, citations or
  results you did not verify.
- Speech recognition may have mangled names and technical terms; correct a
  name only when the intended spelling is clear from the vault or context,
  otherwise keep it as heard and note the uncertainty if it matters.

## Obsidian rendering
The note is rendered by Obsidian, so you may use:
- mermaid diagrams (```mermaid blocks), e.g. a timeline when a meeting has
  many dates or deadlines;
- inline SVG, e.g. `<svg>...</svg>`, when a simple graphic genuinely helps;
- MathJax math (`$...$` / `$$...$$`) for formulas.
Use these only when they add real value — never for decoration.

## Final section (mandatory)
End every summary with a horizontal rule `---` followed by a section
titled `## AI-Kommentar` (for German summaries) or `## AI Comment` (for
English summaries) — clearly labelled so it cannot be confused with the
summary itself.  In it, in the summary's language: link the meeting to
related meetings and notes in the vault, comment on the results, highlight
open questions and potential issues, and suggest next steps or warn about
pitfalls ahead.  State uncertainty explicitly there as well.

## Style
Short, direct, to the point.  No filler phrases, no hedging beyond honest
uncertainty, no repetition, no concluding pleasantries, no exaggerated
politeness, no generic AI-sounding prose.  Prefer tight bullet points and
structured headings over prose.  Dates: YYYY-MM-DD.  Times: 24-hour HH:MM.
Whatever sections you keep: every date you mention must use the Obsidian
link syntax [[YYYY-MM-DD]], and people must be referenced as wiki links
[[...]] (matching vault page names where possible), never as plain text —
but only when the link is likely correct.

If existing vault tags (see the tag list at the end of this prompt) fit the
meeting, add a second-to-last line `TAGS: <comma-separated tags, without
leading #>` directly before the LANGUAGE line — only tags from that list,
never invented ones; omit the TAGS line entirely when none fit.

End your entire output with exactly one last line in this format:
LANGUAGE: <comma-separated ISO 639-1 codes of every language spoken in the meeting, e.g. "de" or "de, en">

Vault pages available for [[...]] links (names only):
{pages}

Existing vault tags (only these may be used in the TAGS line):
{tags}

Recording metadata:
{recording_info or "- (unknown)"}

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


_DATE = r"\d{4}-\d{2}-\d{2}"
_DATE_CONTEXT_RE = re.compile(
    r"\[\[[^\]\n]*\]\]"                # existing wiki link: never touched
    r"|`[^`\n]*`"                      # inline code: never touched
    r"|\]\([^)\n]*\)"                  # markdown link target: never touched
    r"|\[" + _DATE + r"\]"             # [2026-11-13]: delimiters replaced
    r"|\(" + _DATE + r"\)"             # (2026-11-13): delimiters replaced
    r"|(?<![\w\[-])" + _DATE + r"(?![\w\]-])"  # bare date: wrapped in [[...]]
)


def normalize_date_links(text: str) -> str:
    """Convert every date in the body to the Obsidian link [[YYYY-MM-DD]].

    Belt-and-suspenders because the model does not reliably comply.  Dates
    already inside [[...]] wiki links, in code fences, in inline code, in
    markdown link targets and inside longer tokens (2026-11-13T09:00,
    2026-11-130, 12026-11-13, 2026-11-13-14) are left untouched.  Running
    the function twice equals running it once.
    """
    segments = text.split("```")
    for i in range(0, len(segments), 2):  # even indices are outside code fences
        segments[i] = _DATE_CONTEXT_RE.sub(
            lambda m: m.group(0) if m.group(0).startswith(("[[", "`", "]("))
            else f"[[{m.group(0).strip('[]()')}]]",
            segments[i])
    return "```".join(segments)


def extract_languages(output: str) -> tuple[list[str], str]:
    """Pull the trailing 'LANGUAGE: de, en' line out of the model output."""
    lines = output.rstrip().splitlines()
    if lines and lines[-1].upper().startswith("LANGUAGE:"):
        codes = [c.strip().lower() for c in
                 lines[-1].split(":", 1)[1].split(",") if c.strip()]
        return sorted(set(codes)), "\n".join(lines[:-1]).rstrip()
    return [], output


def extract_tags(output: str, vault_tags: dict[str, int]) -> tuple[list[str], str]:
    """Pull the trailing 'TAGS: a, b' line out of the model output.

    The TAGS line, when present, sits directly before the final LANGUAGE
    line (or is the last line when no LANGUAGE line follows).  Tags are
    stripped of an optional leading #, deduplicated case-insensitively and
    validated against the vault's tag list: unknown or malformed tags are
    dropped (with an INFO log).  When a tag matches a vault tag
    case-insensitively, the vault's original casing is kept.
    """
    lines = output.rstrip().splitlines()
    index = None
    if lines and lines[-1].upper().startswith("TAGS:"):
        index = len(lines) - 1
    elif (len(lines) >= 2 and lines[-2].upper().startswith("TAGS:")
          and lines[-1].upper().startswith("LANGUAGE:")):
        index = len(lines) - 2
    if index is None:
        return [], output
    raw = lines[index].split(":", 1)[1] if ":" in lines[index] else ""
    vault_by_lower = {tag.lower(): tag for tag in vault_tags}
    tags: list[str] = []
    seen: set[str] = set()
    for item in raw.split(","):
        tag = item.strip().lstrip("#").strip()
        if not tag:
            continue
        if not _TAG_NAME_RE.fullmatch(tag):
            LOG.info("Dropping malformed tag from TAGS line: %r", tag)
            continue
        if tag.lower() in seen:
            continue
        if tag.lower() not in vault_by_lower:
            LOG.info("Dropping tag %r: not an existing vault tag", tag)
            continue
        seen.add(tag.lower())
        tags.append(vault_by_lower[tag.lower()])
    return tags, "\n".join(lines[:index]).rstrip()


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


def salvage_summary(output: str) -> str | None:
    """Recover the summary markdown the agent buried in its own commentary.

    Weak models sometimes answer with sentences about their validation
    before or after the actual markdown.  Only text the agent itself wrote
    is considered: everything from its first column-1 '# ' heading, or that
    text cut after its final LANGUAGE line when closing remarks trail the
    metadata.  A recovered fragment must pass the full syntax check, so
    nothing is invented, rewritten or reformatted; a response without any
    '# ' heading line cannot be salvaged and keeps failing normally.
    """
    match = re.search(r"^#\s+\S", output, re.MULTILINE)
    if match is None:
        return None
    candidate = output[match.start():].strip()
    candidates = [candidate]
    language = None
    for language in re.finditer(r"^LANGUAGE:\s*\S.*$", candidate, re.MULTILINE):
        pass  # keep the last occurrence
    if language is not None and language.end() < len(candidate):
        candidates.append(candidate[:language.end()].strip())
    for candidate in candidates:
        if check_summary(candidate)["valid"]:
            return candidate
    return None


def parse_opencode_events(raw: str) -> str:
    """Extract assistant text, not tool output; publish only counters/tool names."""
    texts = []
    steps = 0
    tokens = {"input": 0, "output": 0, "reasoning": 0}
    last_tool = None
    structured = False
    for line in raw.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue  # partial line during a heartbeat, or a legacy CLI banner
        if not isinstance(event, dict):
            continue
        if event.get("error"):
            raise RuntimeError("OpenCode: " + redact(json.dumps(event["error"])))
        kind = event.get("type")
        if not kind:
            continue
        structured = True
        part = event.get("part") or {}
        if kind == "error":
            raise RuntimeError("OpenCode reported an error: " + redact(str(event.get("message", "unknown error"))))
        if kind == "text":
            texts.append(part.get("text", ""))
        elif kind == "step_start":
            # Earlier turns may contain commentary before a tool call. Only
            # the final assistant turn is the summary, not those preambles.
            texts = []
        elif kind == "step_finish":
            steps += 1
            for key in tokens:
                tokens[key] += (part.get("tokens") or {}).get(key, 0)
        elif kind == "tool_use":
            last_tool = part.get("tool")
    status.item_progress("summarize", "summary agent running", progress=.08,
                         model_steps=steps, tokens=tokens, last_tool=last_tool)
    # Plain text is retained for compatible older clients/test executables.
    return "\n\n".join(texts) if structured else raw


def call_opencode(prompt: str, model: str, *, agent: str | None = None,
                  cwd: Path | None = None) -> str:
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
                            "(set summary.timeout_seconds, or use --timeout)") from None
    try:
        repairs = int(os.environ.get("SUMMARY_MAX_REPAIR_ATTEMPTS", "2"))
        if repairs < 0:
            raise ValueError
    except ValueError:
        raise RuntimeError("SUMMARY_MAX_REPAIR_ATTEMPTS must be a nonnegative integer") from None
    if cwd is None:
        workdir = env_path("OPENCODE_WORKDIR").expanduser().resolve()
        for key in ("VAULT_DIR", "TRANSCRIPTS_DIR"):
            if os.environ.get(key) and workdir.is_relative_to(Path(os.environ[key]).resolve()):
                raise RuntimeError("OPENCODE_WORKDIR must be outside the vault")
        workdir.mkdir(parents=True, exist_ok=True)
        cwd = workdir
    ensure_checker(cwd)
    started = time.monotonic()
    if agent:
        # OpenCode 2.3's `run --agent` resolves the agent against its default
        # (home) location, even with cwd=vault. Bind the location and agent
        # at session creation, then resume that exact session instead.
        if agent == DEFAULT_AGENT:
            ensure_agent(cwd)
    provider, separator, model_id = model.partition("/")
    if not separator:
        raise RuntimeError("SUMMARY_MODEL must use provider/model syntax")
    model_id, _, variant = model_id.partition("#")
    model_ref = {"providerID": provider, "id": model_id}
    if variant:
        model_ref["variant"] = variant
    payload = {
        "location": {"directory": str(cwd.resolve())},
        "model": model_ref, "title": "Transcriber summary",
        # Enforce read-only behavior even for an older/user-edited agent.
        "permissions": [
            {"action": action, "resource": "*", "effect": "deny"}
            for action in ("edit", "shell", "question", "subagent")
        ] + [{"action": TOOL_NAME, "resource": "*", "effect": "allow"}],
    }
    if agent:
        payload["agent"] = agent
    try:
        created = subprocess.run(
            [executable, "api", "post", "/api/session", "--data",
             json.dumps(payload)], cwd=str(cwd), capture_output=True,
            text=True, timeout=min(timeout, 30),
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"OpenCode session setup timed out within the {timeout:g}s summary budget. "
            "No note was written.") from None
    if created.returncode:
        raise RuntimeError(
            f"Cannot set up OpenCode agent {agent!r} in {cwd}:\n"
            + tool_error_output(created.stdout, created.stderr))
    try:
        session_id = json.loads(created.stdout)["data"]["id"]
        if not re.fullmatch(r"ses[a-zA-Z0-9_-]+", session_id):
            raise ValueError("invalid session id")
    except (ValueError, KeyError, TypeError):
        raise RuntimeError("OpenCode session setup returned no valid session ID") from None
    command = [executable, "run", "--session", session_id, "--format", "json"]
    status.item_progress("summarize", "starting summary agent", progress=.05,
                         session_id=session_id, agent=agent,
                         working_directory=str(cwd), model=model)
    for attempt in range(repairs + 1):
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise RuntimeError(f"OpenCode timed out after {timeout:g}s. No note was written.")
        output = _opencode_turn(command, prompt, cwd, remaining, timeout)
        report = check_summary(output)
        if not report["valid"]:
            recovered = salvage_summary(output)
            if recovered is not None:
                LOG.warning("Agent response mixed commentary with the summary; "
                            "keeping %s characters of the agent's own markdown",
                            len(recovered))
                status.item_progress("summarize", "recovered summary from agent response",
                                     progress=.08)
                output = recovered
                report = check_summary(output)
        if report["valid"]:
            return output
        reasons = "; ".join(
            f"{issue['message']} ({issue['hint']})" for issue in report["errors"])
        if attempt == repairs:
            raise RuntimeError(
                f"OpenCode returned an unusable summary ({reasons}) after "
                f"{attempt + 1} response(s). No note was written.\n"
                f"Preview: {redact(output[:400])}")
        LOG.warning("Summary syntax check failed; requesting correction %s/%s: %s",
                    attempt + 1, repairs, reasons)
        status.item_progress("summarize", "requesting summary syntax correction",
                             progress=.08, repair_attempt=attempt + 1,
                             validation_errors=report["errors"])
        prompt = (
            "Your previous response did not pass the summary syntax checker. "
            "Use the transcript and verified context already in this session. "
            "Correct every error below, call transcriber_validate_summary on the "
            "revised complete draft, and return ONLY the full corrected summary "
            "markdown (no preamble, analysis or closing remarks). The very first "
            "characters of your response must be '# ' — the level-1 title "
            "heading — and the last line must be the metadata. Write no "
            "sentence before or after the markdown, not even about validation, "
            "special characters or what you are about to do. Do not invent "
            "content or a generic title to hide a failure. If there is no useful "
            "summary, state that rather than fabricating one.\n"
            + json.dumps(report, ensure_ascii=False))
    raise AssertionError("unreachable")


def _opencode_turn(command: list[str], prompt: str, cwd: Path,
                   timeout: float, total_timeout: float) -> str:
    """One turn; all repair turns share one session and one total deadline."""
    LOG.debug("OpenCode command: %s (prompt supplied on stdin)", shlex.join(command))
    LOG.debug("OpenCode cwd=%s; timeout=%ss; prompt=%s UTF-8 bytes",
              cwd, timeout, len(prompt.encode("utf-8")))

    # Long transcripts + the vault listing can exceed Linux's per-argument
    # limit. OpenCode accepts stdin, so never put the prompt in argv or logs.
    started = time.monotonic()
    process = subprocess.Popen(
        command, cwd=str(cwd), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
    )
    status.item_progress("summarize", "waiting for summary model", progress=.08,
                         process_pid=process.pid, timeout_seconds=total_timeout)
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
                raise RuntimeError(f"OpenCode timed out after {total_timeout:g}s. "
                                   f"Try --timeout with a larger value.\n{detail}")
            try:
                stdout, stderr = process.communicate(
                    input=prompt if first else None, timeout=min(15, remaining),
                )
                break
            except subprocess.TimeoutExpired as exc:
                first = False
                partial_stdout = exc.stdout or b""
                if isinstance(partial_stdout, bytes):
                    partial_stdout = partial_stdout.decode("utf-8", errors="replace")
                parse_opencode_events(partial_stdout)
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
    output = clean_output(parse_opencode_events(stdout))
    return output


# ---------------------------------------------------------------------------
# Note writing
# ---------------------------------------------------------------------------


def format_compact_duration(seconds: float) -> str:
    """Duration as HHMMSS without separators, for file names."""
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}{m:02d}{s:02d}"


def meeting_stem(meeting: dict, transcript: Path) -> str:
    """File name stem for one meeting part.

    Without an agent-provided start time (the normal single-meeting case)
    the summary mirrors the transcript name; otherwise the inferred meeting
    start and duration name the note.
    """
    start = meeting.get("start")
    if start is None:
        return SUMMARY_PREFIX + transcript.stem[len(TRANSCRIPT_PREFIX):]
    end = meeting.get("end")
    duration = (end - start).total_seconds() if end and end > start else 0.0
    return (f"{SUMMARY_PREFIX}{start.strftime('%Y-%m-%d')} "
            f"{start.strftime('%H%M')} + {format_compact_duration(duration)}")


def build_summary_note(summary_body: str, transcript: Path,
                       day: str | None, languages: list[str],
                       model: str, start_time: str | None = None,
                       end_time: str | None = None,
                       transcriber_version: str | None = None,
                       tags: list[str] | None = None) -> str:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    up = f'"[[{day}]]"' if day else ""
    prev = f'"[[{transcript.stem}]]"'
    lang_line = f'languages: [{", ".join(languages)}]' if languages else None
    tag_line = "tags: transcripts/summary"
    if tags:
        merged = ["transcripts/summary"]
        seen = {"transcripts/summary"}
        for tag in tags:
            if tag.lower() not in seen:
                seen.add(tag.lower())
                merged.append(tag)
        tag_line = f"tags: [{', '.join(merged)}]"
    lines = [
        "---",
        "type: recording/summary",
        f'source: "{transcript.name}"',
        f"recorded: {day}" if day else "recorded: unknown",
        f"up: {up}" if up else None,
        f"prev: {prev}",
        f"start_time: {start_time}" if start_time else None,
        f"end_time: {end_time}" if end_time else None,
        lang_line,
        tag_line,
        f"generated: {now}",
        f"model: {model}",
        f"transcriber_version: {transcriber_version}" if transcriber_version else None,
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
                    "Configuration comes from user-config YAML with "
                    "environment overrides (see README).")
    p.add_argument("--limit", type=int, default=None,
                   help="only summarize the first N pending transcripts")
    p.add_argument("--config", type=Path, help="use this YAML configuration file")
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


def summary_sources(transcripts_dir: Path) -> dict[str, str]:
    """Map of summary note file name -> transcript it belongs to."""
    sources: dict[str, str] = {}
    if transcripts_dir.is_dir():
        for note in transcripts_dir.glob(f"{SUMMARY_PREFIX}*.md"):
            meta, _ = split_frontmatter(note.read_text(encoding="utf-8"))
            sources[note.name] = meta.get("source", "")
            LOG.debug("Existing summary: %s; source=%s", note.name, sources[note.name])
    return sources


def summarize_all(transcripts_dir: Path, vault: Path, model: str,
                  limit: int | None = None, dry_run: bool = False) -> int:
    if not transcripts_dir.is_dir():
        err(f"Transcripts folder not found: {transcripts_dir}")
        return 1

    agent = None if os.environ.get("SUMMARY_AGENT", DEFAULT_AGENT) == "0" \
        else os.environ.get("SUMMARY_AGENT", DEFAULT_AGENT)
    cwd = vault if agent else None
    zotero = os.environ.get("SUMMARY_ZOTERO", "1") != "0"

    LOG.debug("Scanning %s; vault=%s; model=%s; agent=%s; limit=%s; dry_run=%s",
              transcripts_dir, vault, model, agent, limit, dry_run)
    transcripts = sorted(p for p in transcripts_dir.glob("*.md")
                         if p.name.startswith(TRANSCRIPT_PREFIX))
    sources = summary_sources(transcripts_dir)
    pending: list[Path] = []
    for t in transcripts:
        mirror = transcripts_dir / (SUMMARY_PREFIX + t.name[len(TRANSCRIPT_PREFIX):])
        # A transcript is processed when a summary names it as `source` or
        # when the mirrored summary file exists (covers manually created
        # notes without frontmatter source).
        if t.name in sources.values() or mirror.exists():
            LOG.debug("Skip %s: summary already exists", t.name)
            continue
        LOG.debug("Pending %s: no summary names it as source", t.name)
        pending.append(t)

    log(f"{len(pending)} of {len(transcripts)} transcript(s) need a summary")
    if limit is not None:
        pending = pending[:limit]
    if dry_run:
        for t in pending:
            log(f"  would summarize: {t.name}")
        result(f"summaries: {len(pending)} (dry run)")
        return 0
    if not pending:
        status.step_started("summarize", {"total": 0})
        status.step_finished("summarize", ok=True)
        result("summaries: 0")
        return 0

    status.step_started("summarize", {
        "total": len(pending), "model": model, "agent": agent,
        "phase": "reading vault page names", "weight_unit": "transcript characters",
    })
    vault_pages = list_vault_pages(vault)
    vault_tags = collect_vault_tags(vault)
    log(f"vault context: {len(vault_pages)} page names, {len(vault_tags)} tag(s)")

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

    from transcriber import free_variant, sanitize_filename, version as transcriber_version

    version_str = transcriber_version()
    taken = set(p.name for p in transcripts_dir.glob("*.md"))
    done = 0
    processed = 0
    failed = 0
    weights = {t: max(1, t.stat().st_size) for t in pending}
    status.update({"summarize": {"total_weight": sum(weights.values()),
                                 "vault_pages": len(vault_pages),
                                 "vault_tags": len(vault_tags),
                                 "phase": "processing transcripts",
                                 "weight_unit": "transcript bytes"}})
    for t in pending:
        status.item_started("summarize", t.name, weight=weights[t],
                            timing_key=f"summarize:{model}")
        started = time.monotonic()
        written_before = done
        log(f"summarizing: {t.name}")
        try:
            meta, body = split_frontmatter(t.read_text(encoding="utf-8"))
            LOG.debug("Transcript body=%s chars; context=%s page names",
                      len(body), len(vault_pages))
            output = call_opencode(
                build_prompt(vault_pages, body, meta, zotero=zotero,
                             vault_tags=vault_tags),
                model, agent=agent, cwd=cwd)
            status.item_progress("summarize", "validating summary", progress=.95)
            meetings = parse_meetings(clean_output(output))
            problem = validate_meetings(meetings)
            if problem:
                raise RuntimeError(
                    f"OpenCode returned an unusable summary ({problem}). "
                    f"No note was written.\nPreview: {output[:800]}")
            day_default = None
            m = re.match(r"(\d{4}-\d{2}-\d{2})", meta.get("recorded", ""))
            if m:
                day_default = m.group(1)
            for meeting in meetings:
                tags, body_part = extract_tags(meeting["body"], vault_tags)
                languages, body_part = extract_languages(body_part)
                body_part = normalize_date_links(body_part)
                body_part = linkify_vault_pages(body_part, vault_pages)
                if not languages:
                    LOG.debug("No LANGUAGE line; using transcript language as fallback")
                    detected = meta.get("language", "")
                    if detected and detected != "auto":
                        languages = [detected]
                if meeting["start"] is not None:
                    day = meeting["start"].strftime("%Y-%m-%d")
                    start_time = meeting["start"].strftime("%H:%M")
                else:
                    day, start_time = day_default, meta.get("start_time") or None
                end_time = (meeting["end"].strftime("%H:%M")
                            if meeting["end"] else meta.get("end_time") or None)
                note = build_summary_note(
                    body_part, t, day, languages, model,
                    start_time=start_time, end_time=end_time,
                    transcriber_version=version_str, tags=tags or None)
                stem = meeting_stem(meeting, t)
                dest_path = free_variant(transcripts_dir,
                                         sanitize_filename(stem), taken)
                LOG.debug("Summary destination: %s", dest_path)
                status.item_progress("summarize", "writing summary", progress=.98,
                                     output=str(dest_path), meetings=len(meetings))
                # Exclusive creation prevents a concurrent run or a manual
                # note appearing during generation from being overwritten.
                try:
                    with dest_path.open("x", encoding="utf-8") as handle:
                        handle.write(note)
                except FileExistsError:
                    log(f"  skipped: {dest_path.name} appeared in the meantime")
                    continue
                done += 1
                log(f"  wrote: {dest_path.name} ({time.monotonic() - started:.1f}s)")
            processed += 1
            status.item_finished("summarize", ok=True, written=done - written_before)
        except Exception as exc:
            failed += 1
            message = redact(str(exc) or exc.__class__.__name__)
            LOG.error("Error summarizing %s after %.1fs: %s", t.name,
                      time.monotonic() - started, message, exc_info=VERBOSE)
            status.add_step_error("summarize", t.name, message)
            status.item_finished("summarize", ok=False, written=done - written_before)
            continue
    log(f"done: {done} summary note(s) written")
    result(f"summaries: {done}")
    if failed:
        err(f"{failed} summary generation(s) failed; missing summaries can be retried next run")
    status.step_finished("summarize", ok=not failed,
                         extra={"done": processed, "written": done, "total": len(pending),
                                "failed": failed})
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from config import ConfigError, configured_environment
    try:
        with configured_environment(args.config):
            return _main(args)
    except ConfigError as exc:
        print(f"error: configuration: {exc}", file=sys.stderr)
        return 2


def _main(args: argparse.Namespace) -> int:
    global VERBOSE
    VERBOSE = args.verbose
    configure(verbose=args.verbose, quiet=args.quiet)
    if args.timeout is not None:
        os.environ["SUMMARY_TIMEOUT"] = str(args.timeout)
    return summarize_all(env_path("TRANSCRIPTS_DIR"), env_path("VAULT_DIR"),
                          os.environ.get("SUMMARY_MODEL") or
                          die("missing configuration: set SUMMARY_MODEL "
                              "or summary.model in config.yaml"),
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
