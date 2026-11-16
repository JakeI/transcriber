"""Shared syntax validation for agent-produced summary drafts.

Pure standard-library module: no file, vault, network or subprocess access.
The only I/O is the command-line entry point, which reads the draft from
stdin and writes a JSON report to stdout.

Contracts kept compatible with ``summarizer.py``:

- ``MEETING_SEPARATOR`` is the line that splits multi-meeting drafts.
- ``parse_timestamp(value)`` parses ``'YYYY-MM-DD HH:MM'`` (or any ISO
  datetime ``fromisoformat`` accepts) and returns ``None`` on garbage.
- ``parse_meetings(output)`` returns a list of dicts with ``start``/``end``
  (``datetime | None``) and a ``body`` string with the START/END metadata
  lines removed.  Unlike a naive line split, a separator line inside a code
  fence is content and does not split meetings.
- ``validate_meetings(meetings)`` returns the first blocking problem as a
  string (same wording as before) or ``None``.

``check_summary(text)`` reuses exactly those parser/validation rules and
adds syntax-only checks.  It returns a JSON-serializable report::

    {"valid": bool,
     "errors":   [{"code", "meeting", "line", "message", "hint"}, ...],
     "warnings": [...]}

``meeting`` is the 1-based meeting-part number (``None`` for whole-draft
problems); ``line`` is the 1-based line number in the checked draft.
Input longer than MAX_INPUT_BYTES is rejected with a single
``oversized-input`` error, and each diagnostics list is capped at
_MAX_ISSUES entries (a final ``truncated`` entry explains any cut).

Scope: syntax only.  No titles are invented, no facts are judged, tag
existence is the caller's business (only token syntax is checked here), a
missing LANGUAGE line and a missing AI-comment section are warnings because
the pipeline has fallbacks for both.  Metadata lines inside fenced code
blocks are content, not metadata.  Fences follow CommonMark rules: they
open on 3+ backticks or tildes (info string allowed) and close only on a
line of the same character, at least as long, without info text.  Because
extract_languages/extract_tags only recognize final metadata lines in
column 1, indented LANGUAGE/TAGS lines are flagged as errors
(``metadata-indentation``).
"""

from __future__ import annotations

import datetime as dt
import json
import re
import sys

__all__ = [
    "MEETING_SEPARATOR",
    "MAX_INPUT_BYTES",
    "check_summary",
    "main",
    "parse_meetings",
    "parse_timestamp",
    "validate_meetings",
]

MEETING_SEPARATOR = "<<<NEW-MEETING>>>"

#: CLI input cap; real drafts are far smaller, anything above is misuse.
MAX_INPUT_BYTES = 4 * 1024 * 1024

#: Maximum number of reported errors/warnings; keeps the JSON report well
#: under a 64 KiB bridge payload even in the worst case.
_MAX_ISSUES = 100

_TAG_NAME = r"[A-Za-z][A-Za-z0-9_/-]*"
_TAG_NAME_RE = re.compile(_TAG_NAME)

_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_START_RE = re.compile(r"(?i)^\s*START:\s*(.*)$")
_END_RE = re.compile(r"(?i)^\s*END:\s*(.*)$")
_LANGUAGE_RE = re.compile(r"(?i)^\s*LANGUAGE:\s*(.*)$")
_TAGS_RE = re.compile(r"(?i)^\s*TAGS:\s*(.*)$")
# The caller's extract_languages/extract_tags only recognize the final
# metadata lines when they start in column 1 (startswith on the raw line).
_LANGUAGE_COL_RE = re.compile(r"(?i)^LANGUAGE:\s*(.*)$")
_TAGS_COL_RE = re.compile(r"(?i)^TAGS:\s*(.*)$")
_INDENTED_META_RE = re.compile(r"(?i)^\s+(?:LANGUAGE|TAGS):")
_HEADING_RE = re.compile(r"^\s*#{1,6}(?:\s|$)")
_DIVIDER_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_TITLE_RE = re.compile(r"^#\s+\S")
_LANG_CODE_RE = re.compile(r"^[a-z]{2}$")
_AI_COMMENT_RE = re.compile(r"(?i)^\s*##\s*AI[-\s]?(Kommentar|Comment)\b")


# ---------------------------------------------------------------------------
# Parsing (shared by validate_meetings and check_summary)
# ---------------------------------------------------------------------------


def parse_timestamp(value: str) -> dt.datetime | None:
    """Parse an agent-provided 'YYYY-MM-DD HH:MM' line value."""
    try:
        return dt.datetime.fromisoformat(value.strip())
    except ValueError:
        return None


def _fence_marker(text: str) -> tuple[str, int, bool] | None:
    """Classify a line as a fence marker: ``(char, length, may_close)``.

    A fence opens on a line of 3+ backticks or tildes (info string
    allowed); it closes only on a line of the same character that is at
    least as long and carries no info text.  So a `````` fence may
    contain literal ``` lines.
    """
    m = _FENCE_RE.match(text)
    if not m:
        return None
    run = m.group(1)
    return run[0], len(run), m.group(2).strip() == ""


class _FenceState:
    """Shared code-fence state for the splitter and the checker."""

    __slots__ = ("char", "length", "open_at")

    def __init__(self) -> None:
        self.char: str | None = None
        self.length = 0
        self.open_at: int | None = None

    def inside(self) -> bool:
        return self.char is not None

    def feed(self, lineno: int, text: str) -> None:
        """Update the state with one line (call for every content line)."""
        marker = _fence_marker(text)
        if self.char is None:
            if marker:
                self.char, self.length = marker[0], marker[1]
                self.open_at = lineno
        elif (marker and marker[0] == self.char
              and marker[1] >= self.length and marker[2]):
            self.char = None
            self.length = 0
            self.open_at = None


def _fence_flags(lines: list[tuple[int, str]]) -> tuple[list[bool],
                                                        int | None]:
    """Per-line inside-fence flags and the opening line of an unclosed
    fence (``None`` when all fences are closed)."""
    state = _FenceState()
    flags: list[bool] = []
    for lineno, text in lines:
        flags.append(state.inside())
        state.feed(lineno, text)
    return flags, state.open_at


def _split_parts(text: str) -> list[dict]:
    """Split a draft into meeting parts at separator lines.

    Each part is ``{"lines": [(lineno, text), ...]}`` with 1-based
    absolute line numbers.  Lines whose stripped text equals the
    separator end a part - except inside a code fence (``` or ~~~), where
    the separator is content.  Empty parts are dropped, like in
    parse_meetings.  Each part owns its fences: a separator inside an
    open fence does not split, so fences never span parts.
    """
    parts: list[dict] = []
    lines: list[tuple[int, str]] = []
    state = _FenceState()
    for lineno, line in enumerate(text.splitlines(), 1):
        if not state.inside() and line.strip() == MEETING_SEPARATOR:
            parts.append({"lines": lines})
            lines = []
            state = _FenceState()
            continue
        lines.append((lineno, line))
        state.feed(lineno, line)
    parts.append({"lines": lines})
    return [part for part in parts
            if any(text.strip() for _, text in part["lines"])]


def parse_meetings(output: str) -> list[dict]:
    """Split the agent output into meeting parts.

    A single meeting is one part without metadata.  Multi-meeting outputs
    use the <<<NEW-MEETING>>> separator and each part may start with
    'START: ...' / 'END: ...' metadata lines, which are removed from the
    markdown body.  Later START/END lines in the prefix win.  A separator
    inside a code fence is content and does not split.
    """
    meetings: list[dict] = []
    for part in _split_parts(output):
        raw = "\n".join(text for _, text in part["lines"])
        lines = raw.strip().splitlines()
        meeting: dict = {"start": None, "end": None, "body": ""}
        while lines:
            m = _START_RE.match(lines[0])
            if m:
                meeting["start"] = parse_timestamp(m.group(1))
                lines.pop(0)
                continue
            m = _END_RE.match(lines[0])
            if m:
                meeting["end"] = parse_timestamp(m.group(1))
                lines.pop(0)
                continue
            break
        meeting["body"] = "\n".join(lines).strip()
        meetings.append(meeting)
    return meetings


def validate_meetings(meetings: list[dict]) -> str | None:
    """Return an error message if the parsed meetings cannot be written."""
    if not meetings:
        return "empty response"
    for i, meeting in enumerate(meetings, 1):
        if not re.match(r"^#\s+\S", meeting["body"]):
            return f"meeting part {i} has no '# title' line"
        if len(meetings) > 1 and (meeting["start"] is None
                                  or meeting["end"] is None):
            return (f"meeting part {i} lacks START/END metadata lines; "
                    "split summaries must state their times")
    return None


# ---------------------------------------------------------------------------
# check_summary
# ---------------------------------------------------------------------------


def _issue(code: str, meeting: int | None, line: int | None,
           message: str, hint: str) -> dict:
    return {"code": code, "meeting": meeting, "line": line,
            "message": message, "hint": hint}


def _check_part(part: dict, part_no: int, total: int,
                errors: list[dict], warnings: list[dict]) -> None:
    """Run all syntax checks for one meeting part."""
    lines: list[tuple[int, str]] = part["lines"]
    n = len(lines)

    # Fence state per line (a line "is fenced" when inside an open block).
    fenced, open_at = _fence_flags(lines)
    if open_at is not None:
        errors.append(_issue(
            "unclosed-fence", part_no, open_at,
            "code fence opened here is never closed",
            "Close the fenced block with a line of the same character "
            "(``` or ~~~) that is at least as long and has no info text; "
            "an unclosed fence swallows the rest of the part."))

    # Mirror parse_meetings: skip leading/trailing blank lines, then the
    # consecutive START/END prefix; everything after is the markdown body.
    first = 0
    while first < n and not lines[first][1].strip():
        first += 1
    last = n - 1
    while last >= 0 and not lines[last][1].strip():
        last -= 1

    i = first
    starts: list[tuple[int, str]] = []
    ends: list[tuple[int, str]] = []
    while i <= last:
        m = _START_RE.match(lines[i][1])
        if m:
            starts.append((lines[i][0], m.group(1).strip()))
            i += 1
            continue
        m = _END_RE.match(lines[i][1])
        if m:
            ends.append((lines[i][0], m.group(1).strip()))
            i += 1
            continue
        break
    body: list[tuple[int, str]] = lines[i:last + 1]
    bfenced = fenced[i:i + len(body)]

    # Trailing metadata, mirroring extract_languages/extract_tags: the
    # LANGUAGE line must be the last non-blank, non-fenced line starting
    # in column 1, and an optional TAGS line must sit directly above it
    # (or be the last such line when there is no LANGUAGE line).  Indented
    # metadata lines are not recognized by the caller at all.
    visible = [(k, lineno, text) for k, (lineno, text) in enumerate(body)
               if text.strip() and not bfenced[k]]
    lang: dict | None = None
    tags: dict | None = None
    if visible:
        k, lineno, text = visible[-1]
        m = _LANGUAGE_COL_RE.match(text)
        if m:
            lang = {"k": k, "lineno": lineno, "value": m.group(1).strip()}
        else:
            m = _TAGS_COL_RE.match(text)
            if m:
                tags = {"k": k, "lineno": lineno, "value": m.group(1).strip()}
    if lang is not None and lang["k"] > 0:
        lineno, text = body[lang["k"] - 1]
        if not bfenced[lang["k"] - 1]:
            m = _TAGS_COL_RE.match(text)
            if m:
                tags = {"k": lang["k"] - 1, "lineno": lineno,
                        "value": m.group(1).strip()}

    # START/END values, duplicates, order.
    start = parse_timestamp(starts[-1][1]) if starts else None
    end = parse_timestamp(ends[-1][1]) if ends else None
    for lineno, _ in starts[1:]:
        errors.append(_issue(
            "duplicate-start", part_no, lineno, "duplicate START line",
            "State START only once, as the first line of the part."))
    for lineno, _ in ends[1:]:
        errors.append(_issue(
            "duplicate-end", part_no, lineno, "duplicate END line",
            "State END only once, directly below the START line."))
    for lineno, value in starts:
        if parse_timestamp(value) is None:
            errors.append(_issue(
                "bad-timestamp", part_no, lineno,
                "START line has no valid timestamp",
                "Use 'START: YYYY-MM-DD HH:MM' (24-hour), e.g. "
                "'START: 2026-11-13 14:00'."))
    for lineno, value in ends:
        if parse_timestamp(value) is None:
            errors.append(_issue(
                "bad-timestamp", part_no, lineno,
                "END line has no valid timestamp",
                "Use 'END: YYYY-MM-DD HH:MM' (24-hour), e.g. "
                "'END: 2026-11-13 15:00'."))
    if start is not None and end is not None:
        if (start.tzinfo is None) != (end.tzinfo is None):
            errors.append(_issue(
                "bad-timestamp", part_no, ends[-1][0],
                "START and END use inconsistent timestamp formats",
                "Give both times in the same 'YYYY-MM-DD HH:MM' format."))
        elif end <= start:
            errors.append(_issue(
                "reversed-times", part_no, ends[-1][0],
                "END time is not after START time",
                "END must be later than START; check the date and "
                "24-hour times."))
    if total > 1 and (start is None or end is None):
        errors.append(_issue(
            "missing-times", part_no, lines[first][0],
            f"meeting part {part_no} lacks START/END metadata lines; "
            "split summaries must state their times",
            "Begin every separated part with 'START: YYYY-MM-DD HH:MM' "
            "and 'END: YYYY-MM-DD HH:MM'."))

    # Title, mirroring validate_meetings on the stripped body.
    body_first = next(((lineno, text) for lineno, text in body
                       if text.strip()), None)
    title_ok = (body_first is not None
                and _TITLE_RE.match(body_first[1].lstrip()) is not None)
    if not title_ok:
        later_title = any(
            _TITLE_RE.match(text.lstrip())
            for (lineno, text), is_fenced in zip(body, bfenced)
            if text.strip() and not is_fenced
            and (lineno, text) != body_first)
        errors.append(_issue(
            "no-title", part_no,
            body_first[0] if body_first else lines[first][0],
            f"meeting part {part_no} has no '# title' line",
            "Start the part directly with the '# <title>' heading line - "
            "no preamble or analysis before it." if later_title else
            "Begin the part with a '# <title>' heading line describing "
            "the meeting."))

    # Non-empty content after the title; metadata alone is not content.
    meta_ks = {entry["k"] for entry in (lang, tags) if entry is not None}
    stray_ks: set[int] = set()
    for k, lineno, text in visible:
        if _INDENTED_META_RE.match(text):
            stray_ks.add(k)
            errors.append(_issue(
                "metadata-indentation", part_no, lineno,
                "LANGUAGE/TAGS line is indented; the caller only "
                "recognizes it at the start of the line",
                "Remove the leading spaces so the line begins with "
                "'LANGUAGE:' or 'TAGS:' in column 1; otherwise it stays "
                "in the note body."))
            continue
        if _LANGUAGE_RE.match(text) and (lang is None or k != lang["k"]):
            stray_ks.add(k)
            errors.append(_issue(
                "metadata-order", part_no, lineno,
                "LANGUAGE line is not the last line of this meeting part",
                "Move 'LANGUAGE: <iso codes>' below all content, directly "
                "under the optional TAGS line; it is removed before the "
                "note is written."))
            continue
        if _TAGS_RE.match(text) and (tags is None or k != tags["k"]):
            stray_ks.add(k)
            errors.append(_issue(
                "metadata-order", part_no, lineno,
                "TAGS line is not directly before the final LANGUAGE line",
                "Put 'TAGS: <comma-separated tags>' on the line directly "
                "above the final LANGUAGE line, or as the last line when "
                "there is no LANGUAGE line."))
    for k, (lineno, text) in enumerate(body):
        if bfenced[k]:
            continue
        if _START_RE.match(text) or _END_RE.match(text):
            stray_ks.add(k)
            errors.append(_issue(
                "metadata-in-body", part_no, lineno,
                "START/END metadata line inside the markdown body",
                "START/END lines must be the first lines of the part, "
                "directly after the separator (or at the very top of a "
                "single meeting)."))
    if title_ok:
        rest: list[tuple[int, str]] = []
        for k, (lineno, text) in enumerate(body):
            if (not text.strip() or k in meta_ks or k in stray_ks
                    or (lineno, text) == body_first):
                continue
            if _FENCE_RE.match(text):
                continue  # bare fence marker line
            if bfenced[k]:
                rest.append((lineno, text))  # fenced content always counts
                continue
            if _HEADING_RE.match(text) or _DIVIDER_RE.match(text):
                continue  # headings and rules are structure, not content
            rest.append((lineno, text))
        if not rest:
            errors.append(_issue(
                "empty-body", part_no,
                body_first[0] if body_first else lines[first][0],
                f"meeting part {part_no} has no content after the "
                "'# title' line",
                "Add at least a paragraph, bullet point or fenced diagram "
                "below the title; headings, horizontal rules and metadata "
                "lines (START/END/TAGS/LANGUAGE) alone are not content."))

    # Warnings: fallbacks exist, so these never block the draft.
    if lang is None:
        warnings.append(_issue(
            "missing-language", part_no,
            visible[-1][1] if visible else lines[last][0],
            "no LANGUAGE line",
            "End the part with 'LANGUAGE: <comma-separated ISO 639-1 "
            "codes>' (e.g. 'LANGUAGE: de'); the transcript language is "
            "used as a fallback."))
    else:
        codes = [c.strip().lower() for c in lang["value"].split(",")
                 if c.strip()]
        if not codes or any(not _LANG_CODE_RE.fullmatch(c) for c in codes):
            warnings.append(_issue(
                "bad-language", part_no, lang["lineno"],
                "LANGUAGE value is not a comma-separated list of "
                "ISO 639-1 codes",
                "Use two-letter codes like 'de' or 'de, en'."))
    if tags is not None:
        tokens = [t.strip().lstrip("#").strip()
                  for t in tags["value"].split(",")]
        if any(t and not _TAG_NAME_RE.fullmatch(t) for t in tokens):
            warnings.append(_issue(
                "bad-tags", part_no, tags["lineno"],
                "TAGS line contains malformed tag token(s)",
                "Use comma-separated vault tags without spaces, like "
                "'projects/alpha, team/kernel'; invalid tokens are "
                "dropped by the caller."))
    if not any(_AI_COMMENT_RE.match(text)
               for (_lineno, text), is_fenced in zip(body, bfenced)
               if text.strip() and not is_fenced):
        warnings.append(_issue(
            "missing-ai-comment", part_no, None,
            "no '## AI-Kommentar' / '## AI Comment' section",
            "End the summary with '---' and a '## AI-Kommentar' (German) "
            "or '## AI Comment' (English) section before the final "
            "metadata lines."))


def _cap(entries: list[dict], kind: str) -> list[dict]:
    """Cap a diagnostics list; explain truncation without echoing content."""
    if len(entries) <= _MAX_ISSUES:
        return entries
    hidden = len(entries) - (_MAX_ISSUES - 1)
    return entries[:_MAX_ISSUES - 1] + [_issue(
        "truncated", None, None,
        f"{kind} list truncated: {hidden} further {kind} not shown "
        f"(cap {_MAX_ISSUES})",
        "Fix the reported issues and validate again.")]


def check_summary(text: str) -> dict:
    """Syntax-check an agent summary draft; returns a JSON-serializable dict.

    Expects the cleaned draft (as the caller gets it after stripping
    banners/fences), not raw tool output.  See the module docstring for
    the report shape and what is an error vs. a warning.  Input is capped
    at MAX_INPUT_BYTES; the error and warning lists are each capped at
    _MAX_ISSUES entries with a final explanation entry when truncated.
    """
    if len(text) > MAX_INPUT_BYTES:
        return {"valid": False, "warnings": [], "errors": [_issue(
            "oversized-input", None, None,
            f"input exceeds the {MAX_INPUT_BYTES}-byte limit",
            "Validate a shorter draft; the checker reads the whole draft "
            "into memory.")]}
    errors: list[dict] = []
    warnings: list[dict] = []
    if not text or not text.strip():
        errors.append(_issue(
            "empty", None, None, "empty response",
            "The agent produced no summary at all."))
        return {"valid": False, "errors": errors, "warnings": warnings}
    parts = _split_parts(text)
    if not parts:
        errors.append(_issue(
            "empty", None, None, "empty response",
            "The agent produced no summary at all."))
        return {"valid": False, "errors": errors, "warnings": warnings}
    for index, part in enumerate(parts):
        _check_part(part, index + 1, len(parts), errors, warnings)
    return {"valid": not errors,
            "errors": _cap(errors, "errors"),
            "warnings": _cap(warnings, "warnings")}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _emit(result: dict) -> None:
    json.dump(result, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")


def _misuse(message: str) -> int:
    _emit({"valid": False, "warnings": [], "errors": [
        _issue("misuse", None, None, message, "")]})
    return 2


def main(argv: list[str] | None = None) -> int:
    """CLI: read the draft from stdin, print the check_summary JSON report.

    Exit codes: 0 valid draft, 1 invalid draft, 2 internal misuse (any
    argument, oversized input or unreadable stdin).  Takes no arguments,
    runs no commands and never echoes the draft back.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv:
        return _misuse("summary_validation takes no arguments; "
                       "pipe the summary draft on stdin")
    try:
        data = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    except OSError:
        return _misuse("could not read the draft from stdin")
    if len(data) > MAX_INPUT_BYTES:
        return _misuse(f"input exceeds the {MAX_INPUT_BYTES}-byte limit")
    text = data.decode("utf-8-sig", errors="replace")
    try:
        result = check_summary(text)
    except Exception:
        return _misuse("internal validation error")
    _emit(result)
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
