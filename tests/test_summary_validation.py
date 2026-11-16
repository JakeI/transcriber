"""Tests for the shared summary draft syntax validator."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import unittest
from pathlib import Path

import summary_validation as sv

PROJECT = Path(__file__).resolve().parents[1]
# The CLI reads stdin only; prove it needs no files or paths by running it
# from a scratch directory instead of the project.
CLI_CWD = Path("/tmp/opencode")

VALID_SINGLE = """# Weekly Sync

## Summary
We discussed the schedule.

## Details
- Alice owns the build.

---

## AI-Kommentar
Siehe [[2026-11-10]].

TAGS: projects/alpha
LANGUAGE: de
"""

VALID_MULTI = """START: 2026-11-13 09:00
END: 2026-11-13 10:00
# First Meeting

Text.

---

## AI-Kommentar
Notiz.

LANGUAGE: de

<<<NEW-MEETING>>>
START: 2026-11-13 11:00
END: 2026-11-13 12:00
# Second Meeting

Text.

---

## AI-Kommentar
Notiz.

LANGUAGE: en
"""


def codes(result: dict, kind: str) -> list[str]:
    return [entry["code"] for entry in result[kind]]


def errors_of(result: dict, code: str) -> list[dict]:
    return [e for e in result["errors"] if e["code"] == code]


class ParseTimestampTest(unittest.TestCase):
    def test_valid_timestamp(self) -> None:
        self.assertEqual(sv.parse_timestamp("2026-11-13 14:30"),
                         dt.datetime(2026, 11, 13, 14, 30))

    def test_garbage_is_none(self) -> None:
        self.assertIsNone(sv.parse_timestamp("not a time"))
        self.assertIsNone(sv.parse_timestamp(""))
        self.assertIsNone(sv.parse_timestamp("2026-13-45 99:99"))


class ParseMeetingsTest(unittest.TestCase):
    def test_single_meeting_without_metadata(self) -> None:
        meetings = sv.parse_meetings("# Title\n\nBody.\n")
        self.assertEqual(len(meetings), 1)
        self.assertIsNone(meetings[0]["start"])
        self.assertIsNone(meetings[0]["end"])
        self.assertEqual(meetings[0]["body"], "# Title\n\nBody.")

    def test_prefix_metadata_removed_from_body(self) -> None:
        text = ("START: 2026-11-13 09:00\nEND: 2026-11-13 10:00\n"
                "# Title\n\nBody.\n")
        meetings = sv.parse_meetings(text)
        self.assertEqual(meetings[0]["start"],
                         dt.datetime(2026, 11, 13, 9, 0))
        self.assertEqual(meetings[0]["end"],
                         dt.datetime(2026, 11, 13, 10, 0))
        self.assertTrue(meetings[0]["body"].startswith("# Title"))

    def test_separator_splits_meetings(self) -> None:
        meetings = sv.parse_meetings("# A\n\nbody a\n\n  "
                                     f"{sv.MEETING_SEPARATOR}  \n# B\n")
        self.assertEqual(len(meetings), 2)
        self.assertTrue(meetings[0]["body"].startswith("# A"))
        self.assertTrue(meetings[1]["body"].startswith("# B"))

    def test_empty_parts_dropped(self) -> None:
        meetings = sv.parse_meetings(
            f"# A\n\n{sv.MEETING_SEPARATOR}\n\n{sv.MEETING_SEPARATOR}\n# B\n")
        self.assertEqual(len(meetings), 2)

    def test_separator_inside_fence_does_not_split(self) -> None:
        text = ("# Title\n\n```text\n" + sv.MEETING_SEPARATOR + "\n```\n\n"
                "Still one meeting.\n")
        self.assertEqual(len(sv.parse_meetings(text)), 1)

    def test_empty_output(self) -> None:
        self.assertEqual(sv.parse_meetings(""), [])
        self.assertEqual(sv.parse_meetings(f"{sv.MEETING_SEPARATOR}\n"), [])


class ValidateMeetingsTest(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertIsNone(sv.validate_meetings(
            [{"start": None, "end": None, "body": "# Title\n\nText."}]))
        self.assertIsNone(sv.validate_meetings(sv.parse_meetings(VALID_MULTI)))

    def test_empty_response(self) -> None:
        self.assertEqual(sv.validate_meetings([]), "empty response")

    def test_missing_title_wording(self) -> None:
        message = sv.validate_meetings(
            [{"start": None, "end": None, "body": "no heading"}])
        self.assertEqual(message, "meeting part 1 has no '# title' line")

    def test_multi_part_missing_times_wording(self) -> None:
        meetings = sv.parse_meetings(
            "START: 2026-11-13 09:00\nEND: 2026-11-13 10:00\n# A\n\nx\n\n"
            f"{sv.MEETING_SEPARATOR}\n# B\n\ny\n")
        message = sv.validate_meetings(meetings)
        self.assertIn("meeting part 2 lacks START/END", message)
        self.assertIn("must state their times", message)

    def test_single_part_may_omit_times(self) -> None:
        self.assertIsNone(sv.validate_meetings(
            [{"start": None, "end": None, "body": "# Title\n\nText."}]))


class FenceSyntaxTest(unittest.TestCase):
    def test_quadruple_fence_contains_backtick_fences_and_separator(self) -> None:
        text = ("# Title\n\n````md\n```\n" + sv.MEETING_SEPARATOR + "\n```\n"
                "\ninner\n````\n\nStill one meeting.\nLANGUAGE: de\n")
        # A ``` line and a separator line must not close or split inside a
        # ```` fence.
        self.assertEqual(len(sv.parse_meetings(text)), 1)
        result = sv.check_summary(text)
        self.assertEqual(result["errors"], [])
        self.assertTrue(result["valid"])

    def test_tilde_fence_is_supported(self) -> None:
        text = ("# Title\n\n~~~mermaid\ngraph TD\nA --> B\n~~~\n\n"
                "Content.\nLANGUAGE: de\n")
        result = sv.check_summary(text)
        self.assertEqual(result["errors"], [])
        self.assertTrue(result["valid"])

    def test_separator_inside_tilde_fence_does_not_split(self) -> None:
        text = ("# T\n\n~~~\n" + sv.MEETING_SEPARATOR + "\n~~~\n\nx\n"
                "LANGUAGE: de\n")
        self.assertEqual(len(sv.parse_meetings(text)), 1)
        self.assertTrue(sv.check_summary(text)["valid"])

    def test_wrong_character_does_not_close_fence(self) -> None:
        text = "# T\n\n```mermaid\nA\n~~~\nLANGUAGE: de\n"
        result = sv.check_summary(text)
        unclosed = errors_of(result, "unclosed-fence")
        self.assertEqual(len(unclosed), 1)
        self.assertEqual(unclosed[0]["line"], 3)

    def test_closing_fence_with_info_text_does_not_close(self) -> None:
        text = "# T\n\n```\nx\n``` yaml\ny\n```\n\nz\nLANGUAGE: de\n"
        result = sv.check_summary(text)
        self.assertEqual(codes(result, "errors"), [])
        self.assertTrue(result["valid"])

    def test_shorter_close_does_not_close_longer_fence(self) -> None:
        text = "# T\n\n````\nx\n```\ny\n````\n\nz\nLANGUAGE: de\n"
        result = sv.check_summary(text)
        self.assertEqual(codes(result, "errors"), [])
        self.assertTrue(result["valid"])

    def test_unclosed_tilde_fence_reported(self) -> None:
        text = "# T\n\n~~~\ndiagram\n\nContent.\nLANGUAGE: de\n"
        result = sv.check_summary(text)
        unclosed = errors_of(result, "unclosed-fence")
        self.assertEqual(len(unclosed), 1)
        self.assertEqual(unclosed[0]["line"], 3)


class SkeletonContentTest(unittest.TestCase):
    def test_heading_only_skeleton_is_empty_body(self) -> None:
        text = "# Title\n## Summary\n---\n## AI Comment\nLANGUAGE: en\n"
        result = sv.check_summary(text)
        self.assertEqual(codes(result, "errors"), ["empty-body"])
        self.assertIn("no content after the '# title' line",
                      result["errors"][0]["message"])

    def test_divider_only_is_empty_body(self) -> None:
        result = sv.check_summary("# Title\n\n---\n\nLANGUAGE: de\n")
        self.assertEqual(codes(result, "errors"), ["empty-body"])

    def test_fenced_mermaid_counts_as_content(self) -> None:
        text = ("# Title\n## Summary\n```mermaid\ntimeline\nA --> B\n```\n"
                "---\n## AI-Kommentar\nNotiz.\nLANGUAGE: de\n")
        result = sv.check_summary(text)
        self.assertEqual(result["errors"], [])
        self.assertTrue(result["valid"])

    def test_bullets_count_as_content(self) -> None:
        text = "# Title\n## Details\n- point one\n- point two\nLANGUAGE: de\n"
        result = sv.check_summary(text)
        self.assertEqual(result["errors"], [])
        self.assertTrue(result["valid"])

    def test_prose_counts_but_headings_and_rules_do_not(self) -> None:
        text = ("# Title\n## Summary\n---\nReal sentence here.\n"
                "LANGUAGE: de\n")
        self.assertEqual(codes(sv.check_summary(text), "errors"), [])


class IndentedMetaTest(unittest.TestCase):
    def test_indented_language_is_an_error(self) -> None:
        text = "# T\n\nContent.\n\n LANGUAGE: de\n"
        result = sv.check_summary(text)
        self.assertEqual(codes(result, "errors"), ["metadata-indentation"])
        self.assertEqual(result["errors"][0]["line"], 5)
        # The caller would not strip it, so the language fallback applies.
        self.assertIn("missing-language", codes(result, "warnings"))

    def test_indented_tags_above_language_is_an_error(self) -> None:
        text = "# T\n\nContent.\n\n TAGS: projects/alpha\nLANGUAGE: de\n"
        result = sv.check_summary(text)
        self.assertEqual(codes(result, "errors"), ["metadata-indentation"])
        self.assertEqual(result["errors"][0]["line"], 5)
        self.assertNotIn("missing-language", codes(result, "warnings"))

    def test_indented_metadata_inside_fence_is_content(self) -> None:
        text = "# T\n\n```\n LANGUAGE: de\n TAGS: x\n```\n\nx\nLANGUAGE: de\n"
        result = sv.check_summary(text)
        self.assertEqual(result["errors"], [])
        self.assertTrue(result["valid"])


class CapTest(unittest.TestCase):
    def test_error_list_capped_at_100_with_notice(self) -> None:
        text = "# T\n\n" + "LANGUAGE: x\n" * 150
        result = sv.check_summary(text)
        self.assertFalse(result["valid"])
        self.assertEqual(len(result["errors"]), 100)
        self.assertEqual(result["errors"][-1]["code"], "truncated")
        self.assertIn("further", result["errors"][-1]["message"])
        self.assertIn("not shown", result["errors"][-1]["message"])
        json.dumps(result)

    def test_warning_list_capped_and_valid_draft_stays_valid(self) -> None:
        part = "START: 2026-11-13 09:00\nEND: 2026-11-13 10:00\n# T\n\nx\n"
        text = ("\n\n" + sv.MEETING_SEPARATOR + "\n\n").join(
            part.replace("# T", f"# T{i}") for i in range(60))
        result = sv.check_summary(text)
        self.assertTrue(result["valid"])
        self.assertEqual(result["errors"], [])
        self.assertEqual(len(result["warnings"]), 100)
        self.assertEqual(result["warnings"][-1]["code"], "truncated")
        json.dumps(result)

    def test_oversized_input_rejected_without_parsing(self) -> None:
        result = sv.check_summary("x" * (sv.MAX_INPUT_BYTES + 1))
        self.assertFalse(result["valid"])
        self.assertEqual(result["warnings"], [])
        self.assertEqual(codes(result, "errors"), ["oversized-input"])
        json.dumps(result)


class CheckSummaryValidTest(unittest.TestCase):
    def assertValid(self, text: str, *, warnings: list[str] | None = None,
                    msg: str = "") -> None:
        result = sv.check_summary(text)
        self.assertEqual(result["errors"], [], msg or text[:80])
        if warnings is not None:
            self.assertEqual(codes(result, "warnings"), warnings, msg)

    def test_valid_single_meeting(self) -> None:
        self.assertValid(VALID_SINGLE, warnings=[])

    def test_valid_multi_meeting(self) -> None:
        self.assertValid(VALID_MULTI, warnings=[])

    def test_single_meeting_without_metadata(self) -> None:
        text = "# Title\n\nSome content.\n\n---\n\n## AI Comment\nNote.\n"
        self.assertValid(text, warnings=["missing-language"])

    def test_missing_ai_comment_is_warning_only(self) -> None:
        text = "# Title\n\nContent.\n\nLANGUAGE: de\n"
        self.assertValid(text, warnings=["missing-ai-comment"])

    def test_missing_language_is_warning_only(self) -> None:
        text = "# Title\n\nContent.\n"
        result = sv.check_summary(text)
        self.assertEqual(codes(result, "warnings"),
                         ["missing-language", "missing-ai-comment"])

    def test_metadata_alone_is_not_content(self) -> None:
        text = "# Title\n\nTAGS: projects/alpha\nLANGUAGE: de\n"
        result = sv.check_summary(text)
        self.assertEqual(codes(result, "errors"), ["empty-body"])

    def test_fenced_metadata_is_content_not_tags(self) -> None:
        text = ("# Title\n\n```text\nSTART: 2026-11-13 09:00\n"
                "END: 2026-11-13 10:00\nLANGUAGE: de\nTAGS: not a tag!\n```\n"
                "\nReal content.\n")
        self.assertValid(text, warnings=["missing-language",
                                         "missing-ai-comment"])

    def test_separator_inside_fence_is_content(self) -> None:
        text = ("# Title\n\n```text\n" + sv.MEETING_SEPARATOR + "\n```\n\n"
                "Second half of the same meeting.\n\nLANGUAGE: de\n")
        self.assertValid(text, warnings=["missing-ai-comment"])
        self.assertEqual(len(sv.parse_meetings(text)), 1)

    def test_single_meeting_with_start_end_allowed(self) -> None:
        text = ("START: 2026-11-13 09:00\nEND: 2026-11-13 10:00\n"
                "# Title\n\nContent.\n\nLANGUAGE: de\n")
        self.assertValid(text, warnings=["missing-ai-comment"])


class CheckSummaryInvalidTest(unittest.TestCase):
    def test_empty(self) -> None:
        for text in ("", "   \n\n  ", sv.MEETING_SEPARATOR + "\n"):
            result = sv.check_summary(text)
            self.assertEqual(codes(result, "errors"), ["empty"])
            self.assertEqual(result["errors"][0]["message"], "empty response")
            self.assertIsNone(result["errors"][0]["meeting"])

    def test_analysis_only_output(self) -> None:
        text = "Let me analyze the transcript step by step.\nMore thoughts.\n"
        result = sv.check_summary(text)
        self.assertEqual(codes(result, "errors"), ["no-title"])
        self.assertIn("'# <title>'", result["errors"][0]["hint"])

    def test_preamble_before_title(self) -> None:
        text = "Here is the summary you asked for:\n# Title\n\nContent.\n"
        result = sv.check_summary(text)
        self.assertEqual(codes(result, "errors"), ["no-title"])
        self.assertIn("preamble", result["errors"][0]["hint"].lower())
        self.assertEqual(result["errors"][0]["line"], 1)

    def test_title_only(self) -> None:
        result = sv.check_summary("# Title\n")
        self.assertEqual(codes(result, "errors"), ["empty-body"])
        self.assertIn("no content after the '# title' line",
                      result["errors"][0]["message"])

    def test_multi_part_missing_times(self) -> None:
        text = ("START: 2026-11-13 09:00\nEND: 2026-11-13 10:00\n# A\n\nx\n\n"
                f"{sv.MEETING_SEPARATOR}\n# B\n\ny\n")
        result = sv.check_summary(text)
        missing = errors_of(result, "missing-times")
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0]["meeting"], 2)
        self.assertEqual(
            missing[0]["message"],
            "meeting part 2 lacks START/END metadata lines; "
            "split summaries must state their times")

    def test_single_part_without_times_is_valid(self) -> None:
        self.assertEqual(codes(sv.check_summary("# T\n\nx\n"), "errors"), [])

    def test_malformed_timestamp(self) -> None:
        text = ("START: not a time\nEND: 2026-11-13 10:00\n"
                "# Title\n\nContent.\n")
        result = sv.check_summary(text)
        bad = errors_of(result, "bad-timestamp")
        self.assertEqual(len(bad), 1)
        self.assertEqual(bad[0]["line"], 1)
        self.assertIn("START", bad[0]["message"])

    def test_malformed_end_timestamp(self) -> None:
        text = ("START: 2026-11-13 09:00\nEND: yesterday\n"
                "# Title\n\nContent.\n")
        result = sv.check_summary(text)
        bad = errors_of(result, "bad-timestamp")
        self.assertEqual([e["line"] for e in bad], [2])

    def test_reversed_times(self) -> None:
        text = ("START: 2026-11-13 10:00\nEND: 2026-11-13 09:00\n"
                "# Title\n\nContent.\n")
        result = sv.check_summary(text)
        self.assertEqual(codes(result, "errors"), ["reversed-times"])
        self.assertEqual(errors_of(result, "reversed-times")[0]["line"], 2)

    def test_equal_times_rejected(self) -> None:
        text = ("START: 2026-11-13 09:00\nEND: 2026-11-13 09:00\n"
                "# Title\n\nContent.\n")
        self.assertEqual(codes(sv.check_summary(text), "errors"),
                         ["reversed-times"])

    def test_duplicate_start_and_end(self) -> None:
        text = ("START: 2026-11-13 09:00\nSTART: 2026-11-13 10:00\n"
                "END: 2026-11-13 11:00\nEND: 2026-11-13 12:00\n"
                "# Title\n\nContent.\n")
        result = sv.check_summary(text)
        self.assertEqual([e["line"] for e in errors_of(result,
                                                      "duplicate-start")],
                         [2])
        self.assertEqual([e["line"] for e in errors_of(result,
                                                      "duplicate-end")],
                         [4])
        # parse_meetings keeps the last value, check_summary agrees.
        self.assertEqual(sv.parse_meetings(text)[0]["start"],
                         dt.datetime(2026, 11, 13, 10, 0))

    def test_start_end_in_body_not_prefix(self) -> None:
        text = ("# Title\n\nContent.\n\nSTART: 2026-11-13 09:00\n"
                "END: 2026-11-13 10:00\n\nMore.\n")
        result = sv.check_summary(text)
        in_body = errors_of(result, "metadata-in-body")
        self.assertEqual([e["line"] for e in in_body], [5, 6])
        # parse_meetings also leaves them in the body.
        self.assertIn("START:", sv.parse_meetings(text)[0]["body"])

    def test_start_end_inside_fence_is_content(self) -> None:
        text = ("# Title\n\n```\nSTART: 2026-11-13 09:00\nEND: junk\n```\n"
                "\nContent.\n")
        result = sv.check_summary(text)
        self.assertEqual(codes(result, "errors"), [])

    def test_language_not_last_line(self) -> None:
        text = "# Title\n\nContent.\n\nLANGUAGE: de\nExtra text.\n"
        result = sv.check_summary(text)
        self.assertEqual(codes(result, "errors"), ["metadata-order"])
        self.assertEqual(result["errors"][0]["line"], 5)

    def test_tags_not_adjacent_to_language(self) -> None:
        text = "# Title\n\nContent.\n\nTAGS: projects/alpha\n\nLANGUAGE: de\n"
        result = sv.check_summary(text)
        self.assertEqual(codes(result, "errors"), ["metadata-order"])
        self.assertEqual(result["errors"][0]["line"], 5)

    def test_tags_after_language(self) -> None:
        text = "# Title\n\nContent.\n\nLANGUAGE: de\nTAGS: projects/alpha\n"
        result = sv.check_summary(text)
        self.assertEqual(codes(result, "errors"), ["metadata-order"])

    def test_unclosed_fence(self) -> None:
        text = "# Title\n\n```mermaid\ntimeline\n    A --> B\nLANGUAGE: de\n"
        result = sv.check_summary(text)
        unclosed = errors_of(result, "unclosed-fence")
        self.assertEqual(len(unclosed), 1)
        self.assertEqual(unclosed[0]["line"], 3)


class CheckSummaryWarningsTest(unittest.TestCase):
    def test_malformed_tag_tokens_are_warnings(self) -> None:
        text = ("# Title\n\nContent.\n\n---\n\n## AI-Kommentar\nNotiz.\n\n"
                "TAGS: #projects/alpha, Team/Kernel, unknown/tag, "
                "projects/alpha, not a tag!, 9lives\nLANGUAGE: de\n")
        result = sv.check_summary(text)
        self.assertEqual(result["errors"], [])
        self.assertEqual(codes(result, "warnings"), ["bad-tags"])
        self.assertTrue(result["valid"])

    def test_wellformed_but_unknown_tags_not_judged(self) -> None:
        # Existence in the vault is the caller's business.
        text = ("# Title\n\nContent.\n\nTAGS: unknown/tag, "
                "Team/Kernel\nLANGUAGE: de\n")
        result = sv.check_summary(text)
        self.assertEqual(result["errors"], [])
        self.assertNotIn("bad-tags", codes(result, "warnings"))

    def test_malformed_language_codes_are_warnings(self) -> None:
        text = "# Title\n\nContent.\n\nLANGUAGE: german, de-DE\n"
        result = sv.check_summary(text)
        self.assertEqual(result["errors"], [])
        self.assertEqual(codes(result, "warnings"),
                         ["bad-language", "missing-ai-comment"])
        self.assertTrue(result["valid"])

    def test_empty_language_value(self) -> None:
        text = "# Title\n\nContent.\n\nLANGUAGE:\n"
        result = sv.check_summary(text)
        self.assertEqual(result["errors"], [])
        self.assertIn("bad-language", codes(result, "warnings"))


class CheckSummaryShapeTest(unittest.TestCase):
    def test_json_serializable_and_shape(self) -> None:
        result = sv.check_summary("# T\n\nx\n")
        json.dumps(result)
        self.assertEqual(set(result), {"valid", "errors", "warnings"})
        self.assertTrue(result["valid"])

    def test_error_entries_have_all_fields(self) -> None:
        result = sv.check_summary("no heading at all\n")
        json.dumps(result)
        for entry in result["errors"] + result["warnings"]:
            self.assertEqual(set(entry),
                             {"code", "meeting", "line", "message", "hint"})
            self.assertIsInstance(entry["code"], str)
            self.assertIsInstance(entry["message"], str)
            self.assertIsInstance(entry["hint"], str)
        error = result["errors"][0]
        self.assertEqual(error["meeting"], 1)
        self.assertEqual(error["line"], 1)

    def test_meeting_numbers_are_one_based(self) -> None:
        text = (f"# A\n\nx\n\n{sv.MEETING_SEPARATOR}\n"
                "# T\n\nLANGUAGE: de\nExtra.\n")
        result = sv.check_summary(text)
        self.assertEqual(
            {(e["code"], e["meeting"]) for e in result["errors"]},
            {("metadata-order", 2),
             ("missing-times", 1), ("missing-times", 2)})

    def test_no_draft_text_echoed_in_messages(self) -> None:
        marker = "PRIVATE-MARKER-should-not-appear"
        text = (f"# Title\n\nThe secret is {marker}.\n\nLANGUAGE: de\n"
                "Extra.\n")
        dumped = json.dumps(sv.check_summary(text))
        self.assertNotIn(marker, dumped)


class ConsistencyWithLegacyTest(unittest.TestCase):
    CORPUS = [
        VALID_SINGLE,
        VALID_MULTI,
        "# Title\n\nContent.\n",
        "# Title\n\nContent.\n\nLANGUAGE: de\n",
        "",
        "   \n",
        sv.MEETING_SEPARATOR + "\n",
        "no heading at all\n",
        "Preamble.\n# Title\n\nContent.\n",
        "# Title\n",
        "START: 2026-11-13 09:00\nEND: 2026-11-13 10:00\n# A\n\nx\n\n"
        f"{sv.MEETING_SEPARATOR}\n# B\n\ny\n",
        "START: 2026-11-13 09:00\nEND: 2026-11-13 10:00\n# A\n\nx\n\n"
        f"{sv.MEETING_SEPARATOR}\nSTART: bad\nEND: 2026-11-13 12:00\n"
        "# B\n\ny\n",
        "START: 2026-11-13 10:00\nEND: 2026-11-13 09:00\n# T\n\nx\n",
        "START: 2026-11-13 09:00\nSTART: 2026-11-13 10:00\n# T\n\nx\n",
        "# T\n\nx\n\nSTART: 2026-11-13 09:00\n",
        "# T\n\nx\n\nLANGUAGE: de\nExtra.\n",
        "# T\n\n```mermaid\ntimeline\nA --> B\nLANGUAGE: de\n",
        "# T\n\n```text\n" + sv.MEETING_SEPARATOR + "\n```\n\nx\n",
        "# Title\n## Summary\n---\n## AI Comment\nLANGUAGE: en\n",
        "# Title\n## Summary\n```mermaid\ntimeline\nA --> B\n```\n"
        "LANGUAGE: de\n",
        "# Title\n\n````md\n```\n" + sv.MEETING_SEPARATOR + "\n```\n"
        "\ninner\n````\n\nStill one meeting.\nLANGUAGE: de\n",
        "# Title\n\n~~~mermaid\ngraph TD\nA --> B\n~~~\n\nx\nLANGUAGE: de\n",
        "# T\n\n```mermaid\nA\n~~~\nLANGUAGE: de\n",
        "# T\n\nContent.\n\n LANGUAGE: de\n",
        "# T\n\nContent.\n\n TAGS: projects/alpha\nLANGUAGE: de\n",
    ]

    def test_legacy_problem_implies_check_error(self) -> None:
        for text in self.CORPUS:
            with self.subTest(draft=text[:40]):
                legacy = sv.validate_meetings(sv.parse_meetings(text))
                result = sv.check_summary(text)
                if legacy is not None:
                    self.assertFalse(result["valid"],
                                     f"legacy: {legacy}")
                self.assertEqual(result["valid"], not result["errors"])
                json.dumps(result)


class CliTest(unittest.TestCase):
    def run_cli(self, stdin: str, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(PROJECT / "summary_validation.py"), *args],
            input=stdin, capture_output=True, text=True, timeout=120,
            cwd=CLI_CWD)

    def test_valid_draft_exits_zero(self) -> None:
        proc = self.run_cli(VALID_SINGLE)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        result = json.loads(proc.stdout)
        self.assertTrue(result["valid"])

    def test_invalid_draft_exits_one(self) -> None:
        proc = self.run_cli("no heading at all\n")
        self.assertEqual(proc.returncode, 1)
        result = json.loads(proc.stdout)
        self.assertFalse(result["valid"])
        self.assertEqual(result["errors"][0]["code"], "no-title")

    def test_empty_stdin_exits_one(self) -> None:
        proc = self.run_cli("")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(json.loads(proc.stdout)["errors"][0]["code"],
                         "empty")

    def test_arguments_are_misuse_exit_two(self) -> None:
        for args in (["--help"], ["draft.md"], ["-"]):
            with self.subTest(args=args):
                proc = self.run_cli(VALID_SINGLE, *args)
                self.assertEqual(proc.returncode, 2)
                result = json.loads(proc.stdout)
                self.assertEqual(result["errors"][0]["code"], "misuse")
                self.assertFalse(result["valid"])

    def test_oversized_input_is_misuse_exit_two(self) -> None:
        big = "# T\n\n" + "x" * (sv.MAX_INPUT_BYTES + 1)
        proc = self.run_cli(big)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(json.loads(proc.stdout)["errors"][0]["code"],
                         "misuse")

    def test_cli_does_not_echo_the_draft(self) -> None:
        marker = "PRIVATE-MARKER-never-echo"
        proc = self.run_cli("# Title\n\nSecret " + marker + ".\n\n"
                            "LANGUAGE: de\nExtra.\n")
        self.assertEqual(proc.returncode, 1)
        self.assertNotIn(marker, proc.stdout)
        self.assertNotIn(marker, proc.stderr)

    def test_module_main_function(self) -> None:
        import io
        from unittest import mock

        class FakeStdin:
            def __init__(self, data: bytes) -> None:
                self.buffer = io.BytesIO(data)

        out = io.StringIO()
        with mock.patch.object(sv.sys, "stdin", FakeStdin(b"# T\n\nx\n")), \
                mock.patch.object(sv.sys, "stdout", out):
            code = sv.main([])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out.getvalue())["valid"])

        out = io.StringIO()
        with mock.patch.object(sv.sys, "stdin", FakeStdin(b"no heading\n")), \
                mock.patch.object(sv.sys, "stdout", out):
            code = sv.main([])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out.getvalue())["errors"][0]["code"],
                         "no-title")

        with mock.patch.object(sv.sys, "argv",
                               [sv.__name__, "draft.md"]), \
                mock.patch.object(sv.sys, "stdout", out):
            code = sv.main()
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
