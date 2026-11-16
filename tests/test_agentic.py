"""Tests for the agentic summarizer: agent config, meeting splits, sources."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]

# Fake opencode: records its arguments, prints a configurable response and
# rejects prompts not sent on stdin.
FAKE_OPENCODE = r'''
import json, os, sys
from pathlib import Path
if "--version" in sys.argv:
    print("opencode-test 1.0")
    sys.exit(0)
if sys.argv[1:4] == ["api", "post", "/api/session"]:
    data = json.loads(sys.argv[sys.argv.index("--data") + 1])
    assert data["location"]["directory"] == str(Path.cwd())
    assert Path(".opencode/agents/transcriber-summary.md").is_file()
    assert data["permissions"][0] == {"action": "edit", "resource": "*", "effect": "deny"}
    Path(os.environ["FAKE_ARGS"] + "-setup").write_text(json.dumps(data))
    print(json.dumps({"data": {"id": "ses_fixture_summary"}}))
    sys.exit(0)
prompt = sys.stdin.read()
Path(os.environ["FAKE_ARGS"]).write_text(" ".join(sys.argv[1:]) + f"\nstdin={len(prompt)}")
if os.environ.get("FAKE_REPAIR"):
    import time
    trace = Path(os.environ["FAKE_ARGS"] + "-turns")
    turns = json.loads(trace.read_text()) if trace.exists() else []
    turns.append({"argv": sys.argv[1:], "prompt": prompt})
    trace.write_text(json.dumps(turns))
    time.sleep(float(os.environ.get("FAKE_TURN_DELAY", "0")))
    mode = os.environ["FAKE_REPAIR"]
    if mode == "chatter":
        print("Validation passes now. The issue was the special characters in"
              " the title. Let me return the full heading line no preamble"
              " corrected summary document .")
        print()
        print("# Buried fixture summary")
        print()
        print("A useful summary.")
        print()
        print("LANGUAGE: en")
    elif mode == "wrapped":
        print("# Wrapped fixture summary")
        print()
        print("A useful summary.")
        print()
        print("LANGUAGE: en")
        print("That is the complete corrected summary document.")
    elif mode == "skeleton":
        print("Here is my analysis. The special characters are fine now.")
        print()
        print("# Skeleton title")
        print()
        print("## Sections")
        print()
        print("---")
        print()
        print("## AI Comment")
        print("LANGUAGE: en")
    elif len(turns) == 1 or mode == "always":
        print("Now I have strong context. Let me confirm who is present.")
    else:
        assert "title" in prompt.lower() and "hint" in prompt
        assert "<<<TRANSCRIPT" not in prompt  # reuse the session, not the whole prompt
        print("# Corrected fixture summary\n\nA useful summary.\nLANGUAGE: en")
    sys.exit(0)
if "FAIL_THIS_REQUEST" in prompt:
    sys.exit(7)
output_file = os.environ.get("FAKE_OUTPUT")
if output_file and Path(output_file).exists():
    sys.stdout.write(Path(output_file).read_text(encoding="utf-8"))
else:
    print("# Fixture summary")
    print()
    print("A short note.")
    print()
    print("LANGUAGE: de")
'''


class AgenticTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="agentic-test-", dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.vault = self.root / "vault"
        self.notes = self.vault / "transcriptions"
        self.notes.mkdir(parents=True)
        self.fake = self.root / "opencode"
        self.fake.write_text(f"#!{sys.executable}\n" + FAKE_OPENCODE, encoding="utf-8")
        self.fake.chmod(0o700)
        self.args_file = self.root / "opencode-args"
        self.output_file = self.root / "opencode-output"
        self.env = {
            "PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"],
            "XDG_CONFIG_HOME": str(self.root / "config"),
            "TRANSCRIPTS_DIR": str(self.notes), "VAULT_DIR": str(self.vault),
            "SUMMARY_MODEL": "kit/fake", "SUMMARY_TIMEOUT": "20",
            "OPENCODE_BIN": str(self.fake), "OPENCODE_WORKDIR": str(self.root / "w"),
            "FAKE_ARGS": str(self.args_file), "FAKE_OUTPUT": str(self.output_file),
            "TRANSCRIBER_STATUS_FILE": str(self.root / "status.json"),
        }

    def transcript(self, start: str = "17:50", end: str = "17:51") -> Path:
        path = self.notes / "Transcript from 2026-10-26 1750 + 000021.md"
        path.write_text(
            "---\n"
            'source: "rec.mp3"\n'
            "recorded: 2026-10-26 17:50\n"
            "duration: \"00:00:21\"\n"
            f"start_time: {start}\n"
            f"end_time: {end}\n"
            "transcriber_version: v0.3\n"
            "language: de\n"
            "---\n\n# Recording\n\nPrivate fixture content\n", encoding="utf-8")
        return path

    def run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(PROJECT / "run.py"), "--no-monitor", "--no-cleanup",
             "--step", "summarize",
             "--verbose", *args],
            cwd=self.root, env=self.env, capture_output=True, text=True, timeout=60)

    def test_agent_config_created_and_used(self) -> None:
        self.transcript()
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        agent_file = self.vault / ".opencode" / "agents" / "transcriber-summary.md"
        self.assertTrue(agent_file.is_file())
        text = agent_file.read_text(encoding="utf-8")
        self.assertIn("effect: deny", text)
        self.assertIn("zotero_*", text)
        self.assertNotIn("action: edit", text)
        self.assertTrue((self.notes / "Summaries.base").is_file())
        argv = self.args_file.read_text(encoding="utf-8")
        self.assertIn("--session ses_fixture_summary", argv)
        import json
        setup = json.loads(Path(str(self.args_file) + "-setup").read_text())
        self.assertEqual(setup["agent"], "transcriber-summary")
        self.assertEqual(setup["location"]["directory"], str(self.vault))
        # The agent runs with the vault as working directory.
        self.assertIn(str(self.vault), result.stderr)

    def test_customized_agent_is_preserved(self) -> None:
        self.transcript()
        path = self.vault / ".opencode/agents/transcriber-summary.md"
        path.parent.mkdir(parents=True)
        original = "---\nmode: all\n---\nUser instructions. Do not replace.\n"
        path.write_text(original)
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(path.read_text(), original)

    def test_invalid_response_gets_precise_feedback_in_the_same_session(self) -> None:
        self.transcript()
        self.env["FAKE_REPAIR"] = "once"
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        import json
        turns = json.loads(Path(str(self.args_file) + "-turns").read_text())
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0]["argv"], turns[1]["argv"])
        self.assertIn("--session", turns[1]["argv"])
        self.assertIn("hint", turns[1]["prompt"])
        self.assertIn("line", turns[1]["prompt"])
        self.assertIn("Corrected fixture summary", next(self.notes.glob("Summary*.md")).read_text())
        setup = json.loads(Path(str(self.args_file) + "-setup").read_text())
        self.assertIn({"action": "transcriber_validate_summary", "resource": "*",
                       "effect": "allow"}, setup["permissions"])

    def test_persistent_invalid_response_exhausts_bounded_repairs_without_a_note(self) -> None:
        self.transcript()
        self.env.update(FAKE_REPAIR="always", SUMMARY_MAX_REPAIR_ATTEMPTS="2")
        result = self.run_cli()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        import json
        turns = json.loads(Path(str(self.args_file) + "-turns").read_text())
        self.assertEqual(len(turns), 3)
        self.assertIn("No note was written", result.stdout)
        self.assertIn("title", result.stdout)
        self.assertEqual(list(self.notes.glob("Summary*.md")), [])

    def test_all_repair_turns_share_the_timeout_budget(self) -> None:
        self.transcript()
        self.env.update(FAKE_REPAIR="always", FAKE_TURN_DELAY="0.4", SUMMARY_TIMEOUT="0.6")
        result = self.run_cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn("timed out after 0.6s", result.stdout)
        self.assertEqual(list(self.notes.glob("Summary*.md")), [])

    def test_commentary_around_the_summary_is_salvaged(self) -> None:
        self.transcript()
        self.env["FAKE_REPAIR"] = "chatter"
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        import json
        turns = json.loads(Path(str(self.args_file) + "-turns").read_text())
        self.assertEqual(len(turns), 1)  # no wasted repair turn
        summary = next(self.notes.glob("Summary*.md")).read_text()
        self.assertIn("Buried fixture summary", summary)
        self.assertNotIn("Validation passes now", summary)
        self.assertNotIn("Let me return", summary)

    def test_remarks_after_the_metadata_are_salvaged(self) -> None:
        self.transcript()
        self.env["FAKE_REPAIR"] = "wrapped"
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        summary = next(self.notes.glob("Summary*.md")).read_text()
        self.assertIn("Wrapped fixture summary", summary)
        self.assertNotIn("That is the complete", summary)

    def test_buried_heading_only_skeleton_still_fails(self) -> None:
        self.transcript()
        self.env.update(FAKE_REPAIR="skeleton", SUMMARY_MAX_REPAIR_ATTEMPTS="2")
        result = self.run_cli()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        import json
        turns = json.loads(Path(str(self.args_file) + "-turns").read_text())
        self.assertEqual(len(turns), 3)
        self.assertIn("No note was written", result.stdout)
        self.assertEqual(list(self.notes.glob("Summary*.md")), [])

    def test_single_summary_carries_times_and_version(self) -> None:
        self.transcript()
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        summary = self.notes / "Summary from 2026-10-26 1750 + 000021.md"
        self.assertTrue(summary.is_file())
        text = summary.read_text(encoding="utf-8")
        self.assertIn("start_time: 17:50", text)
        self.assertIn("end_time: 17:51", text)
        self.assertRegex(text, r"transcriber_version: \S+")
        self.assertIn('prev: "[[Transcript from 2026-10-26 1750 + 000021]]"', text)
        self.assertIn("languages: [de]", text)

    def test_multi_meeting_split_creates_separate_notes(self) -> None:
        transcript = self.transcript()
        self.output_file.write_text(
            "START: 2026-10-26 17:00\n"
            "END: 2026-10-26 17:15\n"
            "# First meeting\n\nContent one.\n\n"
            "LANGUAGE: de\n"
            "<<<NEW-MEETING>>>\n"
            "START: 2026-10-26 19:30\n"
            "END: 2026-10-26 19:45\n"
            "# Second meeting\n\nContent two.\n\n"
            "LANGUAGE: de, en\n",
            encoding="utf-8")
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        first = self.notes / "Summary from 2026-10-26 1700 + 001500.md"
        second = self.notes / "Summary from 2026-10-26 1930 + 001500.md"
        self.assertTrue(first.is_file(), result.stdout + result.stderr)
        self.assertTrue(second.is_file())
        one = first.read_text(encoding="utf-8")
        two = second.read_text(encoding="utf-8")
        self.assertIn("# First meeting", one)
        self.assertNotIn("<<<NEW-MEETING>>>", one)
        self.assertNotIn("START:", one)
        self.assertIn('source: "Transcript from 2026-10-26 1750 + 000021.md"', one)
        self.assertIn('prev: "[[Transcript from 2026-10-26 1750 + 000021]]"', one)
        self.assertIn("up: \"[[2026-10-26]]\"", one)
        self.assertIn("start_time: 17:00", one)
        self.assertIn("start_time: 19:30", two)
        self.assertIn("languages: [de, en]", two)
        self.assertEqual(one.count("<<<NEW-MEETING>>>"), 0)
        self.assertEqual(transcript.read_text(encoding="utf-8").count("# First"), 0)

    def test_split_without_times_is_rejected(self) -> None:
        transcript = self.transcript()
        self.output_file.write_text(
            "# First meeting\n\nA.\n<<<NEW-MEETING>>>\n# Second meeting\n\nB.\n",
            encoding="utf-8")
        result = self.run_cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn("lacks START/END", result.stdout)
        self.assertEqual(list(self.notes.glob("Summary*.md")), [])
        self.assertTrue(transcript.is_file())

    def test_tags_and_dates_from_agent_output_land_in_the_note(self) -> None:
        self.transcript()
        # Two existing vault tags; the agent may only use these.
        (self.vault / "Project Alpha.md").write_text(
            "---\ntags: [projects/alpha, Team/Kernel]\n---\n\n# Project Alpha\n",
            encoding="utf-8")
        self.output_file.write_text(
            "# Fixture summary\n\n"
            "Follow-up on 2026-11-12, decided [2026-11-13] and "
            "(2026-11-14) planned.\n"
            "Related: [[Transcript from 2026-11-12 1401 + 003833]].\n\n"
            "TAGS: #projects/alpha, Team/Kernel, unknown/tag, "
            "projects/alpha, not a tag!\n"
            "LANGUAGE: de\n",
            encoding="utf-8")
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        summary = self.notes / "Summary from 2026-10-26 1750 + 000021.md"
        self.assertTrue(summary.is_file())
        text = summary.read_text(encoding="utf-8")
        # Frontmatter: valid tags in the YAML list, vault casing, deduped.
        self.assertIn("tags: [transcripts/summary, projects/alpha, "
                      "Team/Kernel]", text)
        body = text.split("---", 2)[2]
        # Body: every date is a wiki link, whatever format the model used.
        self.assertIn("[[2026-11-12]]", body)
        self.assertIn("[[2026-11-13]]", body)
        self.assertIn("[[2026-11-14]]", body)
        self.assertNotIn("(2026-11-14)", body)
        self.assertNotIn("[[[", body)
        # Dates inside an existing wiki link are untouched.
        self.assertIn("[[Transcript from 2026-11-12 1401 + 003833]]", body)
        self.assertNotIn("[[[[", body)

    def test_summary_source_marks_transcript_processed(self) -> None:
        transcript = self.transcript()
        # A summary with a different name but the right `source` counts.
        other = self.notes / "Summary from 2026-10-26 1700 + 001500.md"
        other.write_text(
            "---\ntype: recording/summary\n"
            f'source: "{transcript.name}"\n'
            'prev: "[[Transcript from 2026-10-26 1750 + 000021]]"\n'
            "---\n\n# Manually split summary\n", encoding="utf-8")
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("summaries: 0", result.stdout)
        self.assertNotIn("summarizing", result.stdout)
        self.assertTrue(other.is_file())


if __name__ == "__main__":
    unittest.main()
