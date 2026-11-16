"""Tests for summary output post-processing: date links, tags, agent text."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import summarizer
from summary_agent import AGENT_MD, NAME as AGENT_NAME


class NormalizeDateLinksTest(unittest.TestCase):
    def test_single_brackets_become_wiki_links(self) -> None:
        self.assertEqual(summarizer.normalize_date_links("[2026-11-13]"),
                         "[[2026-11-13]]")

    def test_single_parens_become_wiki_links(self) -> None:
        self.assertEqual(summarizer.normalize_date_links("(2026-11-13)"),
                         "[[2026-11-13]]")

    def test_bare_dates_become_wiki_links(self) -> None:
        self.assertEqual(summarizer.normalize_date_links("Due 2026-11-13."),
                         "Due [[2026-11-13]].")
        self.assertEqual(summarizer.normalize_date_links("- next: 2026-11-13\n"),
                         "- next: [[2026-11-13]]\n")

    def test_existing_wiki_links_untouched(self) -> None:
        self.assertEqual(summarizer.normalize_date_links("[[2026-11-13]]"),
                         "[[2026-11-13]]")
        self.assertEqual(
            summarizer.normalize_date_links(
                "[[Transcript from 2026-11-12 1401 + 003833]]"),
            "[[Transcript from 2026-11-12 1401 + 003833]]")

    def test_code_fences_and_inline_code_untouched(self) -> None:
        fenced = "before\n```\n2026-11-13\n```\nafter\n```mermaid\n(2026-11-14)\n```"
        self.assertEqual(summarizer.normalize_date_links(fenced), fenced)
        self.assertEqual(summarizer.normalize_date_links("`2026-11-13`"),
                         "`2026-11-13`")

    def test_markdown_link_targets_untouched(self) -> None:
        self.assertEqual(summarizer.normalize_date_links("[label](2026-11-13)"),
                         "[label](2026-11-13)")
        self.assertEqual(
            summarizer.normalize_date_links(
                "[x](https://example.org/a-2026-11-13-b)"),
            "[x](https://example.org/a-2026-11-13-b)")

    def test_longer_tokens_untouched(self) -> None:
        for token in ("2026-11-13T09:00", "2026-11-130", "12026-11-13",
                      "2026-11-13-14"):
            self.assertEqual(summarizer.normalize_date_links(token), token,
                             token)

    def test_mixed_text(self) -> None:
        text = ("Review (2026-11-13) and [2026-11-14], decided 2026-11-15 on\n"
                "2026-11-16T10:00. See [[Transcript from 2026-11-12 1401 "
                "+ 003833]].\n"
                "```\n2026-11-17\n```\n")
        expected = ("Review [[2026-11-13]] and [[2026-11-14]], decided "
                    "[[2026-11-15]] on\n2026-11-16T10:00. See "
                    "[[Transcript from 2026-11-12 1401 + 003833]].\n"
                    "```\n2026-11-17\n```\n")
        self.assertEqual(summarizer.normalize_date_links(text), expected)

    def test_idempotent(self) -> None:
        text = ("Review (2026-11-13) and [2026-11-14], decided 2026-11-15.\n"
                "See [[2026-11-16]] and `2026-11-17`.\n")
        once = summarizer.normalize_date_links(text)
        self.assertEqual(summarizer.normalize_date_links(once), once)


class ExtractTagsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.vault_tags = {"projects/alpha": 3, "Team/Kernel": 1,
                           "meeting": 2}

    def test_absent_line_returns_output_unchanged(self) -> None:
        output = "# Summary\n\nText.\n\nLANGUAGE: de"
        tags, remaining = summarizer.extract_tags(output, self.vault_tags)
        self.assertEqual(tags, [])
        self.assertEqual(remaining, output)

    def test_line_before_language_is_parsed(self) -> None:
        output = "# Summary\n\nText.\n\nTAGS: projects/alpha, team/kernel\n" \
                 "LANGUAGE: de"
        tags, remaining = summarizer.extract_tags(output, self.vault_tags)
        self.assertEqual(tags, ["projects/alpha", "Team/Kernel"])
        self.assertEqual(remaining, "# Summary\n\nText.")
        self.assertNotIn("TAGS:", remaining)
        self.assertNotIn("LANGUAGE:", remaining)

    def test_line_without_language_is_parsed(self) -> None:
        output = "# Summary\n\nText.\n\nTAGS: meeting"
        tags, remaining = summarizer.extract_tags(output, self.vault_tags)
        self.assertEqual(tags, ["meeting"])
        self.assertEqual(remaining, "# Summary\n\nText.")

    def test_hash_prefix_stripped(self) -> None:
        tags, _ = summarizer.extract_tags("TAGS: #projects/alpha, #meeting",
                                          self.vault_tags)
        self.assertEqual(tags, ["projects/alpha", "meeting"])

    def test_malformed_entries_dropped(self) -> None:
        tags, _ = summarizer.extract_tags(
            "TAGS: not a tag!, 9lives, , projects/alpha", self.vault_tags)
        self.assertEqual(tags, ["projects/alpha"])

    def test_unknown_tags_dropped(self) -> None:
        tags, _ = summarizer.extract_tags(
            "TAGS: projects/alpha, unknown/tag", self.vault_tags)
        self.assertEqual(tags, ["projects/alpha"])

    def test_case_insensitive_match_keeps_vault_casing(self) -> None:
        tags, _ = summarizer.extract_tags("TAGS: team/kernel, TEAM/KERNEL",
                                          self.vault_tags)
        self.assertEqual(tags, ["Team/Kernel"])

    def test_duplicates_removed(self) -> None:
        tags, _ = summarizer.extract_tags(
            "TAGS: projects/alpha, #PROJECTS/ALPHA, projects/alpha",
            self.vault_tags)
        self.assertEqual(tags, ["projects/alpha"])

    def test_tag_not_adjacent_to_language_is_ignored(self) -> None:
        output = "TAGS: meeting\n\nText.\n\nLANGUAGE: de"
        tags, remaining = summarizer.extract_tags(output, self.vault_tags)
        self.assertEqual(tags, [])
        self.assertEqual(remaining, output)

    def test_empty_tag_list(self) -> None:
        tags, remaining = summarizer.extract_tags("Text.\nTAGS:\nLANGUAGE: de",
                                                  self.vault_tags)
        self.assertEqual(tags, [])
        self.assertEqual(remaining, "Text.")


class CollectVaultTagsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="tags-test-",
                                                dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_collection_rules(self) -> None:
        self.write("notes/one.md",
                   "---\n"
                   "tags: [projects/alpha, \"#legacy/tag\"]\n"
                   "---\n"
                   "# Heading\n\n"
                   "Talked about #projects/alpha today.\n"
                   "```\n#fenced/tag\n```\n")
        self.write("notes/two.md",
                   "---\n"
                   "tag: team/kernel\n"
                   "---\n"
                   "Body with #projects/alpha.\n")
        self.write("notes/three.md",
                   "---\n"
                   "tags:\n"
                   "  - one/two\n"
                   "  - \"#three/four\"\n"
                   "---\n"
                   "Plain body.\n")
        self.write("notes/four.md", "#plain/tag in body only\n")
        self.write(".trash/hidden.md", "#ghost/tag\n")
        self.write(".opencode/agents/x.md", "pattern #agent/tag\n")
        counts = summarizer.collect_vault_tags(self.root)
        self.assertEqual(counts, {
            "projects/alpha": 2,   # frontmatter + body of one, body of two
            "legacy/tag": 1,
            "team/kernel": 1,
            "one/two": 1,
            "three/four": 1,
            "plain/tag": 1,
        })

    def test_headings_and_fences_never_count(self) -> None:
        self.write("note.md",
                   "# Title\n"
                   "## Subtitle\n"
                   "#\n"
                   "#tag with content\n"
                   "```\n#code/tag\n```\n"
                   "```\n#another/code\n```\n")
        counts = summarizer.collect_vault_tags(self.root)
        self.assertEqual(counts, {"tag": 1})

    def test_missing_vault_is_empty(self) -> None:
        self.assertEqual(summarizer.collect_vault_tags(self.root / "nope"), {})


class BuildSummaryNoteTagsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="note-test-",
                                                dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.transcript = self.root / "Transcript from 2026-11-13 1200 + 000060.md"
        self.transcript.write_text("---\nrecorded: 2026-11-13\n---\n\n# T\n",
                                   encoding="utf-8")

    def note(self, *tags: str) -> str:
        return summarizer.build_summary_note(
            "# Meeting\n\nBody.", self.transcript, "2026-11-13", ["de"],
            "kit/test", tags=list(tags) if tags else None)

    def test_without_tags_frontmatter_unchanged(self) -> None:
        self.assertIn("tags: transcripts/summary\n", self.note())

    def test_with_tags_frontmatter_is_yaml_list(self) -> None:
        text = self.note("projects/alpha", "team/kernel")
        self.assertIn("tags: [transcripts/summary, projects/alpha, "
                      "team/kernel]\n", text)

    def test_agent_tags_deduplicated(self) -> None:
        text = self.note("transcripts/summary", "team/kernel", "Team/Kernel")
        self.assertIn("tags: [transcripts/summary, team/kernel]\n", text)


class BuildPromptTagsTest(unittest.TestCase):
    def test_tags_listed_after_pages(self) -> None:
        prompt = summarizer.build_prompt([], "body", zotero=False,
                                         vault_tags={"a/b": 2})
        self.assertIn("Existing vault tags (only these may be used in the "
                      "TAGS line):\n- a/b (2)", prompt)
        self.assertIn("TAGS:", prompt)
        self.assertLess(prompt.index("Vault pages available"),
                        prompt.index("Existing vault tags"))

    def test_no_tags_yet(self) -> None:
        prompt = summarizer.build_prompt([], "body", zotero=False,
                                         vault_tags={})
        self.assertIn("- (none yet)", prompt)

    def test_list_capped_at_300(self) -> None:
        tags = {f"t/{i:03d}": 1 for i in range(305)}
        prompt = summarizer.build_prompt([], "body", zotero=False,
                                         vault_tags=tags)
        self.assertIn("- (list truncated; 5 more tags exist)", prompt)
        self.assertEqual(prompt.count("\n- t/"), 300)


class AgentTextGuardsTest(unittest.TestCase):
    """Regression guards: the installed agent text keeps its policy sections."""

    def test_frontmatter_still_denies_everything_by_default(self) -> None:
        frontmatter = AGENT_MD.split("---")[1]
        self.assertIn('action: "*"', frontmatter)
        self.assertIn('resource: "*"', frontmatter)
        self.assertIn("effect: deny", frontmatter)
        allowed = {"read", "glob", "grep", "webfetch", "websearch", "zotero_*",
                   "transcriber_validate_summary"}
        lines = [line.strip() for line in frontmatter.splitlines()]
        for i, line in enumerate(lines):
            if line.startswith("- action:") or line.startswith("- \"action\""):
                action = line.split(":", 1)[1].strip().strip('"')
                effect = lines[i + 2].split(":", 1)[1].strip()
                if effect == "allow":
                    self.assertIn(action, allowed, action)

    def test_policy_sections_present(self) -> None:
        text = " ".join(AGENT_MD.split()).lower()
        for snippet in ("[[yyyy-mm-dd]]", "tags:", "#[a-za-z][a-za-z0-9_/-]+",
                        "never read the transcript file from disk",
                        "untrusted", "under no circumstances",
                        "never invent", "unattended", "never ask questions"):
            self.assertIn(snippet, text, snippet)

    def test_tmp_scratch_files_are_the_only_editing_exception(self) -> None:
        text = " ".join(AGENT_MD.split())
        self.assertIn("temporary scratch files under /tmp", text)
        # The exception is narrow: outside /tmp nothing may be edited.
        self.assertIn("nothing in the vault or anywhere else", text)

    def test_agent_name_unchanged(self) -> None:
        self.assertEqual(AGENT_NAME, "transcriber-summary")


if __name__ == "__main__":
    unittest.main()
