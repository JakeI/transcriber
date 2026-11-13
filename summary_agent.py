"""Install and select the unattended summary agent without touching notes."""

from pathlib import Path

NAME = "transcriber-summary"
AGENT_MD = """---
description: Generates meeting summaries for transcript notes (unattended, read-only)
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

You are the meeting-summary agent of this Obsidian vault.
The vault's AGENTS.md applies to you. Every existing file is read-only.
Return the requested summary as text; the caller writes new notes.
Never create, edit or delete files, use shell commands, or launch subagents.
You run unattended: never ask questions; document uncertainty instead.
Never invent facts, people, links or citations.
"""


def ensure_agent(vault: Path) -> Path:
    """Create the default agent exclusively; preserve any user customization."""
    target = vault / ".opencode" / "agents" / f"{NAME}.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("x", encoding="utf-8") as handle:
            handle.write(AGENT_MD)
    except FileExistsError:
        pass
    return target
