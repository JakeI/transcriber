"""Create-only installation of the read-only OpenCode summary checker."""

from __future__ import annotations

import json
from pathlib import Path
import sys

TOOL_NAME = "transcriber_validate_summary"
PLUGIN_NAME = "transcriber-summary-validation"


def ensure_checker(directory: Path) -> Path:
    """Install plugin metadata, preserving all existing/customized files.

    This installs infrastructure, not notes. The model receives only a
    string-in/diagnostics-out tool, never permission to run commands.
    """
    source = Path(__file__).resolve().parent
    target = directory / ".opencode" / "plugins" / PLUGIN_NAME
    target.mkdir(parents=True, exist_ok=True)
    files = {
        name: (source / "summary_plugin" / name).read_text(encoding="utf-8")
        for name in ("package.json", "index.mjs", "bridge.mjs")
    }
    files["runtime.json"] = json.dumps({
        "python": sys.executable,
        "validator": str(source / "summary_validation.py"),
    }, indent=2) + "\n"
    for name, content in files.items():
        try:
            with (target / name).open("x", encoding="utf-8") as handle:
                handle.write(content)
        except FileExistsError:
            pass
    return target
