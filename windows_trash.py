"""Explicit Windows-only recycling bridge. Never fall back to unlink or Linux trash."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess

from diagnostics import redact


def windows_path(path: Path) -> str:
    absolute = path.absolute()
    if not re.match(r"^/mnt/[a-zA-Z]/", str(absolute)):
        raise RuntimeError("Not a local Windows drive path; recording kept")
    result = subprocess.run(["wslpath", "-w", str(absolute)],
                            capture_output=True, text=True, check=True, timeout=10)
    converted = result.stdout.strip()
    if not re.match(r"^[a-zA-Z]:\\", converted):
        raise RuntimeError("Windows path is not on a local drive; recording kept")
    return converted


def recycle_recording(path: Path, expected_hash: str, size: int, cutoff) -> None:
    """Recycle exactly one verified file; require explicit native confirmation."""
    if path.is_symlink():
        raise RuntimeError("Refusing to recycle a recording symlink")
    target = windows_path(path)
    script = windows_path(Path(__file__).with_name("recycle_windows.ps1"))
    powershell = shutil.which("powershell.exe")
    if powershell is None:
        fallback = Path("/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
        if not fallback.is_file():
            raise RuntimeError("Windows PowerShell not available; recording kept")
        powershell = str(fallback)
    payload = {"path": target, "sha256": expected_hash, "size_bytes": size,
               "cutoff_utc": cutoff.isoformat()}
    try:
        result = subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-STA", "-File", script],
            input=json.dumps(payload, ensure_ascii=True), capture_output=True,
            text=True, encoding="utf-8", timeout=120,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("Windows recycling timed out; outcome unconfirmed. Check the Windows Recycle Bin.") from None
    if result.returncode:
        raise RuntimeError("Windows recycling failed: " + redact(
            (result.stderr or result.stdout).strip())[-1500:])
    try:
        confirmation = json.loads(result.stdout.strip().lstrip("\ufeff"))
    except ValueError:
        confirmation = {}
    if not isinstance(confirmation, dict) or confirmation.get("recycled") is not True:
        raise RuntimeError("Windows did not confirm recycling; no fallback was attempted")
    if path.exists():
        raise RuntimeError("Windows reported recycling but the recording still exists; outcome unconfirmed")
