"""Explicit Windows-only deletion bridge: verified recycling to the Recycle
Bin, or verified permanent deletion for devices that have no Recycle Bin.
Never fall back to unlink or Linux trash."""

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
    _run_boundary_script("recycle_windows.ps1", windows_path(path),
                         expected_hash, size, cutoff, "recycled", "recycling")
    if path.exists():
        raise RuntimeError("Windows reported recycling but the recording still exists; outcome unconfirmed")


def delete_windows_file(target: str, expected_hash: str, size: int, cutoff) -> None:
    """Permanently delete a verified file given directly as a Windows path.

    Used for recordings on the USB voice recorder: Windows never sends
    removable-media files to the Recycle Bin (they would be destroyed
    immediately, irreversibly), so after the full verification chain the
    recording is deleted natively instead — with the same rigor: the
    native script re-verifies hash, size and age immediately before
    removing the file and confirms the deletion.
    """
    if not re.match(r"^[A-Za-z]:\\", target):
        raise RuntimeError("Not a local Windows drive path; recording kept")
    _run_boundary_script("delete_windows.ps1", target,
                         expected_hash, size, cutoff, "deleted", "deletion")


def _run_boundary_script(script_name: str, target: str, expected_hash: str,
                         size: int, cutoff, confirmed_key: str, action: str) -> None:
    """Run one Windows boundary script and require explicit confirmation."""
    script = windows_path(Path(__file__).with_name(script_name))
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
        raise RuntimeError(f"Windows {action} timed out; outcome unconfirmed. "
                           "Check the recording and the Windows Recycle Bin.") from None
    if result.returncode:
        raise RuntimeError(f"Windows {action} failed: " + redact(
            (result.stderr or result.stdout).strip())[-1500:])
    try:
        confirmation = json.loads(result.stdout.strip().lstrip("\ufeff"))
    except ValueError:
        confirmation = {}
    if not isinstance(confirmation, dict) or confirmation.get(confirmed_key) is not True:
        raise RuntimeError(f"Windows did not confirm the {action}; no fallback was attempted")
