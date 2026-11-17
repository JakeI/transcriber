"""Discovery and access for USB digital voice recorders.

The recorder is a removable Windows drive whose root contains a ``RECORD``
folder with ``YYYYMMDDHHMMSS.WAV`` recordings (the file name is the moment
the recording started); music lives in the drive root and is never read.
Windows assigns drive letters dynamically and WSL only automounts fixed
drives, so the device is located by signature through Windows PowerShell
and single files are fetched with ``robocopy``, which runs natively on
Windows and can reach both the drive and the WSL filesystem.

Nothing here touches the device beyond reading: recycling happens in
``cleanup.py`` through the verified Windows Recycle Bin bridge, and copies
fetched for transcription are deleted again after their note is written.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import time

from diagnostics import redact

#: The only discovery kind accepted in config sources (``discover:`` key).
DISCOVER_KIND = "voice-recorder"

#: Name of the recordings folder on the device (case-insensitive on Windows).
RECORD_DIR = "RECORD"

#: Label used for notes produced from the device.
LABEL = "digital voice recorder"

#: Scratch directory for single files copied off the device.  Lives in the
#: WSL filesystem, reachable from Windows via \\wsl.localhost\<distro>\tmp.
TEMP_DIR = Path("/tmp/transcriber-recorder")

#: A recording whose modification time is younger than this is assumed to
#: still be written by the device and is not fetched yet.
STILL_RECORDING_SECONDS = 60.0

_POWERSHELL = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
_ROBOCOPY = "/mnt/c/Windows/System32/Robocopy.exe"


@dataclass(frozen=True)
class RecorderDevice:
    """One discovered recorder drive."""

    letter: str  # drive letter without colon, e.g. "H"
    label: str  # volume label, may be empty
    sample: str  # one recording file name found in RECORD/

    @property
    def name(self) -> str:
        return f"{LABEL} on {self.letter}:"

    @property
    def record_dir(self) -> str:
        return rf"{self.letter}:\{RECORD_DIR}"


@dataclass(frozen=True)
class DeviceRecording:
    """One recording on the device, described without reading its content."""

    name: str
    size: int
    mtime: float  # unix epoch (UTC) of the file's last write
    windows_path: str  # full Windows path, e.g. H:\RECORD\x.WAV

    def still_recording(self, now: float | None = None) -> bool:
        """True while the device may still be writing this recording."""
        return self.mtime > (now if now is not None else time.time()) \
            - STILL_RECORDING_SECONDS


def _powershell(script: str, timeout: float = 60) -> str:
    """Run a PowerShell one-liner on Windows and return its stdout."""
    if not os.path.isfile(_POWERSHELL):
        raise RuntimeError("Windows PowerShell is not available")
    result = subprocess.run(
        [_POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout)
    if result.returncode:
        raise RuntimeError("PowerShell failed: "
                           + redact((result.stderr or result.stdout).strip())[-500:])
    return result.stdout.strip()


def _records(output: str) -> list[dict]:
    """Parse ConvertTo-Json output that may be one object or a list."""
    if not output:
        return []
    parsed = json.loads(output)
    if isinstance(parsed, dict):
        return [parsed]
    return list(parsed)


def discover_recorder() -> RecorderDevice | None:
    """Find the recorder among the removable Windows drives.

    Returns ``None`` when no recorder is plugged in.  Fails hard when the
    signature (a ``RECORD`` folder containing ``*.wav``) matches several
    drives at once, so recordings are never pulled from the wrong device.
    """
    script = (
        "$ErrorActionPreference='Stop';"
        "$out = foreach ($d in Get-CimInstance Win32_LogicalDisk | "
        "  Where-Object { $_.DriveType -eq 2 -and $_.FileSystem }) {"
        f"  $root = \"$($d.DeviceID)\\{RECORD_DIR}\";"
        "  if (Test-Path -LiteralPath $root -PathType Container) {"
        "    $wav = Get-ChildItem -LiteralPath $root -File -Filter '*.wav' "
        "      -ErrorAction SilentlyContinue | Select-Object -First 1;"
        "    if ($wav) { [pscustomobject]@{ "
        "      drive=$d.DeviceID.TrimEnd(':'); "
        "      label=[string]$d.VolumeName; sample=$wav.Name } } } };"
        "@($out) | ConvertTo-Json -Compress"
    )
    matches = [RecorderDevice(str(r["drive"]), str(r.get("label", "")),
                              str(r.get("sample", "")))
               for r in _records(_powershell(script))]
    if not matches:
        return None
    if len(matches) > 1:
        raise RuntimeError(
            "voice recorder signature found on several drives: "
            + ", ".join(f"{d.letter}: ({d.sample})" for d in matches)
            + "; connect only one recorder at a time")
    return matches[0]


def list_recordings(device: RecorderDevice) -> list[DeviceRecording]:
    """List the WAV recordings in the device's RECORD folder."""
    script = (
        "$ErrorActionPreference='Stop';"
        "Get-ChildItem -LiteralPath "
        f"'{device.record_dir}' -File | ForEach-Object {{ "
        "[pscustomobject]@{ name=$_.Name; length=$_.Length; "
        "mtime=([DateTimeOffset]$_.LastWriteTimeUtc).ToUnixTimeSeconds() } } "
        "| ConvertTo-Json -Compress"
    )
    recordings = []
    for r in _records(_powershell(script)):
        name = str(r["name"])
        if not name.lower().endswith(".wav"):
            continue  # RECORD/ should hold recordings only; be strict anyway
        recordings.append(DeviceRecording(
            name=name, size=int(r["length"]), mtime=float(r["mtime"]),
            windows_path=rf"{device.record_dir}\{name}"))
    recordings.sort(key=lambda r: r.name)
    return recordings


def _wsl_unc_path(directory: Path) -> str:
    """Windows UNC path for a directory inside the WSL filesystem."""
    distro = os.environ.get("WSL_DISTRO_NAME")
    if not distro:
        raise RuntimeError("WSL_DISTRO_NAME is not set; cannot copy from the recorder")
    absolute = directory.absolute()
    return rf"\\wsl.localhost\{distro}" + str(absolute).replace("/", "\\")


def copy_recording(recording: DeviceRecording, dest_dir: Path = TEMP_DIR,
                   timeout: float = 600) -> Path:
    """Copy one recording from the device into the WSL scratch directory.

    robocopy preserves the file's modification time, and the copy is
    verified against the device-side size before it is used.  The caller
    owns the copy and deletes it after use.
    """
    if not os.path.isfile(_ROBOCOPY):
        raise RuntimeError("Windows robocopy is not available")
    dest_dir.mkdir(parents=True, exist_ok=True)
    source_dir = recording.windows_path.rsplit("\\", 1)[0]
    result = subprocess.run(
        [_ROBOCOPY, source_dir, _wsl_unc_path(dest_dir), recording.name,
         "/NJH", "/NJS", "/NP", "/R:2", "/W:5"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout)
    # robocopy exit codes 0-7 mean success (0 nothing to do, 1 copied, ...).
    if result.returncode > 7:
        raise RuntimeError(
            f"robocopy failed with exit code {result.returncode}: "
            + redact((result.stderr or result.stdout).strip())[-500:])
    copied = dest_dir / recording.name
    if not copied.is_file():
        raise RuntimeError(f"robocopy reported success but {recording.name} "
                           "was not copied")
    if copied.stat().st_size != recording.size:
        raise RuntimeError(f"copied {recording.name} has {copied.stat().st_size} "
                           f"bytes, the device file has {recording.size}")
    return copied
