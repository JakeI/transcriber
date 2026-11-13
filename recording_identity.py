"""Streaming recording hashes and change detection; no audio/model dependencies."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path


def fingerprint(value: os.stat_result) -> tuple:
    return (value.st_dev, value.st_ino, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns)


def sha256_file(path: Path, progress=None) -> str:
    """Hash a regular file, refusing files replaced/modified while being read."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError(f"Not a regular recording: {path.name}")
        done = 0
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
            done += len(chunk)
            if progress:
                progress(done, before.st_size)
        after = os.fstat(handle.fileno())
    if fingerprint(before) != fingerprint(after) or fingerprint(after) != fingerprint(path.stat()):
        raise RuntimeError(f"Recording changed while hashing: {path.name}")
    return digest.hexdigest()
