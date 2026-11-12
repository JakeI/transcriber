"""Small, shared logging setup for the two independent applications."""

from __future__ import annotations

import logging
import re


def configure(*, verbose: bool = False, quiet: bool = False) -> None:
    logger = logging.getLogger("recordings")
    logger.setLevel(logging.DEBUG if verbose else logging.WARNING if quiet
                    else logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    ))
    logger.addHandler(handler)


def redact(text: str) -> str:
    """Hide common credential formats in tool error messages."""
    text = re.sub(r"(?i)(\b(?:bearer|basic)\s+)\S+", r"\1[redacted]", text)
    return re.sub(
        r'''(?i)(["']?(?:[\w-]*(?:api[_-]?key|token|secret|password))["']?\s*[:=]\s*["']?)[^\s,"';}]+''',
        r"\1[redacted]", text,
    )
