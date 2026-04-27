"""Structured logging via loguru with run_id injection."""
from __future__ import annotations

import sys

from loguru import logger


def configure_logging(run_id: str | None = None, level: str = "INFO") -> None:
    logger.remove()
    fmt = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{line}"
    if run_id:
        fmt += f" | run={run_id}"
    fmt += " | {message}"
    logger.add(sys.stderr, level=level, format=fmt)
