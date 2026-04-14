"""Central logging setup for CLI and pipeline (see README: --verbose, LOG_LEVEL)."""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional


def setup_logging(
    verbose: bool = False,
    quiet: bool = False,
    log_level: Optional[str] = None,
) -> None:
    """
    Configure root logger once. Env `LOG_LEVEL` overrides when set (DEBUG/INFO/WARNING/ERROR).
    """
    if log_level and log_level.upper() in ("DEBUG", "INFO", "WARNING", "ERROR"):
        level = getattr(logging, log_level.upper())
    elif os.environ.get("LOG_LEVEL", "").upper() in ("DEBUG", "INFO", "WARNING", "ERROR"):
        level = getattr(logging, os.environ["LOG_LEVEL"].upper())
    elif quiet:
        level = logging.WARNING
    elif verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO

    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    root = logging.getLogger()
    root.setLevel(level)
    for h in root.handlers[:]:
        root.removeHandler(h)
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
    root.addHandler(handler)

    # Quiet noisy third-party loggers unless DEBUG
    for name in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(name).setLevel(logging.DEBUG if level <= logging.DEBUG else logging.WARNING)
