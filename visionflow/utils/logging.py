"""Console logging with a compact, colourised format."""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

__all__ = ["get_logger", "setup_logging"]

_LEVEL_COLORS = {
    "DEBUG": "\033[38;5;245m",
    "INFO": "\033[38;5;44m",
    "WARNING": "\033[38;5;214m",
    "ERROR": "\033[38;5;203m",
    "CRITICAL": "\033[1;38;5;203m",
}
_RESET = "\033[0m"


def _supports_color(stream) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return hasattr(stream, "isatty") and stream.isatty()


class _Formatter(logging.Formatter):
    def __init__(self, use_color: bool) -> None:
        super().__init__("%(message)s")
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        level = record.levelname
        if record.exc_info:
            message = f"{message}\n{self.formatException(record.exc_info)}"

        if level == "INFO":
            prefix = ""
        elif self.use_color:
            prefix = f"{_LEVEL_COLORS.get(level, '')}{level.lower()}{_RESET}: "
        else:
            prefix = f"{level.lower()}: "
        return prefix + message


def setup_logging(level: str = "INFO", stream=None) -> logging.Logger:
    """Configure the ``visionflow`` logger. Safe to call more than once."""
    stream = stream or sys.stderr
    logger = logging.getLogger("visionflow")
    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    handler = logging.StreamHandler(stream)
    handler.setFormatter(_Formatter(_supports_color(stream)))
    logger.addHandler(handler)
    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Child logger under the ``visionflow`` namespace."""
    return logging.getLogger("visionflow" if not name else f"visionflow.{name}")
