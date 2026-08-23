"""Small shared helpers."""

from .fps import FPSMonitor, StageTimer
from .logging import get_logger, setup_logging
from .scene import SyntheticScene

__all__ = ["FPSMonitor", "StageTimer", "SyntheticScene", "get_logger", "setup_logging"]
