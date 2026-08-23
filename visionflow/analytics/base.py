"""Analyzer interface.

An analyzer consumes the tracked detections of one frame and produces zero or
more :class:`Event` objects plus a running summary. They are deliberately
independent of each other: the pipeline just runs them in order and collects
whatever they emit.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from ..core.types import Detections, Event

__all__ = ["Analyzer"]


class Analyzer(ABC):
    """Stateful, per-frame video analytics."""

    #: Short identifier used in event payloads and the stats dictionary.
    name: str = "analyzer"

    @abstractmethod
    def update(
        self, detections: Detections, frame_index: int, timestamp: float
    ) -> List[Event]:
        """Process one frame's tracked detections and return any new events."""

    @abstractmethod
    def stats(self) -> Dict[str, Any]:
        """Current running totals, safe to serialise."""

    def reset(self) -> None:
        """Clear accumulated state. The default implementation does nothing."""
