"""Tracker interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..core.types import Detections

__all__ = ["BaseTracker"]


class BaseTracker(ABC):
    """Assigns stable ids to detections across frames.

    Implementations consume the detections of one frame and return the subset
    they are confident about, with :attr:`Detections.tracker_id` populated.
    """

    @abstractmethod
    def update(self, detections: Detections) -> Detections:
        """Advance the tracker by one frame and return the tracked detections."""

    @abstractmethod
    def reset(self) -> None:
        """Drop all state, as if the tracker had just been constructed."""
