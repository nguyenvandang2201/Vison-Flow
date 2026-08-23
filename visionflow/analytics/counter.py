"""Whole-frame tallies: how many objects are on screen, and how many ever were.

Distinct from :class:`~visionflow.analytics.zone.PolygonZone`, which asks the
same questions about a region. This one covers the entire frame and is what
feeds the "12 person / 4 car" line in the overlay.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from ..core.types import Detections, Event
from .base import Analyzer

__all__ = ["ObjectCounter"]


class ObjectCounter(Analyzer):
    """Counts objects currently visible and unique objects seen so far.

    Args:
        label_fn: maps a class id to a display name. Defaults to ``class_<id>``.
        classes: restrict counting to these class ids.
        min_frames: a track must be seen this many frames before it counts
            towards the unique total, which filters out one-frame false hits.
        emit_events: emit a ``object_first_seen`` event per new unique track.
    """

    name = "counter"

    def __init__(
        self,
        label_fn: Optional[Callable[[int], str]] = None,
        classes: Optional[Sequence[int]] = None,
        min_frames: int = 1,
        emit_events: bool = False,
    ) -> None:
        self.label_fn = label_fn or (lambda class_id: f"class_{class_id}")
        self.classes = set(classes) if classes is not None else None
        self.min_frames = max(1, int(min_frames))
        self.emit_events = bool(emit_events)
        self.reset()

    def reset(self) -> None:
        self.current_per_class: Counter = Counter()
        self.unique_per_class: Counter = Counter()
        self.peak_concurrent = 0
        self._frames_seen: Counter = Counter()
        self._counted: set = set()

    def update(
        self, detections: Detections, frame_index: int, timestamp: float
    ) -> List[Event]:
        if self.classes is not None and len(detections) > 0:
            detections = detections[
                np.isin(detections.class_id, np.asarray(sorted(self.classes), dtype=np.int32))
            ]

        self.current_per_class = Counter(int(c) for c in detections.class_id)
        self.peak_concurrent = max(self.peak_concurrent, len(detections))

        events: List[Event] = []
        for i in range(len(detections)):
            tracker_id = int(detections.tracker_id[i])
            if tracker_id < 0 or tracker_id in self._counted:
                continue
            self._frames_seen[tracker_id] += 1
            if self._frames_seen[tracker_id] < self.min_frames:
                continue

            class_id = int(detections.class_id[i])
            self._counted.add(tracker_id)
            self.unique_per_class[class_id] += 1
            if self.emit_events:
                events.append(
                    Event(
                        kind="object_first_seen",
                        frame_index=frame_index,
                        timestamp=timestamp,
                        tracker_id=tracker_id,
                        class_id=class_id,
                        label=self.label_fn(class_id),
                    )
                )
        return events

    # ------------------------------------------------------------------ output
    @property
    def current_total(self) -> int:
        return int(sum(self.current_per_class.values()))

    @property
    def unique_total(self) -> int:
        return int(sum(self.unique_per_class.values()))

    def current_summary(self) -> Dict[str, int]:
        """Visible counts keyed by class name, busiest first."""
        return {
            self.label_fn(cid): count
            for cid, count in self.current_per_class.most_common()
        }

    def unique_summary(self) -> Dict[str, int]:
        """Cumulative unique counts keyed by class name, busiest first."""
        return {
            self.label_fn(cid): count
            for cid, count in self.unique_per_class.most_common()
        }

    def stats(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "current": self.current_total,
            "current_per_class": self.current_summary(),
            "unique": self.unique_total,
            "unique_per_class": self.unique_summary(),
            "peak_concurrent": self.peak_concurrent,
        }
