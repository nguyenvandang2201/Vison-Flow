"""Per-track motion history: trails, direction and distance travelled.

Kept as an analyzer rather than living inside the tracker, because the tracker
should only be responsible for identity. Anything that wants a path -- the trail
renderer, direction classification, path-length statistics -- reads it here.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from ..core.types import Anchor, Detections, Event
from .base import Analyzer

__all__ = ["TrackHistory"]

_COMPASS = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]


class TrackHistory(Analyzer):
    """Remembers where each track has been.

    Args:
        max_length: how many points to keep per track.
        anchor: which box point to record.
        max_age: drop a track's history this many frames after it disappears.
    """

    name = "trajectory"

    def __init__(
        self,
        max_length: int = 64,
        anchor: str = Anchor.BOTTOM_CENTER,
        max_age: int = 60,
    ) -> None:
        self.max_length = max(2, int(max_length))
        self.anchor = anchor
        self.max_age = max(1, int(max_age))
        self.reset()

    def reset(self) -> None:
        self._points: Dict[int, Deque[Tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=self.max_length)
        )
        self._last_seen: Dict[int, int] = {}
        self._class_of: Dict[int, int] = {}
        self._distance: Dict[int, float] = defaultdict(float)

    # ----------------------------------------------------------------- update
    def update(
        self, detections: Detections, frame_index: int, timestamp: float
    ) -> List[Event]:
        tracked = detections[detections.is_tracked]
        if len(tracked) > 0:
            points = tracked.anchors(self.anchor)
            for i in range(len(tracked)):
                tracker_id = int(tracked.tracker_id[i])
                point = (float(points[i][0]), float(points[i][1]))
                history = self._points[tracker_id]
                if history:
                    previous = history[-1]
                    self._distance[tracker_id] += float(
                        np.hypot(point[0] - previous[0], point[1] - previous[1])
                    )
                history.append(point)
                self._last_seen[tracker_id] = frame_index
                self._class_of[tracker_id] = int(tracked.class_id[i])

        for tracker_id, last in list(self._last_seen.items()):
            if frame_index - last > self.max_age:
                self._last_seen.pop(tracker_id, None)
                self._points.pop(tracker_id, None)
                self._distance.pop(tracker_id, None)
                self._class_of.pop(tracker_id, None)
        return []

    # ---------------------------------------------------------------- queries
    def path(self, tracker_id: int) -> np.ndarray:
        """``(K, 2)`` array of the points recorded for a track, oldest first."""
        points = self._points.get(int(tracker_id))
        if not points:
            return np.empty((0, 2), dtype=np.float32)
        return np.asarray(points, dtype=np.float32)

    def paths(self) -> Dict[int, np.ndarray]:
        """Every live track's path, keyed by tracker id."""
        return {tid: np.asarray(p, dtype=np.float32) for tid, p in self._points.items() if p}

    def displacement(self, tracker_id: int) -> Optional[np.ndarray]:
        """Straight-line vector from a track's first recorded point to its last."""
        path = self.path(tracker_id)
        if len(path) < 2:
            return None
        return path[-1] - path[0]

    def distance_travelled(self, tracker_id: int) -> float:
        """Total path length in pixels."""
        return float(self._distance.get(int(tracker_id), 0.0))

    def direction(self, tracker_id: int, min_displacement: float = 12.0) -> Optional[str]:
        """Compass heading of a track, or ``None`` if it has barely moved.

        Image y grows downwards, so the vertical component is negated to make
        "N" mean up the frame.
        """
        vector = self.displacement(tracker_id)
        if vector is None or float(np.hypot(*vector)) < min_displacement:
            return None
        angle = np.degrees(np.arctan2(-vector[1], vector[0])) % 360.0
        return _COMPASS[int((angle + 22.5) % 360.0 // 45.0)]

    def stats(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "tracks": len(self._points),
            "mean_path_pixels": round(
                float(np.mean(list(self._distance.values()))) if self._distance else 0.0, 1
            ),
        }
