"""Polygon zone monitoring: occupancy, entries, exits and dwell time.

A zone answers three different questions that get conflated in most demos:

* *how many objects are inside right now* (occupancy),
* *how many distinct objects have ever been inside* (unique visitors),
* *how long each one stayed* (dwell).

Only the first is stateless. The other two need tracker ids, so a zone silently
degrades to occupancy-only when the detections it is given are untracked.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..core.geometry import as_polygon, points_in_polygon, polygon_area, polygon_centroid
from ..core.types import Anchor, Detections, Event
from .base import Analyzer

__all__ = ["PolygonZone", "ZoneVisit"]


@dataclass
class ZoneVisit:
    """One object's stay inside a zone."""

    tracker_id: int
    class_id: int
    entered_frame: int
    entered_at: float
    last_seen_frame: int
    last_seen_at: float
    frames_inside: int = 1
    alerted: bool = False

    @property
    def duration(self) -> float:
        return max(0.0, self.last_seen_at - self.entered_at)


class PolygonZone(Analyzer):
    """Monitors an arbitrary polygonal region of the frame.

    Args:
        polygon: ``(K, 2)`` vertices in pixel coordinates, at least three.
        name: label used in events and overlays.
        anchor: which point of each box decides whether it is inside. The
            bottom centre is the usual choice for ground-plane occupancy.
        classes: only monitor these class ids; ``None`` monitors everything.
        max_occupancy: emit a ``zone_capacity`` event when occupancy exceeds
            this. ``None`` disables the check.
        dwell_alert_seconds: emit a ``zone_dwell`` event the first time an
            object has been inside for this long. ``None`` disables it.
        exit_grace_frames: how many frames an object may be missing before its
            visit is closed. Absorbs brief detector dropouts near the edge.
    """

    def __init__(
        self,
        polygon: Sequence[Sequence[float]],
        name: str = "zone",
        anchor: str = Anchor.BOTTOM_CENTER,
        classes: Optional[Sequence[int]] = None,
        max_occupancy: Optional[int] = None,
        dwell_alert_seconds: Optional[float] = None,
        exit_grace_frames: int = 5,
    ) -> None:
        self.polygon = as_polygon(polygon)
        self.name = name
        self.anchor = anchor
        self.classes = set(classes) if classes is not None else None
        self.max_occupancy = max_occupancy
        self.dwell_alert_seconds = dwell_alert_seconds
        self.exit_grace_frames = max(0, int(exit_grace_frames))

        self.area = polygon_area(self.polygon)
        self.centroid = polygon_centroid(self.polygon)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.current_count = 0
        self.current_count_per_class: Counter = Counter()
        self.unique_count = 0
        self.unique_count_per_class: Counter = Counter()
        self.peak_occupancy = 0
        self.over_capacity = False
        self.active_visits: Dict[int, ZoneVisit] = {}
        self.completed_visits: List[ZoneVisit] = []
        self._seen_tracker_ids: set = set()

    # ---------------------------------------------------------------- queries
    def contains(self, detections: Detections) -> np.ndarray:
        """Boolean mask of the detections whose anchor lies inside the polygon."""
        if len(detections) == 0:
            return np.zeros(0, dtype=bool)
        inside = points_in_polygon(detections.anchors(self.anchor), self.polygon)
        if self.classes is not None:
            wanted = np.isin(
                detections.class_id, np.asarray(sorted(self.classes), dtype=np.int32)
            )
            inside &= wanted
        return inside

    def filter(self, detections: Detections) -> Detections:
        """The subset of ``detections`` currently inside the zone."""
        return detections[self.contains(detections)]

    # ----------------------------------------------------------------- update
    def update(
        self, detections: Detections, frame_index: int, timestamp: float
    ) -> List[Event]:
        inside = self.contains(detections)
        events: List[Event] = []

        self.current_count = int(inside.sum())
        self.current_count_per_class = Counter(
            int(c) for c in detections.class_id[inside]
        )
        self.peak_occupancy = max(self.peak_occupancy, self.current_count)

        events.extend(self._track_visits(detections, inside, frame_index, timestamp))
        events.extend(self._check_capacity(frame_index, timestamp))
        return events

    def _track_visits(
        self,
        detections: Detections,
        inside: np.ndarray,
        frame_index: int,
        timestamp: float,
    ) -> List[Event]:
        """Open, refresh and close per-object visits. No-op without tracker ids."""
        events: List[Event] = []
        present = set()

        for i in np.flatnonzero(inside):
            tracker_id = int(detections.tracker_id[i])
            if tracker_id < 0:
                continue  # untracked: occupancy still counts, visits cannot
            class_id = int(detections.class_id[i])
            present.add(tracker_id)

            visit = self.active_visits.get(tracker_id)
            if visit is None:
                visit = ZoneVisit(
                    tracker_id=tracker_id,
                    class_id=class_id,
                    entered_frame=frame_index,
                    entered_at=timestamp,
                    last_seen_frame=frame_index,
                    last_seen_at=timestamp,
                )
                self.active_visits[tracker_id] = visit
                if tracker_id not in self._seen_tracker_ids:
                    self._seen_tracker_ids.add(tracker_id)
                    self.unique_count += 1
                    self.unique_count_per_class[class_id] += 1
                events.append(
                    self._event("zone_enter", frame_index, timestamp, visit, {})
                )
            else:
                visit.last_seen_frame = frame_index
                visit.last_seen_at = timestamp
                visit.frames_inside += 1
                visit.class_id = class_id

            if (
                self.dwell_alert_seconds is not None
                and not visit.alerted
                and visit.duration >= self.dwell_alert_seconds
            ):
                visit.alerted = True
                events.append(
                    self._event(
                        "zone_dwell",
                        frame_index,
                        timestamp,
                        visit,
                        {"threshold_seconds": self.dwell_alert_seconds},
                    )
                )

        # Close visits whose object has been gone longer than the grace period.
        for tracker_id, visit in list(self.active_visits.items()):
            if tracker_id in present:
                continue
            if frame_index - visit.last_seen_frame <= self.exit_grace_frames:
                continue
            self.active_visits.pop(tracker_id)
            self.completed_visits.append(visit)
            events.append(self._event("zone_exit", frame_index, timestamp, visit, {}))

        return events

    def _check_capacity(self, frame_index: int, timestamp: float) -> List[Event]:
        if self.max_occupancy is None:
            return []
        exceeded = self.current_count > self.max_occupancy
        if exceeded and not self.over_capacity:
            self.over_capacity = True
            return [
                Event(
                    kind="zone_capacity",
                    frame_index=frame_index,
                    timestamp=timestamp,
                    label=self.name,
                    payload={
                        "occupancy": self.current_count,
                        "max_occupancy": self.max_occupancy,
                        "state": "exceeded",
                    },
                )
            ]
        if not exceeded and self.over_capacity:
            self.over_capacity = False
            return [
                Event(
                    kind="zone_capacity",
                    frame_index=frame_index,
                    timestamp=timestamp,
                    label=self.name,
                    payload={
                        "occupancy": self.current_count,
                        "max_occupancy": self.max_occupancy,
                        "state": "cleared",
                    },
                )
            ]
        return []

    def _event(
        self,
        kind: str,
        frame_index: int,
        timestamp: float,
        visit: ZoneVisit,
        extra: Dict[str, Any],
    ) -> Event:
        payload = {
            "occupancy": self.current_count,
            "dwell_seconds": round(visit.duration, 2),
            **extra,
        }
        return Event(
            kind=kind,
            frame_index=frame_index,
            timestamp=timestamp,
            tracker_id=visit.tracker_id,
            class_id=visit.class_id,
            label=self.name,
            payload=payload,
        )

    # ------------------------------------------------------------------ output
    @property
    def average_dwell(self) -> float:
        """Mean duration of completed visits, in seconds."""
        if not self.completed_visits:
            return 0.0
        return float(np.mean([v.duration for v in self.completed_visits]))

    def stats(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "occupancy": self.current_count,
            "occupancy_per_class": dict(self.current_count_per_class),
            "unique": self.unique_count,
            "unique_per_class": dict(self.unique_count_per_class),
            "peak_occupancy": self.peak_occupancy,
            "average_dwell_seconds": round(self.average_dwell, 2),
            "over_capacity": self.over_capacity,
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return (
            f"PolygonZone(name={self.name!r}, vertices={len(self.polygon)}, "
            f"occupancy={self.current_count})"
        )
