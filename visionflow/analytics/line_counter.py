"""Directional counting across a virtual line.

The naive approach -- watch the box centre and count whenever it changes side --
double-counts every object that sits on the line and wobbles. This counter
instead tracks the side of several box anchors at once and only registers a
crossing when *all* of them agree they have flipped. An object straddling the
line stays uncounted until it has genuinely committed to the other side.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.geometry import signed_side
from ..core.types import Anchor, Detections, Event
from .base import Analyzer

__all__ = ["LineZone"]

DEFAULT_ANCHORS = (
    Anchor.TOP_LEFT,
    Anchor.TOP_RIGHT,
    Anchor.BOTTOM_LEFT,
    Anchor.BOTTOM_RIGHT,
)


class LineZone(Analyzer):
    """Counts objects crossing a directed line segment.

    Direction convention: an object counts as ``in`` when it crosses towards the
    side 90 degrees clockwise from ``start -> end``. For a line drawn
    left to right that means **downwards** in the frame; for one drawn top to
    bottom it means towards the **right**. Crossing the other way counts as
    ``out``. Swap ``start`` and ``end``, or set ``flip=True``, to reverse it.

    Args:
        start: ``(x, y)`` first endpoint, in pixels.
        end: ``(x, y)`` second endpoint, in pixels.
        name: label used in events and overlays.
        triggering_anchors: which box anchors must agree before a crossing counts.
        classes: only count these class ids; ``None`` counts everything.
        flip: swap the meaning of ``in`` and ``out``.
        require_within_segment: ignore crossings that happen beyond the ends of
            the segment, rather than anywhere along its infinite extension.
    """

    def __init__(
        self,
        start: Sequence[float],
        end: Sequence[float],
        name: str = "line",
        triggering_anchors: Sequence[str] = DEFAULT_ANCHORS,
        classes: Optional[Sequence[int]] = None,
        flip: bool = False,
        require_within_segment: bool = True,
    ) -> None:
        self.start = np.asarray(start, dtype=np.float64).reshape(2)
        self.end = np.asarray(end, dtype=np.float64).reshape(2)
        if np.allclose(self.start, self.end):
            raise ValueError("a counting line needs two distinct endpoints")

        self.name = name
        self.triggering_anchors = tuple(triggering_anchors)
        self.classes = set(classes) if classes is not None else None
        self.flip = bool(flip)
        self.require_within_segment = bool(require_within_segment)

        self._direction = self.end - self.start
        self._length_sq = float(self._direction @ self._direction)

        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.in_count = 0
        self.out_count = 0
        self.in_count_per_class: Counter = Counter()
        self.out_count_per_class: Counter = Counter()
        self._side: Dict[int, bool] = {}

    # ---------------------------------------------------------------- helpers
    def _within_segment(self, points: np.ndarray) -> np.ndarray:
        """True where a point projects onto the segment rather than past its ends."""
        if not self.require_within_segment:
            return np.ones(len(points), dtype=bool)
        t = ((points - self.start) @ self._direction) / self._length_sq
        return (t >= 0.0) & (t <= 1.0)

    def _anchor_sides(self, detections: Detections) -> Tuple[np.ndarray, np.ndarray]:
        """Per-detection ``(on_positive_side, is_decided)`` across every anchor."""
        n = len(detections)
        all_positive = np.ones(n, dtype=bool)
        all_negative = np.ones(n, dtype=bool)
        any_within = np.zeros(n, dtype=bool)

        for anchor in self.triggering_anchors:
            points = detections.anchors(anchor).astype(np.float64)
            side = signed_side(points, self.start, self.end)
            all_positive &= side > 0
            all_negative &= side < 0
            any_within |= self._within_segment(points)

        # A detection is only "decided" when every anchor sits on one side; an
        # object straddling the line keeps whatever side it last committed to.
        decided = all_positive | all_negative
        return all_positive, any_within & decided

    # ----------------------------------------------------------------- update
    def trigger(self, detections: Detections) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(crossed_in, crossed_out)`` boolean masks over ``detections``.

        Useful on its own when you want the masks without the event plumbing.
        """
        n = len(detections)
        crossed_in = np.zeros(n, dtype=bool)
        crossed_out = np.zeros(n, dtype=bool)
        if n == 0:
            return crossed_in, crossed_out

        on_positive_side, decided = self._anchor_sides(detections)

        for i in range(n):
            tracker_id = int(detections.tracker_id[i])
            if tracker_id < 0 or not decided[i]:
                continue
            if self.classes is not None and int(detections.class_id[i]) not in self.classes:
                continue

            side = bool(on_positive_side[i])
            previous = self._side.get(tracker_id)
            self._side[tracker_id] = side
            if previous is None or previous == side:
                continue

            going_in = side  # moved onto the clockwise side of start -> end
            if self.flip:
                going_in = not going_in

            if going_in:
                crossed_in[i] = True
            else:
                crossed_out[i] = True

        return crossed_in, crossed_out

    def update(
        self, detections: Detections, frame_index: int, timestamp: float
    ) -> List[Event]:
        crossed_in, crossed_out = self.trigger(detections)
        events: List[Event] = []

        for i in np.flatnonzero(crossed_in | crossed_out):
            direction = "in" if crossed_in[i] else "out"
            class_id = int(detections.class_id[i])
            tracker_id = int(detections.tracker_id[i])

            if direction == "in":
                self.in_count += 1
                self.in_count_per_class[class_id] += 1
            else:
                self.out_count += 1
                self.out_count_per_class[class_id] += 1

            events.append(
                Event(
                    kind="line_crossing",
                    frame_index=frame_index,
                    timestamp=timestamp,
                    tracker_id=tracker_id,
                    class_id=class_id,
                    label=self.name,
                    payload={
                        "direction": direction,
                        "in_count": self.in_count,
                        "out_count": self.out_count,
                    },
                )
            )
        return events

    # ------------------------------------------------------------------ output
    @property
    def net_count(self) -> int:
        """``in`` minus ``out`` -- occupancy on the far side of the line."""
        return self.in_count - self.out_count

    def stats(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "in": self.in_count,
            "out": self.out_count,
            "net": self.net_count,
            "in_per_class": dict(self.in_count_per_class),
            "out_per_class": dict(self.out_count_per_class),
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"LineZone(name={self.name!r}, in={self.in_count}, out={self.out_count})"
