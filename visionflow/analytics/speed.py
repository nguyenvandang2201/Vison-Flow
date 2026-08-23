"""Speed estimation on the ground plane.

Measuring speed in pixels is meaningless: an object near the camera covers far
more pixels per second than the same object at the far end of the road. So the
estimator first maps image points onto a bird's-eye view through a homography,
using four points on the ground whose real-world spacing you know (lane markings
and stop lines are the usual reference), then differentiates position in metres.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.types import Anchor, Detections, Event
from .base import Analyzer

__all__ = ["ViewTransformer", "SpeedEstimator"]


class ViewTransformer:
    """Maps image points to real-world ground coordinates via a homography.

    Args:
        source: four image points, in order, outlining a region of the ground.
        target: the same four points in real-world units (metres), typically
            the corners of a rectangle such as ``[[0,0],[w,0],[w,h],[0,h]]``.
    """

    def __init__(self, source: Sequence[Sequence[float]], target: Sequence[Sequence[float]]):
        src = np.asarray(source, dtype=np.float64).reshape(-1, 2)
        dst = np.asarray(target, dtype=np.float64).reshape(-1, 2)
        if len(src) != len(dst) or len(src) < 4:
            raise ValueError("source and target need matching lists of at least 4 points")
        self.source = src
        self.target = dst
        self.matrix = self._solve_homography(src, dst)

    @staticmethod
    def _solve_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        """Direct linear transform for the 3x3 projective matrix (h22 fixed to 1)."""
        rows = []
        rhs = []
        for (x, y), (u, v) in zip(src, dst):
            rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
            rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
            rhs.extend([u, v])
        a = np.asarray(rows, dtype=np.float64)
        b = np.asarray(rhs, dtype=np.float64)

        solution, *_ = np.linalg.lstsq(a, b, rcond=None)
        return np.append(solution, 1.0).reshape(3, 3)

    def transform(self, points: np.ndarray) -> np.ndarray:
        """Project ``(N, 2)`` image points into ``(N, 2)`` ground coordinates."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float64)
        homogeneous = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
        projected = homogeneous @ self.matrix.T
        w = projected[:, 2:3]
        w = np.where(np.abs(w) < 1e-9, 1e-9, w)
        return projected[:, :2] / w

    @classmethod
    def from_rectangle(
        cls, source: Sequence[Sequence[float]], width_m: float, height_m: float
    ) -> "ViewTransformer":
        """Build a transformer for a ground rectangle of known size in metres."""
        target = [[0.0, 0.0], [width_m, 0.0], [width_m, height_m], [0.0, height_m]]
        return cls(source, target)


class SpeedEstimator(Analyzer):
    """Per-track speed from ground-plane displacement.

    Args:
        fps: source frame rate, used to convert frame gaps to seconds when no
            timestamp is supplied.
        transformer: ground-plane homography. When omitted, ``metres_per_pixel``
            is used instead, which is only valid for a top-down camera.
        metres_per_pixel: fallback scale for orthogonal views.
        window: number of past positions to smooth over. Longer is steadier but
            lags harder on acceleration.
        anchor: box point to track. The bottom centre approximates the object's
            contact point with the ground.
        speed_limit_kmh: emit a ``speed_violation`` event above this speed.
        min_samples: how many positions a track needs before a speed is reported.
    """

    name = "speed"

    def __init__(
        self,
        fps: float = 30.0,
        transformer: Optional[ViewTransformer] = None,
        metres_per_pixel: Optional[float] = None,
        window: int = 10,
        anchor: str = Anchor.BOTTOM_CENTER,
        speed_limit_kmh: Optional[float] = None,
        min_samples: int = 3,
        max_plausible_kmh: float = 300.0,
    ) -> None:
        if transformer is None and metres_per_pixel is None:
            raise ValueError("provide either a ViewTransformer or metres_per_pixel")
        self.fps = float(fps)
        self.transformer = transformer
        self.metres_per_pixel = metres_per_pixel
        self.window = max(2, int(window))
        self.anchor = anchor
        self.speed_limit_kmh = speed_limit_kmh
        self.min_samples = max(2, int(min_samples))
        self.max_plausible_kmh = float(max_plausible_kmh)
        self.reset()

    def reset(self) -> None:
        self._history: Dict[int, Deque[Tuple[float, np.ndarray]]] = defaultdict(
            lambda: deque(maxlen=self.window)
        )
        self.speeds: Dict[int, float] = {}
        self.max_speed_per_class: Dict[int, float] = defaultdict(float)
        self.violations = 0
        self._violated: set = set()
        self._last_seen: Dict[int, int] = {}

    # ---------------------------------------------------------------- helpers
    def _to_ground(self, points: np.ndarray) -> np.ndarray:
        if self.transformer is not None:
            return self.transformer.transform(points)
        return np.asarray(points, dtype=np.float64) * float(self.metres_per_pixel)

    def speed_of(self, tracker_id: int) -> Optional[float]:
        """Latest smoothed speed for a track, in km/h, or ``None`` if unknown."""
        return self.speeds.get(int(tracker_id))

    # ----------------------------------------------------------------- update
    def update(
        self, detections: Detections, frame_index: int, timestamp: float
    ) -> List[Event]:
        events: List[Event] = []
        if len(detections) == 0:
            self._evict(frame_index)
            return events

        tracked = detections[detections.is_tracked]
        if len(tracked) == 0:
            self._evict(frame_index)
            return events

        ground = self._to_ground(tracked.anchors(self.anchor))

        for i in range(len(tracked)):
            tracker_id = int(tracked.tracker_id[i])
            history = self._history[tracker_id]
            history.append((float(timestamp), ground[i]))
            self._last_seen[tracker_id] = frame_index

            if len(history) < self.min_samples:
                continue

            t0, p0 = history[0]
            t1, p1 = history[-1]
            elapsed = t1 - t0
            if elapsed <= 0:
                elapsed = (len(history) - 1) / max(self.fps, 1e-6)

            distance = float(np.linalg.norm(p1 - p0))
            kmh = distance / elapsed * 3.6
            if kmh > self.max_plausible_kmh:
                continue  # homography noise on a barely-moving far object

            self.speeds[tracker_id] = kmh
            class_id = int(tracked.class_id[i])
            self.max_speed_per_class[class_id] = max(
                self.max_speed_per_class[class_id], kmh
            )

            if (
                self.speed_limit_kmh is not None
                and kmh > self.speed_limit_kmh
                and tracker_id not in self._violated
            ):
                self._violated.add(tracker_id)
                self.violations += 1
                events.append(
                    Event(
                        kind="speed_violation",
                        frame_index=frame_index,
                        timestamp=timestamp,
                        tracker_id=tracker_id,
                        class_id=class_id,
                        label=self.name,
                        payload={
                            "speed_kmh": round(kmh, 1),
                            "limit_kmh": self.speed_limit_kmh,
                        },
                    )
                )

        self._evict(frame_index)
        return events

    def _evict(self, frame_index: int, max_age: int = 60) -> None:
        """Forget tracks that have not been seen for a while."""
        for tracker_id, last in list(self._last_seen.items()):
            if frame_index - last > max_age:
                self._last_seen.pop(tracker_id, None)
                self._history.pop(tracker_id, None)
                self.speeds.pop(tracker_id, None)

    def stats(self) -> Dict[str, Any]:
        current = list(self.speeds.values())
        return {
            "name": self.name,
            "tracked": len(current),
            "average_kmh": round(float(np.mean(current)), 1) if current else 0.0,
            "max_kmh": round(max(current), 1) if current else 0.0,
            "violations": self.violations,
        }
