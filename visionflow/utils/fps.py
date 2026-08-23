"""Throughput measurement.

Reports a rolling frame rate rather than a cumulative average, because what you
want to see while tuning is how fast the pipeline is running *now* -- not how
much the first few slow warm-up frames dragged the mean down.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Deque, Dict, Optional

__all__ = ["FPSMonitor", "StageTimer"]


class FPSMonitor:
    """Rolling frame-rate counter over the last ``window`` frames."""

    def __init__(self, window: int = 30) -> None:
        self.window = max(2, int(window))
        self._ticks: Deque[float] = deque(maxlen=self.window)
        self._started: Optional[float] = None
        self.frames = 0

    def tick(self) -> None:
        """Record that one frame finished."""
        now = time.perf_counter()
        if self._started is None:
            self._started = now
        self._ticks.append(now)
        self.frames += 1

    @property
    def fps(self) -> float:
        """Frames per second over the rolling window."""
        if len(self._ticks) < 2:
            return 0.0
        elapsed = self._ticks[-1] - self._ticks[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._ticks) - 1) / elapsed

    @property
    def elapsed(self) -> float:
        """Seconds since the first tick."""
        if self._started is None:
            return 0.0
        return time.perf_counter() - self._started

    @property
    def average_fps(self) -> float:
        """Mean frame rate across the whole run."""
        elapsed = self.elapsed
        return self.frames / elapsed if elapsed > 0 else 0.0

    def reset(self) -> None:
        self._ticks.clear()
        self._started = None
        self.frames = 0


class StageTimer:
    """Accumulates wall time per named pipeline stage.

    Used to answer the only question that matters when a pipeline is too slow:
    which stage is actually eating the budget.

        with timer("detect"):
            detections = detector(frame)
    """

    def __init__(self) -> None:
        self.totals: Dict[str, float] = {}
        self.counts: Dict[str, int] = {}
        self._stage: Optional[str] = None
        self._start: float = 0.0

    def __call__(self, stage: str) -> "StageTimer":
        self._stage = stage
        return self

    def __enter__(self) -> "StageTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info) -> None:
        if self._stage is None:
            return
        elapsed = time.perf_counter() - self._start
        self.totals[self._stage] = self.totals.get(self._stage, 0.0) + elapsed
        self.counts[self._stage] = self.counts.get(self._stage, 0) + 1
        self._stage = None

    def average_ms(self, stage: str) -> float:
        """Mean milliseconds per call for a stage."""
        count = self.counts.get(stage, 0)
        if count == 0:
            return 0.0
        return self.totals[stage] / count * 1000.0

    def summary(self) -> Dict[str, float]:
        """Mean milliseconds per stage, slowest first."""
        return dict(
            sorted(
                ((stage, round(self.average_ms(stage), 2)) for stage in self.totals),
                key=lambda item: item[1],
                reverse=True,
            )
        )

    def reset(self) -> None:
        self.totals.clear()
        self.counts.clear()
