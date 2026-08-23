"""Writing your own analyzer, and driving the pipeline frame by frame.

The built-in analytics cover counting, zones, dwell, speed and density. When you
need something else, implement :class:`Analyzer` and append it to
``pipeline.analyzers`` -- the pipeline calls every analyzer with the same
tracked detections and collects whatever events they return.

This one raises an event when an object reverses direction, which is how you
would flag a vehicle turning around on a one-way street.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from visionflow import Config, Pipeline
from visionflow.analytics.base import Analyzer
from visionflow.core.types import Anchor, Detections, Event


class ReversalDetector(Analyzer):
    """Flags tracks whose direction of travel flips.

    Direction is taken over a short window rather than between consecutive
    frames: box jitter alone will flip a frame-to-frame vector constantly, and
    every one of those would be a false alarm.
    """

    name = "reversal"

    def __init__(self, window: int = 8, min_speed: float = 3.0) -> None:
        self.window = window
        self.min_speed = min_speed
        self.reset()

    def reset(self) -> None:
        self._history: Dict[int, List[np.ndarray]] = {}
        self._last_direction: Dict[int, np.ndarray] = {}
        self.reversals = 0

    def update(
        self, detections: Detections, frame_index: int, timestamp: float
    ) -> List[Event]:
        events: List[Event] = []
        tracked = detections[detections.is_tracked]
        points = tracked.anchors(Anchor.BOTTOM_CENTER)

        for i in range(len(tracked)):
            tracker_id = int(tracked.tracker_id[i])
            history = self._history.setdefault(tracker_id, [])
            history.append(points[i])
            if len(history) > self.window:
                history.pop(0)
            if len(history) < self.window:
                continue

            velocity = history[-1] - history[0]
            speed = float(np.linalg.norm(velocity))
            if speed < self.min_speed:
                continue
            direction = velocity / speed

            previous = self._last_direction.get(tracker_id)
            self._last_direction[tracker_id] = direction
            if previous is None:
                continue

            # A dot product below zero means the heading has flipped by more
            # than 90 degrees -- a genuine reversal, not a lane change.
            if float(previous @ direction) < -0.3:
                self.reversals += 1
                events.append(
                    Event(
                        kind="direction_reversal",
                        frame_index=frame_index,
                        timestamp=timestamp,
                        tracker_id=tracker_id,
                        class_id=int(tracked.class_id[i]),
                        label=self.name,
                    )
                )
        return events

    def stats(self) -> Dict[str, Any]:
        return {"name": self.name, "reversals": self.reversals}


def main() -> int:
    config = Config.from_dict(
        {
            "source": {"path": "demo", "max_frames": 240},
            "detector": {"backend": "synthetic", "confidence": 0.2},
            "output": {"video": "outputs/custom_analyzer.mp4"},
        }
    )
    pipeline = Pipeline.from_config(config)

    reversals = ReversalDetector()
    pipeline.analyzers.append(reversals)

    # Driving the loop by hand, rather than calling pipeline.run().
    for frame_index, timestamp, frame in pipeline.source:
        result = pipeline.process(frame, frame_index, timestamp)
        for event in result.events:
            if event.kind == "direction_reversal":
                print(f"frame {event.frame_index}: track #{event.tracker_id} turned around")

    print(f"\n{reversals.reversals} reversals over {pipeline.frames_processed} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
