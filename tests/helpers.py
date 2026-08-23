"""Small builders shared by the test modules."""

from __future__ import annotations

import numpy as np

from visionflow.core.types import Detections


def moving_box(
    frame: int, start=(100.0, 100.0), velocity=(6.0, 0.0), size=(40.0, 80.0)
) -> np.ndarray:
    """A single box translating at constant velocity -- the simplest track."""
    cx = start[0] + velocity[0] * frame
    cy = start[1] + velocity[1] * frame
    w, h = size
    return np.array(
        [[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]], dtype=np.float32
    )


def as_detections(boxes, score: float = 0.9, class_id: int = 0) -> Detections:
    """Wrap raw boxes in a Detections batch with uniform score and class."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return Detections(
        xyxy=boxes,
        confidence=np.full(len(boxes), score, dtype=np.float32),
        class_id=np.full(len(boxes), class_id, dtype=np.int32),
    )


def box_at(cx: float, cy: float, w: float = 40.0, h: float = 80.0) -> np.ndarray:
    """One box centred on a point."""
    return np.array(
        [[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]], dtype=np.float32
    )
