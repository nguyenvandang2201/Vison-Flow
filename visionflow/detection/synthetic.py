"""A detector that reads a :class:`SyntheticScene` instead of a neural network.

It exists so the whole pipeline -- tracking, counting, zones, rendering, the
CLI -- can be run and tested end to end with no model weights, no GPU and no
video file. It also makes tracker regressions visible: the scene has known
ground-truth identities, so id switches can be counted exactly.

The detections are deliberately imperfect. Box jitter, confidence variation and
random dropouts reproduce the failure modes a real detector has, which is what
the second ByteTrack association pass exists to survive.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ..core.types import Detections
from ..utils.scene import SCENE_CLASSES, SyntheticScene
from .base import COCO_CLASSES, BaseDetector

__all__ = ["SyntheticDetector"]


class SyntheticDetector(BaseDetector):
    """Emits noisy detections for a scripted scene.

    Args:
        scene: the scene to read ground truth from.
        jitter: standard deviation of the per-corner box noise, in pixels.
        dropout: probability that a visible object is missed entirely.
        low_score_rate: probability that a detection is reported with a weak
            score, mimicking an occluded or blurred object.
        seed: RNG seed for the noise.
    """

    def __init__(
        self,
        scene: Optional[SyntheticScene] = None,
        jitter: float = 2.5,
        dropout: float = 0.03,
        low_score_rate: float = 0.12,
        confidence_threshold: float = 0.1,
        classes: Optional[Sequence[int]] = None,
        seed: int = 11,
        **kwargs,
    ) -> None:
        self.scene = scene or SyntheticScene()
        self.jitter = float(jitter)
        self.dropout = float(dropout)
        self.low_score_rate = float(low_score_rate)
        self._rng = np.random.default_rng(seed)
        self._frame_index = -1

        names = list(COCO_CLASSES)
        for idx, name in SCENE_CLASSES.items():
            if idx < len(names):
                names[idx] = name

        super().__init__(
            class_names=names,
            confidence_threshold=confidence_threshold,
            classes=classes,
            min_box_area=kwargs.get("min_box_area"),
            max_box_area=kwargs.get("max_box_area"),
        )

    def seek(self, frame_index: int) -> None:
        """Point the detector at a specific frame of the scene."""
        self._frame_index = frame_index - 1

    def infer(self, frame: np.ndarray) -> Detections:
        self._frame_index += 1
        boxes, class_ids, _ = self.scene.boxes_at(self._frame_index)
        if len(boxes) == 0:
            return Detections.empty()

        rng = self._rng
        keep = rng.random(len(boxes)) >= self.dropout
        boxes, class_ids = boxes[keep], class_ids[keep]
        if len(boxes) == 0:
            return Detections.empty()

        boxes = boxes + rng.normal(0.0, self.jitter, size=boxes.shape).astype(np.float32)

        weak = rng.random(len(boxes)) < self.low_score_rate
        scores = np.where(
            weak,
            rng.uniform(0.12, 0.34, len(boxes)),
            rng.uniform(0.62, 0.96, len(boxes)),
        ).astype(np.float32)

        return Detections(xyxy=boxes, confidence=scores, class_id=class_ids)

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"SyntheticDetector(actors={len(self.scene.actors)})"
