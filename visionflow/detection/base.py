"""Detector interface and shared post-processing."""

from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..core.types import Detections

__all__ = ["BaseDetector", "COCO_CLASSES"]

#: Class names of the 80-category COCO set, the default label space for YOLO.
COCO_CLASSES: List[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


class BaseDetector(ABC):
    """Turns a BGR frame into a :class:`Detections` batch.

    Subclasses implement :meth:`infer`; the shared :meth:`__call__` applies the
    confidence, class and size filters so every backend behaves identically.
    """

    def __init__(
        self,
        class_names: Optional[Sequence[str]] = None,
        confidence_threshold: float = 0.25,
        classes: Optional[Sequence[int]] = None,
        min_box_area: Optional[float] = None,
        max_box_area: Optional[float] = None,
    ) -> None:
        self.class_names: List[str] = list(class_names) if class_names else list(COCO_CLASSES)
        self.confidence_threshold = float(confidence_threshold)
        self.classes = list(classes) if classes is not None else None
        self.min_box_area = min_box_area
        self.max_box_area = max_box_area

    @abstractmethod
    def infer(self, frame: np.ndarray) -> Detections:
        """Run the model on one BGR frame and return raw detections."""

    def __call__(self, frame: np.ndarray) -> Detections:
        detections = self.infer(frame)
        detections = detections.filter_by_confidence(self.confidence_threshold)
        detections = detections.filter_by_class(self.classes)
        detections = detections.filter_by_area(self.min_box_area, self.max_box_area)
        if frame is not None and frame.ndim >= 2:
            detections = detections.clip(frame.shape[1], frame.shape[0])
        return detections

    # ------------------------------------------------------------------ labels
    def label_of(self, class_id: int) -> str:
        """Human-readable name for a class index, falling back to ``class_<id>``."""
        if 0 <= class_id < len(self.class_names):
            return self.class_names[class_id]
        return f"class_{class_id}"

    def class_index(self, name: str) -> int:
        """Index of a class by name. Raises :class:`KeyError` if unknown."""
        try:
            return self.class_names.index(name)
        except ValueError as exc:
            raise KeyError(f"unknown class name {name!r}") from exc

    def resolve_classes(self, names: Optional[Sequence[str]]) -> Optional[List[int]]:
        """Map a list of class names to indices, for config files that use names."""
        if names is None:
            return None
        lookup: Dict[str, int] = {n: i for i, n in enumerate(self.class_names)}
        resolved = []
        for name in names:
            if isinstance(name, int) or (isinstance(name, str) and name.isdigit()):
                resolved.append(int(name))
            elif name in lookup:
                resolved.append(lookup[name])
            else:
                raise KeyError(
                    f"unknown class {name!r}; the model knows {len(self.class_names)} classes"
                )
        return resolved

    def warmup(self, width: int = 640, height: int = 640) -> None:
        """Run one throwaway inference so the first real frame is not the slow one."""
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        with contextlib.suppress(Exception):  # warmup must never break a run
            self.infer(blank)
