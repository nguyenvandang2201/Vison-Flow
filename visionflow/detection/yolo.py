"""YOLO detector backed by the Ultralytics runtime.

Kept deliberately thin: load the weights, run the model, and translate whatever
the runtime hands back into a :class:`Detections` batch. Everything else --
thresholds, class filters, size gates -- lives in :class:`BaseDetector` so the
ONNX backend behaves the same way.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ..core.types import Detections
from .base import BaseDetector

__all__ = ["YOLODetector"]

_IMPORT_HINT = (
    "The YOLO backend needs the Ultralytics runtime.\n"
    "  pip install ultralytics\n"
    "Or point the config at an exported model and use backend: onnx instead."
)


class YOLODetector(BaseDetector):
    """Ultralytics YOLO (v8/v9/v10/v11) detector.

    Args:
        weights: path to a ``.pt`` checkpoint, or a model name such as
            ``yolov8n.pt`` which the runtime downloads on first use.
        device: ``"cpu"``, ``"cuda"``, ``"cuda:0"``, ``"mps"`` or ``None`` to let
            the runtime choose.
        image_size: inference resolution; smaller is faster and less accurate.
        confidence_threshold: minimum score to keep a detection.
        iou_threshold: NMS overlap threshold.
        classes: restrict output to these class indices.
        half: use FP16 weights. Ignored on CPU, where it is not supported.
        max_detections: hard cap on boxes returned per frame.
    """

    def __init__(
        self,
        weights: str = "yolov8n.pt",
        device: Optional[str] = None,
        image_size: int = 640,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.7,
        classes: Optional[Sequence[int]] = None,
        half: bool = False,
        max_detections: int = 300,
        verbose: bool = False,
        **kwargs,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise ImportError(_IMPORT_HINT) from exc

        self.weights = weights
        self.model = YOLO(weights)
        self.device = device
        self.image_size = int(image_size)
        self.iou_threshold = float(iou_threshold)
        self.half = bool(half)
        self.max_detections = int(max_detections)
        self.verbose = bool(verbose)

        min_box_area = kwargs.pop("min_box_area", None)
        max_box_area = kwargs.pop("max_box_area", None)
        # Anything left over is forwarded verbatim to the runtime's predict().
        self._extra = kwargs

        names = self.model.names
        if isinstance(names, dict):
            names = [names[i] for i in sorted(names)]

        super().__init__(
            class_names=names,
            confidence_threshold=confidence_threshold,
            classes=classes,
            min_box_area=min_box_area,
            max_box_area=max_box_area,
        )

    def infer(self, frame: np.ndarray) -> Detections:
        results = self.model.predict(
            frame,
            imgsz=self.image_size,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            half=self.half,
            max_det=self.max_detections,
            classes=self.classes,
            verbose=self.verbose,
            **self._extra,
        )
        if not results:
            return Detections.empty()

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return Detections.empty()

        return Detections(
            xyxy=boxes.xyxy.cpu().numpy(),
            confidence=boxes.conf.cpu().numpy(),
            class_id=boxes.cls.cpu().numpy().astype(np.int32),
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"YOLODetector(weights={self.weights!r}, imgsz={self.image_size})"
