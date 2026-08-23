"""ONNX Runtime backend for exported YOLO models.

Useful when you want the pipeline to run without the training stack installed,
or on a machine where only ONNX Runtime has hardware acceleration. Handles both
common export layouts:

* ``(1, 4 + nc, N)``  -- YOLOv8/v9/v11 style, no objectness column
* ``(1, N, 5 + nc)``  -- YOLOv5/v7 style, with an objectness column
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from ..core.geometry import cxcywh_to_xyxy, nms
from ..core.types import Detections
from .base import COCO_CLASSES, BaseDetector

__all__ = ["ONNXDetector"]

_IMPORT_HINT = (
    "The ONNX backend needs onnxruntime.\n"
    "  pip install onnxruntime          # CPU\n"
    "  pip install onnxruntime-gpu      # CUDA"
)


def letterbox(
    image: np.ndarray, new_shape: Tuple[int, int], color: int = 114
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize preserving aspect ratio and pad to ``new_shape``.

    Returns the padded image, the scale factor applied, and the ``(left, top)``
    padding, which together let you map boxes back to original coordinates.
    """
    import cv2

    h, w = image.shape[:2]
    new_h, new_w = new_shape
    scale = min(new_h / h, new_w / w)
    resized_w, resized_h = int(round(w * scale)), int(round(h * scale))

    if (resized_w, resized_h) != (w, h):
        image = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

    pad_w, pad_h = new_w - resized_w, new_h - resized_h
    left, top = pad_w // 2, pad_h // 2
    padded = cv2.copyMakeBorder(
        image,
        top,
        pad_h - top,
        left,
        pad_w - left,
        cv2.BORDER_CONSTANT,
        value=(color, color, color),
    )
    return padded, scale, (float(left), float(top))


class ONNXDetector(BaseDetector):
    """Runs an exported YOLO ``.onnx`` graph through ONNX Runtime.

    Args:
        weights: path to the ``.onnx`` file.
        image_size: square inference resolution the model was exported at.
        providers: ONNX Runtime execution providers, highest priority first.
            Defaults to CUDA when available, otherwise CPU.
        class_names: label space; defaults to COCO.
    """

    def __init__(
        self,
        weights: str,
        image_size: int = 640,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.7,
        classes: Optional[Sequence[int]] = None,
        providers: Optional[Sequence[str]] = None,
        class_names: Optional[Sequence[str]] = None,
        **kwargs,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise ImportError(_IMPORT_HINT) from exc

        if providers is None:
            available = ort.get_available_providers()
            preferred = ("CUDAExecutionProvider", "CPUExecutionProvider")
            providers = [p for p in preferred if p in available]

        self.weights = weights
        self.session = ort.InferenceSession(weights, providers=list(providers))
        self.input_name = self.session.get_inputs()[0].name
        self.iou_threshold = float(iou_threshold)

        # Prefer the shape baked into the graph; fall back to the argument when
        # the export used dynamic axes.
        shape = self.session.get_inputs()[0].shape
        h = shape[2] if isinstance(shape[2], int) else image_size
        w = shape[3] if isinstance(shape[3], int) else image_size
        self.input_shape: Tuple[int, int] = (int(h), int(w))

        super().__init__(
            class_names=class_names or COCO_CLASSES,
            confidence_threshold=confidence_threshold,
            classes=classes,
            min_box_area=kwargs.get("min_box_area"),
            max_box_area=kwargs.get("max_box_area"),
        )

    # --------------------------------------------------------------- inference
    def infer(self, frame: np.ndarray) -> Detections:
        padded, scale, (pad_x, pad_y) = letterbox(frame, self.input_shape)

        blob = padded[:, :, ::-1].transpose(2, 0, 1)  # BGR HWC -> RGB CHW
        blob = np.ascontiguousarray(blob, dtype=np.float32) / 255.0
        blob = blob[None]

        outputs = self.session.run(None, {self.input_name: blob})
        boxes, scores, class_ids = self._decode(outputs[0])
        if len(boxes) == 0:
            return Detections.empty()

        keep = nms(boxes, scores, self.iou_threshold, class_ids)
        boxes, scores, class_ids = boxes[keep], scores[keep], class_ids[keep]

        # Undo the letterbox to get back to original frame coordinates.
        boxes[:, [0, 2]] -= pad_x
        boxes[:, [1, 3]] -= pad_y
        boxes /= scale

        return Detections(xyxy=boxes, confidence=scores, class_id=class_ids)

    def _decode(self, output: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Normalise either export layout into ``(boxes_xyxy, scores, class_ids)``."""
        pred = np.squeeze(output, axis=0) if output.ndim == 3 else output

        n_classes = len(self.class_names)
        if pred.shape[0] in (4 + n_classes, 5 + n_classes) and pred.shape[0] < pred.shape[1]:
            pred = pred.T  # (4 + nc, N) -> (N, 4 + nc)

        if pred.shape[1] == 5 + n_classes:
            # v5/v7: [cx, cy, w, h, objectness, class scores...]
            objectness = pred[:, 4]
            class_scores = pred[:, 5:] * objectness[:, None]
        else:
            # v8+: [cx, cy, w, h, class scores...]
            class_scores = pred[:, 4:]

        class_ids = class_scores.argmax(axis=1).astype(np.int32)
        scores = class_scores[np.arange(len(class_ids)), class_ids].astype(np.float32)

        keep = scores >= self.confidence_threshold
        if not keep.any():
            return np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.int32)

        boxes = cxcywh_to_xyxy(pred[keep, :4])
        return boxes, scores[keep], class_ids[keep]

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"ONNXDetector(weights={self.weights!r}, input={self.input_shape})"
