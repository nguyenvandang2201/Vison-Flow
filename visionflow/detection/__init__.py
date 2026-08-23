"""Detector backends.

``YOLODetector`` and ``ONNXDetector`` are imported lazily: each pulls in a heavy
runtime, and a config that uses one should not pay for the other.
"""

from typing import TYPE_CHECKING, Any

from .base import COCO_CLASSES, BaseDetector
from .synthetic import SyntheticDetector

__all__ = [
    "BaseDetector",
    "COCO_CLASSES",
    "SyntheticDetector",
    "YOLODetector",
    "ONNXDetector",
]

if TYPE_CHECKING:  # pragma: no cover
    from .onnx_detector import ONNXDetector
    from .yolo import YOLODetector

_LAZY = {"YOLODetector": ".yolo", "ONNXDetector": ".onnx_detector"}


def __getattr__(name: str) -> Any:
    if name not in _LAZY:
        raise AttributeError(f"module 'visionflow.detection' has no attribute {name!r}")
    import importlib

    module = importlib.import_module(_LAZY[name], __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
