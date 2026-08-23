"""VisionFlow -- a real-time computer vision pipeline.

Object detection, multi-object tracking, line counting, zone monitoring and
video analytics, driven by YOLO and ByteTrack.

    from visionflow import Config, Pipeline

    pipeline = Pipeline.from_config(Config.load("configs/traffic.yaml"))
    summary = pipeline.run()

Submodules are imported lazily, so ``import visionflow`` stays fast and does not
drag in OpenCV or a model runtime until you actually build something.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

_LAZY = {
    "Pipeline": "visionflow.core.pipeline",
    "RunSummary": "visionflow.core.pipeline",
    "Config": "visionflow.config",
    "ConfigError": "visionflow.config",
    "Detections": "visionflow.core.types",
    "Event": "visionflow.core.types",
    "FrameResult": "visionflow.core.types",
    "Anchor": "visionflow.core.types",
    "ByteTrack": "visionflow.tracking.byte_tracker",
    "YOLODetector": "visionflow.detection.yolo",
    "ONNXDetector": "visionflow.detection.onnx_detector",
    "SyntheticDetector": "visionflow.detection.synthetic",
    "LineZone": "visionflow.analytics.line_counter",
    "PolygonZone": "visionflow.analytics.zone",
    "SpeedEstimator": "visionflow.analytics.speed",
    "ViewTransformer": "visionflow.analytics.speed",
    "HeatMap": "visionflow.analytics.heatmap",
    "TrackHistory": "visionflow.analytics.trajectory",
    "ObjectCounter": "visionflow.analytics.counter",
    "create_source": "visionflow.io.source",
    "Renderer": "visionflow.viz.renderer",
}

__all__ = ["__version__", *sorted(_LAZY)]

if TYPE_CHECKING:  # pragma: no cover - for type checkers and IDEs only
    from .analytics.counter import ObjectCounter
    from .analytics.heatmap import HeatMap
    from .analytics.line_counter import LineZone
    from .analytics.speed import SpeedEstimator, ViewTransformer
    from .analytics.trajectory import TrackHistory
    from .analytics.zone import PolygonZone
    from .config import Config, ConfigError
    from .core.pipeline import Pipeline, RunSummary
    from .core.types import Anchor, Detections, Event, FrameResult
    from .detection.onnx_detector import ONNXDetector
    from .detection.synthetic import SyntheticDetector
    from .detection.yolo import YOLODetector
    from .io.source import create_source
    from .tracking.byte_tracker import ByteTrack
    from .viz.renderer import Renderer


def __getattr__(name: str) -> Any:
    module_path = _LAZY.get(name)
    if module_path is None:
        raise AttributeError(f"module 'visionflow' has no attribute {name!r}")
    value = getattr(importlib.import_module(module_path), name)
    globals()[name] = value  # cache, so the lookup only happens once
    return value


def __dir__():
    return sorted(__all__)
