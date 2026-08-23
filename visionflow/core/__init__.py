"""Core data types, geometry and the pipeline orchestrator."""

from .geometry import box_iou_batch, points_in_polygon, polygon_area, segments_intersect
from .pipeline import Pipeline, RunSummary
from .types import Anchor, Detections, Event, FrameResult

__all__ = [
    "Anchor",
    "Detections",
    "Event",
    "FrameResult",
    "Pipeline",
    "RunSummary",
    "box_iou_batch",
    "points_in_polygon",
    "polygon_area",
    "segments_intersect",
]
