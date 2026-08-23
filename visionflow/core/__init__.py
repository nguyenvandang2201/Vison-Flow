"""Core data types and geometry primitives."""

from .geometry import box_iou_batch, points_in_polygon, polygon_area, segments_intersect
from .types import Anchor, Detections, Event, FrameResult

__all__ = [
    "Anchor",
    "Detections",
    "Event",
    "FrameResult",
    "box_iou_batch",
    "points_in_polygon",
    "polygon_area",
    "segments_intersect",
]
