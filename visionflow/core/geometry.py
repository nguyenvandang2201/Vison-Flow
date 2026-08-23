"""Vectorised geometry primitives.

These are the numeric building blocks under the tracker (IoU costs, box/state
conversions) and the analytics stage (point-in-polygon, line crossings). All of
them are pure NumPy so they stay fast and testable without OpenCV installed.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

__all__ = [
    "box_iou_batch",
    "box_ioa_batch",
    "nms",
    "xyxy_to_xyah",
    "xyah_to_xyxy",
    "xyxy_to_cxcywh",
    "cxcywh_to_xyxy",
    "points_in_polygon",
    "polygon_area",
    "polygon_centroid",
    "signed_side",
    "segments_intersect",
    "as_polygon",
]

EPS = 1e-9


# --------------------------------------------------------------------- boxes
def box_iou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two sets of xyxy boxes.

    Args:
        boxes_a: (N, 4) array.
        boxes_b: (M, 4) array.

    Returns:
        (N, M) float32 array of intersection-over-union values.
    """
    a = np.asarray(boxes_a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)

    area_a = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    area_b = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)

    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clip(min=0.0)
    inter = wh[..., 0] * wh[..., 1]

    union = area_a[:, None] + area_b[None, :] - inter
    return (inter / np.maximum(union, EPS)).astype(np.float32)


def box_ioa_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Intersection over the area of ``boxes_a`` -- useful for containment tests."""
    a = np.asarray(boxes_a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)

    area_a = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clip(min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    return (inter / np.maximum(area_a[:, None], EPS)).astype(np.float32)


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.5,
    class_ids: np.ndarray = None,
) -> np.ndarray:
    """Greedy non-maximum suppression.

    Args:
        boxes: (N, 4) xyxy boxes.
        scores: (N,) confidences.
        iou_threshold: boxes overlapping a kept box by more than this are dropped.
        class_ids: optional (N,) class labels; when given, suppression is
            class-aware so a car never suppresses an overlapping pedestrian.

    Returns:
        Indices of the boxes to keep, ordered by descending score.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(boxes) == 0:
        return np.empty(0, dtype=np.int64)

    if class_ids is not None:
        # Offset each class into its own coordinate band so cross-class pairs
        # can never overlap, then run a single suppression pass.
        class_ids = np.asarray(class_ids).reshape(-1)
        offset = class_ids.astype(np.float32) * (boxes.max() + 1.0)
        boxes = boxes + offset[:, None]

    order = np.argsort(-scores)
    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        ious = box_iou_batch(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def xyxy_to_xyah(boxes: np.ndarray) -> np.ndarray:
    """xyxy -> (center x, center y, aspect ratio, height), the Kalman state space."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    cx = boxes[:, 0] + w / 2.0
    cy = boxes[:, 1] + h / 2.0
    a = w / np.maximum(h, EPS)
    return np.stack([cx, cy, a, h], axis=1).astype(np.float32)


def xyah_to_xyxy(states: np.ndarray) -> np.ndarray:
    """Inverse of :func:`xyxy_to_xyah`."""
    states = np.asarray(states, dtype=np.float32).reshape(-1, 4)
    cx, cy, a, h = states[:, 0], states[:, 1], states[:, 2], states[:, 3]
    w = a * h
    return np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=1).astype(
        np.float32
    )


def xyxy_to_cxcywh(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    return np.stack([boxes[:, 0] + w / 2.0, boxes[:, 1] + h / 2.0, w, h], axis=1).astype(np.float32)


def cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    return np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=1).astype(
        np.float32
    )


# ------------------------------------------------------------------ polygons
def as_polygon(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Normalise a sequence of points into an (K, 2) float32 polygon."""
    poly = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(poly) < 3:
        raise ValueError(f"a polygon needs at least 3 vertices, got {len(poly)}")
    return poly


def points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Even-odd ray casting test, vectorised over all points at once.

    Args:
        points: (N, 2) array of query points.
        polygon: (K, 2) array of polygon vertices, open or closed.

    Returns:
        (N,) boolean mask, True where the point lies inside the polygon.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    poly = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    if len(poly) >= 2 and np.allclose(poly[0], poly[-1]):
        poly = poly[:-1]
    if len(poly) < 3:
        return np.zeros(len(pts), dtype=bool)

    x, y = pts[:, 0], pts[:, 1]
    x1, y1 = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)

    # Edges straddling the horizontal ray through each point.
    straddles = (y1[None, :] > y[:, None]) != (y2[None, :] > y[:, None])
    # x coordinate where each edge crosses that ray.
    denom = np.where(np.abs(y2 - y1) < EPS, EPS, y2 - y1)
    t = (y[:, None] - y1[None, :]) / denom[None, :]
    x_cross = x1[None, :] + t * (x2 - x1)[None, :]

    crossings = straddles & (x[:, None] < x_cross)
    return (crossings.sum(axis=1) % 2).astype(bool)


def polygon_area(polygon: np.ndarray) -> float:
    """Absolute area via the shoelace formula."""
    poly = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def polygon_centroid(polygon: np.ndarray) -> Tuple[float, float]:
    """Area-weighted centroid, falling back to the vertex mean for degenerate input."""
    poly = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    x, y = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y2 - x2 * y
    area = cross.sum() / 2.0
    if abs(area) < EPS:
        return float(x.mean()), float(y.mean())
    cx = float(((x + x2) * cross).sum() / (6.0 * area))
    cy = float(((y + y2) * cross).sum() / (6.0 * area))
    return cx, cy


# --------------------------------------------------------------------- lines
def signed_side(
    points: np.ndarray, start: Sequence[float], end: Sequence[float]
) -> np.ndarray:
    """Which side of the directed line ``start -> end`` each point falls on.

    Returns a (N,) array of ``+1``, ``-1`` or ``0`` (exactly on the line).

    Note the sign convention in *image* coordinates, where y grows downwards:
    ``+1`` is the side 90 degrees **clockwise** from the direction of travel --
    below a left-to-right line, right of a top-to-bottom one. That is the
    mirror of the usual textbook result, which assumes y grows upwards.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    sx, sy = float(start[0]), float(start[1])
    ex, ey = float(end[0]), float(end[1])
    cross = (ex - sx) * (pts[:, 1] - sy) - (ey - sy) * (pts[:, 0] - sx)
    return np.sign(cross).astype(np.int8)


def _orientation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _on_segment(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> bool:
    return bool(
        min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS
        and min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS
    )


def segments_intersect(
    p1: Sequence[float], p2: Sequence[float], q1: Sequence[float], q2: Sequence[float]
) -> bool:
    """True when segment ``p1p2`` intersects segment ``q1q2`` (collinear touching counts)."""
    a, b = np.asarray(p1, dtype=np.float64), np.asarray(p2, dtype=np.float64)
    c, d = np.asarray(q1, dtype=np.float64), np.asarray(q2, dtype=np.float64)

    o1, o2 = _orientation(a, b, c), _orientation(a, b, d)
    o3, o4 = _orientation(c, d, a), _orientation(c, d, b)

    # Proper crossing: each segment separates the other's endpoints.
    if (o1 * o2 < 0) and (o3 * o4 < 0):
        return True

    # Collinear or touching: an endpoint lies on the other segment.
    touching = (
        (abs(o1) < EPS and _on_segment(a, b, c))
        or (abs(o2) < EPS and _on_segment(a, b, d))
        or (abs(o3) < EPS and _on_segment(c, d, a))
        or (abs(o4) < EPS and _on_segment(c, d, b))
    )
    return bool(touching)
