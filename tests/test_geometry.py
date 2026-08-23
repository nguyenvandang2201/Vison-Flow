"""Tests for the geometry primitives."""

from __future__ import annotations

import numpy as np
import pytest

from visionflow.core.geometry import (
    box_ioa_batch,
    box_iou_batch,
    cxcywh_to_xyxy,
    nms,
    points_in_polygon,
    polygon_area,
    polygon_centroid,
    segments_intersect,
    signed_side,
    xyah_to_xyxy,
    xyxy_to_cxcywh,
    xyxy_to_xyah,
)

SQUARE = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)


# ---------------------------------------------------------------------- boxes
def test_iou_of_identical_boxes_is_one():
    box = np.array([[0, 0, 10, 10]], dtype=np.float32)
    assert box_iou_batch(box, box)[0, 0] == pytest.approx(1.0)


def test_iou_of_disjoint_boxes_is_zero():
    a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    b = np.array([[20, 20, 30, 30]], dtype=np.float32)
    assert box_iou_batch(a, b)[0, 0] == pytest.approx(0.0)


def test_iou_half_overlap():
    a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    b = np.array([[5, 0, 15, 10]], dtype=np.float32)
    # intersection 50, union 150
    assert box_iou_batch(a, b)[0, 0] == pytest.approx(1 / 3)


def test_iou_matrix_shape():
    a = np.random.default_rng(0).random((5, 4)) * 10
    a[:, 2:] += a[:, :2]
    b = np.random.default_rng(1).random((3, 4)) * 10
    b[:, 2:] += b[:, :2]
    assert box_iou_batch(a, b).shape == (5, 3)


def test_iou_with_empty_input():
    empty = np.empty((0, 4), dtype=np.float32)
    assert box_iou_batch(empty, np.array([[0, 0, 1, 1]])).shape == (0, 1)


def test_ioa_measures_containment():
    small = np.array([[2, 2, 4, 4]], dtype=np.float32)  # fully inside
    big = np.array([[0, 0, 10, 10]], dtype=np.float32)
    assert box_ioa_batch(small, big)[0, 0] == pytest.approx(1.0)
    assert box_ioa_batch(big, small)[0, 0] == pytest.approx(4 / 100)


def test_nms_keeps_the_best_of_an_overlapping_cluster():
    boxes = np.array(
        [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32
    )
    scores = np.array([0.6, 0.9, 0.5], dtype=np.float32)
    keep = nms(boxes, scores, iou_threshold=0.5)
    assert list(keep) == [1, 2]


def test_nms_is_class_aware_when_given_classes():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    assert len(nms(boxes, scores, 0.5)) == 1
    assert len(nms(boxes, scores, 0.5, class_ids=np.array([0, 1]))) == 2


def test_nms_on_empty_input():
    assert len(nms(np.empty((0, 4)), np.empty(0))) == 0


def test_xyah_roundtrip():
    boxes = np.array([[10, 20, 50, 120], [0, 0, 8, 16]], dtype=np.float32)
    assert np.allclose(xyah_to_xyxy(xyxy_to_xyah(boxes)), boxes, atol=1e-4)


def test_cxcywh_roundtrip():
    boxes = np.array([[10, 20, 50, 120]], dtype=np.float32)
    assert np.allclose(cxcywh_to_xyxy(xyxy_to_cxcywh(boxes)), boxes, atol=1e-4)


def test_xyah_encodes_aspect_ratio():
    boxes = np.array([[0, 0, 40, 80]], dtype=np.float32)
    cx, cy, a, h = xyxy_to_xyah(boxes)[0]
    assert (cx, cy) == pytest.approx((20.0, 40.0))
    assert a == pytest.approx(0.5)
    assert h == pytest.approx(80.0)


# ------------------------------------------------------------------ polygons
def test_point_inside_and_outside_a_square():
    points = np.array([[50, 50], [150, 50], [-5, 20]], dtype=np.float32)
    assert list(points_in_polygon(points, SQUARE)) == [True, False, False]


def test_point_in_concave_polygon():
    # A 'C' shape: the notch on the right must read as outside.
    poly = np.array(
        [[0, 0], [100, 0], [100, 40], [40, 40], [40, 60], [100, 60], [100, 100], [0, 100]],
        dtype=np.float32,
    )
    points = np.array([[20, 50], [70, 50], [70, 20]], dtype=np.float32)
    assert list(points_in_polygon(points, poly)) == [True, False, True]


def test_closed_polygon_is_accepted():
    closed = np.vstack([SQUARE, SQUARE[:1]])
    assert points_in_polygon(np.array([[50, 50]]), closed)[0]


def test_point_in_polygon_with_no_points():
    assert points_in_polygon(np.empty((0, 2)), SQUARE).shape == (0,)


def test_degenerate_polygon_contains_nothing():
    line = np.array([[0, 0], [10, 0]], dtype=np.float32)
    assert not points_in_polygon(np.array([[5, 0]]), line).any()


def test_polygon_area_and_centroid():
    assert polygon_area(SQUARE) == pytest.approx(10000.0)
    assert polygon_centroid(SQUARE) == pytest.approx((50.0, 50.0))


def test_polygon_area_is_orientation_independent():
    assert polygon_area(SQUARE[::-1]) == pytest.approx(polygon_area(SQUARE))


def test_centroid_of_degenerate_polygon_falls_back_to_vertex_mean():
    collinear = np.array([[0, 0], [5, 0], [10, 0]], dtype=np.float32)
    assert polygon_centroid(collinear) == pytest.approx((5.0, 0.0))


# --------------------------------------------------------------------- lines
def test_signed_side_left_right_and_on():
    points = np.array([[0, 10], [0, -10], [5, 0]], dtype=np.float32)
    # Line pointing along +x; image y grows down, so +y is "left" by cross product.
    sides = signed_side(points, (0, 0), (10, 0))
    assert list(sides) == [1, -1, 0]


def test_signed_side_flips_with_direction():
    points = np.array([[0, 10]], dtype=np.float32)
    assert signed_side(points, (0, 0), (10, 0))[0] == -signed_side(points, (10, 0), (0, 0))[0]


def test_segments_intersect_crossing():
    assert segments_intersect((0, 0), (10, 10), (0, 10), (10, 0))


def test_segments_do_not_intersect_when_apart():
    assert not segments_intersect((0, 0), (1, 1), (5, 5), (6, 6))


def test_collinear_touching_segments_count_as_intersecting():
    assert segments_intersect((0, 0), (5, 0), (5, 0), (10, 0))


def test_parallel_segments_never_intersect():
    assert not segments_intersect((0, 0), (10, 0), (0, 5), (10, 5))
