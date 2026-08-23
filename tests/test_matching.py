"""Tests for the assignment solver and cost matrices.

The Hungarian fallback is exercised directly rather than only through whichever
solver happens to be installed, so a NumPy-only deployment is covered too.
"""

from __future__ import annotations

import numpy as np
import pytest

from visionflow.tracking.matching import (
    _hungarian,
    class_gate,
    fuse_score,
    gate_cost_matrix,
    iou_distance,
    linear_assignment,
    solve_assignment,
)


def _cost_of(matrix, rows, cols):
    return float(matrix[rows, cols].sum())


def test_hungarian_finds_the_optimal_square_assignment():
    # The greedy choice (0, 0) costs 1 but forces a 4 later; optimal is 2 + 2.
    cost = np.array([[1.0, 2.0], [4.0, 2.0]])
    rows, cols = _hungarian(cost)
    assert _cost_of(cost, rows, cols) == pytest.approx(3.0)


def test_hungarian_handles_more_columns_than_rows():
    cost = np.array([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0]])
    rows, cols = _hungarian(cost)
    assert len(rows) == 2
    assert len(set(cols.tolist())) == 2
    assert _cost_of(cost, rows, cols) == pytest.approx(3.0)


def test_hungarian_handles_more_rows_than_columns():
    # Both columns must be used, so the cheapest pair (1, 1) = 0 cannot be
    # combined with (1, 0); the optimum is (0, 1) + (1, 0) = 2 + 1.
    cost = np.array([[4.0, 2.0], [1.0, 0.0], [3.0, 5.0]])
    rows, cols = _hungarian(cost)
    assert len(rows) == 2
    assert len(set(rows.tolist())) == 2
    assert len(set(cols.tolist())) == 2
    assert _cost_of(cost, rows, cols) == pytest.approx(3.0)


@pytest.mark.parametrize("shape", [(1, 1), (3, 3), (4, 7), (9, 5), (12, 12)])
def test_hungarian_matches_the_installed_solver(shape):
    scipy = pytest.importorskip("scipy.optimize")
    cost = np.random.default_rng(shape[0] * 100 + shape[1]).random(shape) * 10

    rows, cols = _hungarian(cost)
    ref_rows, ref_cols = scipy.linear_sum_assignment(cost)
    assert _cost_of(cost, rows, cols) == pytest.approx(
        _cost_of(cost, ref_rows, ref_cols), abs=1e-9
    )


def test_hungarian_handles_negative_costs():
    cost = np.array([[-5.0, 1.0], [2.0, -3.0]])
    rows, cols = _hungarian(cost)
    assert _cost_of(cost, rows, cols) == pytest.approx(-8.0)


def test_solve_assignment_on_empty_matrix():
    rows, cols = solve_assignment(np.empty((0, 3)))
    assert len(rows) == 0 and len(cols) == 0


def test_linear_assignment_rejects_costs_above_the_threshold():
    cost = np.array([[0.1, 0.9], [0.9, 0.95]])
    matches, unmatched_rows, unmatched_cols = linear_assignment(cost, threshold=0.5)
    assert matches == [(0, 0)]
    assert list(unmatched_rows) == [1]
    assert list(unmatched_cols) == [1]


def test_linear_assignment_with_no_rows():
    matches, unmatched_rows, unmatched_cols = linear_assignment(
        np.empty((0, 2)), threshold=0.5
    )
    assert matches == []
    assert len(unmatched_rows) == 0
    assert list(unmatched_cols) == [0, 1]


def test_linear_assignment_returns_every_index_exactly_once():
    cost = np.random.default_rng(3).random((6, 4))
    matches, unmatched_rows, unmatched_cols = linear_assignment(cost, threshold=1.0)
    matched_rows = [m[0] for m in matches]
    matched_cols = [m[1] for m in matches]
    assert sorted(matched_rows + list(unmatched_rows)) == list(range(6))
    assert sorted(matched_cols + list(unmatched_cols)) == list(range(4))


def test_iou_distance_is_one_minus_iou():
    box = np.array([[0, 0, 10, 10]], dtype=np.float32)
    assert iou_distance(box, box)[0, 0] == pytest.approx(0.0)
    far = np.array([[100, 100, 110, 110]], dtype=np.float32)
    assert iou_distance(box, far)[0, 0] == pytest.approx(1.0)


def test_fuse_score_penalises_weak_detections():
    cost = np.array([[0.2, 0.2]], dtype=np.float32)  # identical IoU
    fused = fuse_score(cost, np.array([0.9, 0.3], dtype=np.float32))
    assert fused[0, 0] < fused[0, 1]


def test_fuse_score_on_empty_matrix():
    assert fuse_score(np.empty((0, 0)), np.empty(0)).size == 0


def test_gate_cost_matrix_blanks_masked_pairs():
    cost = np.zeros((2, 2), dtype=np.float32)
    gated = gate_cost_matrix(cost, np.array([[True, False], [False, True]]))
    assert gated[0, 0] > 1e4
    assert gated[0, 1] == 0.0


def test_class_gate_marks_mismatched_pairs():
    mask = class_gate([0, 1], [0, 0, 1])
    assert mask.shape == (2, 3)
    assert list(mask[0]) == [False, False, True]
    assert list(mask[1]) == [True, True, False]


def test_class_gate_with_empty_input():
    assert class_gate([], [1, 2]).shape == (0, 2)
