"""Data association: cost matrices and optimal assignment.

``scipy.optimize.linear_sum_assignment`` is used when SciPy is installed; a
self-contained Hungarian (Jonker-Volgenant style) solver is used otherwise, so
tracking works from a NumPy-only install.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from ..core.geometry import box_iou_batch

try:  # pragma: no cover - exercised implicitly by whichever branch is installed
    from scipy.optimize import linear_sum_assignment as _scipy_lsa

    _HAS_SCIPY = True
except ImportError:  # pragma: no cover
    _scipy_lsa = None
    _HAS_SCIPY = False

__all__ = [
    "iou_distance",
    "fuse_score",
    "gate_cost_matrix",
    "linear_assignment",
    "solve_assignment",
]


def iou_distance(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Cost matrix of ``1 - IoU``: 0 means a perfect box match, 1 means disjoint."""
    return 1.0 - box_iou_batch(boxes_a, boxes_b)


def fuse_score(cost_matrix: np.ndarray, det_scores: np.ndarray) -> np.ndarray:
    """Fold detection confidence into an IoU cost matrix.

    ByteTrack's trick: a high-IoU match with a shaky detection should still cost
    more than a high-IoU match with a confident one. Similarity becomes
    ``IoU * score`` and the result is converted back into a cost.
    """
    cost_matrix = np.asarray(cost_matrix, dtype=np.float32)
    if cost_matrix.size == 0:
        return cost_matrix
    scores = np.asarray(det_scores, dtype=np.float32).reshape(1, -1)
    similarity = (1.0 - cost_matrix) * scores
    return 1.0 - similarity


def gate_cost_matrix(
    cost_matrix: np.ndarray, gate_mask: np.ndarray, gated_cost: float = 1e5
) -> np.ndarray:
    """Blank out forbidden pairs (different classes, implausible motion, ...)."""
    out = np.array(cost_matrix, dtype=np.float32, copy=True)
    out[gate_mask] = gated_cost
    return out


# --------------------------------------------------------------------- solver
def _hungarian(cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Minimum-cost assignment for a rectangular matrix, O(n^2 m).

    Shortest augmenting path with dual potentials -- the same algorithm SciPy
    uses, kept here so the tracker has no hard SciPy dependency.
    """
    cost = np.asarray(cost, dtype=np.float64)
    n, m = cost.shape
    transposed = False
    if n > m:
        cost = cost.T
        n, m = m, n
        transposed = True

    u = np.zeros(n + 1)          # row potentials
    v = np.zeros(m + 1)          # column potentials
    p = np.zeros(m + 1, dtype=np.int64)    # p[j] = row matched to column j (1-based, 0 = free)
    way = np.zeros(m + 1, dtype=np.int64)  # predecessor column on the augmenting path

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)

        while True:
            used[j0] = True
            i0 = p[j0]
            free = ~used[1:]

            reduced = cost[i0 - 1] - u[i0] - v[1:]
            better = free & (reduced < minv[1:])
            minv[1:][better] = reduced[better]
            way[1:][better] = j0

            candidates = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(candidates)) + 1
            delta = candidates[j1 - 1]

            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta

            j0 = j1
            if p[j0] == 0:
                break

        # Walk the augmenting path back, flipping matched edges as we go.
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    cols = np.flatnonzero(p[1:] != 0)
    rows = p[1:][cols] - 1
    if transposed:
        rows, cols = cols, rows
    order = np.argsort(rows)
    return rows[order].astype(np.int64), cols[order].astype(np.int64)


def solve_assignment(cost_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(row_indices, col_indices)`` of the minimum-cost assignment."""
    cost_matrix = np.asarray(cost_matrix, dtype=np.float64)
    if cost_matrix.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if _HAS_SCIPY:
        rows, cols = _scipy_lsa(cost_matrix)
        return rows.astype(np.int64), cols.astype(np.int64)
    return _hungarian(cost_matrix)


def linear_assignment(
    cost_matrix: np.ndarray, threshold: float
) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
    """Assign rows to columns, rejecting any pair costing more than ``threshold``.

    Args:
        cost_matrix: ``(N, M)`` costs, lower is better.
        threshold: maximum acceptable cost for a pair to count as a match.

    Returns:
        ``(matches, unmatched_rows, unmatched_cols)`` where ``matches`` is a list
        of ``(row, col)`` index pairs.
    """
    cost_matrix = np.asarray(cost_matrix, dtype=np.float64)
    n_rows, n_cols = cost_matrix.shape

    if cost_matrix.size == 0:
        return (
            [],
            np.arange(n_rows, dtype=np.int64),
            np.arange(n_cols, dtype=np.int64),
        )

    rows, cols = solve_assignment(cost_matrix)
    keep = cost_matrix[rows, cols] <= threshold
    matched_rows, matched_cols = rows[keep], cols[keep]

    matches = list(zip(matched_rows.tolist(), matched_cols.tolist()))
    unmatched_rows = np.setdiff1d(np.arange(n_rows), matched_rows)
    unmatched_cols = np.setdiff1d(np.arange(n_cols), matched_cols)
    return matches, unmatched_rows, unmatched_cols


def class_gate(track_classes: Sequence[int], det_classes: Sequence[int]) -> np.ndarray:
    """Boolean mask of ``(track, detection)`` pairs whose classes disagree."""
    t = np.asarray(track_classes, dtype=np.int32).reshape(-1, 1)
    d = np.asarray(det_classes, dtype=np.int32).reshape(1, -1)
    if t.size == 0 or d.size == 0:
        return np.zeros((t.size, d.size), dtype=bool)
    return t != d
