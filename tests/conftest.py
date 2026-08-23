"""Shared fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from visionflow.core.types import Detections


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture
def detections() -> Detections:
    """Four boxes with distinct classes, scores and tracker ids."""
    return Detections(
        xyxy=np.array(
            [
                [10, 10, 50, 90],
                [100, 20, 160, 120],
                [200, 200, 260, 300],
                [300, 100, 340, 180],
            ],
            dtype=np.float32,
        ),
        confidence=np.array([0.9, 0.75, 0.4, 0.2], dtype=np.float32),
        class_id=np.array([0, 2, 0, 7], dtype=np.int32),
        tracker_id=np.array([1, 2, 3, -1], dtype=np.int32),
    )
