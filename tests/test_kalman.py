"""Tests for the constant-velocity Kalman filter."""

from __future__ import annotations

import numpy as np
import pytest

from visionflow.core.geometry import xyxy_to_xyah
from visionflow.tracking.kalman import CHI2INV95, KalmanFilter


@pytest.fixture
def kf() -> KalmanFilter:
    return KalmanFilter()


def measurement(cx: float, cy: float, h: float = 80.0, a: float = 0.5) -> np.ndarray:
    return np.array([cx, cy, a, h], dtype=np.float64)


def test_initiate_starts_at_the_measurement_with_zero_velocity(kf):
    mean, cov = kf.initiate(measurement(100, 200))
    assert mean[:4] == pytest.approx([100, 200, 0.5, 80])
    assert mean[4:] == pytest.approx([0, 0, 0, 0])
    assert cov.shape == (8, 8)
    assert np.all(np.diag(cov) > 0)


def test_predict_without_updates_does_not_move_a_still_track(kf):
    mean, cov = kf.initiate(measurement(100, 200))
    mean, cov = kf.predict(mean, cov)
    assert mean[:2] == pytest.approx([100, 200])


def test_predict_grows_uncertainty(kf):
    mean, cov = kf.initiate(measurement(100, 200))
    before = np.trace(cov)
    _, cov = kf.predict(mean, cov)
    assert np.trace(cov) > before


def test_filter_learns_constant_velocity(kf):
    """After tracking a steadily moving box, prediction should lead it."""
    velocity = 6.0
    mean, cov = kf.initiate(measurement(100, 200))
    for step in range(1, 25):
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, measurement(100 + velocity * step, 200))

    assert mean[4] == pytest.approx(velocity, abs=0.5)
    predicted, _ = kf.predict(mean, cov)
    assert predicted[0] == pytest.approx(mean[0] + velocity, abs=0.6)


def test_update_pulls_the_state_towards_the_measurement(kf):
    mean, cov = kf.initiate(measurement(100, 200))
    mean, cov = kf.predict(mean, cov)
    updated, _ = kf.update(mean, cov, measurement(140, 200))
    assert 100 < updated[0] <= 140


def test_update_shrinks_uncertainty(kf):
    mean, cov = kf.initiate(measurement(100, 200))
    mean, cov = kf.predict(mean, cov)
    before = np.trace(cov)
    _, after_cov = kf.update(mean, cov, measurement(102, 200))
    assert np.trace(after_cov) < before


def test_multi_predict_matches_single_predict(kf):
    states = [kf.initiate(measurement(100 + 20 * i, 200, h=60 + 10 * i)) for i in range(4)]
    means = np.stack([m for m, _ in states])
    covs = np.stack([c for _, c in states])

    batch_means, batch_covs = kf.multi_predict(means, covs)
    for i, (mean, cov) in enumerate(states):
        single_mean, single_cov = kf.predict(mean, cov)
        assert batch_means[i] == pytest.approx(single_mean)
        assert batch_covs[i] == pytest.approx(single_cov, abs=1e-9)


def test_multi_predict_on_empty_input(kf):
    means, covs = kf.multi_predict(np.empty((0, 8)), np.empty((0, 8, 8)))
    assert len(means) == 0 and len(covs) == 0


def test_project_adds_observation_noise(kf):
    mean, cov = kf.initiate(measurement(100, 200))
    projected_mean, projected_cov = kf.project(mean, cov)
    assert projected_mean == pytest.approx(mean[:4])
    assert projected_cov.shape == (4, 4)
    assert np.all(np.diag(projected_cov) > np.diag(cov[:4, :4]))


def test_gating_distance_is_small_for_the_measurement_itself(kf):
    mean, cov = kf.initiate(measurement(100, 200))
    distance = kf.gating_distance(mean, cov, measurement(100, 200).reshape(1, 4))
    assert distance[0] == pytest.approx(0.0, abs=1e-6)


def test_gating_distance_rejects_an_implausible_jump(kf):
    mean, cov = kf.initiate(measurement(100, 200))
    near = kf.gating_distance(mean, cov, measurement(105, 200).reshape(1, 4))[0]
    far = kf.gating_distance(mean, cov, measurement(900, 900).reshape(1, 4))[0]
    assert near < CHI2INV95[4] < far


def test_gating_distance_position_only_ignores_shape(kf):
    mean, cov = kf.initiate(measurement(100, 200, h=80))
    same_place_wrong_size = measurement(100, 200, h=300, a=2.0).reshape(1, 4)
    full = kf.gating_distance(mean, cov, same_place_wrong_size)[0]
    position = kf.gating_distance(mean, cov, same_place_wrong_size, only_position=True)[0]
    assert position < full


def test_state_survives_a_realistic_box_sequence(kf):
    """A box shrinking as it recedes should stay tracked without blowing up."""
    boxes = [
        np.array([[100 + 4 * t, 100 + 2 * t, 160 + 3 * t, 200 + t]], dtype=np.float32)
        for t in range(30)
    ]
    mean, cov = kf.initiate(xyxy_to_xyah(boxes[0])[0])
    for box in boxes[1:]:
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, xyxy_to_xyah(box)[0])

    assert np.all(np.isfinite(mean))
    assert np.all(np.isfinite(cov))
    assert np.all(np.linalg.eigvalsh((cov + cov.T) / 2) > -1e-8)  # stays PSD
