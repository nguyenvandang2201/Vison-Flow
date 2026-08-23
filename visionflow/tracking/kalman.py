"""Constant-velocity Kalman filter used by the tracker.

The state is 8-dimensional -- ``(cx, cy, a, h, vcx, vcy, va, vh)`` -- where
``a`` is the box aspect ratio ``w / h``. Measurements are the ``(cx, cy, a, h)``
part of a detection. Modelling height rather than area keeps the noise scale
roughly proportional to apparent object size, so a distant car and a nearby one
are both tracked with sensible uncertainty.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

__all__ = ["KalmanFilter", "CHI2INV95"]

# 0.95 quantile of the chi-square distribution, indexed by degrees of freedom.
CHI2INV95 = {
    1: 3.8415,
    2: 5.9915,
    3: 7.8147,
    4: 9.4877,
    5: 11.070,
    6: 12.592,
    7: 14.067,
    8: 15.507,
    9: 16.919,
}


class KalmanFilter:
    """A linear Kalman filter over box centre, aspect ratio and height."""

    def __init__(
        self,
        std_weight_position: float = 1.0 / 20,
        std_weight_velocity: float = 1.0 / 160,
        dt: float = 1.0,
    ) -> None:
        ndim = 4
        self.ndim = ndim
        self._std_weight_position = std_weight_position
        self._std_weight_velocity = std_weight_velocity

        # x_{k+1} = F x_k : position advances by its velocity every tick.
        self._motion_mat = np.eye(2 * ndim, 2 * ndim, dtype=np.float64)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        # z_k = H x_k : we only ever observe the position half of the state.
        self._update_mat = np.eye(ndim, 2 * ndim, dtype=np.float64)

    # ------------------------------------------------------------------ setup
    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create a track state from an unassociated measurement.

        Args:
            measurement: ``(cx, cy, a, h)`` of the detection.

        Returns:
            ``(mean, covariance)`` with zero initial velocity and a covariance
            wide enough to absorb a fast-moving first association.
        """
        measurement = np.asarray(measurement, dtype=np.float64).reshape(4)
        mean = np.concatenate([measurement, np.zeros(4, dtype=np.float64)])

        h = measurement[3]
        std = np.array(
            [
                2 * self._std_weight_position * h,
                2 * self._std_weight_position * h,
                1e-2,
                2 * self._std_weight_position * h,
                10 * self._std_weight_velocity * h,
                10 * self._std_weight_velocity * h,
                1e-5,
                10 * self._std_weight_velocity * h,
            ]
        )
        return mean, np.diag(np.square(std))

    # ---------------------------------------------------------------- predict
    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Advance a single state one tick."""
        h = mean[3]
        std_pos = np.array(
            [
                self._std_weight_position * h,
                self._std_weight_position * h,
                1e-2,
                self._std_weight_position * h,
            ]
        )
        std_vel = np.array(
            [
                self._std_weight_velocity * h,
                self._std_weight_velocity * h,
                1e-5,
                self._std_weight_velocity * h,
            ]
        )
        motion_cov = np.diag(np.square(np.concatenate([std_pos, std_vel])))

        mean = self._motion_mat @ mean
        covariance = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        return mean, covariance

    def multi_predict(
        self, means: np.ndarray, covariances: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorised :meth:`predict` over ``N`` states at once.

        Args:
            means: ``(N, 8)`` stacked state vectors.
            covariances: ``(N, 8, 8)`` stacked covariances.
        """
        means = np.asarray(means, dtype=np.float64).reshape(-1, 8)
        covariances = np.asarray(covariances, dtype=np.float64).reshape(-1, 8, 8)
        if len(means) == 0:
            return means, covariances

        h = means[:, 3]
        std = np.stack(
            [
                self._std_weight_position * h,
                self._std_weight_position * h,
                np.full_like(h, 1e-2),
                self._std_weight_position * h,
                self._std_weight_velocity * h,
                self._std_weight_velocity * h,
                np.full_like(h, 1e-5),
                self._std_weight_velocity * h,
            ],
            axis=1,
        )
        motion_cov = np.einsum("ij,jk->ijk", np.square(std), np.eye(8))

        means = means @ self._motion_mat.T
        covariances = (
            self._motion_mat @ covariances @ self._motion_mat.T + motion_cov
        )
        return means, covariances

    # ----------------------------------------------------------------- update
    def project(
        self, mean: np.ndarray, covariance: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Project a state into measurement space, adding observation noise."""
        h = mean[3]
        std = np.array(
            [
                self._std_weight_position * h,
                self._std_weight_position * h,
                1e-1,
                self._std_weight_position * h,
            ]
        )
        innovation_cov = np.diag(np.square(std))
        mean = self._update_mat @ mean
        covariance = self._update_mat @ covariance @ self._update_mat.T
        return mean, covariance + innovation_cov

    def update(
        self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Correct a predicted state with an associated measurement."""
        projected_mean, projected_cov = self.project(mean, covariance)
        measurement = np.asarray(measurement, dtype=np.float64).reshape(4)

        # Kalman gain via a least-squares solve rather than an explicit inverse:
        # projected_cov is small (4x4) but can be poorly conditioned when a
        # track has been coasting for many frames without an update.
        kalman_gain = np.linalg.solve(
            projected_cov.T, (covariance @ self._update_mat.T).T
        ).T

        innovation = measurement - projected_mean
        new_mean = mean + kalman_gain @ innovation
        new_covariance = covariance - kalman_gain @ projected_cov @ kalman_gain.T
        return new_mean, new_covariance

    # ------------------------------------------------------------------ gating
    def gating_distance(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurements: np.ndarray,
        only_position: bool = False,
    ) -> np.ndarray:
        """Squared Mahalanobis distance from a state to each measurement.

        Compare against ``CHI2INV95[dof]`` to reject associations that the
        motion model says are implausible, regardless of how well the boxes
        happen to overlap.
        """
        projected_mean, projected_cov = self.project(mean, covariance)
        measurements = np.asarray(measurements, dtype=np.float64).reshape(-1, 4)

        if only_position:
            projected_mean = projected_mean[:2]
            projected_cov = projected_cov[:2, :2]
            measurements = measurements[:, :2]

        # Solve L z = d rather than inverting the covariance: the Cholesky
        # factor is lower triangular, so this is both cheaper and stabler.
        cholesky_factor = np.linalg.cholesky(projected_cov)
        d = (measurements - projected_mean).T
        z = np.linalg.solve(cholesky_factor, d)
        return np.sum(z * z, axis=0)
