# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------


"""Rigid grasp mechanics. All vectors use object axes, SI, force before moment."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

__all__: list[str] = []


def _demand(
    poses: np.ndarray,
    dt: float,
    mass: float,
    com: np.ndarray,
    inertia: np.ndarray,
    gravity: np.ndarray,
) -> np.ndarray:
    """Newton-Euler wrench at the COM. Endpoints have a stationary neighbour."""
    r = poses[:, :3, :3]
    p = poses[:, :3, 3] + r @ com
    a = np.diff(np.pad(p, ((1, 1), (0, 0)), mode="edge"), n=2, axis=0) / dt**2
    # Left increments live in a common inertial basis, including across pi.
    rates = np.zeros((len(r) + 1, 3))
    if len(r) > 1:
        rates[1:-1] = (
            Rotation.from_matrix(r[1:] @ r[:-1].transpose(0, 2, 1)).as_rotvec() / dt
        )

    def local(x: np.ndarray) -> np.ndarray:
        return np.einsum("tji,tj->ti", r, x)

    omega = local((rates[1:] + rates[:-1]) * 0.5)
    alpha = local(np.diff(rates, axis=0) / dt)
    torque = alpha @ inertia.T + np.cross(omega, omega @ inertia.T)
    return np.concatenate((mass * local(a - gravity), torque), axis=1)


def _moment(arms: np.ndarray) -> np.ndarray:
    """Blocks mapping forces at the supplied offsets to moments."""
    return np.cross(arms[:, None, :], np.eye(3)).transpose(2, 0, 1).reshape(3, -1)


class _PatchGrasp:
    """Weighted allocation over four unilateral point contacts per rectangular pad.

    Each point has an isotropic Coulomb cone. Their moments include pressure
    shift and torsional friction. There is no independent free couple.
    """

    def __init__(
        self,
        frames: np.ndarray,
        extents: np.ndarray,
        weights: np.ndarray,
        com: np.ndarray,
        friction: float,
        preload: float,
        reserve: float,
    ) -> None:
        self.com = com
        self.mu = friction
        self.preload = preload
        self.reserve = reserve
        self.n = len(frames)
        self.tcp = frames[:, :3, 3] - com
        # Pad 0 sits on +TCP y. Forces act inward on the object.
        self.axes = frames[:, :3, 1]
        self.normals = np.stack((-self.axes, self.axes), axis=1)
        self.centers = self.tcp[:, None, :] - self.normals * extents[:, None, 1:2]
        signs = np.array([[-1, 0, -1], [-1, 0, 1], [1, 0, -1], [1, 0, 1]])
        self.offset = (signs * extents[:, None, :]) @ frames[:, :3, :3].transpose(
            0, 2, 1
        )
        points = (self.centers[:, :, None] + self.offset[:, None]).reshape(-1, 3)
        self.map = np.vstack((np.tile(np.eye(3), len(points)), _moment(points)))
        self.weight = np.repeat(weights, 24)
        self.right = (
            self.weight[:, None]
            * self.map.T
            @ np.linalg.pinv((self.map * self.weight) @ self.map.T, rcond=1e-12)
        )
        self.normal = np.repeat(self.normals.reshape(-1, 3), 4, axis=0)
        # RMS pad distance to the COM makes moment / radius a force.
        # Avoid scaling angular travel by the much smaller finger gap.
        self.radius = float(
            np.sqrt(np.mean(np.sum(self.tcp**2, axis=1) + extents[:, 1] ** 2))
        )
        g = np.zeros((6, self.n, 6))
        g[:, :, :] = np.diag([1.0] * 3 + [self.radius] * 3)[:, None, :]
        g[3:, :, :3] = _moment(self.tcp).reshape(3, self.n, 3)
        self.grasp = g.reshape(6, -1)
        self.inverse = np.linalg.pinv(self.grasp, rcond=1e-10)

    def _margin(self, x: np.ndarray, static: bool) -> np.ndarray:
        f = x.reshape(*x.shape[:-1], -1, 3)
        normal = (f * self.normal).sum(-1)
        tangential = f - normal[..., None] * self.normal
        mu = self.mu / self.reserve if static else self.mu
        return mu * (normal - (self.preload / 4 if static else 0.0)) - np.linalg.norm(
            tangential, axis=-1
        )

    def _bounded(
        self,
        requested: np.ndarray,
        seed: np.ndarray,
        cap: np.ndarray,
        squeeze: np.ndarray | None,
    ) -> np.ndarray | None:
        """Redistribute saturated contacts while preserving equilibrium."""
        from scipy.optimize import minimize

        static = squeeze is None
        # Only a saturated sample needs a dense constraint Jacobian.
        pad = np.repeat(np.eye(2 * self.n), 4, axis=1)
        pressure = (pad[:, :, None] * self.normal).reshape(2 * self.n, -1)
        matrix, rhs = self.map, requested
        if not static:
            matrix = np.vstack((matrix, pressure.reshape(self.n, 2, -1).mean(1)))
            rhs = np.concatenate((rhs, squeeze))

        def margin(x: np.ndarray) -> np.ndarray:
            return np.r_[self._margin(x, static), cap - pressure @ x]

        def jac(x: np.ndarray) -> np.ndarray:
            f = x.reshape(-1, 3)
            t = f - (f * self.normal).sum(1, keepdims=True) * self.normal
            mu = self.mu / self.reserve if static else self.mu
            grad = mu * self.normal - t / np.maximum(
                np.linalg.norm(t, axis=1, keepdims=True), 1e-12
            )
            rows = np.zeros((len(f), len(f), 3))
            idx = np.arange(len(f))
            rows[idx, idx] = grad
            return np.vstack((rows.reshape(len(f), -1), -pressure))

        res = minimize(
            lambda x: 0.5 * np.sum((x - seed) ** 2 / self.weight),
            seed,
            jac=lambda x: (x - seed) / self.weight,
            method="SLSQP",
            constraints=(
                {
                    "type": "eq",
                    "fun": lambda x: matrix @ x - rhs,
                    "jac": lambda x: matrix,
                },
                {"type": "ineq", "fun": margin, "jac": jac},
            ),
            options={"ftol": 1e-10, "maxiter": 60},
        )
        if (
            not res.success
            or not np.isfinite(res.x).all()
            or np.max(np.abs(matrix @ res.x - rhs)) > 1e-7
            or margin(res.x).min() < -1e-7
        ):
            return None
        return res.x

    def allocate(
        self, demand: np.ndarray, limit: np.ndarray, squeeze: np.ndarray | None = None
    ) -> np.ndarray | None:
        """Return (time, arm, pad, 6) about pad centers, or reject the path.

        At pickup reserve extra friction and preload. During motion maintain
        the selected mean squeeze per jaw and check the actual cones.
        """
        static = squeeze is None
        if (
            not np.isfinite(demand).all()
            or not np.isfinite(limit).all()
            or (limit < self.preload).any()
        ):
            return None
        cap = np.repeat(limit, 2)
        solution = demand @ self.right.T
        # Opposite normal pairs are a pure internal load for any grasp.
        if static:
            f = solution.reshape(-1, len(self.normal), 3)
            normal = (f * self.normal).sum(-1)
            tangent = np.linalg.norm(f - normal[..., None] * self.normal, axis=-1)
            minimum = self.preload + 4 * (
                self.reserve * tangent / self.mu - normal
            ).reshape(len(f), self.n, 8).max(-1)
            bias = np.minimum(minimum, limit)
        else:
            bias = squeeze[None]
        force = solution.reshape(-1, self.n, 2, 4, 3)
        force += bias[:, :, None, None, None] * self.normals[None, :, :, None, :] * 0.25
        pressure = (force.sum(-2) * self.normals).sum(-1).reshape(len(force), -1)
        bad = (self._margin(solution, static).min(1) < -1e-8) | (
            (pressure - cap).max(1) > 1e-8
        )
        for i in np.flatnonzero(bad):
            x = self._bounded(demand[i], solution[i], cap, squeeze)
            if x is None:
                return None
            solution[i] = x
        if (
            not np.isfinite(solution).all()
            or np.max(np.abs(solution @ self.map.T - demand)) > 1e-7
        ):
            return None
        moment = np.cross(self.offset[None, :, None], force)
        return np.concatenate((force.sum(-2), moment.sum(-2)), axis=-1)

    def stations(self, pads: np.ndarray) -> np.ndarray:
        """Shift pad moments to their common wrist reference before summing."""
        f = pads[..., :3]
        m = pads[..., 3:] + np.cross(self.centers - self.tcp[:, None], f)
        return np.concatenate((f.sum(-2), m.sum(-2)), axis=-1)

    def internal(self, error: np.ndarray) -> np.ndarray:
        """Remove the resultant object wrench, retaining only station self-stress."""
        scaled = np.array(error, dtype=float, order="C", copy=True)
        scaled[..., 3:] /= self.radius
        flat = scaled.reshape(-1, self.n * 6)
        flat -= (flat @ self.grasp.T) @ self.inverse.T
        scaled[..., 3:] *= self.radius
        return scaled
