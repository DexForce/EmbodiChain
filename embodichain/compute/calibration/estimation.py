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

"""Offline, double-precision estimating equations and workspace projection."""

from __future__ import annotations

from collections.abc import Callable
import numpy as np
from scipy.spatial.transform import Rotation

__all__ = [
    "pose_error",
    "linearize",
    "godambe_covariance",
    "project_equivalent",
    "select_poses",
]


def pose_error(reference: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Measure local rotation vectors and translations.

    Args:
        reference: Reference transforms of shape (N, 4, 4).
        actual: Measured transforms in the same frame.

    Returns:
        Local rotation and translation errors of shape (N, 6) in rad and m.
    """
    inv = reference[:, :3, :3].transpose(0, 2, 1)
    return np.column_stack(
        (
            Rotation.from_matrix(inv @ actual[:, :3, :3]).as_rotvec(),
            (inv @ (actual[:, :3, 3:] - reference[:, :3, 3:]))[..., 0],
        )
    )


def linearize(
    function: Callable[[np.ndarray], np.ndarray], x: np.ndarray
) -> np.ndarray:
    """Compute a central difference Jacobian for small calibration increments.

    Args:
        function: Vector of residuals in a fixed coordinate chart.
        x: Parameters expressed in metres and radians.

    Returns:
        Double-precision output-by-parameter Jacobian.
    """
    step = np.cbrt(np.finfo(float).eps)
    delta = np.zeros_like(x, dtype=float)
    columns = []
    for j in range(len(x)):
        delta[j] = step
        columns.append((function(x + delta) - function(x - delta)) / (2 * step))
        delta[j] = 0
    return np.column_stack(columns)


def godambe_covariance(
    jacobian: np.ndarray, errors: np.ndarray, clusters: np.ndarray
) -> tuple[np.ndarray, float]:
    """Estimate cluster-robust covariance for standardized least squares.

    Args:
        jacobian: Whitened Jacobian, including any nuisance columns.
        errors: Whitened fit residuals.
        clusters: One nonnegative integer capture ID per residual. Synchronized
            observations from all arms and corners use the same ID.

    Returns:
        CR1 sandwich covariance and condition number of the Jacobian.
    """
    j = np.asarray(jacobian, dtype=float)
    e = np.asarray(errors, dtype=float)
    g = np.asarray(clusters)
    n, p = j.shape
    if not (
        n > p > 0
        and e.shape == g.shape == (n,)
        and np.isfinite(j).all()
        and np.isfinite(e).all()
        and np.issubdtype(g.dtype, np.integer)
        and (g >= 0).all()
    ):
        raise ValueError(
            "Need finite, overdetermined observations with one capture ID per residual"
        )
    _, ids = np.unique(g, return_inverse=True)
    count = int(ids.max()) + 1
    if count <= p:
        raise ValueError(
            f"Need more independent captures ({count}) than fitted parameters ({p})"
        )
    _, s, vt = np.linalg.svd(j, full_matrices=False)
    if s[-1] <= s[0] * 1e-9:
        raise ValueError(
            "Unobservable calibration: fix a reference frame or remove redundant joint/link parameters"
        )
    scores = np.zeros((count, p))
    np.add.at(scores, ids, j * e[:, None])
    influence = ((scores @ vt.T) / s**2) @ vt
    v = influence.T @ influence * (count / (count - 1) * (n - 1) / (n - p))
    return (v + v.T) / 2, float(s[0] / s[-1])


def project_equivalent(
    geometry: np.ndarray,
    hardware: np.ndarray,
    offset: np.ndarray,
    covariance: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project hardware-only errors into simulator coordinates (SAEP).

    Args:
        geometry: Stacked tool/camera output Jacobian for deployable parameters.
        hardware: Matching derivatives for hardware-only parameters.
        offset: Estimated hardware offsets from the simulator's fixed values.
        covariance: Full marginal covariance ordered as geometry then hardware.
        weights: Positive metric weights per output component.

    Returns:
        Equivalent shift, covariance, projection matrix and unrepresented Jacobian.
    """
    a, b, mu, v, w = (
        np.asarray(x, dtype=float)
        for x in (geometry, hardware, offset, covariance, weights)
    )
    n, p = a.shape
    k = p + mu.size
    if (
        b.shape != (n, mu.size)
        or mu.ndim != 1
        or v.shape != (k, k)
        or w.shape != (n,)
        or not all(np.isfinite(x).all() for x in (a, b, mu, v, w))
        or (w <= 0).any()
        or not np.allclose(v, v.T, atol=1e-14, rtol=1e-9)
        or np.linalg.eigvalsh(v).min() < -1e-12
    ):
        raise ValueError("Incompatible SAEP Jacobians, covariance or weights")
    scale = np.sqrt(w)[:, None]
    projection, _, rank, _ = np.linalg.lstsq(a * scale, b * scale, rcond=1e-9)
    if rank != p:
        raise ValueError(
            "Projection workspace does not excite every simulation parameter"
        )
    transform = np.column_stack((np.eye(p), projection))
    effective = transform @ v @ transform.T
    return (
        projection @ mu,
        (effective + effective.T) * 0.5,
        projection,
        b - a @ projection,
    )


def select_poses(
    features: np.ndarray, count: int, *, eligible: np.ndarray | None = None
) -> list[int]:
    """Choose a deterministic maximin cover of a candidate pose set.

    Args:
        features: Scaled Cartesian or rotation-embedding features per candidate.
        count: Number of poses to return.
        eligible: Optional boolean mask from a reachability/collision precheck.

    Returns:
        Candidate indices in acquisition order. Memory is linear in the pool size.
    """
    features = np.asarray(features, dtype=float)
    valid = (
        np.ones(len(features), dtype=bool) if eligible is None else np.asarray(eligible)
    )
    if (
        features.ndim != 2
        or not features.shape[1]
        or valid.dtype != bool
        or valid.shape != (len(features),)
        or type(count) is not int
        or not 0 < count <= valid.sum()
        or not np.isfinite(features[valid]).all()
    ):
        raise ValueError("Expected a finite candidate pool with enough eligible poses")
    pool = np.flatnonzero(valid)
    x = features[pool]
    i = np.argmin(np.linalg.norm(x - x.mean(0), axis=1))
    chosen = []
    nearest = np.full(len(x), np.inf)
    for _ in range(count):
        chosen.append(int(pool[i]))
        diff = x - x[i]
        np.minimum(nearest, np.einsum("ij,ij->i", diff, diff), out=nearest)
        nearest[i] = -np.inf
        i = nearest.argmax()
    return chosen
