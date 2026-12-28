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

"""Batched calibration geometry. All poses map child coordinates into their parent."""

from __future__ import annotations

import math

import torch

from embodichain.utils.math import axis_angle_to_rotation_matrix

__all__ = ["factor_covariance", "pose_delta", "fixed_distance_bases"]


def factor_covariance(covariance: torch.Tensor, width: int) -> torch.Tensor:
    """Factor a symmetric Gaussian covariance, preserving deterministic axes."""
    if covariance.shape != (width, width) or not torch.isfinite(covariance).all():
        raise ValueError(f"Expected a finite {width} by {width} covariance")
    if not torch.allclose(covariance, covariance.T, atol=1e-14, rtol=1e-10):
        raise ValueError("Covariance must be symmetric")
    # A zero variance is an explicit deterministic parameter, with no correlations.
    varying = covariance.diagonal() != 0
    if (covariance[~varying] != 0).any():
        raise ValueError("Deterministic parameters must have zero covariance")
    factor = torch.zeros_like(covariance)
    if varying.any():
        block, info = torch.linalg.cholesky_ex(covariance[varying][:, varying])
        if info.item():
            # An identifiable model can still have an exactly low-rank
            # covariance, e.g. the residual of one projected link error.
            eigenvalues, vectors = torch.linalg.eigh(covariance[varying][:, varying])
            tolerance = (
                torch.finfo(covariance.dtype).eps * width * eigenvalues.abs().max() * 8
            )
            if eigenvalues[0] < -tolerance:
                raise ValueError(
                    "Covariance must be positive definite or positive semidefinite"
                )
            block = vectors * eigenvalues.clamp_min(0).sqrt()
        factor[varying[:, None] & varying[None, :]] = block.reshape(-1)
    return factor


def pose_delta(values: torch.Tensor) -> torch.Tensor:
    """Convert [..., 6] rotation vectors (rad) and direct translations (m) to poses."""
    if values.shape[-1] != 6:
        raise ValueError("A rigid perturbation needs six components")
    result = values.new_zeros((*values.shape[:-1], 4, 4))
    result[..., :3, :3] = axis_angle_to_rotation_matrix(values[..., :3])
    result[..., :3, 3] = values[..., 3:]
    result[..., 3, 3] = 1
    return result


def fixed_distance_bases(
    bases: torch.Tensor, increments: torch.Tensor, distance: float
) -> torch.Tensor:
    """Map 11 local coordinates to two bases with a known positive separation.

    Args:
        bases: Nominal [2,4,4] poses with distinct origins.
        increments: [N,11] rotations (two rotation vectors), midpoint offset
            and two tangent coordinates of the direction from first to second.
        distance: Separation of the two base origins in metres.
    """
    if bases.shape != (2, 4, 4) or increments.ndim != 2 or increments.shape[1] != 11:
        raise ValueError("Expected two nominal poses and [N,11] increments")
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError("Distance must be finite and positive")
    origins = bases[:, :3, 3]
    direction = torch.nn.functional.normalize(origins[1] - origins[0], dim=0)
    # Choose the least aligned canonical axis for a well-conditioned tangent basis.
    axis = torch.eye(3, device=bases.device, dtype=bases.dtype).index_select(
        0, direction.abs().argmin().reshape(1)
    )[0]
    first = torch.nn.functional.normalize(torch.linalg.cross(direction, axis), dim=0)
    tangent = torch.stack([first, torch.linalg.cross(direction, first)])
    unit = torch.nn.functional.normalize(
        direction + increments[:, 9:] @ tangent, dim=-1
    )
    half = 0.5 * distance * unit
    center = origins.mean(0) + increments[:, 6:9]
    result = bases.expand(len(increments), -1, -1, -1).clone()
    result[:, :, :3, :3] = (
        axis_angle_to_rotation_matrix(increments[:, :6].reshape(-1, 2, 3))
        @ bases[:, :3, :3]
    )
    result[:, :, :3, 3] = torch.stack((center - half, center + half), dim=1)
    return result
