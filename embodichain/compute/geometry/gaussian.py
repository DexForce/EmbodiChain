# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Differentiable rigid placement of anisotropic Gaussian primitives."""

from __future__ import annotations

import torch

from embodichain.utils.math import quat_from_matrix, quat_mul

__all__ = ["transform_gaussian_geometry"]


def transform_gaussian_geometry(
    positions: torch.Tensor,
    scales: torch.Tensor,
    quaternions: torch.Tensor,
    transform: torch.Tensor,
    uniform_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Place local Gaussians using a rigid transform and positive uniform scale.

    Args:
        positions: Local centres [P,3].
        scales: Positive principal-axis lengths [P,3].
        quaternions: Local wxyz orientations [P,4].
        transform: Rigid local-to-world matrix [4,4].
        uniform_scale: Positive scalar tensor, applied about the local origin.

    Returns:
        World centres, principal-axis lengths and wxyz orientations. All
        explicitly supplied tensors retain their autograd connections.
    """
    if (
        positions.ndim != 2
        or positions.shape[1] != 3
        or scales.shape != positions.shape
    ):
        raise ValueError("Positions and scales must have matching [P,3] shapes")
    if (
        quaternions.shape != (len(positions), 4)
        or transform.shape != (4, 4)
        or uniform_scale.numel() != 1
    ):
        raise ValueError("Expected [P,4] quaternions, [4,4] transform and scalar scale")
    if not torch.isfinite(uniform_scale).all() or not (uniform_scale > 0).all():
        raise ValueError("Uniform scale must be finite and positive")
    rotation = transform[:3, :3]
    identity = torch.eye(3, device=transform.device, dtype=transform.dtype)
    bottom = transform.new_tensor([0.0, 0.0, 0.0, 1.0])
    if (
        not torch.isfinite(transform).all()
        or not torch.allclose(transform[3], bottom, atol=1e-5, rtol=0)
        or not torch.allclose(rotation.T @ rotation, identity, atol=1e-4, rtol=1e-4)
        or not torch.allclose(
            torch.linalg.det(rotation), transform.new_tensor(1.0), atol=1e-4, rtol=1e-4
        )
    ):
        raise ValueError(
            "Placement must be a finite rigid transform without reflection or shear"
        )
    root_xyzw = quat_from_matrix(rotation).expand(len(positions), 4)
    local_xyzw = quaternions[:, [1, 2, 3, 0]]
    world_xyzw = quat_mul(root_xyzw, local_xyzw)
    return (
        (positions * uniform_scale) @ rotation.T + transform[:3, 3],
        scales * uniform_scale,
        world_xyzw[:, [3, 0, 1, 2]],
    )
