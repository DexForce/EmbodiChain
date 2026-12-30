# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Differentiable SE(3) increments independent of simulation engines."""

from __future__ import annotations

import torch

__all__ = ["se3_exp"]


def se3_exp(delta: torch.Tensor) -> torch.Tensor:
    """Map ``(..., 6)`` twists ``(translation, rotation)`` to ``(..., 4, 4)`` SE(3) matrices.

    Multiplying ``se3_exp(delta) @ T0`` applies a world-frame left rigid increment.
    Using ``torch.matrix_exp`` keeps gradients smooth at zero rotation.

    Args:
        delta: Floating-point twist tensor with final dimension 6 where
            ``delta[..., :3]`` is translation in metres and ``delta[..., 3:]``
            is the axis-angle rotation vector in radians.

    Returns:
        Rigid transformation matrices with shape ``(*delta.shape[:-1], 4, 4)``.
    """
    if not isinstance(delta, torch.Tensor) or delta.shape[-1:] != (6,):
        raise ValueError("delta must be a torch.Tensor with final dimension 6.")
    x, y, z = delta[..., 3:].unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1)
    top = torch.cat(
        (skew.reshape(*delta.shape[:-1], 3, 3), delta[..., :3, None]), dim=-1
    )
    bottom = torch.zeros(
        (*delta.shape[:-1], 1, 4), device=delta.device, dtype=delta.dtype
    )
    return torch.matrix_exp(torch.cat((top, bottom), dim=-2))
