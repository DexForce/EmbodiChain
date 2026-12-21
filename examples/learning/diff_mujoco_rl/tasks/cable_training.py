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

"""Training-only terms and recurrent adjoint bounds for the Franka cable study."""

from __future__ import annotations

from typing import Any

import torch

from ..core.fk import quat_wxyz_to_mat

__all__ = ["capture_bonus", "rate_weight", "limit_cable_adjoint"]


def rate_weight(step: int) -> float:
    """Continuous training schedule in policy ticks, independent of reset frequency."""
    t = max(0.0, min(1.0, (step - 4000) / 8000))
    return -0.001 * (1.0 + t * t * (3.0 - 2.0 * t))


def capture_bonus(
    ee: torch.Tensor,
    before: torch.Tensor,
    hand_rotation: torch.Tensor,
    finger_q: torch.Tensor,
    poses: torch.Tensor,
) -> torch.Tensor:
    """Return unscaled approach, two-sided enclosure and braking terms.

    Find the closest point on each finite rod. Score both *inner* faces
    against that same point in the hand frame. A point outside the jaws
    or squeezed past the center plane receives little credit. Offsets in
    metres follow the box origins in native_cable_model and the EE sensor.
    There is no target finger action or pose demonstration.
    """
    axis = quat_wxyz_to_mat(poses[..., 3:].roll(1, -1))[..., :, 2]
    rel = poses[..., :3] - ee[:, None]
    along = -(axis * rel).sum(-1, keepdim=True)
    point = rel + along.clamp(-0.015, 0.015) * axis
    local = torch.bmm(point, hand_rotation)
    x, y, z = local.unbind(-1)
    # Each pad's centre lies 0.25 mm farther along hand z than the EE.
    # Its inner face is 20 micrometres inside its joint reference.
    left = finger_q[:, 0:1] - 0.00002 - y
    right = finger_q[:, 1:2] - 0.00002 + y
    clearance = 0.5 * ((left - 0.005).square() + (right - 0.005).square())
    # Resolve the 10 mm cable on a wider approach kernel and a narrower
    # contact kernel. Suppress apparent capture across a single pad.
    depth = x.square() + (z - 0.00025).square()
    fraction = ((torch.minimum(left, right) - 0.001) / 0.003).clamp(0.0, 1.0)
    between = fraction.square() * (3.0 - 2.0 * fraction)
    fine = between / (1.0 + depth / 0.010**2 + clearance / 0.008**2)
    # An axial cable crossing both pads cannot be trapped at the centre.
    spread = torch.bmm(axis, hand_rotation)[..., 1].square()
    fine = fine / (1.0 + 4.0 * spread)
    # Smooth approach alone barely separates a loose straddle from touching
    # both sides. Reserve part of the score for sub-mm face clearance.
    seal = 1.0 / (1.0 + clearance / 0.0007**2)
    fine = fine * (0.70 + 0.30 * seal)
    broad = 1.0 / (1.0 + point.square().sum(-1) / 0.22**2)
    # Lifting earns this additional term only while the rod stays enclosed.
    lifted = torch.tanh((poses[..., 2] - 0.005) / 0.035)
    gain = (fine * (2.0 + 3.0 * lifted)).amax(1)
    # Predict one tick of downward travel. Leave upward recovery unpenalized.
    # Use the low corner of the actual tilted pad boxes. The EE reference
    # can be above zero while a pad already intersects the table.
    rz = hand_rotation[:, 2]
    low_face = torch.minimum(
        (finger_q[:, 0] + 0.00758) * rz[:, 1],
        -(finger_q[:, 1] + 0.00758) * rz[:, 1],
    )
    half = (
        0.00875 * rz[:, 0].abs() + 0.00760 * rz[:, 1].abs() + 0.00825 * rz[:, 2].abs()
    )
    bottom = ee[:, 2] + 0.00025 * rz[:, 2] + low_face - half
    forecast = bottom + (ee[:, 2] - before[:, 2]).clamp_max(0.0)
    brake = torch.nn.functional.softplus(-forecast / 0.0015)
    return broad.amax(1) + gain - 0.35 * brake


class _CableBoundary(torch.autograd.Function):
    """Scale an entire world's recurrent adjoint by one positive factor.

    Inputs are the four VBD outputs at one servo boundary. The forward
    map is identity. This is an optimizer safeguard, hence a biased VJP
    when active. Counts are collected on-device and read once per update.
    """

    @staticmethod
    def forward(
        ctx: Any, counts: torch.Tensor, bound: float, *state: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        ctx.counts = counts
        ctx.bound = bound
        return state

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        flat = torch.cat([g.flatten(1) for g in grads], dim=1)
        magnitude = flat.abs().amax(1)
        valid = torch.isfinite(magnitude)
        clipped = magnitude > ctx.bound
        factor = ctx.bound / magnitude.clamp_min(ctx.bound)
        ctx.counts.add_(
            torch.stack((torch.ones_like(valid), valid & clipped, ~valid)).sum(1)
        )
        scale = factor[:, None, None]
        return (
            None,
            None,
            *(torch.where(valid[:, None, None], g * scale, 0.0) for g in grads),
        )


def limit_cable_adjoint(
    state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    counts: torch.Tensor,
    *,
    bound: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bound each row's peak VBD adjoint component without altering the primal state.

    The bound is in loss-scaled coordinates. Use a per-world cap divided
    by the batch size for a batch-mean objective. Keep all four paths on
    the same scale. A nonfinite row is isolated and separately counted.
    """
    if bound <= 0.0:
        raise ValueError("Adjoint bound must be positive")
    return _CableBoundary.apply(counts, bound, *state)
