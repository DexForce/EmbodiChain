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

"""Whole-turn equivalents of periodic joint positions.

A revolute joint reaches the same link pose at ``q`` and ``q + 2 * pi * k``. When its
limits span more than one turn, an IK backend may return any of these equivalents. The
rule here picks, per joint, the equivalent nearest a reference posture (the IK seed or
the previous waypoint of a path) within the joint limits, so that candidates are
compared, and returned, at the angles the arm would actually move through. It is a
pure batched computation shared by IK backends; backends supply which joints are
periodic and their effective limits.
"""

from __future__ import annotations

import math

import torch

__all__ = ["nearest_periodic_equivalents"]


def nearest_periodic_equivalents(
    candidates: torch.Tensor,
    reference: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    periodic: torch.Tensor,
    *,
    period: float = 2.0 * math.pi,
) -> torch.Tensor:
    """Shift periodic joints by whole periods to the equivalents nearest a reference.

    Args:
        candidates: Joint positions ``(..., dof)``.
        reference: Reference joint positions broadcastable to ``candidates``.
        lower: Lower joint limits ``(dof,)``.
        upper: Upper joint limits ``(dof,)``.
        periodic: Boolean mask ``(dof,)`` of joints whose position is periodic
            (revolute joints). Prismatic joints must be ``False``.
        period: Period of the periodic joints.

    Returns:
        ``candidates`` with each periodic joint whose limit range spans more than one
        period moved to its equivalent nearest ``reference`` inside ``[lower, upper]``.
        Other joints, non-finite values and shifts that would leave the limits are
        unchanged.
    """
    lower = lower.to(candidates.device, candidates.dtype)
    upper = upper.to(candidates.device, candidates.dtype)
    periodic = periodic.to(candidates.device, torch.bool)
    reference = reference.to(candidates.device, candidates.dtype)
    shifted = candidates + torch.round((reference - candidates) / period) * period
    shifted = torch.where(shifted > upper, shifted - period, shifted)
    shifted = torch.where(shifted < lower, shifted + period, shifted)
    keep = periodic & ((upper - lower) > period + 1e-6)
    keep = keep & (shifted >= lower) & (shifted <= upper) & torch.isfinite(shifted)
    return torch.where(keep, shifted, candidates)
