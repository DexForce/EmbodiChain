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


"""Shared rigid lift reward for both simulation backends."""

from __future__ import annotations

import torch

__all__ = ["_lift_objective"]


def _approach(
    parts: tuple[torch.Tensor, ...],
    q: torch.Tensor,
    pad_half: float,
    support: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a, b, c = parts
    # Closest opposing cube faces in the actual closing direction. The
    # support function accounts for rotation of the 50 mm cube (wxyz).
    axis = torch.nn.functional.normalize(a - b, dim=1)
    v = q[:, 1:]
    t = 2 * torch.linalg.cross(v, axis)
    local = axis - q[:, :1] * t + torch.linalg.cross(v, t)
    radius = (0.025 * local.abs().sum(1) if support is None else support) + pad_half
    pad_offsets = torch.stack((a - c, b - c), 1)
    directions = torch.stack((axis, -axis), 1)
    gaps = pad_offsets - (directions * radius[:, None, None])
    pair = (gaps.square().sum(2).mean(1) + 1.0e-8).sqrt()
    center = (a + b) * 0.5 - c
    # A closed hand over the top face cannot descend through the block.
    shortfall = (radius - 0.5 * (a - b).norm(dim=1)).relu()
    over = torch.sigmoid((center[:, 2] - 0.018) / 0.006)
    approach = (
        2 * torch.exp(-18 * pair)
        + 1.5 * torch.exp(-65 * pair)
        - 1.5 * over * torch.tanh(shortfall / 0.012)
    )
    return approach, pair, center


def _lift_objective(
    prev: torch.Tensor,
    st: torch.Tensor,
    parts: tuple[torch.Tensor, ...],
    act: torch.Tensor,
    pa: torch.Tensor,
    loads: torch.Tensor,
    goal: torch.Tensor,
    pad_half: float,
    *,
    support: torch.Tensor | None = None,
    start_z: float = 0.025,
) -> torch.Tensor:
    c = parts[2]
    approach, pair, center = _approach(parts, st[:, 12:16], pad_half, support)
    # Smooth load response remains informative between light and firm grip.
    grip = loads.prod(1)
    err = (goal - c).norm(dim=1)
    advance = (goal - prev[:, 9:12]).norm(dim=1) - err
    height = ((c[:, 2] - start_z) / (0.155 - start_z)).clamp(0, 1)
    precise = torch.exp(-(err / 0.042).square())
    still = torch.exp(-st[:, 25:28].square().sum(1) / 0.01)
    centered = torch.exp(-32 * pair)
    lateral_slip = (center.square().sum(1) / 0.030**2).clamp(max=2.0)
    carry = (
        height * (3.0 + 2.0 * centered)
        + 4 * torch.exp(-10 * err)
        + precise * (5.0 + 3.0 * still)
    )
    return (
        approach
        + grip * (0.6 + carry + 30.0 * advance - 0.3 * lateral_slip)
        - 0.04 * (act - pa).square().sum(1)
        - 0.0003 * st[:, 16:23].square().sum(1)
    )
