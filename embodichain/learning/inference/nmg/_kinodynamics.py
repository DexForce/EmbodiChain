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

"""Discrete braking limits and trapezoidal integration on the NMG clock."""

from __future__ import annotations

import torch

_VEL_FD_GUARD = 0.9995
_ACC_FD_GUARD = 0.994


def _max_safe_speed(
    dist: torch.Tensor, approach_v: torch.Tensor, a_max: torch.Tensor, dt: float
) -> torch.Tensor:
    room = (dist - 0.5 * dt * approach_v).clamp_min(0.0)
    denom = (a_max * (dt * dt)).clamp_min(1e-12)
    steps_k = ((torch.sqrt(1.0 + 8.0 * room / denom) - 1.0) * 0.5).floor().detach()
    return room / ((steps_k + 1.0) * dt) + 0.5 * steps_k * a_max * dt


def _integrate_joints(
    q: torch.Tensor,
    v: torch.Tensor,
    action: torch.Tensor,
    *,
    alive: torch.Tensor,
    waiting: torch.Tensor,
    steps: torch.Tensor | None,
    deadline: torch.Tensor | None,
    v_limit: torch.Tensor,
    a_limit: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    v_eff = v_limit * _VEL_FD_GUARD
    a_eff = a_limit * _ACC_FD_GUARD
    v_high = torch.minimum(
        torch.minimum(v + a_eff * dt, torch.maximum(v_eff, v - a_eff * dt)),
        _max_safe_speed(upper - q, v, a_eff, dt),
    )
    v_low = torch.maximum(
        torch.maximum(v - a_eff * dt, torch.minimum(-v_eff, v + a_eff * dt)),
        -_max_safe_speed(q - lower, -v, a_eff, dt),
    )
    mid = 0.5 * (v_low + v_high)
    crossed = v_low > v_high
    v_low = torch.where(crossed, mid, v_low)
    v_high = torch.where(crossed, mid, v_high)

    # Only fixed goal sequences have a deadline. A streamed reference
    # can change indefinitely, including after a stop or a pause.
    if deadline is not None:
        assert steps is not None
        rem_steps = (deadline - 1 - steps).clamp_min(0).to(q.dtype)[:, None]
        v_horizon = a_eff * (rem_steps * dt)
        cone = (deadline >= 15)[:, None]
        v_low = torch.where(cone, torch.maximum(v_low, -v_horizon), v_low)
        v_high = torch.where(cone, torch.minimum(v_high, v_horizon), v_high)
        v_mid = 0.5 * (v_low + v_high)
        v_low, v_high = torch.minimum(v_low, v_mid), torch.maximum(v_high, v_mid)

    alive_col = alive[:, None]
    policy_v = 0.5 * (v_low + v_high) + 0.5 * (v_high - v_low) * action
    rest_v = torch.zeros_like(v).clamp(min=v_low, max=v_high)
    next_v = torch.where(
        alive_col,
        torch.where(waiting[:, None], rest_v, policy_v),
        torch.zeros_like(v),
    )
    next_q = torch.where(
        alive_col, (q + 0.5 * dt * (v + next_v)).clamp(min=lower, max=upper), q
    )
    return next_q, next_v
