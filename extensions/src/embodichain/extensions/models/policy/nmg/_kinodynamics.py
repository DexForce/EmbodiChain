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

import math

import torch

_VEL_FD_GUARD = 0.9995
_ACC_FD_GUARD = 0.994


def _substep_count(control_dt_s: float, sample_dt: float) -> int:
    """Keep the sampling grid aligned with the policy clock."""
    if (
        isinstance(sample_dt, bool)
        or not isinstance(sample_dt, (int, float))
        or not math.isfinite(sample_dt)
        or sample_dt <= 0
    ):
        raise ValueError("sample_dt must be finite and positive")
    ratio = control_dt_s / sample_dt
    if not math.isfinite(ratio) or ratio < 1 - 1e-6 or abs(ratio - round(ratio)) > 1e-6:
        raise ValueError(
            f"control_dt_s ({control_dt_s}) must be an integer multiple of sample_dt ({sample_dt})"
        )
    return round(ratio)


def _sample_command(
    q0: torch.Tensor,
    v0: torch.Tensor,
    q1: torch.Tensor,
    v1: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    dt: float,
    count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample (0, dt] from the last drive target to the new feedback command."""
    u = torch.arange(1, count + 1, dtype=q0.dtype, device=q0.device)[:, None] / count
    velocity = torch.lerp(v0[:, None], v1[:, None], u)
    # Exact constant-acceleration motion for a trapezoidal step. Distribute
    # any position correction from measured feedback across the whole tick.
    position = torch.lerp(q0[:, None], q1[:, None], u)
    position = position + (0.5 * dt * u * (1 - u)) * (v0 - v1)[:, None]
    return position.clamp(lower, upper), velocity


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
    drive_velocity: torch.Tensor | None = None,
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
    # Live measurements may leave less room than the current speed needs
    # to stop. Brake at the acceleration bound and clip the position below.
    # A midpoint between incompatible bounds would exceed that deceleration.
    fallback = (
        torch.where(v > 0, v_low, v_high)
        if deadline is None
        else 0.5 * (v_low + v_high)
    )
    crossed = v_low > v_high
    v_low = torch.where(crossed, fallback, v_low)
    v_high = torch.where(crossed, fallback, v_high)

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
    if drive_velocity is not None:
        # Bound the reference change even if the measured and commanded
        # velocities disagree. Brake towards a tighter speed cap if needed.
        delta = a_eff * dt
        next_v = next_v.clamp(-v_eff, v_eff).clamp(
            drive_velocity - delta, drive_velocity + delta
        )
    next_q = torch.where(
        alive_col, (q + 0.5 * dt * (v + next_v)).clamp(min=lower, max=upper), q
    )
    return next_q, next_v
