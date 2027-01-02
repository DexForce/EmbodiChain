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
"""Differentiable position drives, torque limits and delayed commands."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

from .spec import match_regex_map

__all__ = [
    "DiffActuator",
    "IdealPDActuator",
    "DCMotorActuator",
    "DelayedPDActuator",
    "RemotizedPDActuator",
]


def _resolve_joint_param(
    val: float | Mapping[str, float],
    joint_names: Sequence[str],
    device: torch.device,
    default: float = 0.0,
) -> torch.Tensor:
    if isinstance(val, (int, float)):
        return torch.full(
            (1, len(joint_names)), float(val), dtype=torch.float32, device=device
        )
    out = match_regex_map(joint_names, val, default)
    return torch.tensor(out, dtype=torch.float32, device=device).unsqueeze(0)


class DiffActuator(nn.Module):
    """Base interface for differentiable, stateful, CUDA-Graph-safe actuators."""

    def __init__(self, num_envs: int, num_joints: int, device: torch.device) -> None:
        super().__init__()
        self.num_envs = int(num_envs)
        self.num_joints = int(num_joints)
        self.device = torch.device(device)

    def reset_all(
        self,
        generator: torch.Generator | None = None,
        *,
        enable_dr: bool = True,
    ) -> None:
        del generator, enable_dr

    def reset_done(
        self,
        done_mask: torch.Tensor,
        generator: torch.Generator | None = None,
        *,
        enable_dr: bool = True,
    ) -> None:
        del done_mask, generator, enable_dr

    def compute(
        self,
        q_des: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def state_tensors(self) -> tuple[torch.Tensor, ...]:
        return ()

    def restore_state_tensors(self, tensors: Sequence[torch.Tensor]) -> int:
        del tensors
        return 0

    def state_meta(self) -> dict[str, Any]:
        return {}

    def restore_state_meta(self, meta: Mapping[str, Any]) -> None:
        del meta

    def detach_state(self) -> None:
        return None


class IdealPDActuator(DiffActuator):
    """Explicit PD actuator with symmetric torque limit clamp."""

    def __init__(
        self,
        *,
        joint_names: Sequence[str],
        num_envs: int,
        device: torch.device,
        stiffness: float | Mapping[str, float],
        damping: float | Mapping[str, float],
        effort_limit: float | Mapping[str, float],
    ) -> None:
        super().__init__(num_envs, len(joint_names), device)
        self.register_buffer("kp", _resolve_joint_param(stiffness, joint_names, device))
        self.register_buffer("kd", _resolve_joint_param(damping, joint_names, device))
        self.register_buffer(
            "effort_limit", _resolve_joint_param(effort_limit, joint_names, device)
        )

    def _clip_effort(self, effort: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        del qd
        return torch.clamp(effort, min=-self.effort_limit, max=self.effort_limit)

    def compute(
        self,
        q_des: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
    ) -> torch.Tensor:
        raw = self.kp * (q_des - q) - self.kd * qd
        return self._clip_effort(raw, qd)


class DCMotorActuator(IdealPDActuator):
    """Differentiable four-quadrant linear torque-speed DC motor actuator.

    Matches ``isaaclab.actuators.DCMotor`` exactly:
        vel_corner = v_max * (1 + tau_con / tau_stall)
        qd_c       = clamp(qd, -vel_corner, vel_corner)
        tau_max    = clamp(tau_stall * (1 - qd_c / v_max), max=tau_con)
        tau_min    = clamp(tau_stall * (-1 - qd_c / v_max), min=-tau_con)
        tau        = clamp(tau_raw, tau_min, tau_max)
    """

    def __init__(
        self,
        *,
        joint_names: Sequence[str],
        num_envs: int,
        device: torch.device,
        stiffness: float | Mapping[str, float],
        damping: float | Mapping[str, float],
        effort_limit: float | Mapping[str, float],
        saturation_effort: float | Mapping[str, float],
        velocity_limit: float | Mapping[str, float],
    ) -> None:
        super().__init__(
            joint_names=joint_names,
            num_envs=num_envs,
            device=device,
            stiffness=stiffness,
            damping=damping,
            effort_limit=effort_limit,
        )
        sat = _resolve_joint_param(saturation_effort, joint_names, device)
        vlim = _resolve_joint_param(velocity_limit, joint_names, device)
        self.register_buffer("saturation_effort", sat)
        self.register_buffer("velocity_limit", vlim)
        self.register_buffer(
            "vel_at_effort_lim", vlim * (1.0 + self.effort_limit / sat)
        )

    def _clip_effort(self, effort: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        # The official velocity task uses minimum/maximum. At the saturation
        # tie those split the derivative. The reference controller passes it
        # through clamp, which affects gradients at rest.
        qd_c = torch.clamp(qd, min=-self.vel_at_effort_lim, max=self.vel_at_effort_lim)
        top = self.saturation_effort * (1.0 - qd_c / self.velocity_limit)
        bot = self.saturation_effort * (-1.0 - qd_c / self.velocity_limit)
        max_eff = torch.clamp(top, max=self.effort_limit)
        min_eff = torch.clamp(bot, min=-self.effort_limit)
        return torch.clamp(effort, min=min_eff, max=max_eff)


class DelayedPDActuator(IdealPDActuator):
    """Differentiable PD actuator with branchless per-env command delay buffer.

    Matches ``isaaclab.actuators.DelayedPDActuator`` (FIFO history of length
    ``max_delay + 1`` with per-env integer lag sampled uniformly in
    ``[min_delay, max_delay]`` on reset). Uses out-of-place concatenation so
    gradients flow across delayed physics substeps without autograd mutation errors.
    """

    def __init__(
        self,
        *,
        joint_names: Sequence[str],
        num_envs: int,
        device: torch.device,
        stiffness: float | Mapping[str, float],
        damping: float | Mapping[str, float],
        effort_limit: float | Mapping[str, float],
        min_delay: int = 0,
        max_delay: int = 0,
        q_default: torch.Tensor | None = None,
    ) -> None:
        super().__init__(
            joint_names=joint_names,
            num_envs=num_envs,
            device=device,
            stiffness=stiffness,
            damping=damping,
            effort_limit=effort_limit,
        )
        self.min_delay = int(min_delay)
        self.max_delay = int(max_delay)
        if self.max_delay < self.min_delay or self.min_delay < 0:
            raise ValueError(f"Invalid delay bounds: min={min_delay}, max={max_delay}")
        if q_default is None:
            q_def = torch.zeros(
                (1, self.num_joints), dtype=torch.float32, device=device
            )
        else:
            q_def = q_default.to(device=device, dtype=torch.float32).reshape(
                1, self.num_joints
            )
        self.register_buffer("_q_default", q_def)
        self._history = (
            q_def.unsqueeze(1)
            .expand(self.num_envs, self.max_delay + 1, self.num_joints)
            .clone()
        )
        self._lag = torch.full(
            (self.num_envs,), self.min_delay, dtype=torch.long, device=device
        )
        self._buf_steps = torch.zeros((self.num_envs,), dtype=torch.long, device=device)

    def _sample_lags(
        self,
        generator: torch.Generator | None,
        enable_dr: bool,
    ) -> torch.Tensor:
        if not enable_dr or self.max_delay == self.min_delay:
            return torch.full(
                (self.num_envs,), self.min_delay, dtype=torch.long, device=self.device
            )
        return torch.randint(
            low=self.min_delay,
            high=self.max_delay + 1,
            size=(self.num_envs,),
            generator=generator,
            dtype=torch.long,
            device=self.device,
        )

    def reset_all(
        self,
        generator: torch.Generator | None = None,
        *,
        enable_dr: bool = True,
    ) -> None:
        self._history = (
            self._q_default.unsqueeze(1)
            .expand(self.num_envs, self.max_delay + 1, self.num_joints)
            .clone()
            .detach()
        )
        self._lag = self._sample_lags(generator, enable_dr).detach()
        self._buf_steps = torch.zeros(
            (self.num_envs,), dtype=torch.long, device=self.device
        )

    def reset_done(
        self,
        done_mask: torch.Tensor,
        generator: torch.Generator | None = None,
        *,
        enable_dr: bool = True,
    ) -> None:
        fresh_hist = self._q_default.unsqueeze(1).expand_as(self._history)
        fresh_lag = self._sample_lags(generator, enable_dr)
        self._history = torch.where(done_mask[:, None, None], fresh_hist, self._history)
        self._lag = torch.where(done_mask, fresh_lag, self._lag).detach()
        self._buf_steps = torch.where(
            done_mask, torch.zeros_like(self._buf_steps), self._buf_steps
        )

    def _delay_command(self, q_des: torch.Tensor) -> torch.Tensor:
        if self.max_delay == 0:
            return q_des
        new_hist = torch.cat((q_des.unsqueeze(1), self._history[:, :-1, :]), dim=1)
        eff_lag = torch.minimum(self._lag, self._buf_steps)
        idx = eff_lag.view(self.num_envs, 1, 1).expand(
            self.num_envs, 1, self.num_joints
        )
        delayed = torch.gather(new_hist, 1, idx).squeeze(1)
        self._history = new_hist
        self._buf_steps = torch.clamp(self._buf_steps + 1, max=self.max_delay)
        return delayed

    def compute(
        self,
        q_des: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
    ) -> torch.Tensor:
        q_des_d = self._delay_command(q_des)
        return super().compute(q_des_d, q, qd)

    def state_tensors(self) -> tuple[torch.Tensor, ...]:
        # Only return floating-point differentiable tensors so CheckpointedBPTT
        # `.requires_grad_(True)` never fails on integer delay counters.
        return (self._history,)

    def restore_state_tensors(self, tensors: Sequence[torch.Tensor]) -> int:
        self._history = tensors[0]
        return 1

    def state_meta(self) -> dict[str, Any]:
        return {
            "lag": self._lag.detach().clone(),
            "buf_steps": self._buf_steps.detach().clone(),
        }

    def restore_state_meta(self, meta: Mapping[str, Any]) -> None:
        if "lag" in meta:
            self._lag = meta["lag"].to(self.device).clone()
        if "buf_steps" in meta:
            self._buf_steps = meta["buf_steps"].to(self.device).clone()

    def detach_state(self) -> None:
        self._history = self._history.detach()
        self._lag = self._lag.detach()
        self._buf_steps = self._buf_steps.detach()


class RemotizedPDActuator(DelayedPDActuator):
    """Differentiable delayed PD actuator with angle-dependent lookup torque limits.

    Matches ``isaaclab.actuators.RemotizedPDActuator`` (used for Boston Dynamics
    Spot knee joints). Linear interpolation over ``joint_parameter_lookup`` is
    fully differentiable w.r.t. ``q`` and CUDA-Graph safe.
    """

    def __init__(
        self,
        *,
        joint_names: Sequence[str],
        num_envs: int,
        device: torch.device,
        stiffness: float | Mapping[str, float],
        damping: float | Mapping[str, float],
        joint_parameter_lookup: Sequence[Sequence[float]],
        min_delay: int = 0,
        max_delay: int = 0,
        q_default: torch.Tensor | None = None,
    ) -> None:
        super().__init__(
            joint_names=joint_names,
            num_envs=num_envs,
            device=device,
            stiffness=stiffness,
            damping=damping,
            effort_limit=1e6,
            min_delay=min_delay,
            max_delay=max_delay,
            q_default=q_default,
        )
        tbl = torch.tensor(joint_parameter_lookup, dtype=torch.float32, device=device)
        # Ensure strictly ascending angles for torch.searchsorted
        order = torch.argsort(tbl[:, 0])
        tbl = tbl[order]
        self.register_buffer("_angles", tbl[:, 0].contiguous())
        self.register_buffer("_max_torques", tbl[:, 2].contiguous())

    def _interp_torque_limit(self, q: torch.Tensor) -> torch.Tensor:
        a0 = self._angles[0]
        a1 = self._angles[-1]
        q_c = torch.clamp(q, min=a0, max=a1)
        hi = torch.searchsorted(self._angles, q_c.detach()).clamp(
            1, self._angles.numel() - 1
        )
        lo = hi - 1
        x0 = self._angles[lo]
        x1 = self._angles[hi]
        y0 = self._max_torques[lo]
        y1 = self._max_torques[hi]
        t = (q_c - x0) / (x1 - x0).clamp_min(1e-8)
        return y0 + t * (y1 - y0)

    def compute(
        self,
        q_des: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
    ) -> torch.Tensor:
        q_des_d = self._delay_command(q_des)
        raw = self.kp * (q_des_d - q) - self.kd * qd
        abs_lim = self._interp_torque_limit(q)
        return torch.clamp(raw, min=-abs_lim, max=abs_lim)
