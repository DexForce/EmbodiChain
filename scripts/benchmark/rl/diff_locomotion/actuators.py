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
"""Differentiable, CUDA-Graph-safe actuator models aligned with Isaac Lab v3.0.0.

All actuator models map desired joint positions ``q_des`` and current joint state
``(q, qd)`` to applied joint torques ``tau`` in pure PyTorch with full autograd
support and branchless state updates (no GPU->CPU syncs, safe for CUDA Graph
capture and checkpoint replay).

Implemented models (exact mathematical parity with Isaac Lab v3.0.0):
- ``IdealPDActuator``: explicit PD + symmetric box effort clamp.
- ``DCMotorActuator``: four-quadrant linear torque-speed saturation envelope.
- ``DelayedPDActuator``: per-environment configurable physics-step command delay.
- ``RemotizedPDActuator``: delayed PD with angle-dependent lookup-table effort limits.
- ``ActuatorNetMLPActuator``: Unitree Go1 3-step history MLP + DC-motor saturation.
- ``ActuatorNetLSTMActuator``: ANYdrive 3.0 2-layer LSTM (pure PyTorch unrolled cell) + DC-motor saturation.
- ``CompositeDiffActuator``: combines multiple per-joint-group actuators (e.g. Spot hip + knee).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _resolve_checkpoint_path(rel_or_abs: str) -> str:
    p = Path(rel_or_abs)
    if p.is_absolute() and p.exists():
        return str(p)
    roots = [
        os.environ.get("DIFF_LOCO_ASSET_DIR", ""),
        os.environ.get("EMBODICHAIN_DATA_DIR", ""),
        str(Path.home() / ".cache" / "embodichain_data"),
    ]
    for root in roots:
        if not root:
            continue
        cand = Path(root) / rel_or_abs
        if cand.exists():
            return str(cand)
    return rel_or_abs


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
    out: list[float] = []
    for raw in joint_names:
        clean = re.sub(r"^arena_\d+_", "", raw)
        matched = default
        for pat, v in val.items():
            if re.fullmatch(pat, clean) or re.fullmatch(pat, raw):
                matched = float(v)
                break
        out.append(matched)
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
        # `.requires_grad_(True)` never fails on integer delay counters (P0-04).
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


class ActuatorNetMLPActuator(DCMotorActuator):
    """Differentiable MLP ActuatorNet (Unitree Go1) + DC-motor torque-speed clamp.

    Loads official TorchScript checkpoint (e.g. ``unitree_go1.pt``) into frozen
    pure-PyTorch linear buffers with exact ``softsign`` activations so autograd
    and CUDA Graph capture run without JIT overhead.
    """

    def __init__(
        self,
        *,
        joint_names: Sequence[str],
        num_envs: int,
        device: torch.device,
        network_file: str,
        effort_limit: float | Mapping[str, float],
        saturation_effort: float | Mapping[str, float],
        velocity_limit: float | Mapping[str, float],
        pos_scale: float = -1.0,
        vel_scale: float = 1.0,
        torque_scale: float = 1.0,
        input_order: str = "pos_vel",
        input_idx: Sequence[int] = (0, 1, 2),
    ) -> None:
        super().__init__(
            joint_names=joint_names,
            num_envs=num_envs,
            device=device,
            stiffness=0.0,
            damping=0.0,
            effort_limit=effort_limit,
            saturation_effort=saturation_effort,
            velocity_limit=velocity_limit,
        )
        ckpt_path = _resolve_checkpoint_path(network_file)
        jit_net = torch.jit.load(ckpt_path, map_location="cpu").eval()
        sd = jit_net.state_dict()
        self.register_buffer(
            "w0", sd["0.weight"].to(device=device, dtype=torch.float32)
        )
        self.register_buffer("b0", sd["0.bias"].to(device=device, dtype=torch.float32))
        self.register_buffer(
            "w2", sd["2.weight"].to(device=device, dtype=torch.float32)
        )
        self.register_buffer("b2", sd["2.bias"].to(device=device, dtype=torch.float32))
        self.register_buffer(
            "w4", sd["4.weight"].to(device=device, dtype=torch.float32)
        )
        self.register_buffer("b4", sd["4.bias"].to(device=device, dtype=torch.float32))
        self.pos_scale = float(pos_scale)
        self.vel_scale = float(vel_scale)
        self.torque_scale = float(torque_scale)
        self.input_order = str(input_order)
        self.input_idx = tuple(int(i) for i in input_idx)
        self.history_len = max(self.input_idx) + 1
        self._pos_err_hist = torch.zeros(
            (self.num_envs, self.history_len, self.num_joints),
            dtype=torch.float32,
            device=device,
        )
        self._vel_hist = torch.zeros(
            (self.num_envs, self.history_len, self.num_joints),
            dtype=torch.float32,
            device=device,
        )

    def reset_all(
        self,
        generator: torch.Generator | None = None,
        *,
        enable_dr: bool = True,
    ) -> None:
        del generator, enable_dr
        self._pos_err_hist = torch.zeros(
            (self.num_envs, self.history_len, self.num_joints),
            dtype=torch.float32,
            device=self.device,
        )
        self._vel_hist = torch.zeros(
            (self.num_envs, self.history_len, self.num_joints),
            dtype=torch.float32,
            device=self.device,
        )

    def reset_done(
        self,
        done_mask: torch.Tensor,
        generator: torch.Generator | None = None,
        *,
        enable_dr: bool = True,
    ) -> None:
        del generator, enable_dr
        m = done_mask[:, None, None]
        self._pos_err_hist = torch.where(
            m, torch.zeros_like(self._pos_err_hist), self._pos_err_hist
        )
        self._vel_hist = torch.where(
            m, torch.zeros_like(self._vel_hist), self._vel_hist
        )

    def compute(
        self,
        q_des: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
    ) -> torch.Tensor:
        pos_err = q_des - q
        new_pe = torch.cat((pos_err.unsqueeze(1), self._pos_err_hist[:, :-1, :]), dim=1)
        new_vel = torch.cat((qd.unsqueeze(1), self._vel_hist[:, :-1, :]), dim=1)
        self._pos_err_hist = new_pe
        self._vel_hist = new_vel

        pe_in = torch.stack([new_pe[:, i, :] for i in self.input_idx], dim=-1).reshape(
            -1, len(self.input_idx)
        )
        v_in = torch.stack([new_vel[:, i, :] for i in self.input_idx], dim=-1).reshape(
            -1, len(self.input_idx)
        )
        if self.input_order == "pos_vel":
            x = torch.cat((pe_in * self.pos_scale, v_in * self.vel_scale), dim=-1)
        elif self.input_order == "vel_pos":
            x = torch.cat((v_in * self.vel_scale, pe_in * self.pos_scale), dim=-1)
        else:
            raise ValueError(f"Invalid input_order={self.input_order!r}")

        h = F.softsign(F.linear(x, self.w0, self.b0))
        h = F.softsign(F.linear(h, self.w2, self.b2))
        raw = (
            F.linear(h, self.w4, self.b4).view(self.num_envs, self.num_joints)
            * self.torque_scale
        )
        return self._clip_effort(raw, qd)

    def state_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self._pos_err_hist, self._vel_hist)

    def restore_state_tensors(self, tensors: Sequence[torch.Tensor]) -> int:
        self._pos_err_hist = tensors[0]
        self._vel_hist = tensors[1]
        return 2

    def detach_state(self) -> None:
        self._pos_err_hist = self._pos_err_hist.detach()
        self._vel_hist = self._vel_hist.detach()


class ActuatorNetLSTMActuator(DCMotorActuator):
    """Differentiable LSTM ActuatorNet (ANYdrive 3.0) + DC-motor torque-speed clamp.

    Unrolls the official 2-layer hidden=8 LSTM checkpoint (``anydrive_3_lstm_jit.pt``)
    into pure PyTorch ``F.linear`` + ``sigmoid``/``tanh`` ops so autograd backward
    is 100% CUDA-Graph safe and numerically identical (<1e-6) to TorchScript.
    """

    def __init__(
        self,
        *,
        joint_names: Sequence[str],
        num_envs: int,
        device: torch.device,
        network_file: str,
        effort_limit: float | Mapping[str, float],
        saturation_effort: float | Mapping[str, float],
        velocity_limit: float | Mapping[str, float],
        detach_hidden_grad: bool = True,
    ) -> None:
        super().__init__(
            joint_names=joint_names,
            num_envs=num_envs,
            device=device,
            stiffness=0.0,
            damping=0.0,
            effort_limit=effort_limit,
            saturation_effort=saturation_effort,
            velocity_limit=velocity_limit,
        )
        self.detach_hidden_grad = bool(detach_hidden_grad)
        ckpt_path = _resolve_checkpoint_path(network_file)
        jit_net = torch.jit.load(ckpt_path, map_location="cpu").eval()
        sd = jit_net.state_dict()
        self.register_buffer(
            "in_scale",
            sd["in_scale"].reshape(1, 2).to(device=device, dtype=torch.float32),
        )
        self.register_buffer(
            "out_scale",
            sd["out_scale"].reshape(1).to(device=device, dtype=torch.float32),
        )
        self.register_buffer(
            "w_ih_0", sd["lstm.weight_ih_l0"].to(device=device, dtype=torch.float32)
        )
        self.register_buffer(
            "w_hh_0", sd["lstm.weight_hh_l0"].to(device=device, dtype=torch.float32)
        )
        self.register_buffer(
            "b_0",
            (sd["lstm.bias_ih_l0"] + sd["lstm.bias_hh_l0"]).to(
                device=device, dtype=torch.float32
            ),
        )
        self.register_buffer(
            "w_ih_1", sd["lstm.weight_ih_l1"].to(device=device, dtype=torch.float32)
        )
        self.register_buffer(
            "w_hh_1", sd["lstm.weight_hh_l1"].to(device=device, dtype=torch.float32)
        )
        self.register_buffer(
            "b_1",
            (sd["lstm.bias_ih_l1"] + sd["lstm.bias_hh_l1"]).to(
                device=device, dtype=torch.float32
            ),
        )
        self.register_buffer(
            "lin_w", sd["linear.weight"].to(device=device, dtype=torch.float32)
        )
        self.register_buffer(
            "lin_b", sd["linear.bias"].to(device=device, dtype=torch.float32)
        )
        self.hidden_dim = int(self.w_hh_0.shape[1])

        shape = (self.num_envs, self.num_joints, self.hidden_dim)
        self._h0 = torch.zeros(shape, dtype=torch.float32, device=device)
        self._c0 = torch.zeros(shape, dtype=torch.float32, device=device)
        self._h1 = torch.zeros(shape, dtype=torch.float32, device=device)
        self._c1 = torch.zeros(shape, dtype=torch.float32, device=device)

    @staticmethod
    def _lstm_cell(
        x: torch.Tensor,
        h: torch.Tensor,
        c: torch.Tensor,
        w_ih: torch.Tensor,
        w_hh: torch.Tensor,
        bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gates = F.linear(x, w_ih, bias) + F.linear(h, w_hh)
        i, f, g, o = gates.chunk(4, dim=-1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, c_new

    def reset_all(
        self,
        generator: torch.Generator | None = None,
        *,
        enable_dr: bool = True,
    ) -> None:
        del generator, enable_dr
        shape = (self.num_envs, self.num_joints, self.hidden_dim)
        self._h0 = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self._c0 = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self._h1 = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self._c1 = torch.zeros(shape, dtype=torch.float32, device=self.device)

    def reset_done(
        self,
        done_mask: torch.Tensor,
        generator: torch.Generator | None = None,
        *,
        enable_dr: bool = True,
    ) -> None:
        del generator, enable_dr
        m = done_mask[:, None, None]
        self._h0 = torch.where(m, torch.zeros_like(self._h0), self._h0)
        self._c0 = torch.where(m, torch.zeros_like(self._c0), self._c0)
        self._h1 = torch.where(m, torch.zeros_like(self._h1), self._h1)
        self._c1 = torch.where(m, torch.zeros_like(self._c1), self._c1)

    def compute(
        self,
        q_des: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
    ) -> torch.Tensor:
        B, N = self.num_envs, self.num_joints
        x = torch.stack((q_des - q, qd), dim=-1).reshape(B * N, 2) * self.in_scale
        if self.detach_hidden_grad:
            # Truncate cross-substep recurrent hidden-state BPTT while preserving exact
            # instantaneous d(tau_t)/d(q_des_t, q_t, qd_t) through both LSTM layers.
            h0 = self._h0.detach().reshape(B * N, self.hidden_dim)
            c0 = self._c0.detach().reshape(B * N, self.hidden_dim)
            h1 = self._h1.detach().reshape(B * N, self.hidden_dim)
            c1 = self._c1.detach().reshape(B * N, self.hidden_dim)
        else:
            h0 = self._h0.reshape(B * N, self.hidden_dim)
            c0 = self._c0.reshape(B * N, self.hidden_dim)
            h1 = self._h1.reshape(B * N, self.hidden_dim)
            c1 = self._c1.reshape(B * N, self.hidden_dim)

        h0_n, c0_n = self._lstm_cell(x, h0, c0, self.w_ih_0, self.w_hh_0, self.b_0)
        h1_n, c1_n = self._lstm_cell(h0_n, h1, c1, self.w_ih_1, self.w_hh_1, self.b_1)
        raw = (
            F.linear(h1_n, self.lin_w, self.lin_b).squeeze(-1) * self.out_scale
        ).view(B, N)

        self._h0 = h0_n.view(B, N, self.hidden_dim)
        self._c0 = c0_n.view(B, N, self.hidden_dim)
        self._h1 = h1_n.view(B, N, self.hidden_dim)
        self._c1 = c1_n.view(B, N, self.hidden_dim)
        return self._clip_effort(raw, qd)

    def state_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self._h0, self._c0, self._h1, self._c1)

    def restore_state_tensors(self, tensors: Sequence[torch.Tensor]) -> int:
        self._h0 = tensors[0]
        self._c0 = tensors[1]
        self._h1 = tensors[2]
        self._c1 = tensors[3]
        return 4

    def detach_state(self) -> None:
        self._h0 = self._h0.detach()
        self._c0 = self._c0.detach()
        self._h1 = self._h1.detach()
        self._c1 = self._c1.detach()


class CompositeDiffActuator(DiffActuator):
    """Dispatches disjoint joint groups to separate differentiable actuators."""

    def __init__(
        self,
        *,
        num_envs: int,
        num_joints: int,
        device: torch.device,
        groups: Sequence[tuple[Sequence[int], DiffActuator]],
    ) -> None:
        super().__init__(num_envs, num_joints, device)
        self.sub_actuators = nn.ModuleList()
        self._group_idx: list[torch.Tensor] = []
        self._proj_mats: list[torch.Tensor] = []
        covered: set[int] = set()
        for idxs, act in groups:
            idx_list = [int(i) for i in idxs]
            if not idx_list:
                continue
            covered.update(idx_list)
            self.sub_actuators.append(act)
            idx_t = torch.tensor(idx_list, dtype=torch.long, device=device)
            self._group_idx.append(idx_t)
            proj = torch.zeros(
                (len(idx_list), num_joints), dtype=torch.float32, device=device
            )
            for k, j in enumerate(idx_list):
                proj[k, j] = 1.0
            self._proj_mats.append(proj)
        if len(covered) != num_joints:
            raise ValueError(
                f"CompositeDiffActuator must cover all {num_joints} joints, covered {len(covered)}"
            )

    def reset_all(
        self,
        generator: torch.Generator | None = None,
        *,
        enable_dr: bool = True,
    ) -> None:
        for act in self.sub_actuators:
            act.reset_all(generator, enable_dr=enable_dr)

    def reset_done(
        self,
        done_mask: torch.Tensor,
        generator: torch.Generator | None = None,
        *,
        enable_dr: bool = True,
    ) -> None:
        for act in self.sub_actuators:
            act.reset_done(done_mask, generator, enable_dr=enable_dr)

    def compute(
        self,
        q_des: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
    ) -> torch.Tensor:
        tau_total: torch.Tensor | None = None
        for idx_t, proj, act in zip(
            self._group_idx, self._proj_mats, self.sub_actuators
        ):
            sub_tau = act.compute(q_des[:, idx_t], q[:, idx_t], qd[:, idx_t])
            contrib = torch.matmul(sub_tau, proj)
            tau_total = contrib if tau_total is None else (tau_total + contrib)
        assert tau_total is not None
        return tau_total

    def state_tensors(self) -> tuple[torch.Tensor, ...]:
        out: list[torch.Tensor] = []
        for act in self.sub_actuators:
            out.extend(act.state_tensors())
        return tuple(out)

    def restore_state_tensors(self, tensors: Sequence[torch.Tensor]) -> int:
        offset = 0
        for act in self.sub_actuators:
            consumed = act.restore_state_tensors(tensors[offset:])
            offset += consumed
        return offset

    def state_meta(self) -> dict[str, Any]:
        return {"sub_meta": [act.state_meta() for act in self.sub_actuators]}

    def restore_state_meta(self, meta: Mapping[str, Any]) -> None:
        sub_meta = meta.get("sub_meta", [])
        for act, m in zip(self.sub_actuators, sub_meta):
            act.restore_state_meta(m)

    def detach_state(self) -> None:
        for act in self.sub_actuators:
            act.detach_state()


def _match_joint_indices(
    joint_names: Sequence[str], patterns: Sequence[str]
) -> list[int]:
    idxs: list[int] = []
    for idx, raw in enumerate(joint_names):
        clean = re.sub(r"^arena_\d+_", "", raw)
        if any(re.fullmatch(p, clean) or re.fullmatch(p, raw) for p in patterns):
            idxs.append(idx)
    return idxs


def build_diff_actuator(
    cfg: Mapping[str, Any],
    *,
    joint_names: Sequence[str],
    num_envs: int,
    device: torch.device,
    q_default: torch.Tensor,
) -> DiffActuator:
    """Construct a single or composite differentiable actuator from a declarative dict."""
    kind = str(cfg["type"]).lower()
    if kind == "composite":
        groups: list[tuple[list[int], DiffActuator]] = []
        for gcfg in cfg["groups"]:
            idxs = _match_joint_indices(joint_names, gcfg["joint_patterns"])
            sub_names = [joint_names[i] for i in idxs]
            sub_qdef = q_default[idxs]
            sub_act = build_diff_actuator(
                gcfg,
                joint_names=sub_names,
                num_envs=num_envs,
                device=device,
                q_default=sub_qdef,
            )
            groups.append((idxs, sub_act))
        return CompositeDiffActuator(
            num_envs=num_envs, num_joints=len(joint_names), device=device, groups=groups
        )
    if kind == "ideal_pd":
        return IdealPDActuator(
            joint_names=joint_names,
            num_envs=num_envs,
            device=device,
            stiffness=cfg["stiffness"],
            damping=cfg["damping"],
            effort_limit=cfg["effort_limit"],
        )
    if kind == "dc_motor":
        return DCMotorActuator(
            joint_names=joint_names,
            num_envs=num_envs,
            device=device,
            stiffness=cfg["stiffness"],
            damping=cfg["damping"],
            effort_limit=cfg["effort_limit"],
            saturation_effort=cfg["saturation_effort"],
            velocity_limit=cfg["velocity_limit"],
        )
    if kind == "delayed_pd":
        return DelayedPDActuator(
            joint_names=joint_names,
            num_envs=num_envs,
            device=device,
            stiffness=cfg["stiffness"],
            damping=cfg["damping"],
            effort_limit=cfg["effort_limit"],
            min_delay=int(cfg.get("min_delay", 0)),
            max_delay=int(cfg.get("max_delay", 0)),
            q_default=q_default,
        )
    if kind == "remotized_pd":
        return RemotizedPDActuator(
            joint_names=joint_names,
            num_envs=num_envs,
            device=device,
            stiffness=cfg["stiffness"],
            damping=cfg["damping"],
            joint_parameter_lookup=cfg["joint_parameter_lookup"],
            min_delay=int(cfg.get("min_delay", 0)),
            max_delay=int(cfg.get("max_delay", 0)),
            q_default=q_default,
        )
    if kind == "actuator_net_mlp":
        return ActuatorNetMLPActuator(
            joint_names=joint_names,
            num_envs=num_envs,
            device=device,
            network_file=cfg["network_file"],
            effort_limit=cfg["effort_limit"],
            saturation_effort=cfg["saturation_effort"],
            velocity_limit=cfg["velocity_limit"],
            pos_scale=float(cfg.get("pos_scale", -1.0)),
            vel_scale=float(cfg.get("vel_scale", 1.0)),
            torque_scale=float(cfg.get("torque_scale", 1.0)),
            input_order=str(cfg.get("input_order", "pos_vel")),
            input_idx=tuple(cfg.get("input_idx", (0, 1, 2))),
        )
    if kind == "actuator_net_lstm":
        return ActuatorNetLSTMActuator(
            joint_names=joint_names,
            num_envs=num_envs,
            device=device,
            network_file=cfg["network_file"],
            effort_limit=cfg["effort_limit"],
            saturation_effort=cfg["saturation_effort"],
            velocity_limit=cfg["velocity_limit"],
            detach_hidden_grad=bool(cfg.get("detach_hidden_grad", True)),
        )
    raise ValueError(f"Unknown differentiable actuator type {kind!r}")
