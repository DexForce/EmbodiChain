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
"""Learned joint torques for Go1 and ANYmal with replayable history."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F

from .motors import DCMotorActuator
from .spec import resolve_asset_path

__all__ = ["ActuatorNetMLPActuator", "ActuatorNetLSTMActuator"]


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
        ckpt_path = resolve_asset_path(network_file)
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
        ckpt_path = resolve_asset_path(network_file)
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
