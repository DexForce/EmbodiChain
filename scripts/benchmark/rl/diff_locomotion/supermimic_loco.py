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
"""Faithful SE(2)-Invariant Residual World Model + Analytic FK/Reward + Imagined APG (SuperMimic).

Aligned strictly with EmbodiChain PR #1392 & PR #1397
(``examples/learning/diff_mujoco_rl/supermimic/supermimic_algo.py``) for both
flat-ground and heightfield rough-terrain floating-base velocity locomotion:
1. Fast ``torch.no_grad()`` real DexSim data collection into a GPU ring buffer.
2. SE(2)-invariant body-frame ``LocomotionResidualWM`` (LayerNorm + SiLU +
   RunningNorm + zero-init head, with local height-scan conditioning on rough
   heightfields) trained with multi-step open-loop rollout consistency loss,
   ``error_floor=5e-3``, reset-boundary state re-anchoring, and WM-only warmup
   (6% default in ``train_bench.py``, 10% dataclass fallback).
3. Exact analytic observations & Isaac Lab rewards computed via ``env.fk``,
   ``env._compute_obs``, and ``env._compute_reward_and_done`` (zero learned reward head).
4. Imagined-rollout APG with smooth bounded actions (``action_tanh_bound * tanh``),
   ``clip_grad_value_(actor, 0.5)``, privileged ``(s_feat, obs)`` Critic, strict
   alive-only masking of post-termination imagined steps (preventing post-fall
   Critic blowup), and PR #1397 ``fit_real_values`` real-rollout TD(lambda) anchoring.
"""

from __future__ import annotations

import copy
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from .fk import quat_wxyz_to_mat
from .env import IsaacVelocityDiffEnv

# ---------------------------------------------------------------------------
# Pure-PyTorch SE(3) quaternion & normalization utilities
# (Self-contained for EmbodiChain main compatibility — zero deleted PR imports)
# ---------------------------------------------------------------------------


def quat_normalize(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(eps)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def quat_exp(rotvec: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    half = 0.5 * rotvec
    angle = torch.linalg.norm(half, dim=-1, keepdim=True)
    small = angle < 1e-4
    scale = torch.where(
        small,
        1.0 - angle.square() / 6.0,
        torch.sin(angle) / angle.clamp_min(eps),
    )
    return quat_normalize(torch.cat((torch.cos(angle), half * scale), dim=-1), eps=eps)


def quat_log(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    qn = quat_normalize(q, eps=eps)
    sign = torch.where(qn[..., :1] < 0.0, -1.0, 1.0)
    qn = qn * sign
    w = qn[..., :1].clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    v = qn[..., 1:]
    v_norm = torch.linalg.norm(v, dim=-1, keepdim=True)
    angle = torch.atan2(v_norm, w)
    small = v_norm < 1e-4
    scale = torch.where(
        small,
        2.0 * (1.0 + v_norm.square() / 6.0),
        2.0 * angle / v_norm.clamp_min(eps),
    )
    return v * scale


class RunningNorm(nn.Module):
    """Streaming feature normalizer matching EmbodiChain SuperMimic / RWM convention."""

    def __init__(self, dim: int, eps: float = 1e-4) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.register_buffer("mean", torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(self.dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x_flat = x.detach().reshape(-1, self.dim).float()
        n = float(x_flat.shape[0])
        if n <= 0.0:
            return
        b_mean = x_flat.mean(dim=0)
        b_var = x_flat.var(dim=0, unbiased=False)
        tot = self.count + n
        delta = b_mean - self.mean
        new_mean = self.mean + delta * (n / tot)
        m_a = self.var * self.count
        m_b = b_var * n
        m2 = m_a + m_b + delta.square() * (self.count * n / tot)
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / tot).clamp_min(1e-12))
        self.count.copy_(tot)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps * self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std()


def _build_mlp(
    in_dim: int,
    hidden: tuple[int, ...],
    out_dim: int,
    *,
    activation: type[nn.Module] = nn.ELU,
    layer_norm: bool = False,
    last_tanh: bool = False,
    last_scale: float = 0.05,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = int(in_dim)
    for h in hidden:
        lin = nn.Linear(d, int(h))
        nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if layer_norm:
            layers.append(nn.LayerNorm(int(h)))
        layers.append(activation())
        d = int(h)
    head = nn.Linear(d, int(out_dim))
    if last_scale <= 0.0:
        nn.init.zeros_(head.weight)
    else:
        nn.init.orthogonal_(head.weight, gain=float(last_scale))
    nn.init.zeros_(head.bias)
    layers.append(head)
    if last_tanh:
        layers.append(nn.Tanh())
    return nn.Sequential(*layers)


@contextmanager
def _freeze(*modules: nn.Module):
    saved = [(p, p.requires_grad) for m in modules for p in m.parameters()]
    try:
        for p, _ in saved:
            p.requires_grad_(False)
        yield
    finally:
        for p, flag in saved:
            p.requires_grad_(flag)


class LocomotionActor(nn.Module):
    """Policy MLP matched to PPO/APG/SHAC hidden widths with smooth bounded actions."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: tuple[int, ...],
        action_clip: float = 10.0,
        action_tanh_bound: float | None = None,
    ) -> None:
        super().__init__()
        self.obs_norm = RunningNorm(obs_dim, eps=1e-2)
        self.action_clip = float(action_clip)
        self.action_tanh_bound = (
            None if action_tanh_bound is None else float(action_tanh_bound)
        )
        self.net = _build_mlp(
            obs_dim,
            hidden,
            act_dim,
            activation=nn.ELU,
            layer_norm=False,
            last_tanh=False,
            last_scale=0.05,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.obs_norm(obs).clamp(-10.0, 10.0)
        raw = self.net(x)
        if self.action_tanh_bound is not None:
            return (self.action_tanh_bound * torch.tanh(raw)).clamp(
                -self.action_clip, self.action_clip
            )
        return raw.clamp(-self.action_clip, self.action_clip)

    def get_action(
        self, td: Any, deterministic: bool = True
    ) -> dict[str, torch.Tensor]:
        del deterministic
        return {"action": self.forward(td["obs"])}


class LocomotionCritic(nn.Module):
    """Privileged ``(state_features, obs)`` Critic matching PR #1392 ``SuperMimicCritic``."""

    def __init__(self, in_dim: int, hidden: tuple[int, ...]) -> None:
        super().__init__()
        self.norm = RunningNorm(in_dim, eps=1e-2)
        self.net = _build_mlp(
            in_dim,
            hidden,
            1,
            activation=nn.ELU,
            layer_norm=False,
            last_tanh=False,
            last_scale=1.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x).clamp(-10.0, 10.0)).squeeze(-1)


class LocomotionResidualWM(nn.Module):
    """SE(2)-invariant body-frame residual dynamics model for flat & heightfield terrain."""

    def __init__(
        self,
        env: IsaacVelocityDiffEnv,
        *,
        hidden: tuple[int, ...] = (512, 512, 512),
        use_bf16: bool = True,
    ) -> None:
        super().__init__()
        self.nq = int(env.nq)
        self.nv = int(env.nv)
        self.num_joints = int(env.num_joints)
        self.root_qadr = int(env._root_qadr)
        self.root_dadr = int(env._root_dadr)
        self.use_bf16 = bool(use_bf16)
        self.terrain_map = env.terrain_map
        self.height_scan_dim = int(env.height_scan_dim)
        if env._scan_offsets is not None:
            self.register_buffer("scan_offsets", env._scan_offsets.clone())
        else:
            self.scan_offsets = None

        self.register_buffer("act_qadr", env._act_qadr.clone())
        self.register_buffer("act_dadr", env._act_dadr.clone())
        self.register_buffer("q_default", env._q_default.clone())
        self._is_contiguous_layout: bool = bool(
            self.root_qadr == 0
            and self.nq == 7 + self.num_joints
            and self.root_dadr == 0
            and self.nv == 6 + self.num_joints
            and torch.equal(
                self.act_qadr,
                torch.arange(
                    7,
                    7 + self.num_joints,
                    dtype=self.act_qadr.dtype,
                    device=self.act_qadr.device,
                ),
            )
            and torch.equal(
                self.act_dadr,
                torch.arange(
                    6,
                    6 + self.num_joints,
                    dtype=self.act_dadr.dtype,
                    device=self.act_dadr.device,
                ),
            )
        )

        # State-only SE(2)-invariant feature dim (for privileged Critic)
        # [z_rel(1), proj_grav(3), v_lin_b(3), omega_b(3), q_rel(N), qd(N), hscan(P)]
        self.state_feat_dim = 10 + 2 * self.num_joints + self.height_scan_dim
        self.in_dim = self.state_feat_dim + self.num_joints
        # Delta: [d_pos_b(3), d_rotvec_b(3), dv_lin_b(3), d_omega_b(3), dq_j(N), dqd_j(N)]
        self.delta_dim = 12 + 2 * self.num_joints

        self.in_norm = RunningNorm(self.in_dim, eps=1e-2)
        self.out_norm = RunningNorm(self.delta_dim, eps=1e-4)
        self.net = _build_mlp(
            self.in_dim,
            hidden,
            self.delta_dim,
            activation=nn.SiLU,
            layer_norm=True,
            last_scale=0.0,
        )

    def extract_state_features(self, s: torch.Tensor) -> torch.Tensor:
        qpos = s[:, : self.nq]
        qvel = s[:, self.nq :]
        base_pos = qpos[:, self.root_qadr : self.root_qadr + 3]
        if self.terrain_map is not None:
            gz = self.terrain_map.query_height(base_pos[:, :2]).unsqueeze(-1)
            z_rel = base_pos[:, 2:3] - gz
        else:
            z_rel = base_pos[:, 2:3]
        quat = quat_normalize(qpos[:, self.root_qadr + 3 : self.root_qadr + 7])
        R = quat_wxyz_to_mat(quat)
        proj_grav = -R[:, 2, :]
        v_lin_w = qvel[:, self.root_dadr : self.root_dadr + 3]
        v_lin_b = torch.einsum("bji,bj->bi", R, v_lin_w)
        omega_b = qvel[:, self.root_dadr + 3 : self.root_dadr + 6]
        q_rel = qpos[:, self.act_qadr] - self.q_default.unsqueeze(0)
        qd = qvel[:, self.act_dadr]
        parts = [z_rel, proj_grav, v_lin_b, omega_b, q_rel, qd]
        if self.terrain_map is not None and self.scan_offsets is not None:
            yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
            hscan = self.terrain_map.height_scan(base_pos, yaw, self.scan_offsets)
            parts.append(hscan)
        return torch.cat(parts, dim=-1)

    def _extract_features(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.extract_state_features(s), a), dim=-1)

    def compute_target_delta(self, s0: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        q0, v0 = s0[:, : self.nq], s0[:, self.nq :]
        q1, v1 = s1[:, : self.nq], s1[:, self.nq :]
        p0 = q0[:, self.root_qadr : self.root_qadr + 3]
        p1 = q1[:, self.root_qadr : self.root_qadr + 3]
        quat0 = quat_normalize(q0[:, self.root_qadr + 3 : self.root_qadr + 7])
        quat1 = quat_normalize(q1[:, self.root_qadr + 3 : self.root_qadr + 7])
        R0 = quat_wxyz_to_mat(quat0)
        R1 = quat_wxyz_to_mat(quat1)

        d_pos_b = torch.einsum("bji,bj->bi", R0, p1 - p0)
        d_quat = quat_mul(quat_conj(quat0), quat1)
        d_rotvec_b = quat_log(d_quat)

        v0_b = torch.einsum(
            "bji,bj->bi", R0, v0[:, self.root_dadr : self.root_dadr + 3]
        )
        v1_b = torch.einsum(
            "bji,bj->bi", R1, v1[:, self.root_dadr : self.root_dadr + 3]
        )
        dv_lin_b = v1_b - v0_b

        w0_b = v0[:, self.root_dadr + 3 : self.root_dadr + 6]
        w1_b = v1[:, self.root_dadr + 3 : self.root_dadr + 6]
        d_omega_b = w1_b - w0_b

        dq_j = q1[:, self.act_qadr] - q0[:, self.act_qadr]
        dqd_j = v1[:, self.act_dadr] - v0[:, self.act_dadr]
        return torch.cat(
            (d_pos_b, d_rotvec_b, dv_lin_b, d_omega_b, dq_j, dqd_j), dim=-1
        )

    def predict_delta(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        feat = self._extract_features(s, a)
        x = self.in_norm(feat).clamp(-10.0, 10.0)
        if self.use_bf16:
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
                raw = self.net(x).float()
        else:
            raw = self.net(x)
        # Bound normalized delta prediction so imagined rollouts on fallen states cannot explode
        raw = raw.clamp(-12.0, 12.0)
        return raw * self.out_norm.std() + self.out_norm.mean

    def integrate(self, s0: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        q0, v0 = s0[:, : self.nq], s0[:, self.nq :]
        N = self.num_joints
        d_pos_b = delta[:, 0:3]
        d_rotvec_b = delta[:, 3:6]
        dv_lin_b = delta[:, 6:9]
        d_omega_b = delta[:, 9:12]
        dq_j = delta[:, 12 : 12 + N]
        dqd_j = delta[:, 12 + N : 12 + 2 * N]

        p0 = q0[:, self.root_qadr : self.root_qadr + 3]
        quat0 = quat_normalize(q0[:, self.root_qadr + 3 : self.root_qadr + 7])
        R0 = quat_wxyz_to_mat(quat0)

        p1 = p0 + torch.einsum("bij,bj->bi", R0, d_pos_b)
        quat1 = quat_normalize(quat_mul(quat0, quat_exp(d_rotvec_b)))
        R1 = quat_wxyz_to_mat(quat1)

        v0_b = torch.einsum(
            "bji,bj->bi", R0, v0[:, self.root_dadr : self.root_dadr + 3]
        )
        v1_b = (v0_b + dv_lin_b).clamp(-20.0, 20.0)
        v1_w = torch.einsum("bij,bj->bi", R1, v1_b)
        w1_b = (v0[:, self.root_dadr + 3 : self.root_dadr + 6] + d_omega_b).clamp(
            -30.0, 30.0
        )

        q_j1 = (q0[:, self.act_qadr] + dq_j).clamp(-6.28, 6.28)
        qd_j1 = (v0[:, self.act_dadr] + dqd_j).clamp(-40.0, 40.0)

        if self._is_contiguous_layout:
            return torch.cat((p1, quat1, q_j1, v1_w, w1_b, qd_j1), dim=-1)

        q1 = q0.clone()
        v1 = v0.clone()
        q1[:, self.root_qadr : self.root_qadr + 3] = p1
        q1[:, self.root_qadr + 3 : self.root_qadr + 7] = quat1
        q1[:, self.act_qadr] = q_j1
        v1[:, self.root_dadr : self.root_dadr + 3] = v1_w
        v1[:, self.root_dadr + 3 : self.root_dadr + 6] = w1_b
        v1[:, self.act_dadr] = qd_j1
        return torch.cat((q1, v1), dim=-1)

    def step(self, s0: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.integrate(s0, self.predict_delta(s0, a))


class LocoReplayBuffer:
    """Time x Env GPU ring buffer storing states, commands, actions, next states, dones."""

    def __init__(
        self,
        capacity_steps: int,
        num_envs: int,
        state_dim: int,
        act_dim: int,
        device: torch.device,
    ) -> None:
        self.T = int(capacity_steps)
        self.B = int(num_envs)
        self.device = device
        self.s = torch.zeros(
            (self.T, self.B, state_dim), dtype=torch.float32, device=device
        )
        self.cmd = torch.zeros((self.T, self.B, 3), dtype=torch.float32, device=device)
        self.prev_a = torch.zeros(
            (self.T, self.B, act_dim), dtype=torch.float32, device=device
        )
        self.a = torch.zeros(
            (self.T, self.B, act_dim), dtype=torch.float32, device=device
        )
        self.s1 = torch.zeros(
            (self.T, self.B, state_dim), dtype=torch.float32, device=device
        )
        self.done = torch.ones((self.T, self.B), dtype=torch.bool, device=device)
        self.is_reset = torch.zeros((self.T, self.B), dtype=torch.bool, device=device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add(
        self,
        s: torch.Tensor,
        cmd: torch.Tensor,
        prev_a: torch.Tensor,
        a: torch.Tensor,
        s1: torch.Tensor,
        done: torch.Tensor,
        is_reset: torch.Tensor,
    ) -> None:
        idx = self.ptr
        self.s[idx].copy_(s)
        self.cmd[idx].copy_(cmd)
        self.prev_a[idx].copy_(prev_a)
        self.a[idx].copy_(a)
        self.s1[idx].copy_(s1)
        self.done[idx].copy_(done)
        self.is_reset[idx].copy_(is_reset)
        self.ptr = (idx + 1) % self.T
        self.size = min(self.size + 1, self.T)

    @torch.no_grad()
    def sample_windows(self, batch_size: int, window: int) -> dict[str, torch.Tensor]:
        if self.size < self.T:
            t0 = torch.randint(
                0, max(1, self.size - window + 1), (batch_size,), device=self.device
            )
        else:
            offset = torch.randint(
                0, self.T - window + 1, (batch_size,), device=self.device
            )
            t0 = (self.ptr + offset) % self.T
        ei = torch.randint(0, self.B, (batch_size,), device=self.device)
        t_idx = (
            t0[:, None] + torch.arange(window, device=self.device)[None, :]
        ) % self.T
        e_idx = ei[:, None].expand(batch_size, window)

        s_w = self.s[t_idx, e_idx]
        a_w = self.a[t_idx, e_idx]
        s1_w = self.s1[t_idx, e_idx]
        done_w = self.done[t_idx, e_idx]
        mask = (~done_w[:, 0]).float().unsqueeze(-1).expand(batch_size, window).clone()
        for k in range(1, window):
            mask[:, k] = mask[:, k - 1] * (~done_w[:, k]).float()
        return {"s": s_w, "a": a_w, "s1": s1_w, "mask": mask}

    @torch.no_grad()
    def sample_starts(
        self, batch_size: int, reset_fraction: float = 0.25
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_rst = int(round(batch_size * reset_fraction))
        n_uni = batch_size - n_rst
        tu = torch.randint(0, self.size, (n_uni,), device=self.device)
        eu = torch.randint(0, self.B, (n_uni,), device=self.device)
        su, cu, pau = self.s[tu, eu], self.cmd[tu, eu], self.prev_a[tu, eu]
        if n_rst > 0:
            rst_coords = self.is_reset[: self.size].nonzero(as_tuple=False)
            if rst_coords.shape[0] > 0:
                pick = torch.randint(
                    0, rst_coords.shape[0], (n_rst,), device=self.device
                )
                rc = rst_coords[pick]
                return (
                    torch.cat((su, self.s[rc[:, 0], rc[:, 1]]), dim=0),
                    torch.cat((cu, self.cmd[rc[:, 0], rc[:, 1]]), dim=0),
                    torch.cat((pau, self.prev_a[rc[:, 0], rc[:, 1]]), dim=0),
                )
        tf = torch.randint(0, self.size, (n_rst,), device=self.device)
        ef = torch.randint(0, self.B, (n_rst,), device=self.device)
        return (
            torch.cat((su, self.s[tf, ef]), dim=0),
            torch.cat((cu, self.cmd[tf, ef]), dim=0),
            torch.cat((pau, self.prev_a[tf, ef]), dim=0),
        )


def _td_lambda(
    rewards: torch.Tensor,
    cont: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    H = rewards.shape[0]
    ret = values[-1]
    outs: list[torch.Tensor] = []
    for t in range(H - 1, -1, -1):
        ret = rewards[t] + gamma * cont[t] * ((1.0 - lam) * values[t + 1] + lam * ret)
        outs.append(ret)
    outs.reverse()
    return torch.stack(outs, dim=0)


@dataclass
class SuperMimicLocoCfg:
    wm_hidden: tuple[int, ...] = (512, 512, 512)
    buffer_capacity_steps: int = 1024
    collect_steps_per_iter: int = 16
    warmup_collect_steps: int = 32
    wm_warmup_fraction: float = 0.10
    wm_window: int = 4
    wm_batch_size: int = 1024
    wm_updates_per_iter: int = 16
    wm_lr: float = 4e-4
    wm_error_floor: float = 5e-3
    imagine_batch_size: int = 512
    imagine_horizon: int = 16
    policy_updates_per_iter: int = 4
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    critic_epochs: int = 5
    critic_minibatches: int = 4
    fit_real_values: bool = True
    action_tanh_bound: float = 3.0
    policy_grad_value_clip: float = 0.5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    explore_std_start: float = 0.30
    explore_std_end: float = 0.05
    grad_clip: float = 1.0


def train_supermimic_loco(
    env: IsaacVelocityDiffEnv,
    eval_env: IsaacVelocityDiffEnv,
    *,
    total_steps: int,
    eval_interval_steps: int,
    eval_scenes: int,
    seed: int,
    cfg: SuperMimicLocoCfg,
    eval_callback: Any,
    t0_wall: float,
    should_stop_fn: Any = None,
) -> tuple[LocomotionActor, dict[str, Any]]:
    """Train faithful SuperMimic (PR #1392 + #1397 parity) and return ``(actor, telemetry)``."""
    del eval_env, eval_scenes
    device = env.device
    hidden = env.spec.policy_hidden
    action_bound = min(float(env.spec.action_clip), float(cfg.action_tanh_bound))
    wm = LocomotionResidualWM(env, hidden=cfg.wm_hidden).to(device)
    actor = LocomotionActor(
        env.obs_dim,
        env.action_dim,
        hidden,
        env.spec.action_clip,
        action_tanh_bound=action_bound,
    ).to(device)
    critic_in_dim = wm.state_feat_dim + env.obs_dim
    critic = LocomotionCritic(critic_in_dim, hidden).to(device)
    target_critic = copy.deepcopy(critic).to(device)

    wm_opt = torch.optim.Adam(wm.parameters(), lr=cfg.wm_lr)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=cfg.actor_lr, betas=(0.9, 0.95))
    critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)

    buf = LocoReplayBuffer(
        capacity_steps=cfg.buffer_capacity_steps,
        num_envs=env.num_envs,
        state_dim=env.nq + env.nv,
        act_dim=env.action_dim,
        device=device,
    )
    error_floor = torch.full(
        (wm.delta_dim,), float(cfg.wm_error_floor), dtype=torch.float32, device=device
    )

    obs, _ = env.reset(seed=seed)
    prev_was_reset = torch.ones(env.num_envs, dtype=torch.bool, device=device)

    env_steps = 0
    next_eval = eval_interval_steps
    upd = 0
    skipped_updates = 0
    nan_count = 0
    eval_wall_total = 0.0

    # Scale exploration std inversely with action_scale so bipeds (0.5) & quadrupeds (0.25)
    # experience comparable joint-angle exploration amplitude (0.075 - 0.12 rad)
    scale_factor = min(1.0, 0.25 / max(float(env.spec.action_scale), 0.1))
    exp_start = float(cfg.explore_std_start) * (0.65 + 0.35 * scale_factor)
    exp_end = float(cfg.explore_std_end)

    t_ev = time.perf_counter()
    eval_callback(
        actor, None, env_steps, time.perf_counter() - t0_wall, upd, {"wm_loss": 0.0}
    )
    eval_wall_total += time.perf_counter() - t_ev

    @torch.no_grad()
    def _collect(
        n_steps: int, explore_std: float, *, record_real_critic: bool = False
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        nonlocal obs, prev_was_reset, env_steps
        real_feats: list[torch.Tensor] = []
        real_rews: list[torch.Tensor] = []
        real_conts: list[torch.Tensor] = []
        for _ in range(n_steps):
            s_cur = env._phys_state.detach().clone()
            cmd_cur = env._vel_cmd.detach().clone()
            pa_cur = env._prev_action.detach().clone()
            actor.obs_norm.update(obs)
            if record_real_critic:
                sf_cur = wm.extract_state_features(s_cur)
                real_feats.append(torch.cat((sf_cur, obs), dim=-1))
            mean_a = actor(obs)
            act = (mean_a + explore_std * torch.randn_like(mean_a)).clamp(
                -action_bound, action_bound
            )
            next_obs, rew, term, trunc, info = env.step(act)
            done = term | trunc
            if record_real_critic:
                real_rews.append(rew)
                # Bootstrap through time-limit truncations (~term), only cut off on true falls!
                real_conts.append((~term).float())
            s_next = env._phys_state.detach().clone()
            valid_mask = (
                (~done)
                & torch.isfinite(s_cur).all(dim=-1)
                & torch.isfinite(s_next).all(dim=-1)
            )
            if bool(valid_mask.any()):
                wm.in_norm.update(
                    wm._extract_features(s_cur[valid_mask], act[valid_mask])
                )
                wm.out_norm.update(
                    wm.compute_target_delta(s_cur[valid_mask], s_next[valid_mask])
                )
            buf.add(s_cur, cmd_cur, pa_cur, act, s_next, done, prev_was_reset)
            prev_was_reset = done.clone()
            obs = next_obs
            env_steps += env.num_envs

        if not record_real_critic or not real_feats:
            return None, None
        sf_end = wm.extract_state_features(env._phys_state.detach())
        real_feats.append(torch.cat((sf_end, obs), dim=-1))
        feat_seq = torch.stack(real_feats, dim=0)  # (T+1, B, D)
        rew_seq = torch.stack(real_rews, dim=0)
        cont_seq = torch.stack(real_conts, dim=0)
        v_seq = target_critic(feat_seq.reshape(-1, critic_in_dim)).reshape(
            feat_seq.shape[:2]
        )
        y_seq = _td_lambda(rew_seq, cont_seq, v_seq, cfg.gamma, cfg.gae_lambda)
        rx = feat_seq[:-1].reshape(-1, critic_in_dim)
        ry = y_seq.reshape(-1)
        ok = torch.isfinite(rx).all(dim=-1) & torch.isfinite(ry)
        if not bool(ok.any()):
            return None, None
        return rx[ok], ry[ok]

    # Initial buffer fill
    _collect(max(cfg.warmup_collect_steps, cfg.wm_window + 2), exp_start)

    steps_per_iter = cfg.collect_steps_per_iter * env.num_envs
    est_iters = max(1, math.ceil(total_steps / steps_per_iter))
    warmup_iters = max(2, int(round(est_iters * float(cfg.wm_warmup_fraction))))

    wm_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        wm_opt, T_max=est_iters, eta_min=cfg.wm_lr * 0.05
    )
    actor_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        actor_opt, T_max=max(1, est_iters - warmup_iters), eta_min=cfg.actor_lr * 0.05
    )
    critic_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        critic_opt, T_max=max(1, est_iters - warmup_iters), eta_min=cfg.critic_lr * 0.05
    )

    it = 0
    while env_steps < total_steps:
        it += 1
        in_warmup = it <= warmup_iters
        frac = min(1.0, env_steps / max(1, total_steps))
        exp_std = exp_start + frac * (exp_end - exp_start)
        real_x, real_y = _collect(
            cfg.collect_steps_per_iter,
            exp_start if in_warmup else exp_std,
            record_real_critic=(cfg.fit_real_values and not in_warmup),
        )

        # 1. Train residual world model on W-step open-loop rollouts
        wm_loss_val = 0.0
        scale = torch.maximum(wm.out_norm.std(), error_floor).detach()
        for _ in range(cfg.wm_updates_per_iter):
            win = buf.sample_windows(cfg.wm_batch_size, cfg.wm_window)
            s_pred = win["s"][:, 0]
            loss_wm = torch.zeros((), device=device)
            valid_tot = torch.zeros((), device=device)
            for k in range(cfg.wm_window):
                ak = win["a"][:, k]
                s1_gt = win["s1"][:, k]
                mk = win["mask"][:, k]
                pred_d = wm.predict_delta(s_pred, ak)
                gt_d = wm.compute_target_delta(s_pred.detach(), s1_gt)
                err = (pred_d - gt_d) / scale
                step_l = (err.square().mean(dim=-1) * mk).sum()
                loss_wm = loss_wm + step_l
                valid_tot = valid_tot + mk.sum()
                s_next_pred = wm.integrate(s_pred, pred_d)
                # PR #1392 reset-boundary re-anchoring so masked rows never drift
                s_pred = torch.where(
                    mk.unsqueeze(-1) > 0.5, s_next_pred, win["s"][:, k]
                )
            loss_wm = loss_wm / valid_tot.clamp_min(1.0)
            if torch.isfinite(loss_wm):
                wm_opt.zero_grad(set_to_none=True)
                loss_wm.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), cfg.grad_clip)
                wm_opt.step()
                wm_loss_val = float(loss_wm.item())
            else:
                nan_count += 1
        wm_sched.step()

        # 2. Imagined APG + Alive-Masked Critic TD(lambda) (skipped during WM warmup)
        actor_loss_val = 0.0
        critic_loss_val = 0.0
        if not in_warmup:
            for _ in range(cfg.policy_updates_per_iter):
                s0, cmd0, pa0 = buf.sample_starts(
                    cfg.imagine_batch_size, reset_fraction=0.25
                )
                s = s0.detach()
                pa = pa0.detach()
                xpos, xmat = env._run_fk(s[:, : env.nq])

                rew_list: list[torch.Tensor] = []
                feat_list: list[torch.Tensor] = []
                done_list: list[torch.Tensor] = []

                with _freeze(wm, target_critic):
                    for _t in range(cfg.imagine_horizon):
                        obs_t = env._compute_obs(
                            s, xpos, xmat, pa, vel_cmd=cmd0, add_noise=False
                        )
                        sf_t = wm.extract_state_features(s)
                        feat_list.append(torch.cat((sf_t, obs_t), dim=-1).detach())
                        act_t = actor(obs_t)
                        s_next = wm.step(s, act_t)
                        xpos_n, xmat_n = env._run_fk(s_next[:, : env.nq])
                        rew_t, term_t, _ = env._compute_reward_and_done(
                            prev_state=s,
                            next_state=s_next,
                            prev_xpos=xpos,
                            prev_xmat=xmat,
                            xpos=xpos_n,
                            xmat=xmat_n,
                            action=act_t,
                            prev_action=pa,
                            con_out=None,
                            vel_cmd=cmd0,
                            update_gait_buffers=False,
                        )
                        rew_list.append(rew_t)
                        done_list.append(term_t.float().detach())

                        s = s_next
                        pa = act_t
                        xpos, xmat = xpos_n, xmat_n

                    obs_last = env._compute_obs(
                        s, xpos, xmat, pa, vel_cmd=cmd0, add_noise=False
                    )
                    sf_last = wm.extract_state_features(s)
                    feat_last = torch.cat((sf_last, obs_last), dim=-1)
                    feat_list.append(feat_last.detach())
                    v_boot = target_critic(feat_last)

                    rew_t_stack = torch.stack(rew_list, dim=0)  # (H, B_img)
                    done_t_stack = torch.stack(done_list, dim=0)  # (H, B_img)
                    alive_hard = torch.cumprod(1.0 - done_t_stack, dim=0)
                    before_hard = torch.cat(
                        (torch.ones_like(alive_hard[:1]), alive_hard[:-1]), dim=0
                    )
                    disc = (
                        cfg.gamma
                        ** torch.arange(
                            cfg.imagine_horizon, device=device, dtype=torch.float32
                        )
                    )[:, None]
                    # Exact PR #1392 objective: detached alive[-1] prevents inverted
                    # survival gradients when V(s) < 0 under biped termination penalties.
                    obj = (disc * before_hard * rew_t_stack).sum(0) + (
                        cfg.gamma**cfg.imagine_horizon
                    ) * alive_hard[-1] * v_boot
                    actor_loss = -obj.mean()

                if torch.isfinite(actor_loss):
                    actor_opt.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        actor.parameters(), cfg.grad_clip
                    )
                    if torch.isfinite(grad_norm):
                        torch.nn.utils.clip_grad_value_(
                            actor.parameters(), float(cfg.policy_grad_value_clip)
                        )
                        actor_opt.step()
                        actor_loss_val = float(actor_loss.item())
                    else:
                        skipped_updates += 1
                        nan_count += 1
                else:
                    skipped_updates += 1
                    nan_count += 1

                # Fit critic STRICTLY on alive pre-termination steps (PR #1392 fix)
                # + real-rollout TD(lambda) anchoring (PR #1397 fix)
                with torch.no_grad():
                    x_all = torch.stack(feat_list, dim=0)  # (H+1, B_img, D)
                    w_flat = before_hard.detach().reshape(-1)
                    x_flat = x_all[:-1].reshape(-1, critic_in_dim)
                    v_all = target_critic(x_all.reshape(-1, critic_in_dim)).reshape(
                        cfg.imagine_horizon + 1, -1
                    )
                    y_all = _td_lambda(
                        rew_t_stack.detach(),
                        1.0 - done_t_stack.detach(),
                        v_all,
                        cfg.gamma,
                        cfg.gae_lambda,
                    )
                    y_flat = y_all.reshape(-1)
                    valid = (
                        (w_flat > 0.0)
                        & torch.isfinite(x_flat).all(dim=-1)
                        & torch.isfinite(y_flat)
                    )
                    x_in = x_flat[valid]
                    y_in = y_flat[valid]
                    w_in = w_flat[valid]
                    if x_in.shape[0] >= 16:
                        critic.norm.update(x_in)
                        if (
                            real_x is not None
                            and real_y is not None
                            and real_x.shape[0] >= 16
                        ):
                            idx = torch.randint(
                                real_x.shape[0], (x_in.shape[0],), device=device
                            )
                            x_in = torch.cat((x_in, real_x[idx]), dim=0)
                            y_in = torch.cat((y_in, real_y[idx]), dim=0)
                            w_in = torch.cat((w_in, torch.ones_like(w_in)), dim=0)

                if x_in.shape[0] >= 16:
                    n_mb = min(int(cfg.critic_minibatches), x_in.shape[0] // 16)
                    n_mb = max(1, n_mb)
                    for _ in range(cfg.critic_epochs):
                        perm = torch.randperm(x_in.shape[0], device=device)
                        for mb in perm.tensor_split(n_mb):
                            v_pred = critic(x_in[mb])
                            c_err = (v_pred - y_in[mb]).square()
                            c_loss = (
                                0.5
                                * (c_err * w_in[mb]).sum()
                                / w_in[mb].sum().clamp_min(1e-6)
                            )
                            if torch.isfinite(c_loss):
                                critic_opt.zero_grad(set_to_none=True)
                                c_loss.backward()
                                torch.nn.utils.clip_grad_norm_(
                                    critic.parameters(), cfg.grad_clip
                                )
                                critic_opt.step()
                                critic_loss_val = float(c_loss.item())

                # Soft update target critic
                with torch.no_grad():
                    for p, tp in zip(critic.parameters(), target_critic.parameters()):
                        tp.lerp_(p, 0.2)
                    for b, tb in zip(critic.buffers(), target_critic.buffers()):
                        tb.copy_(b)

            actor_sched.step()
            critic_sched.step()

        upd += 1
        if env_steps >= next_eval or env_steps >= total_steps:
            torch.cuda.synchronize()
            t_ev = time.perf_counter()
            wall = t_ev - t0_wall
            eval_callback(
                actor,
                None,
                env_steps,
                wall,
                upd,
                {
                    "wm_loss": wm_loss_val,
                    "actor_loss": actor_loss_val,
                    "critic_loss": critic_loss_val,
                    "skipped_updates": skipped_updates,
                    "nan_count": nan_count,
                },
            )
            eval_wall_total += time.perf_counter() - t_ev
            next_eval += eval_interval_steps
            if should_stop_fn is not None and bool(should_stop_fn()):
                break

    return actor, {
        "skipped_updates": skipped_updates,
        "nan_count": nan_count,
        "eval_wall_sec": eval_wall_total,
    }
