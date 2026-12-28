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
"""Body-frame residual dynamics, actors and trajectory storage for SuperMimic."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from ..envs.rotations import (
    quat_conj,
    quat_exp,
    quat_log,
    quat_mul,
    quat_normalize,
    quat_wxyz_to_mat,
)

if TYPE_CHECKING:
    from ..envs.env import IsaacVelocityDiffEnv

__all__ = [
    "LocomotionActor",
    "LocomotionCritic",
    "LocomotionResidualWM",
    "LocoReplayBuffer",
]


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
        """Merge a batch into the running moments without gradients.

        Args:
            x: Samples with the feature dimension last.
        """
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
        """Compute the feature scale.

        Returns:
            Per-feature standard deviation with the configured floor.
        """
        return torch.sqrt(self.var + self.eps * self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize features with the stored moments.

        Args:
            x: Samples with the feature dimension last.

        Returns:
            Standardized samples.
        """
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
        """Evaluate the deterministic policy.

        Args:
            obs: Raw policy observations.

        Returns:
            Bounded actions before exploration noise.
        """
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
        """Adapt the deterministic actor to the evaluation interface.

        Args:
            td: Input mapping containing the observation batch.
            deterministic: Accepted for compatibility. This actor has no stochastic head.

        Returns:
            Mapping containing the action tensor.
        """
        del deterministic
        return {"action": self.forward(td["obs"])}


class LocomotionCritic(nn.Module):
    """Privileged ``(state_features, obs)`` Critic for SuperMimic."""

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
        """Estimate returns for real or imagined scenes.

        Args:
            x: Privileged features and command input.

        Returns:
            One value per input row.
        """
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
        """Build features invariant to horizontal position and heading.

        Args:
            s: Batch of concatenated positions and velocities.

        Returns:
            Height, gravity, local velocities, joint state and optional terrain scan.
        """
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
        """Express a transition in the coordinates used for model regression.

        Args:
            s0: States at the beginning of the step.
            s1: States at the end of the step.

        Returns:
            Body-frame pose and velocity changes followed by joint changes.
        """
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
        """Predict a single control interval.

        Args:
            s: Current states.
            a: Actions in policy units.

        Returns:
            Predicted increments in the units of the training targets.
        """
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
        """Apply local increments and limit the imagined state.

        Args:
            s0: Starting positions and velocities.
            delta: Body and joint increments in model output order.

        Returns:
            Next state in the simulator's joint order.
        """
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
        """Advance a batch of imagined scenes.

        Args:
            s0: Current states.
            a: Policy actions.

        Returns:
            Predicted next states.
        """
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
        """Store one batched transition and advance the ring.

        Args:
            s: Current states.
            cmd: Velocity commands.
            prev_a: Previous policy actions.
            a: Policy actions applied for this step.
            s1: Next states.
            done: Episode boundaries on this step.
            is_reset: Rows starting at a reset state.
        """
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
        """Sample contiguous windows in chronological order.

        Args:
            batch_size: Number of windows.
            window: Steps per window, at most the available history.

        Returns:
            States, actions, next states and a mask excluding the first reset and later steps.
        """
        if not 1 <= window <= self.size:
            raise ValueError(
                f"Window length {window} exceeds available history ({self.size}) or is nonpositive."
            )
        if self.size < self.T:
            t0 = torch.randint(
                0, self.size - window + 1, (batch_size,), device=self.device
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
        """Mix uniform and reset-biased starting states for imagination.

        Args:
            batch_size: Number of initial states.
            reset_fraction: Share sampled from resets when available.

        Returns:
            States, commands and previous actions in matching order.
        """
        if not self.size or not 0 <= reset_fraction <= 1:
            raise ValueError(
                "Sampling requires a populated buffer and a reset fraction in [0, 1]."
            )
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
