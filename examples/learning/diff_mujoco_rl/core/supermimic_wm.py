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

"""SuperMimic-style Learned Neural World Model + Analytic FK/Reward + APG.

Faithful implementation of the SuperMimic paradigm (``HybridRobotics/supermimic``,
``CumulusAlpha/Dex-Supermimic``, and ``EmbodiChain/wuji_inhand``) for S2
(``s2_dex_inhand_cube``: 16-DOF palm-up dexterous hand cube reorientation):

1. Fast ``torch.no_grad()`` real simulator data collection into a GPU ring
   replay buffer storing physical states, previous actions, actions, next
   physical states, and episode-boundary masks.
2. Differentiable ``ResidualDynamicsWM`` MLP (``[512, 512, 512]`` with
   LayerNorm + SiLU, online input & residual target normalization, exact
   differentiable SO(3) quaternion exponential-map integration, and multi-step
   rollout consistency loss).
3. Analytic, differentiable observations and rewards computed directly via
   ``env.fk.forward(...)``, ``env._compute_obs(...)``, and
   ``env._compute_reward_and_done(...)`` — never a learned reward head — paired
   with differentiable soft survival for cube drop boundaries.
4. Imagined-rollout APG with frozen world model & target critic value bootstrap,
   cosine learning-rate decay, and TD(lambda) critic fitting on detached
   imagined trajectories.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from embodichain.learning.rl.differentiable_trainer import (
    RunningObservationNormalizer,
)

from .fk import quat_wxyz_to_mat
from .runner import build_actor_critic, evaluate_policy

# ---------------------------------------------------------------------------
# Differentiable SO(3) quaternion utilities (WXYZ convention, matching MuJoCo)
# ---------------------------------------------------------------------------


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    """Differentiably normalize WXYZ quaternions ``(..., 4)``."""
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Conjugate / inverse of unit WXYZ quaternion ``(..., 4)``."""
    return torch.stack((q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]), dim=-1)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product of WXYZ quaternions ``(..., 4)``."""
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


def quat_exp(rotvec: torch.Tensor) -> torch.Tensor:
    """Differentiable exponential map ``so(3) -> S^3`` (WXYZ), finite at 0."""
    theta_sq = (rotvec * rotvec).sum(dim=-1, keepdim=True)
    small = theta_sq < 1e-6
    safe_theta_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    theta = torch.sqrt(safe_theta_sq)
    half = 0.5 * theta
    w = torch.where(small, 1.0 - theta_sq / 8.0, torch.cos(half))
    scale = torch.where(small, 0.5 - theta_sq / 48.0, torch.sin(half) / theta)
    return quat_normalize(torch.cat((w, scale * rotvec), dim=-1))


def quat_log(q: torch.Tensor) -> torch.Tensor:
    """Differentiable shortest-arc logarithm map ``S^3 -> so(3)`` (WXYZ)."""
    q = quat_normalize(q)
    # Canonicalize double cover (w >= 0) for shortest geodesic arc.
    q = torch.where(q[..., :1] < 0.0, -q, q)
    w = q[..., :1].clamp(0.0, 1.0)
    v = q[..., 1:]
    v_norm_sq = (v * v).sum(dim=-1, keepdim=True)
    small = v_norm_sq < 1e-8
    safe_v_norm = torch.sqrt(torch.where(small, torch.ones_like(v_norm_sq), v_norm_sq))
    scale = torch.where(
        small,
        2.0 / w.clamp_min(1e-6),
        2.0 * torch.atan2(safe_v_norm, w) / safe_v_norm,
    )
    return scale * v


# ---------------------------------------------------------------------------
# GPU Ring Replay Buffer (time-indexed for 1-step & multi-step WM chunks)
# ---------------------------------------------------------------------------


class GPURingReplayBuffer:
    """Time-indexed ``(T, E)`` GPU ring buffer for real simulator transitions.

    Tracks ``dones`` so world-model training never regresses across auto-reset
    teleportations and multi-step rollout chunks remain 100% physically valid.
    """

    def __init__(
        self,
        capacity: int,
        num_envs: int,
        state_dim: int,
        action_dim: int,
        device: torch.device,
    ) -> None:
        self.num_envs = int(num_envs)
        self.capacity_steps = max(4, int(capacity) // self.num_envs)
        self.capacity = self.capacity_steps * self.num_envs
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.device = device

        T, E = self.capacity_steps, self.num_envs
        self.states = torch.zeros((T, E, state_dim), dtype=torch.float32, device=device)
        self.prev_actions = torch.zeros(
            (T, E, action_dim), dtype=torch.float32, device=device
        )
        self.actions = torch.zeros(
            (T, E, action_dim), dtype=torch.float32, device=device
        )
        self.next_states = torch.zeros(
            (T, E, state_dim), dtype=torch.float32, device=device
        )
        self.dones = torch.ones((T, E), dtype=torch.bool, device=device)

        self.ptr = 0
        self.filled = 0
        self.total_added = 0

    @property
    def size(self) -> int:
        return self.filled * self.num_envs

    @torch.no_grad()
    def add(
        self,
        state: torch.Tensor,
        prev_action: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
        done: torch.Tensor,
    ) -> None:
        idx = self.ptr
        self.states[idx].copy_(state)
        self.prev_actions[idx].copy_(prev_action)
        self.actions[idx].copy_(action)
        self.next_states[idx].copy_(next_state)
        self.dones[idx].copy_(done.to(torch.bool))
        self.ptr = (idx + 1) % self.capacity_steps
        self.filled = min(self.filled + 1, self.capacity_steps)
        self.total_added += self.num_envs

    def _valid_time_indices(self, rollout_steps: int) -> torch.Tensor:
        """Return 1D tensor of time indices whose K-step window doesn't cross write ptr."""
        K = int(rollout_steps)
        if self.filled < K:
            raise RuntimeError(
                f"Buffer has only {self.filled} steps, need at least {K}."
            )
        if self.filled < self.capacity_steps:
            return torch.arange(0, self.filled - K + 1, device=self.device)
        T = self.capacity_steps
        all_t = torch.arange(T, device=self.device)
        dist_to_ptr = (self.ptr - 1 - all_t) % T
        return all_t[dist_to_ptr >= (K - 1)]

    @torch.no_grad()
    def sample_wm_chunks(
        self, batch_size: int, rollout_steps: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample valid physical ``K``-step chunks without episode resets.

        Returns:
            s0: ``(B, state_dim)`` initial physical state
            actions: ``(K, B, action_dim)`` sequence of real actions
            next_states: ``(K, B, state_dim)`` sequence of real next states
        """
        K = int(rollout_steps)
        T = self.capacity_steps
        valid_t = self._valid_time_indices(K)
        n_vt = int(valid_t.numel())

        oversample = max(batch_size * 2, batch_size + 256)
        t_sel: list[torch.Tensor] = []
        e_sel: list[torch.Tensor] = []
        collected = 0
        for _ in range(4):
            ti = valid_t[torch.randint(0, n_vt, (oversample,), device=self.device)]
            ei = torch.randint(0, self.num_envs, (oversample,), device=self.device)
            ok = torch.ones(oversample, dtype=torch.bool, device=self.device)
            for k in range(K):
                ok = ok & (~self.dones[(ti + k) % T, ei])
            if bool(ok.any()):
                t_sel.append(ti[ok])
                e_sel.append(ei[ok])
                collected += int(ok.sum().item())
                if collected >= batch_size:
                    break

        if collected < batch_size:
            valid_grid = torch.ones(
                (n_vt, self.num_envs), dtype=torch.bool, device=self.device
            )
            for k in range(K):
                valid_grid = valid_grid & (~self.dones[(valid_t + k) % T])
            pairs = torch.nonzero(valid_grid, as_tuple=False)
            if pairs.shape[0] == 0:
                raise RuntimeError(
                    "No valid non-terminal transitions in replay buffer."
                )
            pick = torch.randint(0, pairs.shape[0], (batch_size,), device=self.device)
            t_idx = valid_t[pairs[pick, 0]]
            e_idx = pairs[pick, 1]
        else:
            t_idx = torch.cat(t_sel, dim=0)[:batch_size]
            e_idx = torch.cat(e_sel, dim=0)[:batch_size]

        s0 = self.states[t_idx, e_idx]
        act_list = [self.actions[(t_idx + k) % T, e_idx] for k in range(K)]
        nxt_list = [self.next_states[(t_idx + k) % T, e_idx] for k in range(K)]
        return s0, torch.stack(act_list, dim=0), torch.stack(nxt_list, dim=0)

    @torch.no_grad()
    def sample_starts(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample valid non-terminal ``(state_t, prev_action_t)`` start states."""
        T = self.capacity_steps
        valid_t = self._valid_time_indices(1)
        n_vt = int(valid_t.numel())
        oversample = max(batch_size * 2, batch_size + 128)
        ti = valid_t[torch.randint(0, n_vt, (oversample,), device=self.device)]
        ei = torch.randint(0, self.num_envs, (oversample,), device=self.device)
        ok = ~self.dones[ti % T, ei]
        if int(ok.sum().item()) >= batch_size:
            t_idx = ti[ok][:batch_size]
            e_idx = ei[ok][:batch_size]
        else:
            t_idx = ti[:batch_size]
            e_idx = ei[:batch_size]
        return self.states[t_idx, e_idx], self.prev_actions[t_idx, e_idx]


# ---------------------------------------------------------------------------
# Differentiable Neural Residual World Model
# ---------------------------------------------------------------------------


class ResidualDynamicsWM(nn.Module):
    """Differentiable residual physics world model for ``DexInHandCubeEnv``.

    Input (63-dim, normalized):
        ``[q_hand_rel(16), v_hand(16), cube_pos_rel(3), cube_rot6d(6),
           cube_vlin(3), cube_vang_world(3), action(16)]``

    Output (44-dim residual, denormalized):
        ``[dq_hand(16), dv_hand(16), d_cube_pos(3), d_cube_rotvec(3),
           d_cube_vlin(3), d_cube_vang_world(3)]``

    Differentiably integrates ``q_next`` (using exact ``quat_mul(q_cube,
    quat_exp(d_rotvec))`` + renormalization) and ``v_next`` (converting
    world angular velocity back into MuJoCo's freejoint local body frame),
    reconstructing the full ``(B, nq + nv)`` physical state tensor.
    """

    def __init__(
        self,
        env: Any,
        *,
        hidden: tuple[int, ...] = (512, 512, 512),
        activation: type[nn.Module] = nn.SiLU,
        input_clamp: float = 10.0,
    ) -> None:
        super().__init__()
        self.nq = int(env.nq)
        self.nv = int(env.nv)
        self.action_dim = int(env.action_dim)
        self.cube_qadr = int(env._cube_qadr)
        self.cube_dadr = int(env._cube_dadr)
        self.input_clamp = float(input_clamp)

        hand_q_list = env._hand_qadr.tolist()
        hand_d_list = env._hand_dadr.tolist()
        self.hand_dim = len(hand_q_list)
        # Fast contiguous pure-functional torch.cat layout (enables full torch.compile
        # without index_copy mutations in AOTAutograd).
        self._contiguous_layout = (
            hand_q_list == list(range(self.hand_dim))
            and self.cube_qadr == self.hand_dim
            and self.nq == self.hand_dim + 7
            and hand_d_list == list(range(self.hand_dim))
            and self.cube_dadr == self.hand_dim
            and self.nv == self.hand_dim + 6
        )

        self.register_buffer("hand_qadr", env._hand_qadr.clone().to(torch.long))
        self.register_buffer("hand_dadr", env._hand_dadr.clone().to(torch.long))
        self.register_buffer(
            "cube_q_idx",
            torch.arange(
                self.cube_qadr,
                self.cube_qadr + 7,
                dtype=torch.long,
                device=env.device,
            ),
        )
        self.register_buffer(
            "cube_d_idx",
            torch.arange(
                self.cube_dadr,
                self.cube_dadr + 6,
                dtype=torch.long,
                device=env.device,
            ),
        )
        self.register_buffer("q_hold", env._q_hold.clone().to(torch.float32))
        self.register_buffer("palm_target", env._palm_target.clone().to(torch.float32))

        # Input: q_hand(16) + v_hand(16) + cube_pos(3) + rot6d(6) + vlin(3) + vang(3) + act(16) = 63
        self.in_dim = 2 * self.hand_dim + 3 + 6 + 3 + 3 + self.action_dim
        # Residual: dq_hand(16) + dv_hand(16) + d_pos(3) + d_rotvec(3) + d_vlin(3) + d_vang(3) = 44
        self.out_dim = 2 * self.hand_dim + 12

        # Observation-consistent metric scale (0.1 on angular velocities, matching S2 obs)
        # so 1-step physical MSE is well-conditioned across rad/m/rad-per-s channels.
        metric_scale = torch.ones(self.out_dim, dtype=torch.float32, device=env.device)
        metric_scale[self.hand_dim : 2 * self.hand_dim] = 0.1
        metric_scale[2 * self.hand_dim + 9 : 2 * self.hand_dim + 12] = 0.1
        self.register_buffer("metric_scale", metric_scale)

        layers: list[nn.Module] = []
        d = self.in_dim
        for h in hidden:
            lin = nn.Linear(d, h)
            nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            layers.append(nn.LayerNorm(h))
            layers.append(activation())
            d = h
        head = nn.Linear(d, self.out_dim)
        nn.init.orthogonal_(head.weight, gain=0.01)
        nn.init.zeros_(head.bias)
        layers.append(head)
        self.net = nn.Sequential(*layers)

        # Running Welford statistics for input features and residual targets.
        self.register_buffer("x_mean", torch.zeros(self.in_dim, dtype=torch.float32))
        self.register_buffer("x_var", torch.ones(self.in_dim, dtype=torch.float32))
        self.register_buffer("x_count", torch.tensor(1e-4, dtype=torch.float64))

        self.register_buffer("y_mean", torch.zeros(self.out_dim, dtype=torch.float32))
        self.register_buffer("y_var", torch.ones(self.out_dim, dtype=torch.float32))
        self.register_buffer("y_count", torch.tensor(1e-4, dtype=torch.float64))

    def _x_std(self) -> torch.Tensor:
        return torch.sqrt(self.x_var).clamp_min(1e-3)

    def _y_std(self) -> torch.Tensor:
        return torch.sqrt(self.y_var).clamp_min(1e-4)

    def _slice_hand_q(self, phys_state: torch.Tensor) -> torch.Tensor:
        if self._contiguous_layout:
            return phys_state[:, : self.hand_dim]
        return phys_state[:, self.hand_qadr]

    def _slice_hand_v(self, phys_state: torch.Tensor) -> torch.Tensor:
        if self._contiguous_layout:
            return phys_state[:, self.nq : self.nq + self.hand_dim]
        return phys_state[:, self.nq + self.hand_dadr]

    def state_action_to_features(
        self, phys_state: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        """Differentiable feature vector ``(B, 63)`` from ``(phys_state, action)``."""
        B = phys_state.shape[0]
        cq, cd, nq = self.cube_qadr, self.cube_dadr, self.nq
        q_hand = self._slice_hand_q(phys_state) - self.q_hold.unsqueeze(0)
        v_hand = self._slice_hand_v(phys_state)

        cube_pos = phys_state[:, cq : cq + 3] - self.palm_target.unsqueeze(0)
        cube_quat = quat_normalize(phys_state[:, cq + 3 : cq + 7])
        cube_mat = quat_wxyz_to_mat(cube_quat)
        cube_rot6d = cube_mat[:, :, :2].reshape(B, 6)

        cube_vlin = phys_state[:, nq + cd : nq + cd + 3]
        cube_vang_local = phys_state[:, nq + cd + 3 : nq + cd + 6]
        cube_vang_world = torch.einsum("bij,bj->bi", cube_mat, cube_vang_local)

        return torch.cat(
            (
                q_hand,
                v_hand,
                cube_pos,
                cube_rot6d,
                cube_vlin,
                cube_vang_world,
                action,
            ),
            dim=-1,
        )

    def compute_residual(
        self, state_a: torch.Tensor, state_b: torch.Tensor
    ) -> torch.Tensor:
        """Compute exact tangent-space residual ``state_b (-) state_a`` ``(B, 44)``.

        Differentiable with respect to both arguments and double-cover invariant
        on SO(3) via ``quat_log(quat_conj(q_a) * q_b)``.
        """
        cq, cd, nq = self.cube_qadr, self.cube_dadr, self.nq
        dq_hand = self._slice_hand_q(state_b) - self._slice_hand_q(state_a)
        dv_hand = self._slice_hand_v(state_b) - self._slice_hand_v(state_a)

        d_cube_pos = state_b[:, cq : cq + 3] - state_a[:, cq : cq + 3]
        q_a = quat_normalize(state_a[:, cq + 3 : cq + 7])
        q_b = quat_normalize(state_b[:, cq + 3 : cq + 7])
        d_cube_rotvec = quat_log(quat_mul(quat_conj(q_a), q_b))

        d_cube_vlin = (
            state_b[:, nq + cd : nq + cd + 3] - state_a[:, nq + cd : nq + cd + 3]
        )
        r_a = quat_wxyz_to_mat(q_a)
        r_b = quat_wxyz_to_mat(q_b)
        w_a = torch.einsum("bij,bj->bi", r_a, state_a[:, nq + cd + 3 : nq + cd + 6])
        w_b = torch.einsum("bij,bj->bi", r_b, state_b[:, nq + cd + 3 : nq + cd + 6])
        d_cube_vang = w_b - w_a

        return torch.cat(
            (dq_hand, dv_hand, d_cube_pos, d_cube_rotvec, d_cube_vlin, d_cube_vang),
            dim=-1,
        )

    @staticmethod
    def _welford_merge(
        mean: torch.Tensor,
        var: torch.Tensor,
        count: torch.Tensor,
        batch: torch.Tensor,
    ) -> None:
        n = batch.shape[0]
        if n == 0:
            return
        b_mean = batch.mean(dim=0)
        b_var = batch.var(dim=0, unbiased=False)
        old_c = float(count.item())
        tot_c = old_c + float(n)
        delta = b_mean - mean
        mean.add_(delta * (float(n) / tot_c))
        m2 = (
            var * old_c + b_var * float(n) + delta.square() * (old_c * float(n) / tot_c)
        )
        var.copy_(m2 / tot_c)
        count.fill_(tot_c)

    @torch.no_grad()
    def update_stats(
        self,
        state_t: torch.Tensor,
        action_t: torch.Tensor,
        state_next: torch.Tensor,
    ) -> None:
        """Update running input and residual normalization stats from real data."""
        if state_t.shape[0] == 0:
            return
        x = self.state_action_to_features(state_t, action_t)
        y = self.compute_residual(state_t, state_next)
        if not (bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all())):
            return
        self._welford_merge(self.x_mean, self.x_var, self.x_count, x)
        self._welford_merge(self.y_mean, self.y_var, self.y_count, y)

    def predict_normalized_residual(
        self, phys_state: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        x = self.state_action_to_features(phys_state, action)
        x_norm = ((x - self.x_mean) / self._x_std()).clamp(
            -self.input_clamp, self.input_clamp
        )
        return self.net(x_norm)

    def integrate_residual(
        self, state_t: torch.Tensor, delta: torch.Tensor
    ) -> torch.Tensor:
        """Differentiably integrate tangent residual ``delta`` onto ``state_t``."""
        B = state_t.shape[0]
        h = self.hand_dim
        cq, cd, nq = self.cube_qadr, self.cube_dadr, self.nq

        dq_hand = delta[:, :h]
        dv_hand = delta[:, h : 2 * h]
        d_cube_pos = delta[:, 2 * h : 2 * h + 3]
        d_cube_rotvec = delta[:, 2 * h + 3 : 2 * h + 6]
        d_cube_vlin = delta[:, 2 * h + 6 : 2 * h + 9]
        d_cube_vang = delta[:, 2 * h + 9 : 2 * h + 12]

        q_hand_next = self._slice_hand_q(state_t) + dq_hand
        v_hand_next = (self._slice_hand_v(state_t) + dv_hand).clamp(-60.0, 60.0)

        cube_pos_next = (state_t[:, cq : cq + 3] + d_cube_pos).clamp(-1.0, 1.0)
        q_t = quat_normalize(state_t[:, cq + 3 : cq + 7])
        cube_quat_next = quat_normalize(quat_mul(q_t, quat_exp(d_cube_rotvec)))

        cube_vlin_next = (state_t[:, nq + cd : nq + cd + 3] + d_cube_vlin).clamp(
            -10.0, 10.0
        )
        r_t = quat_wxyz_to_mat(q_t)
        w_t = torch.einsum("bij,bj->bi", r_t, state_t[:, nq + cd + 3 : nq + cd + 6])
        w_next = (w_t + d_cube_vang).clamp(-60.0, 60.0)
        r_next = quat_wxyz_to_mat(cube_quat_next)
        cube_vang_local_next = torch.einsum("bji,bj->bi", r_next, w_next)

        if self._contiguous_layout:
            return torch.cat(
                (
                    q_hand_next,
                    cube_pos_next,
                    cube_quat_next,
                    v_hand_next,
                    cube_vlin_next,
                    cube_vang_local_next,
                ),
                dim=-1,
            )

        q_next = state_t.new_zeros((B, self.nq))
        q_next = q_next.index_copy(1, self.hand_qadr, q_hand_next)
        q_next = q_next.index_copy(
            1, self.cube_q_idx, torch.cat((cube_pos_next, cube_quat_next), dim=-1)
        )
        v_next = state_t.new_zeros((B, self.nv))
        v_next = v_next.index_copy(1, self.hand_dadr, v_hand_next)
        v_next = v_next.index_copy(
            1,
            self.cube_d_idx,
            torch.cat((cube_vlin_next, cube_vang_local_next), dim=-1),
        )
        return torch.cat((q_next, v_next), dim=-1)

    def step(self, state_t: torch.Tensor, action_t: torch.Tensor) -> torch.Tensor:
        """Differentiable 1-step neural world-model transition."""
        z_delta = self.predict_normalized_residual(state_t, action_t)
        delta = z_delta * self._y_std() + self.y_mean
        return self.integrate_residual(state_t, delta)

    def compute_rollout_loss(
        self,
        s0: torch.Tensor,
        actions: torch.Tensor,
        target_next_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute multi-step normalized rollout loss + 1-step physical/norm MSE.

        Returns pure GPU scalar tensors (zero ``.item()`` graph breaks for
        ``torch.compile``):
            ``(total_norm_loss, one_step_scaled_phys_mse, one_step_norm_mse)``
        """
        K = actions.shape[0]
        y_std = self._y_std()
        state = s0
        total_loss = torch.zeros((), dtype=torch.float32, device=s0.device)
        one_step_phys_mse = torch.zeros((), dtype=torch.float32, device=s0.device)
        one_step_norm_mse = torch.zeros((), dtype=torch.float32, device=s0.device)

        for k in range(K):
            pred_next = self.step(state, actions[k])
            err = self.compute_residual(target_next_states[k], pred_next)
            norm_err = err / y_std
            step_norm_mse = norm_err.square().mean()
            total_loss = total_loss + step_norm_mse
            if k == 0:
                one_step_phys_mse = (err.detach() * self.metric_scale).square().mean()
                one_step_norm_mse = step_norm_mse.detach()
            state = pred_next

        total_loss = total_loss / float(K)
        return total_loss, one_step_phys_mse, one_step_norm_mse


# ---------------------------------------------------------------------------
# SuperMimic-WM Trainer & Benchmark Runner
# ---------------------------------------------------------------------------


@dataclass
class SuperMimicConfig:
    task_name: str = "s2_dex_inhand_cube"
    algo: str = "supermimic_wm"
    num_envs: int = 256
    eval_envs: int = 64
    total_steps: int = 300_000
    eval_interval_steps: int = 25_000
    warmup_steps: int = 16_384
    collect_steps_per_iter: int = 5
    replay_capacity: int = 200_000

    # World model
    wm_hidden: tuple[int, ...] = (512, 512, 512)
    wm_lr: float = 1e-3
    wm_weight_decay: float = 1e-4
    wm_grad_clip: float = 1.0
    wm_batch_size: int = 2048
    wm_updates_per_iter: int = 10
    wm_warmup_updates: int = 200
    wm_rollout_steps: int = 2

    # Policy / APG / Critic
    policy_hidden: tuple[int, ...] = (256, 128)
    pi_batch: int = 512
    horizon: int = 16
    gamma: float = 0.99
    gae_lambda: float = 0.95
    actor_lr: float = 1e-3
    actor_min_lr: float = 1e-4
    critic_lr: float = 3e-3
    critic_epochs: int = 8
    critic_minibatches: int = 4
    critic_warmup_iters: int = 10
    critic_tau: float = 0.2
    max_grad_norm: float = 1.0
    action_adjoint_max_norm: float = 10.0
    imagination_deterministic: bool = True
    use_compile: bool = True

    # Exploration during real collection
    collect_noise_start: float = 0.25
    collect_noise_end: float = 0.08

    seed: int = 0
    precision_mode: str = "fp32"
    out_dir: str = "" "outputs/diff_mujoco_rl/s2_supermimic_wm"


def _compute_env_obs_batch(
    env: Any,
    phys_state: torch.Tensor,
    xpos: torch.Tensor,
    xmat: torch.Tensor,
    prev_action: torch.Tensor,
    dummy_con: torch.Tensor,
) -> torch.Tensor:
    """Call ``env._compute_obs`` differentiably for any batch size ``B``."""
    saved = env._obs_action_override
    env._obs_action_override = prev_action
    try:
        return env._compute_obs(phys_state, xpos, xmat, dummy_con)
    finally:
        env._obs_action_override = saved


def _clip_grad_norm_per_sample(grad: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Per-sample gradient norm clipping hook for action adjoints."""
    norms = grad.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = torch.clamp(max_norm / norms, max=1.0)
    return grad * scale


def _soft_survival_s2(xpos: torch.Tensor, cube_bid: int) -> torch.Tensor:
    """Differentiable soft survival matching S2 cube drop termination boundaries."""
    cube_pos = xpos[:, cube_bid]
    cube_z = cube_pos[:, 2]
    cube_r_xy = torch.sqrt((cube_pos[:, :2] * cube_pos[:, :2]).sum(dim=-1) + 1e-8)
    alive_z = torch.sigmoid((cube_z - 0.015) / 0.004)
    alive_xy = torch.sigmoid((0.065 - cube_r_xy) / 0.006)
    return alive_z * alive_xy


class SuperMimicLearner:
    """Faithful SuperMimic learner (Neural WM + Analytic FK/Reward + APG + Critic)."""

    def __init__(
        self,
        env: Any,
        cfg: SuperMimicConfig,
        device: torch.device,
    ) -> None:
        self.env = env
        self.cfg = cfg
        self.device = device

        # Exact same policy architecture as SHAC/AHAC in core/runner.py.
        self.policy = build_actor_critic(
            env.obs_dim,
            env.action_dim,
            device,
            hidden=cfg.policy_hidden,
            initial_std=0.3,
            actor_obs_norm=False,
            critic_obs_norm=False,
        )
        self.target_critic = copy.deepcopy(self.policy.critic).to(device)
        self.target_critic.requires_grad_(False)

        self.obs_norm = RunningObservationNormalizer(env.obs_dim, device)
        self.wm = ResidualDynamicsWM(env, hidden=cfg.wm_hidden).to(device)
        self.buffer = GPURingReplayBuffer(
            capacity=cfg.replay_capacity,
            num_envs=env.num_envs,
            state_dim=env.nq + env.nv,
            action_dim=env.action_dim,
            device=device,
        )

        self.wm_opt = torch.optim.AdamW(
            self.wm.parameters(),
            lr=cfg.wm_lr,
            weight_decay=cfg.wm_weight_decay,
        )
        if cfg.imagination_deterministic:
            self.actor_params = list(self.policy.actor.parameters())
        else:
            self.actor_params = list(self.policy.actor.parameters()) + [
                self.policy.log_std
            ]
        self.actor_opt = torch.optim.Adam(self.actor_params, lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(
            self.policy.critic.parameters(), lr=cfg.critic_lr
        )

        est_iters = max(
            1,
            math.ceil(
                max(1, cfg.total_steps - cfg.warmup_steps)
                / (cfg.collect_steps_per_iter * env.num_envs)
            ),
        )
        self.actor_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.actor_opt, T_max=est_iters, eta_min=cfg.actor_min_lr
        )

        # Multi-scale per-env exploration multipliers centered at 1.0.
        self._env_noise_scale = torch.linspace(
            0.6, 1.4, env.num_envs, dtype=torch.float32, device=device
        ).unsqueeze(-1)

        self._obs: torch.Tensor | None = None
        self.env_steps = 0
        self.updates = 0
        self.last_wm_phys_mse = 0.0
        self.last_wm_norm_mse = 0.0
        self._dummy_con = torch.zeros((1, 1, 17), dtype=torch.float32, device=device)
        self._dummy_step = torch.zeros(1, dtype=torch.int64, device=device)

        # Build single-FK-per-step imagination step and WM rollout loss functions,
        # optionally accelerated with torch.compile (matching SuperMimic).
        self._wm_loss_fn = self._make_wm_loss_fn(cfg.use_compile)
        self._imag_step_fn = self._make_imag_step_fn(cfg.use_compile)

    def _make_wm_loss_fn(self, use_compile: bool):
        wm = self.wm

        def _fn(
            s0: torch.Tensor, acts: torch.Tensor, nxts: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return wm.compute_rollout_loss(s0, acts, nxts)

        return torch.compile(_fn) if use_compile else _fn

    def _make_imag_step_fn(self, use_compile: bool):
        env = self.env
        wm = self.wm
        actor = self.policy.actor
        log_std = self.policy.log_std
        det = self.cfg.imagination_deterministic
        dummy_con = self._dummy_con
        dummy_step = self._dummy_step
        cube_bid = int(env._cube_bid)
        nq = int(env.nq)

        def _step(
            state: torch.Tensor,
            prev_act: torch.Tensor,
            norm_obs: torch.Tensor,
            obs_mean: torch.Tensor,
            obs_std: torch.Tensor,
        ) -> tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]:
            mean = actor(norm_obs)
            if det:
                action = mean
            else:
                std = log_std.exp().clamp(0.05, 1.5)
                action = (mean + std * torch.randn_like(mean)).clamp(-1.0, 1.0)

            next_state = wm.step(state, action)
            xpos_next, xmat_next = env.fk.forward(next_state[:, :nq])
            reward, _, _, _ = env._compute_reward_and_done(
                prev_state=state,
                next_state=next_state,
                xpos=xpos_next,
                xmat=xmat_next,
                action=action,
                prev_action=prev_act,
                con_out=dummy_con,
                step_count=dummy_step,
            )
            soft_alive = _soft_survival_s2(xpos_next, cube_bid)
            obs_next = _compute_env_obs_batch(
                env, next_state, xpos_next, xmat_next, action, dummy_con
            )
            norm_obs_next = (obs_next - obs_mean) / obs_std
            return next_state, action, norm_obs_next, reward, soft_alive

        return torch.compile(_step) if use_compile else _step

    def warmup_compile(self) -> None:
        """Warm up torch.compile kernels once before wall-clock timer starts."""
        if not self.cfg.use_compile:
            return
        B_wm = self.cfg.wm_batch_size
        K = self.cfg.wm_rollout_steps
        B_pi = self.cfg.pi_batch
        s_wm = self.env._sample_initial_state(B_wm).detach()
        a_wm = torch.zeros((K, B_wm, self.env.action_dim), device=self.device)
        n_wm = s_wm.unsqueeze(0).expand(K, -1, -1).clone()
        loss, _, _ = self._wm_loss_fn(s_wm, a_wm, n_wm)
        self.wm_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.wm_opt.zero_grad(set_to_none=True)

        # Warm up compiled imagination step with consistent requires_grad=True.
        self.wm.eval()
        self.wm.requires_grad_(False)
        try:
            s_pi = self.env._sample_initial_state(B_pi).detach().requires_grad_(True)
            pa_pi = torch.zeros(
                (B_pi, self.env.action_dim), device=self.device, requires_grad=True
            )
            no_pi = torch.zeros(
                (B_pi, self.env.obs_dim), device=self.device, requires_grad=True
            )
            om = self.obs_norm.mean
            os_ = self.obs_norm.var.sqrt() + 1.0e-8
            ns, act, no2, rew, sa = self._imag_step_fn(s_pi, pa_pi, no_pi, om, os_)
            self.actor_opt.zero_grad(set_to_none=True)
            (rew.sum() + sa.sum() * 0.0 + ns.sum() * 0.0 + no2.sum() * 0.0).backward()
            self.actor_opt.zero_grad(set_to_none=True)
        finally:
            self.wm.requires_grad_(True)
        torch.cuda.synchronize()

    @torch.no_grad()
    def reset_env(self, seed: int) -> None:
        self._obs, _ = self.env.reset(seed=seed)

    @torch.no_grad()
    def collect(self, num_steps: int) -> int:
        """Collect ``num_steps`` vectorized real transitions under ``no_grad``."""
        if self._obs is None:
            self.reset_env(self.cfg.seed)
        assert self._obs is not None

        self.policy.eval()
        frac = min(1.0, float(self.env_steps) / max(1.0, float(self.cfg.total_steps)))
        base_noise = (
            self.cfg.collect_noise_start * (1.0 - frac)
            + self.cfg.collect_noise_end * frac
        )
        noise_scale = base_noise * self._env_noise_scale

        added = 0
        for _ in range(int(num_steps)):
            self.obs_norm.update(self._obs)
            norm_obs = self.obs_norm.normalize(self._obs)
            mean_act = self.policy.actor(norm_obs)
            action = (mean_act + noise_scale * torch.randn_like(mean_act)).clamp(
                -1.0, 1.0
            )

            state_t = self.env._phys_state.detach().clone()
            prev_act_t = self.env._prev_action.detach().clone()

            next_obs, _, terminated, truncated, _ = self.env.step(action)
            done = (terminated | truncated).to(torch.bool)
            next_state_t = self.env._phys_state.detach().clone()

            self.buffer.add(state_t, prev_act_t, action, next_state_t, done)
            valid = ~done
            if bool(valid.any()):
                self.wm.update_stats(state_t[valid], action[valid], next_state_t[valid])

            self._obs = next_obs
            added += self.env.num_envs
            self.env_steps += self.env.num_envs

        self.policy.train()
        return added

    def update_wm(self, num_batches: int) -> dict[str, float]:
        """Train ``ResidualDynamicsWM`` on real multi-step transitions."""
        self.wm.train()
        phys_sum = 0.0
        norm_sum = 0.0
        rollout_k = min(self.cfg.wm_rollout_steps, max(1, self.buffer.filled - 1))
        for _ in range(int(num_batches)):
            s0, acts, nxts = self.buffer.sample_wm_chunks(
                self.cfg.wm_batch_size, rollout_steps=rollout_k
            )
            loss, phys_mse_t, norm_mse_t = self._wm_loss_fn(s0, acts, nxts)
            if not bool(torch.isfinite(loss)):
                continue
            self.wm_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.wm.parameters(), self.cfg.wm_grad_clip)
            self.wm_opt.step()
            phys_sum += float(phys_mse_t.item())
            norm_sum += float(norm_mse_t.item())

        denom = max(1, int(num_batches))
        self.last_wm_phys_mse = phys_sum / denom
        self.last_wm_norm_mse = norm_sum / denom
        return {
            "wm_loss": self.last_wm_phys_mse,
            "wm_norm_loss": self.last_wm_norm_mse,
        }

    def _fit_critic(
        self,
        norm_obs_seq: torch.Tensor,
        rewards_seq: torch.Tensor,
        soft_dones_seq: torch.Tensor,
        *,
        hard_sync_target: bool = False,
    ) -> float:
        """Fit critic via TD(lambda) on detached imagined trajectories."""
        H, B = rewards_seq.shape
        gamma = float(self.cfg.gamma)
        lam = float(self.cfg.gae_lambda)

        with torch.no_grad():
            flat_all = norm_obs_seq.reshape((H + 1) * B, -1)
            values = self.target_critic(flat_all).reshape(H + 1, B)
            target = values[-1]
            targets_rev: list[torch.Tensor] = []
            for t in reversed(range(H)):
                cont = 1.0 - soft_dones_seq[t]
                target = rewards_seq[t] + gamma * cont * (
                    (1.0 - lam) * values[t + 1] + lam * target
                )
                targets_rev.append(target)
            targets = torch.stack(targets_rev[::-1], dim=0)

        flat_x = norm_obs_seq[:-1].reshape(H * B, -1)
        flat_y = targets.reshape(H * B)
        n = flat_x.shape[0]
        mbs = max(1, int(self.cfg.critic_minibatches))
        mb_size = max(1, n // mbs)

        loss_val = 0.0
        for _ in range(int(self.cfg.critic_epochs)):
            perm = torch.randperm(n, device=self.device)
            for i in range(mbs):
                idx = perm[i * mb_size : (i + 1) * mb_size]
                pred = self.policy.critic(flat_x[idx]).squeeze(-1)
                loss = (pred - flat_y[idx]).square().mean()
                if not bool(torch.isfinite(loss)):
                    continue
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.policy.critic.parameters(), self.cfg.max_grad_norm
                )
                self.critic_opt.step()
                loss_val = float(loss.detach().item())

        with torch.no_grad():
            if hard_sync_target:
                self.target_critic.load_state_dict(self.policy.critic.state_dict())
            else:
                tau = float(self.cfg.critic_tau)
                for p_t, p in zip(
                    self.target_critic.parameters(),
                    self.policy.critic.parameters(),
                    strict=True,
                ):
                    p_t.lerp_(p, tau)
        return loss_val

    def policy_update(
        self, *, update_actor: bool = True, hard_sync_target: bool = False
    ) -> dict[str, float]:
        """Run imagined rollout APG update + TD(lambda) critic update."""
        B = int(self.cfg.pi_batch)
        H = int(self.cfg.horizon)
        gamma = float(self.cfg.gamma)

        state0, prev_act0 = self.buffer.sample_starts(B)
        obs_mean = self.obs_norm.mean
        obs_std = self.obs_norm.var.sqrt() + 1.0e-8

        self.wm.eval()
        self.wm.requires_grad_(False)
        self.policy.critic.requires_grad_(False)

        actor_grad_norm = 0.0
        skipped = 0.0
        mean_survival = 1.0
        imag_return = 0.0

        norm_obs_list: list[torch.Tensor] = []
        rewards_list: list[torch.Tensor] = []
        soft_dones_list: list[torch.Tensor] = []

        try:
            with torch.no_grad():
                xpos0, xmat0 = self.env.fk.forward(state0[:, : self.env.nq])
                obs0 = _compute_env_obs_batch(
                    self.env, state0, xpos0, xmat0, prev_act0, self._dummy_con
                )
                norm_obs0 = (obs0 - obs_mean) / obs_std
            norm_obs_list.append(norm_obs0.detach())

            grad_ctx = torch.enable_grad() if update_actor else torch.no_grad()
            with grad_ctx:
                if update_actor:
                    # Keep requires_grad=True from step 0 so torch.compile uses a
                    # single graph across all 16 horizon steps (zero recompilation).
                    state = state0.detach().requires_grad_(True)
                    prev_act = prev_act0.detach().requires_grad_(True)
                    norm_obs = norm_obs0.detach().requires_grad_(True)
                else:
                    state = state0.detach()
                    prev_act = prev_act0.detach()
                    norm_obs = norm_obs0.detach()

                survival = torch.ones(B, dtype=torch.float32, device=self.device)
                actor_obj = torch.zeros(B, dtype=torch.float32, device=self.device)
                discount = 1.0

                for _ in range(H):
                    if update_actor:
                        next_state, action, norm_obs_next, reward, soft_alive = (
                            self._imag_step_fn(
                                state, prev_act, norm_obs, obs_mean, obs_std
                            )
                        )
                    else:
                        mean = self.policy.actor(norm_obs)
                        action = mean
                        next_state = self.wm.step(state, action)
                        xpos_n, xmat_n = self.env.fk.forward(
                            next_state[:, : self.env.nq]
                        )
                        reward, _, _, _ = self.env._compute_reward_and_done(
                            prev_state=state,
                            next_state=next_state,
                            xpos=xpos_n,
                            xmat=xmat_n,
                            action=action,
                            prev_action=prev_act,
                            con_out=self._dummy_con,
                            step_count=self._dummy_step,
                        )
                        soft_alive = _soft_survival_s2(xpos_n, self.env._cube_bid)
                        obs_n = _compute_env_obs_batch(
                            self.env,
                            next_state,
                            xpos_n,
                            xmat_n,
                            action,
                            self._dummy_con,
                        )
                        norm_obs_next = (obs_n - obs_mean) / obs_std

                    if (
                        update_actor
                        and action.requires_grad
                        and self.cfg.action_adjoint_max_norm > 0.0
                    ):
                        max_n = float(self.cfg.action_adjoint_max_norm)
                        action.register_hook(
                            lambda g, mn=max_n: _clip_grad_norm_per_sample(g, mn)
                        )

                    actor_obj = actor_obj + discount * (survival * reward)
                    survival = survival * soft_alive
                    discount *= gamma

                    rewards_list.append(reward.detach())
                    soft_dones_list.append((1.0 - soft_alive).detach())

                    state = next_state
                    prev_act = action
                    norm_obs = norm_obs_next
                    norm_obs_list.append(norm_obs.detach())

                v_terminal = self.target_critic(norm_obs).squeeze(-1)
                actor_obj = actor_obj + discount * (survival * v_terminal)

                mean_survival = float(survival.detach().mean().item())
                imag_return = float(actor_obj.detach().mean().item())

                if update_actor:
                    actor_loss = -actor_obj.mean()
                    self.actor_opt.zero_grad(set_to_none=True)
                    if bool(torch.isfinite(actor_loss)):
                        actor_loss.backward()
                        grads_ok = all(
                            (p.grad is None) or bool(torch.isfinite(p.grad).all())
                            for p in self.actor_params
                        )
                        if grads_ok:
                            actor_grad_norm = float(
                                torch.nn.utils.clip_grad_norm_(
                                    self.actor_params, self.cfg.max_grad_norm
                                ).item()
                            )
                            self.actor_opt.step()
                            self.actor_sched.step()
                        else:
                            self.actor_opt.zero_grad(set_to_none=True)
                            skipped = 1.0
                    else:
                        skipped = 1.0
        finally:
            self.wm.requires_grad_(True)
            self.policy.critic.requires_grad_(True)

        critic_loss = self._fit_critic(
            torch.stack(norm_obs_list, dim=0),
            torch.stack(rewards_list, dim=0),
            torch.stack(soft_dones_list, dim=0),
            hard_sync_target=hard_sync_target,
        )
        if update_actor:
            self.updates += 1

        return {
            "actor_grad_norm": actor_grad_norm,
            "critic_loss": critic_loss,
            "imag_survival": mean_survival,
            "imag_return": imag_return,
            "skipped": skipped,
        }


def run_supermimic_benchmark(
    env_factory: Any,
    cfg: SuperMimicConfig,
) -> dict[str, Any]:
    """Run SuperMimic-WM benchmark on S2 with exact JSONL format & fair timing."""
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda:0")

    env = env_factory(cfg.num_envs, cfg.precision_mode, cfg.seed)
    eval_env = env_factory(cfg.eval_envs, "fp32", cfg.seed + 1000)

    out_path = Path(cfg.out_dir) / cfg.task_name
    out_path.mkdir(parents=True, exist_ok=True)
    log_file = out_path / f"{cfg.algo}_seed{cfg.seed}.jsonl"
    if log_file.exists():
        log_file.unlink()

    records: list[dict[str, Any]] = []

    def _log(rec: dict[str, Any]) -> None:
        records.append(rec)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    learner = SuperMimicLearner(env, cfg, device)

    # Warmup Warp & torch.compile JIT kernels once before wall-clock timer,
    # identical to SHAC and PPO in core/runner.py.
    with torch.no_grad():
        env.reset(seed=cfg.seed)
        env.step(
            torch.zeros(
                (env.num_envs, env.action_dim), dtype=torch.float32, device=device
            )
        )
    learner.warmup_compile()
    _ = evaluate_policy(
        eval_env,
        learner.policy,
        obs_normalizer=learner.obs_norm,
        seed=cfg.seed + 777,
    )
    learner.reset_env(seed=cfg.seed)
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    ev0 = evaluate_policy(
        eval_env,
        learner.policy,
        obs_normalizer=learner.obs_norm,
        seed=cfg.seed + 777,
    )
    _log(
        {
            "env_steps": 0,
            "wall_sec": 0.0,
            "update": 0,
            "wm_loss": 0.0,
            **ev0,
        }
    )
    print(
        f"[{cfg.task_name}][SUPERMIMIC_WM s={cfg.seed}] steps={0:7d} "
        f"t={0.0:6.1f}s ret={ev0['eval_return']:8.3f} "
        f"succ={ev0['eval_success']*100:5.1f}% wm_loss=0.00e+00",
        flush=True,
    )

    # 1. Warmup real data collection + WM pretraining + initial critic calibration.
    warmup_vec_steps = max(
        cfg.wm_rollout_steps + 2,
        math.ceil(cfg.warmup_steps / cfg.num_envs),
    )
    learner.collect(warmup_vec_steps)
    learner.update_wm(cfg.wm_warmup_updates)
    for _ in range(cfg.critic_warmup_iters):
        learner.policy_update(update_actor=False, hard_sync_target=True)

    next_eval = cfg.eval_interval_steps
    while learner.env_steps < cfg.total_steps:
        rem_steps = cfg.total_steps - learner.env_steps
        n_collect = min(
            cfg.collect_steps_per_iter,
            max(1, math.ceil(rem_steps / cfg.num_envs)),
        )
        learner.collect(n_collect)
        wm_m = learner.update_wm(cfg.wm_updates_per_iter)
        pi_m = learner.policy_update(update_actor=True)

        if learner.env_steps >= next_eval or learner.env_steps >= cfg.total_steps:
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            ev = evaluate_policy(
                eval_env,
                learner.policy,
                obs_normalizer=learner.obs_norm,
                seed=cfg.seed + 777,
            )
            rec = {
                "env_steps": int(learner.env_steps),
                "wall_sec": round(wall, 3),
                "update": int(learner.updates),
                "wm_loss": float(wm_m["wm_loss"]),
                "wm_norm_loss": float(wm_m["wm_norm_loss"]),
                "imag_survival": float(pi_m["imag_survival"]),
                **ev,
            }
            _log(rec)
            print(
                f"[{cfg.task_name}][SUPERMIMIC_WM s={cfg.seed}] "
                f"steps={learner.env_steps:7d} t={wall:6.1f}s "
                f"ret={ev['eval_return']:8.3f} succ={ev['eval_success']*100:5.1f}% "
                f"wz={ev.get('eval_omega_z', 0.0):5.3f} "
                f"wm_loss={wm_m['wm_loss']:.2e} "
                f"wm_nmse={wm_m['wm_norm_loss']:.3f} "
                f"surv={pi_m['imag_survival']:.3f}",
                flush=True,
            )
            while next_eval <= learner.env_steps:
                next_eval += cfg.eval_interval_steps

    return {
        "task": cfg.task_name,
        "algo": cfg.algo,
        "seed": cfg.seed,
        "records": records,
    }


def run_sanity_check(env_factory: Any, cfg: SuperMimicConfig) -> dict[str, Any]:
    """Verify SO(3) round-trip, WM convergence (<1e-3), 16-step drift, and APG grads."""
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda:0")

    # 1. Exact SO(3) exp/log round-trip check + zero-angle gradient finiteness.
    q1 = quat_normalize(torch.randn(128, 4, device=device))
    rv = 0.2 * torch.randn(128, 3, device=device)
    q2 = quat_normalize(quat_mul(q1, quat_exp(rv)))
    rv_rec = quat_log(quat_mul(quat_conj(q1), q2))
    so3_err = float((rv - rv_rec).abs().max().item())
    rv0 = torch.zeros(8, 3, device=device, requires_grad=True)
    quat_exp(rv0).sum().backward()
    so3_zero_grad_finite = bool(torch.isfinite(rv0.grad).all().item())

    env = env_factory(cfg.num_envs, "fp32", cfg.seed)
    learner = SuperMimicLearner(env, cfg, device)
    learner.warmup_compile()
    learner.reset_env(seed=cfg.seed)

    # 2. Collect warmup transitions and verify WM loss drops strongly (< 1e-3).
    warmup_vec = max(
        cfg.wm_rollout_steps + 2, math.ceil(cfg.warmup_steps / cfg.num_envs)
    )
    learner.collect(warmup_vec)

    with torch.no_grad():
        s0_val, a_val, nxt_val = learner.buffer.sample_wm_chunks(2048, rollout_steps=1)
        _, init_phys_t, init_norm_t = learner.wm.compute_rollout_loss(
            s0_val, a_val, nxt_val
        )
        init_phys_mse = float(init_phys_t.item())
        init_norm_mse = float(init_norm_t.item())

    wm_m = learner.update_wm(cfg.wm_warmup_updates)

    # Evaluate 1-step and 16-step rollout error on real trajectories.
    with torch.no_grad():
        s0_h, a_h, nxt_h = learner.buffer.sample_wm_chunks(
            512, rollout_steps=min(16, learner.buffer.filled - 2)
        )
        _, h1_phys_t, h1_norm_t = learner.wm.compute_rollout_loss(
            s0_h, a_h[:1], nxt_h[:1]
        )
        h1_phys = float(h1_phys_t.item())
        h1_norm = float(h1_norm_t.item())

        st = s0_h
        for k in range(a_h.shape[0]):
            st = learner.wm.step(st, a_h[k])
        err_16 = learner.wm.compute_residual(nxt_h[-1], st)
        h = learner.wm.hand_dim
        pos_mae_16 = float(err_16[:, 2 * h : 2 * h + 3].abs().mean().item())
        rot_mae_16 = float(err_16[:, 2 * h + 3 : 2 * h + 6].abs().mean().item())
        q_mae_16 = float(err_16[:, :h].abs().mean().item())

    # 3. Verify critic warmup & imagined APG actor gradients (finite and non-zero).
    for _ in range(cfg.critic_warmup_iters):
        learner.policy_update(update_actor=False, hard_sync_target=True)
    pi_m = learner.policy_update(update_actor=True)
    actor_grad_norm = pi_m["actor_grad_norm"]
    grads_ok = (
        (pi_m["skipped"] == 0.0)
        and math.isfinite(actor_grad_norm)
        and (actor_grad_norm > 0.0)
    )

    report = {
        "contiguous_layout": learner.wm._contiguous_layout,
        "so3_roundtrip_max_err": so3_err,
        "so3_zero_grad_finite": so3_zero_grad_finite,
        "init_wm_loss": init_phys_mse,
        "init_wm_norm_mse": init_norm_mse,
        "trained_wm_loss": h1_phys,
        "trained_wm_norm_mse": h1_norm,
        "avg_warmup_wm_loss": wm_m["wm_loss"],
        "rollout16_cube_pos_mae_m": pos_mae_16,
        "rollout16_cube_rot_mae_rad": rot_mae_16,
        "rollout16_q_hand_mae_rad": q_mae_16,
        "actor_grad_norm": actor_grad_norm,
        "actor_grads_finite_nonzero": grads_ok,
        "imag_survival": pi_m["imag_survival"],
        "imag_return": pi_m["imag_return"],
    }
    print("[SANITY_CHECK]", json.dumps(report, indent=2), flush=True)
    assert so3_err < 1e-5, f"SO(3) round-trip error too large: {so3_err}"
    assert so3_zero_grad_finite, "SO(3) zero-angle gradient non-finite!"
    assert h1_phys < 1e-3, f"Expected trained 1-step WM MSE < 1e-3, got {h1_phys}"
    assert grads_ok, f"Actor gradient check failed: {pi_m}"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SuperMimic-WM (Learned Neural WM + Analytic FK/Reward + APG) on S2."
    )
    parser.add_argument("--seeds", type=str, default="0,1")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--eval-envs", type=int, default=64)
    parser.add_argument("--total-steps", type=int, default=300_000)
    parser.add_argument("--eval-interval", type=int, default=25_000)
    parser.add_argument("--warmup-steps", type=int, default=16_384)
    parser.add_argument("--collect-steps", type=int, default=5)
    parser.add_argument("--replay-capacity", type=int, default=200_000)
    parser.add_argument("--wm-hidden", type=str, default="512,512,512")
    parser.add_argument("--wm-lr", type=float, default=1e-3)
    parser.add_argument("--wm-batch-size", type=int, default=2048)
    parser.add_argument("--wm-updates-per-iter", type=int, default=10)
    parser.add_argument("--wm-warmup-updates", type=int, default=200)
    parser.add_argument("--wm-rollout-steps", type=int, default=2)
    parser.add_argument("--pi-batch", type=int, default=512)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--actor-lr", type=float, default=1e-3)
    parser.add_argument("--actor-min-lr", type=float, default=1e-4)
    parser.add_argument("--critic-lr", type=float, default=3e-3)
    parser.add_argument("--critic-epochs", type=int, default=8)
    parser.add_argument("--critic-minibatches", type=int, default=4)
    parser.add_argument("--critic-warmup-iters", type=int, default=10)
    parser.add_argument("--critic-tau", type=float, default=0.2)
    parser.add_argument("--collect-noise-start", type=float, default=0.25)
    parser.add_argument("--collect-noise-end", type=float, default=0.08)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument(
        "--stochastic-imagination",
        action="store_true",
        help="Use reparameterized stochastic actions during imagined rollouts.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=("" "outputs/diff_mujoco_rl/s2_supermimic_wm"),
    )
    parser.add_argument("--sanity-check", action="store_true")
    args = parser.parse_args()

    from ..tasks.s2_dex_inhand_cube import make_env

    wm_hidden = tuple(int(x.strip()) for x in args.wm_hidden.split(",") if x.strip())
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    for seed in seeds:
        cfg = SuperMimicConfig(
            num_envs=args.num_envs,
            eval_envs=args.eval_envs,
            total_steps=args.total_steps,
            eval_interval_steps=args.eval_interval,
            warmup_steps=args.warmup_steps,
            collect_steps_per_iter=args.collect_steps,
            replay_capacity=args.replay_capacity,
            wm_hidden=wm_hidden,
            wm_lr=args.wm_lr,
            wm_batch_size=args.wm_batch_size,
            wm_updates_per_iter=args.wm_updates_per_iter,
            wm_warmup_updates=args.wm_warmup_updates,
            wm_rollout_steps=args.wm_rollout_steps,
            pi_batch=args.pi_batch,
            horizon=args.horizon,
            actor_lr=args.actor_lr,
            actor_min_lr=args.actor_min_lr,
            critic_lr=args.critic_lr,
            critic_epochs=args.critic_epochs,
            critic_minibatches=args.critic_minibatches,
            critic_warmup_iters=args.critic_warmup_iters,
            critic_tau=args.critic_tau,
            collect_noise_start=args.collect_noise_start,
            collect_noise_end=args.collect_noise_end,
            imagination_deterministic=not args.stochastic_imagination,
            use_compile=not args.no_compile,
            seed=seed,
            out_dir=args.out_dir,
        )
        if args.sanity_check:
            run_sanity_check(make_env, cfg)
            return
        run_supermimic_benchmark(make_env, cfg)


if __name__ == "__main__":
    main()
