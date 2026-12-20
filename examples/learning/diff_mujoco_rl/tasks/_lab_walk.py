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

"""Shared ant and humanoid observations, reset and progress rewards."""

# Equations from Isaac Lab core/locomotion. See models/IsaacLab_v3_LICENSE.
from __future__ import annotations

import math
import gymnasium as gym
import mujoco_warp as mjw
import numpy as np
import torch
from torch import Tensor
import warp as wp

from ._lab_model import _model
from ._lab_reward import boundary, gate
from ._models import _ASSETS, _IntervalEnv, _rot

__all__: list[str] = []


class _Walk(_IntervalEnv):
    action_dim = 0
    obs_dim = 0

    def __init__(self, n: int, precision: str, seed: int, task: str) -> None:
        self.ant = task == "ant"
        xml = (_ASSETS / f"lab_{task}.xml").read_text()
        model = _model(xml)
        feet = (
            ["front_left_foot", "front_right_foot", "left_back_foot", "right_back_foot"]
            if self.ant
            else ["left_foot", "right_foot"]
        )
        self.action_dim = model.nu
        self.obs_dim = 12 + 3 * model.nu + 6 * len(feet)
        self._bind(
            xml,
            n,
            precision,
            seed,
            dt=1 / 120 if self.ant else 1 / 240,
            repeat=2 if self.ant else 4,
            limit=960,
            ncon=25,
            nj=45 if self.ant else 80,
            self_collision=not self.ant,
            model=model,
            iterations=100,
        )
        self.single_action_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(model.nu,), dtype=np.float32
        )
        self._lo, self._hi = self._initial.new_tensor(model.jnt_range[1:]).unbind(-1)
        gears = self._initial.new_tensor(
            model.actuator_gear[:, 0] if self.ant else model.actuator_gainprm[:, 0]
        )
        self._gear = gears / gears.max()
        self._target = self._initial.new_tensor([1000.0, 0.0])
        self._feet = torch.tensor([model.body(f).id for f in feet], device=self.device)
        if self.ant:
            self._initial[:, 7:15] = self._initial.new_tensor(
                [0, 0.785398, 0, -0.785398, 0, -0.785398, 0, 0.785398]
            )
            frames = [
                [0.38268343, 0, 0, 0.92387953],
                [0.92387953, 0, 0, 0.38268343],
            ] * 2
        else:
            frames = [[0.16245985, 0.688191, 0.68819094, 0.16245985]] * 2
        self._frame = _rot(self._initial.new_tensor(frames))
        self._wrench = self._initial.new_zeros((n, 6 * len(feet)))
        self._issued = self._prev_action
        self.reset(seed=seed)

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> Tensor:
        rng = self._draw_generator(generator)
        delta = torch.empty((count, 2 * self.nu), device=self.device).uniform_(
            -1.0, 1.0, generator=rng
        )
        q = (self._initial[:, 7 : self.nq] + 0.2 * delta[:, : self.nu]).clamp(
            self._lo, self._hi
        )
        return torch.cat(
            (
                self._initial[:, :7],
                q,
                self._initial[:, self.nq : self.nq + 6],
                0.1 * delta[:, self.nu :],
            ),
            1,
        )

    def _incoming_wrench(self) -> Tensor:
        # Translate the world-frame wrench from the root subtree COM to the ankle.
        inner = self.solver.mujoco_solver
        d = inner.mjw_data
        caller = torch.cuda.current_stream()
        stream = (
            self.adjoint._warp_stream
            if caller == self.adjoint.capture_stream
            else wp.stream_from_torch(caller)
        )
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            mjw.rne_postconstraint(inner.mjw_model, d)
        wrench = wp.to_torch(d.cfrc_int).index_select(1, self._feet)
        rot = (
            wp.to_torch(d.xmat)
            .index_select(1, self._feet)
            .view(self.num_envs, -1, 3, 3)
        )
        center = wp.to_torch(d.subtree_com)[:, 1:2]
        origin = wp.to_torch(d.xpos).index_select(1, self._feet)
        if not self.ant:
            origin = origin + 0.08 * rot[:, :, :, 2]
        torque, force = wrench.split(3, -1)
        torque = torque + torch.linalg.cross(center - origin, force)
        basis = rot @ self._frame
        return (torch.stack((force, torque), 2) @ basis).flatten(1)

    def _advance(self, x: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        self._issued = action
        ctrl = action.clamp(-1.0, 1.0)
        for _ in range(self.control_substeps):
            x, contacts = self.adjoint.step(x, ctrl, None)
            if not self.ant:
                x = torch.cat(
                    (x[:, : self.nq + 6], x[:, self.nq + 6 :].clamp(-100.0, 100.0)), 1
                )
        self._wrench = self._incoming_wrench()
        return x, contacts

    def _reset_task_buffers(self, reset_mask: Tensor | None) -> None:
        if reset_mask is None:
            self._issued = torch.zeros_like(self._prev_action)
            self._wrench = torch.zeros_like(self._wrench)
        else:
            self._issued = torch.where(reset_mask[:, None], 0.0, self._issued)
            self._wrench = torch.where(reset_mask[:, None], 0.0, self._wrench)

    def _extra_checkpoint_tensors(self) -> tuple[Tensor, ...]:
        return (self._wrench,)

    def _restore_extra_checkpoint_tensors(self, extra: tuple[Tensor, ...]) -> None:
        (self._wrench,) = extra
        self._issued = self._prev_action

    def detach_state(self) -> Tensor:
        """Detach the previous command at a segment boundary."""
        self._issued = self._prev_action.detach()
        return super().detach_state()

    def _features(self, x: Tensor) -> tuple[Tensor, ...]:
        rot = _rot(x[:, 3:7])
        diff = self._target - x[:, :2]
        dist = diff.norm(dim=1)
        heading = (rot[:, :2, 0] * diff).sum(1) / dist.clamp_min(1.0e-9)
        q = 2.0 * (x[:, 7 : self.nq] - self._lo) / (self._hi - self._lo) - 1.0
        return rot, diff, dist, heading, q

    def _compute_obs(
        self, phys_state: Tensor, xpos: Tensor, xmat: Tensor, con_out: Tensor
    ) -> Tensor:
        x = phys_state
        rot, diff, _, heading, q = self._features(x)
        yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        roll = torch.atan2(rot[:, 2, 1], rot[:, 2, 2])
        ang = (torch.atan2(diff[:, 1], diff[:, 0]) - yaw + math.pi) % (
            2 * math.pi
        ) - math.pi
        axis = torch.stack((yaw, roll, ang, rot[:, 2, 2], heading), 1)
        v = x[:, self.nq :]
        lin = (v[:, None, :3] @ rot).squeeze(1)
        return torch.cat(
            (
                x[:, 2:3],
                lin,
                v[:, 3:6] * (1.0 if self.ant else 0.25),
                axis,
                q,
                v[:, 6:] * (0.2 if self.ant else 0.1),
                self._wrench * (0.1 if self.ant else 0.01),
                self._issued,
            ),
            1,
        )

    def _compute_reward_and_done(
        self,
        prev_state: Tensor,
        next_state: Tensor,
        xpos: Tensor,
        xmat: Tensor,
        action: Tensor,
        prev_action: Tensor,
        con_out: Tensor,
        step_count: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, dict]:
        rot, _, dist, heading, q = self._features(next_state)
        before = (self._target - prev_state[:, :2]).norm(dim=1)
        dt = self.dt * self.control_substeps
        progress = before / dt - dist / dt
        floor = 0.31 if self.ant else 0.8
        fail = next_state[:, 2] < floor
        alive = 0.5 if self.ant else 2.0
        timeout = step_count >= self.max_episode_steps
        upright = gate(rot[:, 2, 2], 0.93, 1.0)
        power = (action * next_state[:, self.nq + 6 :] * self._gear).abs().sum(1)
        threshold = 0.99 if self.ant else 0.98
        limits = (((q.abs() - threshold) / (1.0 - threshold)).relu() * self._gear).sum(
            1
        )
        effort = action.square().sum(1)
        score = (
            progress
            + alive * (~fail).float()
            - alive * boundary(next_state[:, 2], self._initial[0, 2], floor)
            + 0.1 * upright
            + 0.5 * (heading / 0.8).clamp_max(1.0)
        )
        cost = (
            (0.005 if self.ant else 0.01) * effort
            + (0.05 if self.ant else 0.005) * power
            + (0.1 if self.ant else 0.25) * limits
        )
        reward = (score - cost) * dt - (2.0 if self.ant else 1.0) * fail.float()
        return (
            reward,
            fail,
            timeout,
            {
                "success": timeout & ~fail,
                "metrics": {"height": next_state[:, 2].detach()},
            },
        )
