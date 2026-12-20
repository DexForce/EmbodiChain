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
"""Isaac Lab v3 manager-based Allegro with optional randomized episode physics."""

from __future__ import annotations

import os

import torch
import numpy as np
from ._lab_reward import ORIGINAL, gate
from ._lab_dex import DexEnv, ASSETS, T, angle, mul, conj, rotate, xyzw, choose

TASK_SPEC = {"hidden": (256, 128)}
# Isaac Lab registers this task with resets only; its "randomized" preset is opt-in.
RANDOMIZED = os.getenv("LAB_DEX_RANDOMIZED", "0") == "1"


def _event_bonus(
    before: torch.Tensor, after: torch.Tensor, done: torch.Tensor
) -> torch.Tensor:
    """Unscaled event credit for a single target, before any goal change."""
    if ORIGINAL:
        return 250.0 * (after <= 0.2)
    hit = (after < 0.2) & ~done
    end = torch.where(hit, torch.ones_like(after), gate(after, 0.4, 0.2))
    return 250.0 * (end - gate(before, 0.4, 0.2))


def _reward(
    before: torch.Tensor,
    theta: torch.Tensor,
    distance: torch.Tensor,
    action: torch.Tensor,
    done: torch.Tensor,
) -> torch.Tensor:
    """Both angles refer to the target at the start of this control step."""
    return (
        (theta + 0.1).reciprocal()
        + _event_bonus(before, theta, done)
        - 10 * distance
        - 0.0002 * action.square().sum(1)
    ) / 30


class Hand(DexEnv):
    obs_dim = 124
    action_dim = 16
    max_episode_steps = 300

    def __init__(self, n, precision, seed):
        self.bind((ASSETS / "allegro.xml").read_text(), n, precision, seed)
        self.anchor = self.q.new_tensor([0, -0.17, 0.52]).expand(n, 3)
        self.goal = self.q.new_zeros(n, 4)
        self._mid = (self.lo + self.hi) * 0.5
        self._span = (self.hi - self.lo) * 0.5
        m = self.mj_model
        self.roots = torch.tensor(
            m.body_rootid[self._tips], device=self.device, dtype=torch.long
        )
        self.reset(seed=seed)

    def randomize(self, mask):
        m = self.mj_model
        if not RANDOMIZED:
            return
        scale = 0.95 + 0.1 * self.random(m.nbody)
        scale[:, self.obj] = 0.4 + 1.2 * self.random()
        friction = 0.7 + 0.6 * self.random(m.ngeom)
        kp = 0.3 * torch.exp(np.log(10.0) * self.random(self.nu))
        kd = 0.75 * torch.exp(np.log(2.0) * self.random(self.nu))
        self.set_params(mask, scale, friction, kp, kd)

    def restart(self, mask):
        joint = self.initial[:16]
        q = joint + 0.2 * (self.lo + self.random(16) * (self.hi - self.lo) - joint)
        cube = self.initial[16:19] + 0.02 * self.random(3) - 0.01
        new = torch.cat((q, cube, self.random_quat()), 1)
        self.q.copy_(choose(mask, new, self.q))
        self.v.masked_fill_(mask[:, None], 0)
        self._prev_action.masked_fill_(mask[:, None], 0)
        self._step_count.masked_fill_(mask, 0)
        self.randomize(mask)

    def observe(self):
        self.launch("kinematics", self.forward)
        tips = self.tips
        pose = torch.cat(
            (self.xpos.index_select(1, tips), xyzw(self.quat.index_select(1, tips))), -1
        )
        velocity = T(self.d.cvel).index_select(1, tips)
        body_offset = T(self.d.xipos).index_select(1, tips) - T(
            self.d.subtree_com
        ).index_select(1, self.roots)
        omega = velocity[:, :, :3]
        linear = velocity[:, :, 3:] + torch.linalg.cross(omega, body_offset)
        quat = self.q[:, 19:23]
        return torch.cat(
            (
                self.q[:, 16:19],
                xyzw(quat),
                self.v[:, 16:19],
                0.2 * rotate(quat, self.v[:, 19:22]),
                self.anchor,
                xyzw(self.goal),
                xyzw(mul(quat, conj(self.goal))),
                (self.q[:, :16] - self._mid) / self._span,
                self.v[:, :16] * 0.2,
                pose.flatten(1),
                torch.cat((linear, omega), 2).flatten(1),
                self._prev_action,
            ),
            1,
        )

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng.manual_seed(seed)
        self.goal.copy_(self.random_quat())
        self.restart(self._all)
        self.obs = self.observe()
        return self.obs, {}

    @torch.no_grad()
    def step(self, action):
        before = angle(self.q[:, 19:23], self.goal)
        self.integrate(self._mid + self._span * action.clamp(-1, 1))
        theta = angle(self.q[:, 19:23], self.goal)
        distance = (self.q[:, 16:19] - self.anchor).norm(dim=1)
        term = distance > 0.24
        trunc = self._step_count >= self.max_episode_steps
        done = term | trunc
        reward = _reward(before, theta, distance, action, done)
        self._prev_action.copy_(action)
        details = {"terminal_observation": self.observe()}
        if getattr(self, "record", False):
            details.update(state=self._phys_state, goal=self.goal.clone())
        self.goal.copy_(choose(done | (theta < 0.2), self.random_quat(), self.goal))
        self.restart(done)
        obs = self.observe()
        return self.finish(reward, term, trunc, obs, details)


def make_env(num_envs, precision_mode="fp32", seed=0):
    return Hand(num_envs, precision_mode, seed)
