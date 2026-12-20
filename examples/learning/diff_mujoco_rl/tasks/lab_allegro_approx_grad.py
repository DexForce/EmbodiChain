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
"""Allegro reorientation stepped through the adjoint for gradient-based training."""

from __future__ import annotations

import os
from typing import Any

import torch

from ._lab_dex import angle, choose, conj, mul, rotate, xyzw
from ._lab_allegro_dex_grad import GradEnv
from .lab_allegro_approx import RANDOMIZED, TASK_SPEC, Hand as _Forward, _reward

__all__ = ["TASK_SPEC", "Hand", "make_env"]


class Hand(GradEnv, _Forward):
    adjoint_slots = int(os.environ.get("LAB_ALLEGRO_ADJOINT_SLOTS", "0"))

    @GradEnv._phys_state.setter
    def _phys_state(self, value: torch.Tensor) -> None:
        # Graph SHAC also binds the checkpoint buffers directly between replays.
        self._x = value

    def _extra_checkpoint_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.goal,)

    def _restore_extra_checkpoint_tensors(
        self, extra: tuple[torch.Tensor, ...]
    ) -> None:
        (self.goal,) = extra
        self._prev = self._prev_action

    def restore_checkpoint_state(
        self, state_tensors: tuple[torch.Tensor, ...], metadata: Any
    ) -> torch.Tensor:
        """Restore the hand state, goal, action history and episode clock."""
        if self.graph_capture_mode and RANDOMIZED:
            raise ValueError("Graph Allegro requires the fixed-physics preset")
        self._x, self._prev_action, self._last_con_out, self.goal = state_tensors
        self._prev = self._prev_action
        self._step_count = metadata["step_count"].clone()
        self.q.copy_(self._x[:, : self.nq].detach())
        self.v.copy_(self._x[:, self.nq :].detach())
        self.obs = self.features(self._x, self._prev)
        return self.obs

    def features(self, x: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        q, v = x[:, : self.nq], x[:, self.nq :]
        point, turn, linear, omega = self.tip_kinematics(q, v)
        quat = q[:, 19:23]
        return torch.cat(
            (
                q[:, 16:19],
                xyzw(quat),
                v[:, 16:19],
                0.2 * rotate(quat, v[:, 19:22]),
                self.anchor,
                xyzw(self.goal),
                xyzw(mul(quat, conj(self.goal))),
                (q[:, :16] - self._mid) / self._span,
                v[:, :16] * 0.2,
                torch.cat((point, xyzw(turn)), -1).flatten(1),
                torch.cat((linear, omega), 2).flatten(1),
                prev,
            ),
            1,
        )

    def step(self, action: torch.Tensor):
        action = action.to(device=self.device, dtype=torch.float32)
        before = angle(self._x[:, 19:23], self.goal)
        x, contact = self.advance(self._mid + self._span * action.clamp(-1, 1))
        theta = angle(x[:, 19:23], self.goal)
        distance = (x[:, 16:19] - self.anchor).norm(dim=1)
        term = (distance > 0.24).detach()
        trunc = self._step_count >= self.max_episode_steps
        done = term | trunc
        reward = _reward(before, theta, distance, action, done)
        details = {"terminal_observation": self.features(x, action)}
        if not self.graph_capture_mode:
            details["contact_impulse"] = torch.quantile(
                contact[:, :, 16].abs().sum(-1).detach(), 0.95
            )
        if getattr(self, "record", False):
            details.update(state=x.detach(), goal=self.goal.clone())
        with torch.no_grad():
            self._prev_action.copy_(action)
            self.goal.copy_(choose(done | (theta < 0.2), self.random_quat(), self.goal))
            self.restart(done)
        obs = self.settle(x, contact, action, done)
        return self.finish(reward, term, trunc, obs, details)


def make_env(num_envs, precision_mode="fp32_refined", seed=0):
    return Hand(num_envs, precision_mode, seed)
