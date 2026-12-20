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
"""SuperMimic transitions for the fixed-physics Allegro benchmark."""

from __future__ import annotations

from copy import copy
from typing import Any

import torch
from torch import Tensor
from torch.nn.functional import normalize

from ..supermimic.arx5_base import quat_to_rotvec_wxyz, rotvec_to_quat_wxyz
from ._lab_dex import angle, choose, conj, mul
from ._lab_dex_grad import GradEnv
from .lab_allegro_approx import Hand, RANDOMIZED, _reward
from .lab_allegro_approx_grad import Hand as DifferentiableHand

__all__ = ["AllegroWM"]


class AllegroWM(Hand):
    """Use physical coordinates and known task dynamics in imagination.

    State has 23 qpos, 22 qvel, 4 target components, a clock and a draw
    index. The actor never sees the clock or index. The network predicts
    only the 44 physical increments. The draw index allows shuffled batches
    to replay the same independent target change on a hit.
    """

    wm_state_dim = 51
    wm_delta_dim = 44
    _rows = 1024  # longer than 600 real replay rows plus the 16 imagined steps
    _ahead = 16
    tip_kinematics = GradEnv.tip_kinematics

    def __init__(self, n: int, precision: str = "fp32", seed: int = 0):
        if RANDOMIZED:
            raise ValueError("AllegroWM requires default fixed episode physics")
        super().__init__(n, precision, seed)
        GradEnv._bind_chain(self)
        self._fk: dict[int, Hand] = {}

    def _fill_goal(self, row: int) -> None:
        # Mirror the draw order in Hand.step and Hand.restart. This generator
        # is separate and never moves the real environment's RNG cursor.
        kw = dict(device=self.device, generator=self._draw_rng)
        n = self.num_envs
        goal = normalize(torch.randn((n, 4), **kw), dim=-1)
        self._goals[row % self._rows].copy_(goal)
        torch.rand((n, 16), **kw)
        torch.rand((n, 3), **kw)
        torch.randn((n, 4), **kw)

    def reset(
        self, *, seed: int | None = None, options: Any = None
    ) -> tuple[Tensor, dict]:
        obs, info = super().reset(seed=seed, options=options)
        self._row = 0
        self._lanes = torch.arange(
            self.num_envs, device=self.device, dtype=torch.float32
        )
        assert self._rows * self.num_envs <= 2**24
        self._goals = self.q.new_empty(self._rows, self.num_envs, 4)
        self._draw_rng = torch.Generator(device=self.device)
        self._draw_rng.set_state(self.rng.get_state())
        for i in range(self._ahead + 1):
            self._fill_goal(i)
        return obs, info

    def step(self, action: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, dict]:
        result = super().step(action)
        self._row = (self._row + 1) % self._rows
        self._fill_goal(self._row + self._ahead)
        return result

    def extract_wm_state(self, phys_state: Tensor) -> Tensor:
        """Snapshot the physical state, current goal and reset clock."""
        key = self._lanes + self.num_envs * self._row
        return torch.cat(
            (phys_state, self.goal, self._step_count[:, None].float(), key[:, None]), 1
        )

    def wm_targets(self, s: Tensor, s1: Tensor) -> Tensor:
        """Tangent rotation of the free cube, retaining its observed sign."""
        rel = mul(s1[:, 19:23], conj(s[:, 19:23]))
        rot = quat_to_rotvec_wxyz(rel)
        rot = torch.where(
            rel[:, :1] < 0, rot - 2 * torch.pi * normalize(rot, dim=1), rot
        )
        return torch.cat((s1[:, :19] - s[:, :19], rot, s1[:, 23:45] - s[:, 23:45]), 1)

    def wm_integrate(self, s: Tensor, delta: Tensor) -> Tensor:
        """Integrate through the physical endpoint and advance exogenous state."""
        q = normalize(mul(rotvec_to_quat_wxyz(delta[:, 19:22]), s[:, 19:23]), dim=1)
        y = s[:, :19] + delta[:, :19]
        vel = s[:, 23:45] + delta[:, 22:]
        old = s[:, 45:49]
        clock = s[:, 49:50] + 1
        key = s[:, 50].long()
        pending = self._goals.view(-1, 4).index_select(0, key)
        active = ((y[:, 16:19] - self.anchor[0]).norm(dim=1) <= 0.24) & (
            clock[:, 0] < self.max_episode_steps
        )
        # Endpoints of terminated lanes are pre-reset, as in the real trainer.
        goal = choose(active & (angle(q, old) < 0.2), pending, old)
        key1 = (key + self.num_envs) % (self._rows * self.num_envs)
        return torch.cat((y, q, vel, goal, clock, key1[:, None].float()), 1)

    def _observation(self, x: Tensor, goal: Tensor, a: Tensor) -> Tensor:
        # Use the exact batched MJWarp FK for values. Reuse the differentiable
        # hand's analytic FK for the Jacobian of the same quantities. No physics
        # step or live training buffer mutation occurs in this function.
        n = x.shape[0]
        with torch.no_grad():
            if n not in self._fk:
                self._fk[n] = Hand(n, "fp32", 0)
            fk = self._fk[n]
            fk.q.copy_(x[:, :23])
            fk.v.copy_(x[:, 23:45])
            fk.goal.copy_(goal)
            fk._prev_action.copy_(a)
            value = fk.observe()
        if not torch.is_grad_enabled() or not (x.requires_grad or a.requires_grad):
            return value
        view = copy(self)
        view.anchor = self.anchor[:1].expand(n, -1)
        view.goal = goal
        analytic = DifferentiableHand.features(view, x[:, :45], a)
        return value + (analytic - analytic.detach())

    def _transition(
        self, s: Tensor, a: Tensor, s1: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        theta = angle(s1[:, 19:23], s[:, 45:49])
        distance = (s1[:, 16:19] - self.anchor[0]).norm(dim=1)
        before = angle(s[:, 19:23], s[:, 45:49])
        term = distance > 0.24
        trunc = s1[:, 49] >= self.max_episode_steps
        return _reward(before, theta, distance, a, term | trunc), term, trunc

    def wm_obs_and_reward(
        self,
        s: Tensor,
        a: Tensor,
        prev_a: Tensor,
        s1: Tensor,
        *,
        reset_state: Tensor | None = None,
        terminal: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Score the old goal. Observe the new one on nonterminal hits.

        A real post-reset state may be supplied to reproduce vector autoreset.
        In imagined rollouts the trainer masks terminal lanes.
        """
        r, term, trunc = self._transition(s, a, s1)
        done = term | trunc
        goal = s[:, 45:49] if terminal else s1[:, 45:49]
        x = s1
        if reset_state is not None:
            x = choose(done, reset_state, s1)
            goal = choose(done, reset_state[:, 45:49], goal)
            a = choose(done, torch.zeros_like(a), a)
        return self._observation(x, goal, a), r, done
