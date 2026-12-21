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

"""Differentiable CartPole with the observation, reset and termination of Isaac Lab."""

# Task equations adapted from Isaac Lab v3.0.0 (BSD-3-Clause).
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch

from embodichain.extensions.tasks.classic_control.diff_cartpole import DiffCartPoleEnv
from embodichain.lab.gym.utils.registration import register_env

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffCartPoleShowcaseEnv"]


@register_env(
    "DiffCartPoleShowcase-v1", supports_rl=True, supports_handwritten_demo=False
)
class DiffCartPoleShowcaseEnv(DiffCartPoleEnv):
    """Balance the CartPole as the Box-Box preset of the Isaac Lab showcase defines it.

    The pole angle and rate come first in the observation, followed by the cart
    position and speed. An episode starts at rest with the cart centred and the
    pole within 45 degrees of upright, and ends early when the cart leaves the
    rail or the pole passes horizontal. It succeeds when it reaches the time
    limit with the pole within 0.25 rad of upright.
    """

    POLE_LIMIT: float = math.pi / 2.0
    POLE_START: float = math.pi / 4.0

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        del ids, base
        draw = torch.rand((self.num_envs,), device=self.device, generator=rng)
        state = self.dynamics_view.empty_mujoco_state()
        state[:, self._q_pole] = (2.0 * draw - 1.0) * self.POLE_START
        return self._functional_state_from_mujoco(state)

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        x, angle, speed, omega = super()._observe(state, task).unbind(-1)
        return torch.stack((angle, omega, x, speed), dim=-1)

    def _evaluate_transition(
        self,
        previous: FunctionalSolverState,
        action: torch.Tensor,
        successor: FunctionalSolverState,
        task: dict[str, torch.Tensor],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        dict[str, Any],
    ]:
        del previous, action
        view = self.dynamics_view
        qpos = view.qpos(successor)
        qvel = view.qvel(successor)
        x = qpos[:, self._q_cart]
        angle = qpos[:, self._q_pole]
        speed = qvel[:, self._v_cart]
        omega = qvel[:, self._v_pole]

        term = (x.abs() > self.CART_LIMIT) | (angle.abs() > self.POLE_LIMIT)
        penalty = angle.square() + 0.01 * speed.abs() + 0.005 * omega.abs()
        edge = (x.abs() / self.CART_LIMIT).clamp(0.0, 1.0).square()
        reward = (1.0 - 3.0 * term.float() - penalty - edge) / 60.0

        info: dict[str, Any] = {
            "angle": angle.detach().abs(),
            "success": ((~term) & (angle.abs() < 0.25)).detach(),
        }
        return reward, term, torch.zeros_like(term), task, info
