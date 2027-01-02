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

"""Differentiable CartPole with the observation order of the Isaac Lab showcase."""

# Task equations adapted from Isaac Lab v3.0.0 (BSD-3-Clause).
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_cartpole import (
    DiffCartPoleEnv,
)
from embodichain.lab.gym.utils.registration import register_env

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffCartPoleShowcaseEnv"]


@register_env(
    "DiffCartPoleShowcase-v1", supports_rl=True, supports_handwritten_demo=False
)
class DiffCartPoleShowcaseEnv(DiffCartPoleEnv):
    """Balance the CartPole as the Box-Box preset of the Isaac Lab showcase defines it.

    The showcase is the CartPole task with another observation order: the pole
    angle and rate come first, followed by the cart position and speed. Reset,
    reward, termination and success are those of :class:`DiffCartPoleEnv`.
    """

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        x, angle, speed, omega = super()._observe(state, task).unbind(-1)
        return torch.stack((angle, omega, x, speed), dim=-1)
