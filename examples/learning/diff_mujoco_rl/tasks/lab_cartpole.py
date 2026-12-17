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

"""Balance a passive pole with a single cart force, following Isaac Lab v3.0.0."""

# Task equations adapted from Isaac Lab. See models/IsaacLab_v3_LICENSE.
from __future__ import annotations

import math
import gymnasium as gym
from ._lab_model import _model
from ._lab_reward import boundary
import numpy as np
import torch
from torch import Tensor

from ._models import _ASSETS, _IntervalEnv

__all__ = ["make_env", "TASK_SPEC"]


class _LabCartpole(_IntervalEnv):
    obs_dim = 4
    action_dim = 1

    def __init__(
        self, n: int, precision: str, seed: int, showcase: bool = False
    ) -> None:
        self.showcase = showcase
        xml = (_ASSETS / "lab_cartpole.xml").read_text()
        model = _model(xml)
        self._bind(
            xml,
            n,
            precision,
            seed,
            dt=1 / 120,
            repeat=2,
            limit=300,
            ncon=4,
            nj=16,
            model=model,
            iterations=4,
        )
        if not showcase:
            self.single_action_space = gym.spaces.Box(
                -np.inf, np.inf, shape=(1,), dtype=np.float32
            )
        self._span = self._initial.new_tensor([1.0, math.pi / 4, 0.5, math.pi / 4])
        self.reset(seed=seed)

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> Tensor:
        rng = self._draw_generator(generator)
        return (
            torch.empty((count, 4), device=self.device).uniform_(-1, 1, generator=rng)
            * self._span
        )

    def _advance(self, x: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        ctrl = 100.0 * action
        for _ in range(self.control_substeps):
            x, contacts = self.adjoint.step(x, ctrl, None)
            # The asset has separate linear and angular joint velocity limits.
            x = torch.cat(
                (x[:, :2], x[:, 2:3].clamp(-100.0, 100.0), x[:, 3:].clamp(-8.0, 8.0)), 1
            )
        return x, contacts

    def _compute_obs(
        self, phys_state: Tensor, xpos: Tensor, xmat: Tensor, con_out: Tensor
    ) -> Tensor:
        if self.showcase:
            x, angle, speed, omega = phys_state.unbind(1)
            return torch.stack((angle, omega, x, speed), 1)
        return phys_state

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
        x, angle, speed, omega = next_state.unbind(1)
        angle = (angle + math.pi) % (2 * math.pi) - math.pi
        term = x.abs() > 3.0
        timeout = step_count >= self.max_episode_steps
        import os

        variant = os.environ.get("LAB_VARIANT", "v1")
        penalty = angle.square() + 0.01 * speed.abs() + 0.005 * omega.abs()
        edge = boundary(x.abs(), 0.0, 3.0)
        if variant == "v1":
            reward = (1.0 - 3.0 * term.float() - penalty - edge) / 60.0
        elif variant == "v2":
            reward = (torch.exp(-penalty) - 3.0 * term.float() - edge) / 60.0
        elif variant == "v3":
            reward = (torch.exp(-penalty) - 3.0 * term.float()) / 60.0
        elif variant == "v4":
            reward = (torch.exp(-penalty - edge) - 3.0 * term.float()) / 60.0
        return (
            reward,
            term,
            timeout,
            {"success": timeout & ~term, "metrics": {"angle": angle.detach().abs()}},
        )


TASK_SPEC = {"hidden": (256, 128)}


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> _LabCartpole:
    """Build the force-controlled cartpole.

    Args:
        num_envs: Number of parallel worlds.
        precision_mode: Suite adjoint precision preset.
        seed: Initial reset seed.

    Returns:
        A vectorized cartpole environment.
    """
    return _LabCartpole(num_envs, precision_mode, seed)
