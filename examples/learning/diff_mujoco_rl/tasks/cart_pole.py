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

"""Two driven joints, relative position commands and a true terminal on a fall."""

from __future__ import annotations

import math

import gymnasium as gym
import mujoco
import numpy as np
import torch
from torch import Tensor

from ._models import _ASSETS, _ModelEnv

__all__ = ["make_env", "TASK_SPEC"]


class _CartPole(_ModelEnv):
    obs_dim = 6
    action_dim = 2

    def __init__(self, n: int, precision: str, seed: int) -> None:
        xml = (_ASSETS / "cart_pole.xml").read_text()
        m = mujoco.MjModel.from_xml_string(xml)
        self._bind(
            xml,
            n,
            precision,
            seed,
            dt=0.0025,
            repeat=16,
            limit=500,
            ncon=64,
            nj=384,
            model=m,
            iterations=20,
        )
        self.single_action_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(2,), dtype=np.float32
        )
        self._initial[:, :2] = self._initial.new_tensor([-0.2, 0.07])
        self._upper = self._initial.new_tensor([4.9, 2 * math.pi])
        self._lo, self._hi = self._initial.new_tensor(m.jnt_range).unbind(-1)
        self.reset(seed=seed)

    def _action_to_ctrl(self, action: Tensor) -> Tensor:
        q = (self._phys_state[:, :2] + 0.1 * action).clamp(self._lo, self._hi)
        return torch.stack((q, torch.zeros_like(q)), 2).flatten(1)

    def _compute_obs(
        self, phys_state: Tensor, xpos: Tensor, xmat: Tensor, con_out: Tensor
    ) -> Tensor:
        q = phys_state[:, :2]
        return torch.cat(
            (
                torch.zeros_like(q),
                (q + self._upper) / (2 * self._upper),
                phys_state[:, 2:],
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
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
        angle = next_state[:, 1].abs()
        speed = next_state[:, 3].abs()
        reward = 1 - angle / torch.pi - 0.005 * speed
        fallen = angle > torch.pi * 0.5
        final = step_count >= self.max_episode_steps
        settled = final & (angle < 0.02) & (speed < 0.05)
        return (
            reward,
            fallen | settled,
            final & ~fallen,
            {
                "success": settled,
                "terminal_observation_mask": final & ~fallen & ~settled,
                "metrics": {
                    "fell": fallen.float(),
                    "angle": angle.detach(),
                    "omega": speed.detach(),
                },
            },
        )


TASK_SPEC = {"hidden": (256, 128)}


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> _CartPole:
    """Build the vectorized environment.

    Args:
        num_envs: Number of parallel worlds.
        precision_mode: Suite adjoint precision preset.
        seed: Initial reset seed.

    Returns:
        Environment on the selected CUDA device.
    """
    return _CartPole(num_envs, precision_mode, seed)
