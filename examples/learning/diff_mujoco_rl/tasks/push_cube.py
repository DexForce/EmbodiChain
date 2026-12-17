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

"""Push a free cube with a ball on two orthogonal prismatic rails."""

from __future__ import annotations

import mujoco
import torch
from torch import Tensor

from ._models import _ASSETS
from ._targets import _TargetEnv

__all__ = ["make_env", "TASK_SPEC"]


class _BallPush(_TargetEnv):
    obs_dim = 10
    action_dim = 2
    minimum = 0.10

    def __init__(self, n: int, precision: str, seed: int) -> None:
        xml = (_ASSETS / "push_cube.xml").read_text()
        self._bind(
            xml,
            n,
            precision,
            seed,
            dt=0.005,
            repeat=4,
            limit=100,
            ncon=64,
            nj=384,
            model=mujoco.MjModel.from_xml_string(xml),
            iterations=100,
        )
        m = self.mj_model
        if (self.nq, self.nv) != (9, 8) or list(m.jnt_type) != [0, 2, 2]:
            raise ValueError("Expected a free cube followed by two slide joints")
        self._mask = torch.zeros((1, self.nb_mov, 1), device=self.device)
        self._mask[0, int(m.jnt_bodyid[-1]) - 1, 0] = 1.0
        self.reset(seed=seed)

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> Tensor:
        u = torch.rand(
            (count, 5), device=self.device, generator=self._generator(generator)
        )
        box = (u[:, :2] - 0.5) * 0.2
        theta = (u[:, 2] - 0.5) * 0.9
        direction = torch.stack((theta.cos(), theta.sin()), 1)
        tip = box - direction * (0.081 + 0.003 * u[:, 3:4])
        self._next_target = box + direction * (self.minimum + 0.10 * u[:, 4:5])
        state = u.new_zeros((count, 17))
        state[:, :2] = box
        state[:, 2] = 0.05
        state[:, 3] = (0.5 * theta).cos()
        state[:, 6] = (0.5 * theta).sin()
        state[:, 7:9] = tip
        return state

    def _action_to_ctrl(self, action: Tensor) -> None:
        desired = 0.36 * action / action.norm(dim=1, keepdim=True).clamp_min(1.0)
        force = 20.0 * (desired - self._phys_state[:, 15:17])
        force = force / (force.norm(dim=1, keepdim=True) / 6.0).clamp_min(1.0)
        self._force = (
            torch.cat((force, torch.zeros_like(force), torch.zeros_like(force)), 1)[
                :, None, :
            ]
            * self._mask
        )
        return None

    def _compute_obs(
        self, phys_state: Tensor, xpos: Tensor, xmat: Tensor, con_out: Tensor
    ) -> Tensor:
        x = phys_state
        return torch.cat(
            (
                x[:, :2] - self.target,
                x[:, 7:9] - x[:, :2],
                x[:, 9:11],
                x[:, 15:17],
                x[:, 6:7],
                x[:, 14:15],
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
        # Release references to the previous policy graph before changing streams.
        self._force = None
        distance = (next_state[:, :2] - self.target).norm(dim=1)
        gap = (next_state[:, 7:9] - next_state[:, :2]).norm(dim=1)
        reward = -distance - 0.02 * gap - 0.0001 * action.square().sum(1)
        done = torch.zeros_like(reward, dtype=torch.bool)
        return (
            reward,
            done,
            done,
            {
                "success": distance.detach() < 0.05,
                "metrics": {"distance": distance.detach()},
            },
        )


TASK_SPEC = {"hidden": (256, 128)}


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> _BallPush:
    """Build the vectorized environment.

    Args:
        num_envs: Number of parallel worlds.
        precision_mode: Suite adjoint precision preset.
        seed: Initial reset seed.

    Returns:
        Environment on the selected CUDA device.
    """
    return _BallPush(num_envs, precision_mode, seed)
