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

"""Track a randomized 3D target in free flight without a ground plane."""

from __future__ import annotations

import math
import mujoco
import torch
from torch import Tensor

from ._models import _ASSETS
from ._targets import _TargetEnv

__all__ = ["make_env", "TASK_SPEC"]


class _FreeHover(_TargetEnv):
    obs_dim = 6
    action_dim = 3

    def __init__(self, n: int, precision: str, seed: int) -> None:
        xml = (_ASSETS / "air_hover.xml").read_text()
        self._bind(
            xml,
            n,
            precision,
            seed,
            dt=0.005,
            repeat=4,
            limit=64,
            ncon=64,
            nj=384,
            model=mujoco.MjModel.from_xml_string(xml),
            iterations=100,
        )
        # Reproduce the 5 m square grid used by the original Gym arenas.
        ids = torch.arange(n, device=self.device)
        columns = math.ceil(math.sqrt(n))
        self._xy = 5.0 * torch.stack((ids % columns, ids // columns), 1)
        self._gravity = self._phys_state.new_tensor([0, 0, 9.81])
        self.reset(seed=seed)

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> Tensor:
        state = self._phys_state.new_zeros((count, 13))
        state[:, :2] = self._xy
        state[:, 2] = 0.8
        state[:, 3] = 1.0
        offset = (
            torch.rand(
                (count, 3), device=self.device, generator=self._generator(generator)
            )
            - 0.5
        )
        self._next_target = state[:, :3] + 0.6 * offset
        return state

    def _action_to_ctrl(self, action: Tensor) -> None:
        f = self._gravity + 5.0 * action.clamp(-1, 1)
        self._force = torch.cat((f, torch.zeros_like(f)), 1)[:, None, :]
        return None

    def _compute_obs(
        self, phys_state: Tensor, xpos: Tensor, xmat: Tensor, con_out: Tensor
    ) -> Tensor:
        return torch.cat((phys_state[:, :3] - self.target, phys_state[:, 7:10]), 1)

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
        d2 = (next_state[:, :3] - self.target).square().sum(1)
        v2 = next_state[:, 7:10].square().sum(1)
        reward = -d2 - 0.01 * v2 - 0.001 * action.square().sum(1)
        failure = d2.detach() > 2.25
        return (
            reward,
            failure,
            torch.zeros_like(failure),
            {
                "success": d2.detach() <= 0.05**2,
                "metrics": {"distance": d2.detach().sqrt(), "failure": failure.float()},
            },
        )


TASK_SPEC = {"hidden": (256, 128)}


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> _FreeHover:
    """Build the vectorized environment.

    Args:
        num_envs: Number of parallel worlds.
        precision_mode: Suite adjoint precision preset.
        seed: Initial reset seed.

    Returns:
        Environment on the selected CUDA device.
    """
    return _FreeHover(num_envs, precision_mode, seed)
