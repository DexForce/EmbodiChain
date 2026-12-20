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

"""Crazyflie target tracking using body-frame thrust and moments."""

# Task equations adapted from Isaac Lab. See models/IsaacLab_LICENSE.
from __future__ import annotations

from typing import Any
import torch
from torch import Tensor

from ._models import _ASSETS, _ModelEnv, _rot

__all__ = ["make_env", "TASK_SPEC"]


class _QuadHover(_ModelEnv):
    obs_dim = 12
    action_dim = 4

    def __init__(self, n: int, precision: str, seed: int) -> None:
        self._bind(
            (_ASSETS / "quad_hover.xml").read_text(),
            n,
            precision,
            seed,
            dt=0.01,
            repeat=2,
            limit=499,
        )
        self._scale = self._initial.new_tensor([4.0, 4.0, 1.0])
        self._offset = self._initial.new_tensor([-2.0, -2.0, 0.5])
        self.reset(seed=seed)

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> Tensor:
        rng = self._draw_generator(generator)
        # Stagger only the training batch. Evaluation starts at age zero.
        if generator is not None and self.num_envs == 1024:
            self._age = torch.randint(
                0, 500, (count,), device=self.device, generator=rng
            )
        self._target = (
            torch.rand((count, 3), device=self.device, generator=rng) * self._scale
            + self._offset
        )
        return self._initial.clone()

    def _reset_task_buffers(self, reset_mask: Tensor | None) -> None:
        if reset_mask is None:
            self.goal = self._target
            if self.num_envs == 1024:
                self._step_count.copy_(self._age)
        else:
            self.goal = torch.where(reset_mask[:, None], self._target, self.goal)

    def _extra_checkpoint_tensors(self) -> tuple[Tensor, ...]:
        return (self.goal,)

    def _restore_extra_checkpoint_tensors(self, extra: tuple[Tensor, ...]) -> None:
        (self.goal,) = extra

    def _step_wrench(self, phys_state: Tensor) -> Tensor:
        r = _rot(phys_state[:, 3:7])
        u = self._held.clamp(-1.0, 1.0)
        f = r[:, :, 2] * ((1.0 + u[:, :1]) * (0.5 * 1.9 * 0.0282 * 9.81))
        tau = (r @ (0.01 * u[:, 1:, None])).squeeze(-1)
        return torch.cat([f, tau], 1)[:, None, :]

    def _compute_obs(
        self, phys_state: Tensor, xpos: Tensor, xmat: Tensor, con_out: Tensor
    ) -> Tensor:
        x = phys_state
        r = _rot(x[:, 3:7])
        v = (x[:, None, 7:10] @ r).squeeze(1)
        target = ((self.goal - x[:, :3])[:, None, :] @ r).squeeze(1)
        return torch.cat([v, x[:, 10:13], -r[:, 2], target], 1)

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
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
        self._held = None
        o = self._compute_obs(next_state, xpos, xmat, con_out)
        distance = (self.goal - next_state[:, :3]).norm(dim=1)
        reward = (
            -0.05 * o[:, :3].square().sum(1) * 0.02
            - 0.01 * o[:, 3:6].square().sum(1) * 0.02
            + 15 * (1 - torch.tanh(distance / 0.8)) * 0.02
        )
        bad = (next_state[:, 2] < 0.1) | (next_state[:, 2] > 2.0)
        return (
            reward,
            bad,
            torch.zeros_like(bad),
            {
                "success": (~bad) & (distance.detach() <= 0.2),
                "metrics": {"distance": distance.detach()},
            },
        )


TASK_SPEC = {"hidden": (256, 128)}


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> _QuadHover:
    """Build the vectorized environment with the selected suite precision."""
    return _QuadHover(num_envs, precision_mode, seed)
