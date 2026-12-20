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
"""Two right Shadow Hands facing each other, with a shared policy."""

from __future__ import annotations

import torch
from .lab_shadow_approx import Hand, TASK_SPEC

__all__ = ["Handover", "TASK_SPEC", "make_env"]


class Handover(Hand):
    obs_dim = 290
    action_dim = 40
    hands = 2
    max_episode_steps = 450
    control_substeps = 8
    dt = 1 / 480

    def _extra_init(self) -> None:
        self.left_pos = self.q.new_tensor([0.0, -0.64, 0.54])
        self.right_pos = self.q.new_tensor([0.0, -0.36, 0.54])

    def position(self, progress: torch.Tensor) -> torch.Tensor:
        # The low 20 steps encode attempts at the left hand, the next 20 the right.
        return torch.where(progress < 20, self.left_pos, self.right_pos)

    def next_progress(
        self, x: torch.Tensor, progress: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        dist = (x[:, self.nu : self.nu + 3] - self.position(progress)).norm(dim=1)
        near = (dist < 0.1).unsqueeze(-1)
        new = (progress + near.float()).remainder(40)
        return new, ((progress < 20) != (new < 20)).squeeze(-1), dist

    def outcome(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        goal: torch.Tensor,
        progress: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        new, switched, dist = self.next_progress(x, progress)
        # Sum of both agents' 2 exp(-20d), as in the manager implementation.
        return (
            4 * torch.exp(-20 * dist),
            x[:, self.nu + 2] <= 0.24,
            switched,
            new,
            dist,
            dist,
        )

    def next_goal(
        self, goal: torch.Tensor, hit: torch.Tensor, done: torch.Tensor
    ) -> torch.Tensor:
        # Only the position switches; rotation is resampled at episode reset.
        return goal


def make_env(num_envs: int, precision_mode: str = "fp32", seed: int = 0) -> Handover:
    return Handover(num_envs, precision_mode, seed)
