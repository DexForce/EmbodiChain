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

"""Free-body target tracking with either FK velocity commands or DexUni forces."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.utils.registration import register_env

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim.objects import Robot

__all__ = ["DifferentiableHoverEnv"]


@register_env(
    "DifferentiableHoverFK-v0", supports_rl=True, supports_handwritten_demo=False
)
@register_env(
    "DifferentiableHover-v0", supports_rl=True, supports_handwritten_demo=False
)
class DifferentiableHoverEnv(DifferentiableEnv):
    """Track a randomized target with a unit-mass, freely translating body.

    The policy observes position error and linear velocity. Actions specify
    velocities for FK or residual forces around gravity compensation for DexUni.
    """

    _supports_replay = True

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode not in (
            "kinematics",
            "dynamics",
        ):
            raise ValueError("Hover requires a kinematics or dynamics transition.")
        robot = self.cfg.robot
        if robot.source is not None or robot.urdf_cfg is not None or robot.fpath:
            raise ValueError("Hover owns its single-body URDF.")
        robot.fpath = str(
            Path(__file__).parents[1]
            / "configs/tasks/classic_control/differentiable_hover/body.urdf"
        )
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        self.single_action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(3,), dtype=np.float32
        )
        self._hover_force = torch.tensor([0.0, 0.0, 9.81], device=self.device)
        return self.robot

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator
    ) -> dict[str, torch.Tensor]:
        origin = self._executor.initial.physical["body_q"][ids, :3]
        offset = torch.rand((ids.numel(), 3), device=self.device, generator=rng) - 0.5
        return {"target": origin + 0.6 * offset}

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        command = action.clamp(-1, 1)
        if self.cfg.differentiation.mode == "dynamics":
            force = self._hover_force + 5.0 * command
            return {
                "wrench": torch.cat((force, torch.zeros_like(force)), dim=-1).unsqueeze(
                    1
                )
            }
        q = state.physical["joint_q"].view(self.num_envs, 7)
        return {
            "joint_q": torch.cat(
                (q[:, :3] + command * self.step_dt, q[:, 3:]), dim=-1
            ).flatten(),
            "joint_qd": torch.cat(
                (command, torch.zeros_like(command)), dim=-1
            ).flatten(),
        }

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        error = state.physical["body_q"][:, :3] - task["target"]
        return torch.cat((error, state.physical["body_qd"][:, :3]), dim=-1)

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
        distance_sq = (
            (successor.physical["body_q"][:, :3] - task["target"]).square().sum(-1)
        )
        speed_sq = successor.physical["body_qd"][:, :3].square().sum(-1)
        reward = -distance_sq - 0.01 * speed_sq - 0.001 * action.square().sum(-1)
        failure = distance_sq.detach() > 2.25
        return reward, failure, torch.zeros_like(failure), task, {"fail": failure}
