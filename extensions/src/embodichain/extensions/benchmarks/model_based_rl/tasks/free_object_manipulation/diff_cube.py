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

# The control, rewards and success test follow IsaacContrib-Lift-Cube-Franka
# in Isaac Lab v3.0.0 (e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4).
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# BSD-3-Clause, see licenses/IsaacLab-BSD-3-Clause.txt.
"""Lift a DexCube with the authored Panda drives and a passive mimic finger."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from embodichain.lab.gym.utils.registration import register_env
from embodichain.utils.math import quat_apply

from ._diff_lift import JointLiftEnv

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffCubeEnv"]


@register_env("DiffCube-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffCubeEnv(JointLiftEnv):
    """Isaac Lab v3 joint-position lift with an ever-hit episode score.

    A policy action is held for two 10 ms physics intervals. The fingers
    have a binary open/close command and no surrogate gradient. A hit does
    not terminate the episode, and success survives a subsequent drop.
    """

    _model = "diff_cube/panda.urdf"
    _observation_dim = 36
    _action_limit = float("inf")
    _joints = tuple(f"panda_joint{i}" for i in range(1, 8)) + (
        "panda_finger_joint1",
        "panda_finger_joint2",
    )

    def _setup_differentiation(self) -> None:
        super()._setup_differentiation()
        self._hand = self.dynamics_view.body_local_index("panda_hand")
        self._home = torch.tensor(
            (0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741, 0.04, 0.04),
            device=self.device,
            dtype=torch.float32,
        )
        self._ee_offset = self._home.new_tensor((0.0, 0.0, 0.1034))
        self._goal_rotation = self._home.new_tensor((0.0, 0.0, 0.0, 1.0))
        self._start = self._home.new_tensor(self.cfg.rigid_object[0].init_pos)

    def _initial_physical_state(
        self, ids: Tensor, rng: torch.Generator | None, base: FunctionalSolverState
    ) -> FunctionalSolverState:
        # A single draw pairs object and goal coordinates across methods.
        u = torch.rand((self.num_envs, 5), generator=rng, device=self.device)
        obj = self._start.expand(self.num_envs, -1).clone()
        obj[:, 0] += 0.2 * u[:, 0] - 0.1
        obj[:, 1] += 0.5 * u[:, 1] - 0.25
        xyz = torch.stack(
            (0.4 + 0.2 * u[:, 2], 0.5 * u[:, 3] - 0.25, 0.25 + 0.25 * u[:, 4]), 1
        )
        self._reset_goal = torch.cat(
            (xyz, self._goal_rotation.expand(self.num_envs, -1)), 1
        )
        return self._reset_state(self._home, obj)

    def _initial_task_state(
        self, ids: Tensor, rng: torch.Generator | None
    ) -> dict[str, Tensor]:
        ticks = self._training_ticks()[ids]
        penalty = self._home.new_full(ticks.shape, -1e-4)
        if self._started:
            penalty = torch.where(
                ticks > 10_000, self._task_state["penalty"][ids], penalty
            )
        return dict(
            training_ticks=ticks,
            penalty=penalty,
            goal=self._reset_goal[ids],
            steps=torch.zeros_like(ticks),
            success=torch.zeros_like(ticks, dtype=torch.bool),
            prev_action=self._home.new_zeros((ids.numel(), 8)),
        )

    def _map_action(
        self, state: FunctionalSolverState, action: Tensor
    ) -> dict[str, Tensor]:
        finger = torch.where(action[:, 7:8] < 0.0, 0.0, self._home[7:8])
        return {"target": torch.cat((self._home[:7] + 0.5 * action[:, :7], finger), 1)}

    def _observe(self, state: FunctionalSolverState, task: dict[str, Tensor]) -> Tensor:
        view = self.dynamics_view
        return torch.cat(
            (
                view.qpos(state)[:, self._q] - self._home,
                view.qvel(state)[:, self._v],
                self._object_position(state),
                task["goal"],
                task["prev_action"],
            ),
            dim=1,
        )

    def _evaluate_transition(
        self,
        previous: FunctionalSolverState,
        action: Tensor,
        successor: FunctionalSolverState,
        task: dict[str, Tensor],
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor], dict[str, Any]]:
        view = self.dynamics_view
        p, quat = view.body_poses(successor, self._hand, origin=self._origins)
        ee = p + quat_apply(quat, self._ee_offset.expand_as(p))
        cube = self._object_position(successor)
        height = cube[:, 2]
        nearest = (cube - ee).norm(dim=1)
        distance = (cube - task["goal"][:, :3]).norm(dim=1)
        lifted = height > 0.04
        hit = lifted & (distance < 0.05)
        success = task["success"] | hit
        rate = (action - task["prev_action"]).square().sum(1)
        speed = view.qvel(successor)[:, self._v].square().sum(1)
        reach = 1.0 - torch.tanh(nearest / 0.1)
        track = lifted * (1.0 - torch.tanh(distance / 0.3))
        fine = lifted * (1.0 - torch.tanh(distance / 0.05))
        penalty = task["penalty"]
        weight = -1e-4 if self._evaluation else penalty
        terms = torch.stack(
            (
                reach,
                lifted.float() * 15.0,
                track * 16.0,
                fine * 5.0,
                rate * weight,
                speed * weight,
            ),
            dim=1,
        )
        reward = terms.sum(dim=1) * self.step_dt
        steps = task["steps"] + 1
        ticks = task["training_ticks"] + int(not self._evaluation)
        terminated = height < -0.05
        truncated = steps >= self.max_episode_steps
        # CurriculumManager changes both costs for every row after a reset.
        # The transition causing the reset is still scored with the old weight.
        if not self._evaluation:
            switch = (ticks > 10_000) & (terminated | truncated).any()
            penalty = torch.where(switch, -0.1, penalty)
        new_task = dict(
            training_ticks=ticks,
            penalty=penalty,
            goal=task["goal"],
            steps=steps,
            success=success,
            prev_action=action,
        )
        info = dict(
            success=success,
            hit=hit,
            lifted=lifted,
            nearest=nearest.detach(),
            distance=distance.detach(),
            mean_z=height.detach(),
            object_quaternion=view.qpos(successor)[
                :, self._object_q + 3 : self._object_q + 7
            ].detach(),
            finite=torch.isfinite(view.mujoco_state(successor)).all(1)
            & torch.isfinite(reward),
        )
        return reward, terminated, truncated, new_task, info
