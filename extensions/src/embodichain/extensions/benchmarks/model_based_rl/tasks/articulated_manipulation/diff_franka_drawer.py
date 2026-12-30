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

"""Differentiable Franka joint-position control of the upper Sektion drawer."""

# Task equations adapted from Isaac Lab v3.0.0 (BSD-3-Clause); robot and cabinet
# geometry adapted from MuJoCo Menagerie Panda (Apache-2.0) and IsaacGymEnvs
# (BSD-3-Clause).
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks.articulated_manipulation._diff_drawer_clamp import (
    FRANKA_DRAWER,
    ClampDrawer,
    ClampDrawerCfg,
)
from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.utils.registration import register_env
from embodichain.lab.sim.cfg import (
    NewtonCollisionPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RobotCfg,
)
from embodichain.lab.sim.objects import Robot

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffFrankaDrawerEnv"]

_TASK_CONFIG_DIR = (
    Path(__file__).resolve().parent.parent
    / "configs"
    / "articulated_manipulation"
    / "diff_franka_drawer"
)
_FRANKA_URDF = _TASK_CONFIG_DIR / "franka.urdf"
_SEKTION_URDF = _TASK_CONFIG_DIR / "sektion_cabinet.urdf"


@register_env("DiffFrankaDrawer-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffFrankaDrawerEnv(DifferentiableEnv):
    """Open the upper Sektion cabinet drawer with a Franka arm and its gripper.

    Ported from the Isaac Lab v3 Franka cabinet task onto the managed
    :class:`DifferentiableEnv` contract. The drawer only counts as opened when
    both finger pads hold the handle bar for most of the pull, and the reward
    pays the opening in proportion to that hold (see :class:`ClampDrawer`).
    ``env.extensions.clamp_drawer`` takes the optional reward terms of
    :class:`ClampDrawerCfg`.

    ``env.extensions.isaaclab_reward`` selects the reward of the Isaac Lab
    task, with its hard conditions and without the hold. That reward charges
    arm joint speeds above 0.3 rad/s, which fits the action of the Isaac Lab
    task: ``env.extensions.isaaclab_action`` selects it. The arm action then
    spans the middle 90% of each joint range and the arm target moves 1% of
    the way to it per control step; the gripper is open or shut. The success
    measure stays the same.
    """

    _supports_replay = True

    def _setup_scene(self, **kwargs: Any) -> None:
        if self.cfg.sim_cfg.ground_plane_attrs is None:
            self.cfg.sim_cfg.ground_plane_attrs = RigidBodyPhysicsCfg(
                collision_props=NewtonCollisionPropertiesCfg(
                    condim=3,
                    contype=2,
                    conaffinity=1,
                ),
                material_props=NewtonRigidBodyMaterialCfg(
                    static_friction=1.0,
                    dynamic_friction=1.0,
                    solref=(0.005, 1.0),
                ),
            )
        super()._setup_scene(**kwargs)

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise ValueError(
                "DiffFrankaDrawer-v1 requires managed dynamics differentiation."
            )
        robot_cfg = self.cfg.robot
        assert isinstance(robot_cfg, RobotCfg)
        if (
            robot_cfg.source is not None
            or robot_cfg.urdf_cfg is not None
            or robot_cfg.fpath
        ):
            raise ValueError("DiffFrankaDrawer-v1 owns its Franka URDF.")
        robot_cfg.fpath = str(_FRANKA_URDF)
        return super()._declare_robot(**kwargs)

    def _setup_interactive_objects(self) -> None:
        if len(self.cfg.articulation) != 1 or self.cfg.articulation[0].uid != "sektion":
            raise ValueError(
                "DiffFrankaDrawer-v1 requires a single 'sektion' cabinet articulation."
            )
        cabinet = self.cfg.articulation[0]
        if cabinet.fpath:
            raise ValueError("DiffFrankaDrawer-v1 owns its Sektion cabinet URDF.")
        cabinet.fpath = str(_SEKTION_URDF)
        super()._setup_interactive_objects()

    def _setup_robot(self, **kwargs: Any) -> Robot:
        del kwargs
        self.active_joint_ids = list(range(self.robot.dof))
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(8,), dtype=np.float32
        )
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(31,), dtype=np.float32
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        extensions = self.cfg.extensions or {}
        smoothed = bool(extensions.get("isaaclab_action", False))
        self._clamp = ClampDrawer(
            self,
            FRANKA_DRAWER,
            ClampDrawerCfg.from_dict(extensions.get("clamp_drawer")),
            smoothing=(0.01, 0.9) if smoothed else None,
        )
        # The smoothed arm target is task memory carried between control steps.
        self._interval_control = smoothed
        self._isaaclab_reward = bool(extensions.get("isaaclab_reward", False))

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        del ids, base
        st = self.dynamics_view.empty_mujoco_state()
        st[:, self._clamp.qadr] = self._clamp.initial_joint_positions(rng)
        return self._functional_state_from_mujoco(st)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        del rng
        return self._clamp.initial_task_state(int(ids.numel()))

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        del state
        return self._clamp.map_action(action)

    def _map_interval_action(
        self,
        state: FunctionalSolverState,
        action: torch.Tensor,
        task: dict[str, torch.Tensor],
        interval: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        return self._clamp.map_smoothed_action(state, action, task, interval)

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        return self._clamp.observe(state, task)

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
        reward, terminated, truncated, next_task, info = self._clamp.evaluate(
            previous, action, successor, task
        )
        if self._isaaclab_reward:
            # The Franka task of Isaac Lab weighs the action change by 0.05 and the
            # joint speeds by 5.0. It charges the arm joints 10 per radian outside
            # the middle 90% of their range and 100 per rad/s above 0.3 rad/s.
            reward = self._clamp.isaaclab_reward(
                action,
                successor,
                task,
                action_rate=0.05,
                joint_speed=5.0,
                arm_range=(0.9, 10.0),
                arm_speed=(0.3, 100.0),
            )
        return reward, terminated, truncated, next_task, info
