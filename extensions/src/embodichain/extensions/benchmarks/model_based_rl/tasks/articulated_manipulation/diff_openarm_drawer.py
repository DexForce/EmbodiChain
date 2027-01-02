# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Differentiable OpenArm joint-position control of the lower Sektion drawer."""

# Task equations adapted from Isaac Lab v3.0.0 (BSD-3-Clause); robot and cabinet
# geometry adapted from OpenArm (Apache-2.0) and IsaacGymEnvs (BSD-3-Clause).
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks.articulated_manipulation._diff_drawer_clamp import (
    OPENARM_DRAWER,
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
from embodichain.utils.math import matrix_from_quat

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffOpenArmDrawerEnv"]

_TASK_CONFIG_DIR = (
    Path(__file__).resolve().parent.parent
    / "configs"
    / "articulated_manipulation"
    / "diff_openarm_drawer"
)
_OPENARM_URDF = _TASK_CONFIG_DIR / "openarm.urdf"
_SEKTION_URDF = _TASK_CONFIG_DIR / "sektion_cabinet.urdf"


def _soft_gate(
    value: torch.Tensor,
    threshold: float,
    ideal: float,
) -> torch.Tensor:
    """Smooth sigmoid counterpart of an Isaac Lab threshold gate."""
    width = (ideal - threshold) / 4.0
    return torch.sigmoid((value - threshold) / width)


@register_env("DiffOpenArmDrawer-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffOpenArmDrawerEnv(DifferentiableEnv):
    """Open the lower Sektion cabinet drawer with a 7-DOF OpenArm + parallel gripper.

    Ported from the Isaac Lab v3 OpenArm drawer formulation onto the managed
    :class:`DifferentiableEnv` contract so ``embodichain train-rl`` runs paired
    CG-SHAC, eager SHAC, AHAC, and PPO on the exact same scene.

    ``env.extensions.clamp_drawer`` (a mapping of :class:`ClampDrawerCfg`
    fields, possibly empty) selects the clamp-and-pull variant: the drawer only
    counts as opened with both finger pads holding the handle bar. Without that
    key the task is unchanged.

    The default reward replaces the hard conditions of the Isaac Lab reward
    with sigmoid gates. ``env.extensions.isaaclab_reward`` selects the Isaac
    Lab reward, with or without ``clamp_drawer``, and changes nothing else.
    """

    _supports_replay = True

    _ARM_JOINT_NAMES: tuple[str, ...] = (
        "openarm_joint1",
        "openarm_joint2",
        "openarm_joint3",
        "openarm_joint4",
        "openarm_joint5",
        "openarm_joint6",
        "openarm_joint7",
        "openarm_finger_joint1",
        "openarm_finger_joint2",
    )
    _HOME_VALUES: tuple[float, ...] = (
        1.57,
        0.0,
        -1.57,
        1.57,
        0.0,
        0.0,
        0.0,
        0.044,
        0.044,
    )
    _RESET_SOFT_SCALE: float = 0.5
    _TCP_OFFSET_Z: float = 0.1931 - 0.003
    _HANDLE_ORIGIN_XZ: tuple[float, float] = (0.222, 0.005)
    _FINGER_HEIGHT: float = 0.075
    _FINGER_Y: float = 0.005
    _OPENING: float = 0.044
    _APERTURE: float = 0.088
    DRAWER_TRAVEL: float = 0.3
    SUCCESS_OPENING: float = 0.225  # 75% of the 0.30 m drawer rail stop.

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
                "DiffOpenArmDrawer-v1 requires managed dynamics differentiation."
            )
        robot_cfg = self.cfg.robot
        assert isinstance(robot_cfg, RobotCfg)
        if (
            robot_cfg.source is not None
            or robot_cfg.urdf_cfg is not None
            or robot_cfg.fpath
        ):
            raise ValueError("DiffOpenArmDrawer-v1 owns its OpenArm URDF.")
        robot_cfg.fpath = str(_OPENARM_URDF)
        return super()._declare_robot(**kwargs)

    def _setup_interactive_objects(self) -> None:
        if len(self.cfg.articulation) != 1 or self.cfg.articulation[0].uid != "sektion":
            raise ValueError(
                "DiffOpenArmDrawer-v1 requires a single 'sektion' cabinet articulation."
            )
        cabinet = self.cfg.articulation[0]
        if cabinet.fpath:
            raise ValueError("DiffOpenArmDrawer-v1 owns its Sektion cabinet URDF.")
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
        view = self.dynamics_view
        self._arm_qadr = view.joint_qpos_indices(self._ARM_JOINT_NAMES)
        self._arm_dadr = view.joint_dof_indices(self._ARM_JOINT_NAMES)
        self._drawer_qadr = view.joint_qpos_index("drawer_bottom_joint")
        self._drawer_dadr = view.joint_dof_index("drawer_bottom_joint")

        self._home = torch.tensor(
            self._HOME_VALUES, dtype=torch.float32, device=self.device
        )
        lo, hi = view.joint_limits(self._ARM_JOINT_NAMES)
        mid = 0.5 * (lo + hi)
        span = self._RESET_SOFT_SCALE * (hi - lo)
        self._reset_lo = mid - span
        self._reset_hi = mid + span

        self._hand_body = view.body_local_index("openarm_link7")
        self._left_body = view.body_local_index("openarm_left_finger")
        self._right_body = view.body_local_index("openarm_right_finger")
        self._drawer_body = view.body_local_index("drawer_bottom")

        options = (self.cfg.extensions or {}).get("clamp_drawer")
        self._clamp: ClampDrawer | None = (
            None
            if options is None
            else ClampDrawer(self, OPENARM_DRAWER, ClampDrawerCfg.from_dict(options))
        )
        self._isaaclab_reward = bool(
            (self.cfg.extensions or {}).get("isaaclab_reward", False)
        )

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        del ids, base
        delta = torch.empty(
            (self.num_envs, 9), dtype=torch.float32, device=self.device
        ).uniform_(-0.1, 0.1, generator=rng)
        q_arm = (self._home + delta).clamp(min=self._reset_lo, max=self._reset_hi)
        st = self.dynamics_view.empty_mujoco_state()
        st[:, self._arm_qadr] = q_arm
        return self._functional_state_from_mujoco(st)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        del rng
        if self._clamp is not None:
            return self._clamp.initial_task_state(int(ids.numel()))
        return {
            "prev_action": torch.zeros(
                (int(ids.numel()), 8), dtype=torch.float32, device=self.device
            )
        }

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        del state
        if self._clamp is not None:
            return self._clamp.map_action(action)
        a = action.clamp(-1.0, 1.0)
        arm_cmd = self._home[:7] + a[:, :7]
        fingers = 0.5 * self._OPENING * (1.0 + a[:, 7:8])
        return {"target": torch.cat((arm_cmd, fingers, fingers), dim=-1)}

    def _body_pos_rot(
        self, state: FunctionalSolverState, local_body: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos, quat = self.dynamics_view.body_poses(state, local_body)
        return pos, matrix_from_quat(quat)

    def _handle_offset(
        self,
        hand_p: torch.Tensor,
        hand_r: torch.Tensor,
        drawer_p: torch.Tensor,
        drawer_r: torch.Tensor,
    ) -> torch.Tensor:
        tcp = hand_p + self._TCP_OFFSET_Z * hand_r[:, :, 2]
        handle = (
            drawer_p
            + self._HANDLE_ORIGIN_XZ[0] * drawer_r[:, :, 0]
            + self._HANDLE_ORIGIN_XZ[1] * drawer_r[:, :, 2]
        )
        return handle - tcp

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        view = self.dynamics_view
        qpos = view.qpos(state)
        qvel = view.qvel(state)
        hand_p, hand_r = self._body_pos_rot(state, self._hand_body)
        drawer_p, drawer_r = self._body_pos_rot(state, self._drawer_body)
        offset = self._handle_offset(hand_p, hand_r, drawer_p, drawer_r)
        return torch.cat(
            (
                qpos[:, self._arm_qadr] - self._home,
                qvel[:, self._arm_dadr],
                qpos[:, self._drawer_qadr : self._drawer_qadr + 1],
                qvel[:, self._drawer_dadr : self._drawer_dadr + 1],
                offset,
                task["prev_action"],
            ),
            dim=-1,
        )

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
        if self._clamp is not None:
            reward, terminated, truncated, next_task, info = self._clamp.evaluate(
                previous, action, successor, task
            )
            if self._isaaclab_reward:
                reward = self._clamp.isaaclab_reward(action, successor, task)
            return reward, terminated, truncated, next_task, info
        del previous
        view = self.dynamics_view
        qpos = view.qpos(successor)
        qvel = view.qvel(successor)
        drawer = qpos[:, self._drawer_qadr]
        q_arm = qpos[:, self._arm_qadr]
        v_arm = qvel[:, self._arm_dadr]

        hand_p, hand_r = self._body_pos_rot(successor, self._hand_body)
        left_p, left_r = self._body_pos_rot(successor, self._left_body)
        right_p, right_r = self._body_pos_rot(successor, self._right_body)
        drawer_p, drawer_r = self._body_pos_rot(successor, self._drawer_body)

        offset = self._handle_offset(hand_p, hand_r, drawer_p, drawer_r)
        distance2 = offset.square().sum(dim=-1)
        distance = torch.sqrt(distance2 + 1.0e-12)

        # Align hand Z with drawer Y and hand X with -drawer Z (Isaac Lab handle frame).
        z_align = (hand_r[:, :, 2] * drawer_r[:, :, 1]).sum(dim=-1)
        a_align = -(hand_r[:, :, 0] * drawer_r[:, :, 2]).sum(dim=-1)
        orient = 0.5 * (z_align * z_align.abs() + a_align * a_align.abs())

        handle_z = drawer_p[:, 2] + self._HANDLE_ORIGIN_XZ[1]
        left_z = (
            left_p[:, 2]
            + self._FINGER_HEIGHT * left_r[:, 2, 2]
            - self._FINGER_Y * left_r[:, 2, 1]
        )
        right_z = (
            right_p[:, 2]
            + self._FINGER_HEIGHT * right_r[:, 2, 2]
            + self._FINGER_Y * right_r[:, 2, 1]
        )
        if self._isaaclab_reward:
            near = (distance <= 0.2).float()
            around = ((right_z < handle_z) & (left_z > handle_z)).float()
            close = (distance <= 0.03).float()
            stages = 0.5 * (drawer > 0.01).float() + around * (
                (drawer > 0.2).float() + (drawer > 0.3).float()
            )
        else:
            half = 0.5 * self._APERTURE
            near = _soft_gate(distance, 0.2, 0.0)
            around = _soft_gate(handle_z - right_z, 0.0, half) * _soft_gate(
                left_z - handle_z, 0.0, half
            )
            close = _soft_gate(distance, 0.03, 0.0)
            stages = 0.5 * _soft_gate(drawer, 0.01, 0.4) + around * (
                _soft_gate(drawer, 0.2, 0.4) + _soft_gate(drawer, 0.3, 0.4)
            )
        reach = (1.0 + near) / (1.0 + distance2).square()
        approach = around * (
            0.08 - (left_z - handle_z).abs() - (right_z - handle_z).abs()
        )
        grasp = close * (self._APERTURE - q_arm[:, 7] - q_arm[:, 8])
        score = (
            2.0 * reach
            + 0.5 * orient
            + 5.0 * approach
            + 0.125 * around
            + 0.5 * grasp
            + 7.5 * (1.0 + around) * drawer
            + stages
        )
        a = action.clamp(-1.0, 1.0)
        cost = 0.01 * (a - task["prev_action"]).square().sum(
            dim=-1
        ) + 0.0001 * v_arm.square().sum(dim=-1)
        reward = (score - cost) / 60.0

        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        truncated = torch.zeros_like(terminated)
        next_task = {"prev_action": a}
        opened = drawer >= self.SUCCESS_OPENING
        grasped = around > 0.5
        info: dict[str, Any] = {
            "opening": drawer.detach(),
            "handle_grasp": grasped.float().detach(),
            "strict_success": (opened & grasped).detach(),
            "success": opened.detach(),
        }
        return reward, terminated, truncated, next_task, info
