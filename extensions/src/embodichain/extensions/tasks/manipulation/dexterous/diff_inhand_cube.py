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

"""Differentiable 16-DOF palm-up dexterous hand in-hand cube rotation task."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.utils.registration import register_env
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.lab.sim.objects import Robot
from embodichain.utils.math import matrix_from_quat, quat_apply

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffDexInHandCubeEnv"]

_DEX_HAND_URDF = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "tasks"
    / "manipulation"
    / "dexterous"
    / "diff_inhand_cube"
    / "dex_hand.urdf"
)


@register_env("DiffDexInHandCube-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffDexInHandCubeEnv(DifferentiableEnv):
    """16-DOF palm-up dexterous hand continuous +Z in-hand cube reorientation."""

    _supports_replay = True

    _FINGER_NAMES: tuple[str, ...] = ("east", "north", "west", "south")
    _JOINT_SUFFIXES: tuple[str, ...] = ("abd", "mcp", "pip", "dip")
    _Q_HOLD_PER_FINGER: tuple[float, float, float, float] = (0.0, 0.55, 0.95, 0.75)
    _PALM_TARGET_LOCAL: tuple[float, float, float] = (0.0, 0.0, 0.042)
    _TIP_LOCAL_OFFSET: tuple[float, float, float] = (0.0, 0.0, 0.016)

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise ValueError(
                "DiffDexInHandCube-v1 requires managed dynamics differentiation."
            )
        robot_cfg = self.cfg.robot
        assert isinstance(robot_cfg, RobotCfg)
        if (
            robot_cfg.source is not None
            or robot_cfg.urdf_cfg is not None
            or robot_cfg.fpath
        ):
            raise ValueError(
                "DiffDexInHandCube-v1 owns its 16-DOF dexterous hand URDF."
            )
        robot_cfg.fpath = str(_DEX_HAND_URDF)
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        del kwargs
        self.active_joint_ids = list(range(self.robot.dof))
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(16,), dtype=np.float32
        )
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(75,), dtype=np.float32
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        view = self.dynamics_view
        self._cube_qadr, self._cube_dadr, self._cube_body_local = (
            view.free_joint_addresses()
        )
        hand_names = tuple(
            f"f_{fname}_{suffix}_jnt"
            for fname in self._FINGER_NAMES
            for suffix in self._JOINT_SUFFIXES
        )
        self._hand_qadr = view.joint_qpos_indices(hand_names)
        self._hand_dadr = view.joint_dof_indices(hand_names)
        self._q_hold = torch.tensor(
            list(self._Q_HOLD_PER_FINGER) * len(self._FINGER_NAMES),
            dtype=torch.float32,
            device=self.device,
        )
        self._jnt_low, self._jnt_high = view.joint_limits(hand_names)
        self._ctrl_low, self._ctrl_high = view.position_actuator_limits(hand_names)

        self._dist_body_locals = view.body_local_indices(
            tuple(f"f_{fname}_dist" for fname in self._FINGER_NAMES)
        )
        self._tip_local_offset = torch.tensor(
            self._TIP_LOCAL_OFFSET, dtype=torch.float32, device=self.device
        ).view(1, 1, 3)

        # Per-world palm center positions from fixed mocap root (includes arena_space & Z=0.10).
        self._palm_origins = view.world_origins(0)
        self._palm_target_local = torch.tensor(
            self._PALM_TARGET_LOCAL, dtype=torch.float32, device=self.device
        )

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        del ids, base
        count = self.num_envs
        st = self.dynamics_view.empty_mujoco_state()
        noise = 0.03 * (
            2.0
            * torch.rand(
                (count, 16), dtype=torch.float32, device=self.device, generator=rng
            )
            - 1.0
        )
        st[:, self._hand_qadr] = torch.clamp(
            self._q_hold.unsqueeze(0) + noise, self._jnt_low, self._jnt_high
        )

        cq = self._cube_qadr
        st[:, cq : cq + 3] = self._palm_origins + self._palm_target_local.unsqueeze(0)
        yaw = (
            2.0
            * math.pi
            * torch.rand(
                (count,), dtype=torch.float32, device=self.device, generator=rng
            )
            - math.pi
        )
        st[:, cq + 3] = torch.cos(0.5 * yaw)
        st[:, cq + 6] = torch.sin(0.5 * yaw)
        return self._functional_state_from_mujoco(st)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        del rng
        count = int(ids.numel())
        return {
            "prev_action": torch.zeros(
                (count, 16), dtype=torch.float32, device=self.device
            ),
            "cum_rot_z": torch.zeros((count,), dtype=torch.float32, device=self.device),
        }

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        del state
        a = action.clamp(-1.0, 1.0)
        target_16 = torch.clamp(
            self._q_hold.unsqueeze(0) + 0.45 * a, self._ctrl_low, self._ctrl_high
        )
        return {"target": target_16}

    def _body_kinematics(
        self, state: FunctionalSolverState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        view = self.dynamics_view
        cube_pos_palm, cube_quat = view.body_poses(
            state, self._cube_body_local, origin=self._palm_origins
        )
        cube_mat = matrix_from_quat(cube_quat)

        cd = self._cube_dadr
        omega_local = view.qvel(state)[:, cd + 3 : cd + 6]
        cube_omega = torch.einsum("bij,bj->bi", cube_mat, omega_local)

        dist_pos_palm, dist_quat = view.body_poses(
            state, self._dist_body_locals, origin=self._palm_origins
        )
        tip_palm = dist_pos_palm + quat_apply(
            F.normalize(dist_quat, dim=-1, eps=1.0e-8),
            self._tip_local_offset.expand_as(dist_pos_palm),
        )
        return cube_pos_palm, cube_mat, cube_omega, tip_palm

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        view = self.dynamics_view
        B = self.num_envs
        q_hand = view.qpos(state)[:, self._hand_qadr] - self._q_hold.unsqueeze(0)
        qvel = view.qvel(state)
        qd_hand = 0.1 * qvel[:, self._hand_dadr]

        cube_pos_palm, cube_mat, cube_omega, tip_palm = self._body_kinematics(state)
        cube_pos_rel = cube_pos_palm - self._palm_target_local.unsqueeze(0)
        cube_rot6d = cube_mat[:, :, :2].reshape(B, 6)
        cd = self._cube_dadr
        cube_v_lin = qvel[:, cd : cd + 3]
        tip_rel = (tip_palm - cube_pos_palm.unsqueeze(1)).reshape(B, 12)

        return torch.cat(
            (
                q_hand,
                qd_hand,
                cube_pos_rel,
                cube_rot6d,
                cube_v_lin,
                cube_omega,
                tip_rel,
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
        del previous
        a = action.clamp(-1.0, 1.0)
        cube_pos_palm, _, cube_omega, tip_palm = self._body_kinematics(successor)
        omega_x = cube_omega[:, 0]
        omega_y = cube_omega[:, 1]
        omega_z = cube_omega[:, 2]

        tip_rel = tip_palm - cube_pos_palm.unsqueeze(1)
        tip_dists = torch.sqrt((tip_rel * tip_rel).sum(dim=-1) + 1.0e-8)
        pos_err = cube_pos_palm - self._palm_target_local.unsqueeze(0)

        r_spin = 2.0 * torch.tanh(omega_z / 2.0) + 0.4 * omega_z.clamp(-2.0, 3.0)
        omega_xy_sq = omega_x * omega_x + omega_y * omega_y
        # Pseudo-Huber tilt-spin penalty: matches -0.12 * omega_xy^2 at small
        # rates while bounding extreme transient flick spikes.
        r_tilt = -0.96 * (torch.sqrt(1.0 + omega_xy_sq / 4.0) - 1.0)
        r_pos = -25.0 * (pos_err * pos_err).sum(dim=-1)
        r_tip = -3.0 * ((tip_dists - 0.036) ** 2).mean(dim=-1)
        r_act = -0.04 * ((a - task["prev_action"]) ** 2).mean(dim=-1) - 0.01 * (
            a * a
        ).mean(dim=-1)
        reward = r_spin + r_tilt + r_pos + r_tip + r_act + 0.5

        cube_xy = cube_pos_palm[:, :2]
        cube_z = cube_pos_palm[:, 2]
        terminated = (cube_z < 0.015) | ((cube_xy * cube_xy).sum(dim=-1) > 0.065**2)
        truncated = torch.zeros_like(terminated)

        control_dt = float(self.cfg.sim_cfg.physics_dt) * int(
            self.cfg.sim_steps_per_control
        )
        cum_rot_z = task["cum_rot_z"] + omega_z.detach() * control_dt
        next_task = {"prev_action": a, "cum_rot_z": cum_rot_z}
        info: dict[str, Any] = {
            "omega_z": omega_z.detach(),
            "cum_rot_z": cum_rot_z,
            "cube_dist": torch.linalg.vector_norm(pos_err, dim=-1).detach(),
            "success": ((cum_rot_z >= 1.57) & (~terminated)).detach(),
        }
        return reward, terminated, truncated, next_task, info
