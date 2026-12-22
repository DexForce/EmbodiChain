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

"""18-DOF quadruped agile velocity tracking on differentiable DexUni MuJoCo."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.utils.registration import register_env
from embodichain.lab.sim.cfg import (
    NewtonCollisionPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
)
from embodichain.utils.math import matrix_from_quat, quat_wxyz_to_xyzw

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim.objects import Robot

__all__ = ["DiffQuadrupedTrackEnv"]


@register_env(
    "DiffQuadrupedTrack-v1", supports_rl=True, supports_handwritten_demo=False
)
class DiffQuadrupedTrackEnv(DifferentiableEnv):
    """18-DOF floating-base quadruped agile forward velocity tracking task.

    Tracks a 1.2 m/s forward velocity command with 12 PD-actuated leg joints
    and spherical feet on a flat plane via DexUni MuJoCo analytic adjoints.
    """

    _supports_replay = True

    NOMINAL_Z: float = 0.305
    NOMINAL_ABD: float = 0.0
    NOMINAL_HIP: float = 0.55
    NOMINAL_KNEE: float = -0.95
    TARGET_VX: float = 1.2
    TARGET_Z: float = 0.28

    def _setup_scene(self, **kwargs: Any) -> None:
        if self.cfg.sim_cfg.ground_plane_attrs is None:
            self.cfg.sim_cfg.ground_plane_attrs = RigidBodyPhysicsCfg(
                collision_props=NewtonCollisionPropertiesCfg(condim=3),
                material_props=NewtonRigidBodyMaterialCfg(
                    static_friction=0.9,
                    dynamic_friction=0.9,
                    solref=(0.025, 1.0),
                    solimp=(0.9, 0.95, 0.004, 0.5, 2.0),
                ),
            )
        super()._setup_scene(**kwargs)

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise ValueError(
                "DiffQuadrupedTrack-v1 requires managed dynamics differentiation."
            )
        robot = self.cfg.robot
        if robot.source is not None or robot.urdf_cfg is not None or robot.fpath:
            raise ValueError("DiffQuadrupedTrack-v1 owns its 18-DOF quadruped URDF.")
        robot.fpath = str(
            Path(__file__).parents[2]
            / "configs/tasks/locomotion/velocity/diff_quadruped/quadruped.urdf"
        )
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        self.single_action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(12,), dtype=np.float32
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        view = self.dynamics_view
        self._root_qadr, self._root_dadr, _ = view.free_joint_addresses()

        joint_names = view.controlled_joints
        if len(joint_names) != 12:
            raise RuntimeError(
                f"DiffQuadrupedTrack-v1 expected 12 controlled_joints, found {len(joint_names)}."
            )
        self._act_qadr = view.joint_qpos_indices(joint_names)
        self._act_dadr = view.joint_dof_indices(joint_names)
        self._jnt_low_act, self._jnt_high_act = view.joint_limits(joint_names)
        self._ctrl_low, self._ctrl_high = view.position_actuator_limits(joint_names)

        q_nom_act: list[float] = []
        act_scale: list[float] = []
        for idx, jname in enumerate(joint_names):
            c_lo = float(self._ctrl_low[idx].item())
            c_hi = float(self._ctrl_high[idx].item())
            if jname.endswith("_hip_j"):
                qn, desired_scale = self.NOMINAL_HIP, 0.60
            elif jname.endswith("_knee"):
                qn, desired_scale = self.NOMINAL_KNEE, 0.65
            elif jname.endswith("_abd"):
                qn, desired_scale = self.NOMINAL_ABD, 0.35
            else:
                raise RuntimeError(f"Unexpected actuated joint name: {jname!r}")

            margin = min(c_hi - qn, qn - c_lo)
            if margin <= 0.0:
                raise RuntimeError(
                    f"Nominal angle {qn} outside range [{c_lo}, {c_hi}] for {jname}."
                )
            q_nom_act.append(qn)
            act_scale.append(min(desired_scale, 0.92 * margin))

        self._q_nom_act = torch.tensor(
            q_nom_act, dtype=torch.float32, device=self.device
        )
        self._act_scale = torch.tensor(
            act_scale, dtype=torch.float32, device=self.device
        )

        q0 = view.qpos0
        q0[self._root_qadr : self._root_qadr + 3] = torch.tensor(
            [0.0, 0.0, self.NOMINAL_Z], dtype=torch.float32, device=self.device
        )
        q0[self._root_qadr + 3 : self._root_qadr + 7] = torch.tensor(
            [1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device
        )
        q0[self._act_qadr] = self._q_nom_act
        self._base_qpos = q0

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        del ids, base
        st = self.dynamics_view.empty_mujoco_state()
        qpos = st[:, : self.dynamics_view.nq]
        qvel = st[:, self.dynamics_view.nq :]
        qpos[:] = self._base_qpos.unsqueeze(0)

        q_noise = 0.02 * torch.randn(
            (self.num_envs, 12),
            generator=rng,
            dtype=torch.float32,
            device=self.device,
        )
        qpos[:, self._act_qadr] = torch.clamp(
            self._q_nom_act.unsqueeze(0) + q_noise,
            self._jnt_low_act.unsqueeze(0) + 0.05,
            self._jnt_high_act.unsqueeze(0) - 0.05,
        )
        qvel[:, self._act_dadr] = 0.05 * torch.randn(
            (self.num_envs, 12),
            generator=rng,
            dtype=torch.float32,
            device=self.device,
        )
        return self._functional_state_from_mujoco(st)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        del rng
        count = int(ids.numel())
        return {
            "prev_action": torch.zeros(
                (count, 12), dtype=torch.float32, device=self.device
            ),
            "ep_vx_sum": torch.zeros(count, dtype=torch.float32, device=self.device),
        }

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        del state
        a = action.clamp(-1.0, 1.0)
        q_tgt = torch.clamp(
            self._q_nom_act.unsqueeze(0) + self._act_scale.unsqueeze(0) * a,
            self._ctrl_low.unsqueeze(0),
            self._ctrl_high.unsqueeze(0),
        )
        return {"target": q_tgt}

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        view = self.dynamics_view
        qpos = view.qpos(state)
        qvel = view.qvel(state)

        z = qpos[:, self._root_qadr + 2 : self._root_qadr + 3]
        r_trunk = matrix_from_quat(
            quat_wxyz_to_xyzw(qpos[:, self._root_qadr + 3 : self._root_qadr + 7])
        )
        g_local = -r_trunk[:, 2, :]

        v_lin_world = qvel[:, self._root_dadr : self._root_dadr + 3]
        v_lin_body = torch.einsum("bji,bj->bi", r_trunk, v_lin_world)
        omega_body = qvel[:, self._root_dadr + 3 : self._root_dadr + 6]

        q_rel = qpos[:, self._act_qadr] - self._q_nom_act.unsqueeze(0)
        dq_scaled = 0.1 * qvel[:, self._act_dadr]

        return torch.cat(
            (z, g_local, v_lin_body, omega_body, q_rel, dq_scaled, task["prev_action"]),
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
        view = self.dynamics_view
        qpos = view.qpos(successor)
        qvel = view.qvel(successor)

        z = qpos[:, self._root_qadr + 2]
        r_trunk = matrix_from_quat(
            quat_wxyz_to_xyzw(qpos[:, self._root_qadr + 3 : self._root_qadr + 7])
        )
        r22 = r_trunk[:, 2, 2]

        v_lin_world = qvel[:, self._root_dadr : self._root_dadr + 3]
        v_lin_body = torch.einsum("bji,bj->bi", r_trunk, v_lin_world)
        vx = v_lin_body[:, 0]
        vy = v_lin_body[:, 1]

        omega_body = qvel[:, self._root_dadr + 3 : self._root_dadr + 6]
        wx = omega_body[:, 0]
        wy = omega_body[:, 1]
        wz = omega_body[:, 2]

        q_j = qpos[:, self._act_qadr]

        r_vel = 2.0 * torch.exp(-(((vx - self.TARGET_VX) / 0.6) ** 2)) + 1.0 * vx.clamp(
            -0.5, 1.8
        )
        r_drift = -0.3 * (vy**2) - 0.15 * (wz**2)
        r_upright = (
            0.6 * r22 - 4.0 * ((z - self.TARGET_Z) ** 2) - 0.25 * (wx**2 + wy**2)
        )
        r_reg = -0.05 * ((q_j - self._q_nom_act.unsqueeze(0)) ** 2).mean(
            dim=-1
        ) - 0.02 * ((a - task["prev_action"]) ** 2).mean(dim=-1)

        terminated = (z < 0.14) | (r22 < 0.35)
        truncated = torch.zeros_like(terminated)
        r_alive = 0.5 * (~terminated).to(r_vel.dtype)

        reward = r_vel + r_drift + r_upright + r_reg + r_alive

        ep_vx_sum = task["ep_vx_sum"] + vx.detach()
        step_count = (self._elapsed_steps + 1).clamp_min(1).to(vx.dtype)
        ep_mean_vx = ep_vx_sum / step_count
        success = (
            (ep_mean_vx > 0.8) & (z > 0.20) & (r22 > 0.75) & (~terminated)
        ).detach()

        next_task = {
            "prev_action": a,
            "ep_vx_sum": ep_vx_sum,
        }
        info: dict[str, Any] = {
            "success": success,
            "vx": vx.detach(),
            "ep_mean_vx": ep_mean_vx.detach(),
            "height": z.detach(),
        }
        return reward, terminated, truncated, next_task, info
