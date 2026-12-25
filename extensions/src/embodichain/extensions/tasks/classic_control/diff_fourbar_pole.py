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

"""Swing up and balance a passive pole mounted on a closed-loop four-bar linkage."""

# Task equations adapted from Isaac Lab v3.0.0 (BSD-3-Clause).
from __future__ import annotations

import math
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

__all__ = ["DiffFourbarPoleEnv"]

_FOURBAR_URDF = (
    Path(__file__).resolve().parent.parent
    / "configs"
    / "tasks"
    / "classic_control"
    / "diff_fourbar_pole"
    / "fourbar_pole.urdf"
)


@register_env("DiffFourbarPole-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffFourbarPoleEnv(DifferentiableEnv):
    """Swing up and hold an inverted pole mounted on a parallelogram four-bar linkage.

    Ported from the Isaac Lab v3 ``FourbarPoleSwingup`` task onto the managed
    :class:`DifferentiableEnv` contract. The rocker's lower pin closes the
    kinematic loop to ``ground_link`` via a native MuJoCo ``mjEQ_CONNECT``
    equality constraint differentiated analytically by DexUni's ``pure_mujoco``
    GPU adjoint.

    The reward is identical to the Isaac Lab task (scaled by control ``dt``):
    ``cos(pole) - 0.01 * |pole_vel| - 0.05 * |crank_vel| - 0.01 * action^2``.
    Episodes run strictly until timeout (5 s = 300 control steps) and succeed
    when ``cos(pole) > 0.9`` is held consecutively for the final 0.5 s.
    """

    _supports_replay = True

    TORQUE_SCALE: float = 50.0
    EFFORT_LIMIT: float = 400.0
    SUCCESS_COS_THRESHOLD: float = 0.9
    SUCCESS_HOLD_TIME_S: float = 0.5

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise ValueError(
                "DiffFourbarPole-v1 requires managed dynamics differentiation."
            )
        robot_cfg = self.cfg.robot
        if (
            robot_cfg.source is not None
            or robot_cfg.urdf_cfg is not None
            or robot_cfg.fpath
        ):
            raise ValueError("DiffFourbarPole-v1 owns its URDF.")
        robot_cfg.fpath = str(_FOURBAR_URDF)
        robot = super()._declare_robot(**kwargs)
        from dexsim.spawn import NewtonEqualityDesc, NewtonSceneDesc, SceneDesc

        # Close the parallelogram loop: rocker link frame sits at the top pivot
        # (coupler_to_rocker), so its bottom pin lies at (0, 0, -0.5) in rocker
        # coordinates and meets ground_link at (0, +0.2, 0) at q = 0.
        self.sim._spawn_scene.builder.add_scene(
            SceneDesc(
                newton=NewtonSceneDesc(
                    equalities=[
                        NewtonEqualityDesc(
                            name="rocker_to_ground",
                            equality_type=0,
                            object1="rocker",
                            object2="ground_link",
                            data=(0.0, 0.0, -0.5),
                            solref=(0.004, 1.0),
                            solimp=(0.95, 0.99, 0.001, 0.5, 2.0),
                        )
                    ]
                )
            )
        )
        return robot

    def _setup_robot(self, **kwargs: Any) -> Robot:
        del kwargs
        bound = self.EFFORT_LIMIT / self.TORQUE_SCALE
        self.single_action_space = gym.spaces.Box(
            -bound, bound, shape=(1,), dtype=np.float32
        )
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(5,), dtype=np.float32
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        view = self.dynamics_view
        self._q_crank = view.joint_qpos_index("ground_to_crank")
        self._q_coupler = view.joint_qpos_index("crank_to_coupler")
        self._q_pole = view.joint_qpos_index("coupler_to_pole")
        self._q_rocker = view.joint_qpos_index("coupler_to_rocker")
        self._v_crank = view.joint_dof_index("ground_to_crank")
        self._v_coupler = view.joint_dof_index("crank_to_coupler")
        self._v_pole = view.joint_dof_index("coupler_to_pole")
        self._v_rocker = view.joint_dof_index("coupler_to_rocker")
        self._crank_slot = view.body_wrench_slot("crank")
        self._bodies = view.num_movable_bodies
        self._control_dt = self.cfg.sim_steps_per_control * float(
            self.sim.sim_config.physics_dt
        )
        self._hold_steps = max(1, round(self.SUCCESS_HOLD_TIME_S / self._control_dt))

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        del ids, base
        view = self.dynamics_view
        st = view.empty_mujoco_state()
        draw = (
            torch.rand(
                (self.num_envs, 4),
                dtype=torch.float32,
                device=self.device,
                generator=rng,
            )
            * 2.0
            - 1.0
        )
        crank_q = draw[:, 0] * (0.25 * math.pi)
        crank_v = draw[:, 1] * 0.5
        pole_q = draw[:, 2] * math.pi
        pole_v = draw[:, 3] * 0.5

        # Exact parallelogram kinematics: coupler stays horizontal (-crank_q)
        # while rocker stays parallel to crank (+crank_q).
        st[:, self._q_crank] = crank_q
        st[:, self._q_coupler] = -crank_q
        st[:, self._q_rocker] = crank_q
        st[:, self._q_pole] = pole_q
        st[:, view.nq + self._v_crank] = crank_v
        st[:, view.nq + self._v_coupler] = -crank_v
        st[:, view.nq + self._v_rocker] = crank_v
        st[:, view.nq + self._v_pole] = pole_v
        return self._functional_state_from_mujoco(st)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        del rng
        return {"upright_steps": torch.zeros(ids.numel(), device=self.device)}

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        del state
        torque = (self.TORQUE_SCALE * action[:, 0]).clamp(
            -self.EFFORT_LIMIT, self.EFFORT_LIMIT
        )
        # ground_link is fixed, and ground_to_crank rotates about +x, so an +x
        # body torque on crank is identical to the joint effort on ground_to_crank.
        wrench = action.new_zeros((self.num_envs, self._bodies, 6))
        wrench[:, self._crank_slot, 3] = torque
        return {"wrench": wrench}

    def reference_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        """Return the motor command the source MuJoCo model takes for ``action``."""
        return (self.TORQUE_SCALE * action).clamp(-self.EFFORT_LIMIT, self.EFFORT_LIMIT)

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        del task
        view = self.dynamics_view
        qpos = view.qpos(state)
        qvel = view.qvel(state)
        pole_q = qpos[:, self._q_pole]
        return torch.stack(
            (
                torch.cos(pole_q),
                torch.sin(pole_q),
                qvel[:, self._v_pole],
                qpos[:, self._q_crank],
                qvel[:, self._v_crank],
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
        view = self.dynamics_view
        qpos = view.qpos(successor)
        qvel = view.qvel(successor)
        cos_pole = torch.cos(qpos[:, self._q_pole])
        pole_vel = qvel[:, self._v_pole]
        crank_vel = qvel[:, self._v_crank]

        upright = cos_pole > self.SUCCESS_COS_THRESHOLD
        upright_steps = torch.where(
            upright,
            task["upright_steps"] + 1.0,
            torch.zeros_like(task["upright_steps"]),
        )
        reward = (
            cos_pole
            - 0.01 * pole_vel.abs()
            - 0.05 * crank_vel.abs()
            - 0.01 * action.square().sum(dim=-1)
        ) * self._control_dt
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        info = {
            "success": (upright_steps >= self._hold_steps).detach(),
            "pole_cos": cos_pole.detach(),
        }
        next_task = {"upright_steps": upright_steps.detach()}
        return (
            reward,
            terminated,
            torch.zeros_like(terminated),
            next_task,
            info,
        )
