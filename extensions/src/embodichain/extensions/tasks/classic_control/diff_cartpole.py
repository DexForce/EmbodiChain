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

"""Differentiable force-controlled CartPole balancing task (Isaac Lab v3 equations)."""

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
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.lab.sim.objects import Robot

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffCartPoleEnv"]

_CARTPOLE_URDF = (
    Path(__file__).resolve().parent.parent
    / "configs"
    / "tasks"
    / "classic_control"
    / "diff_cartpole"
    / "cartpole.urdf"
)


@register_env("DiffCartPole-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffCartPoleEnv(DifferentiableEnv):
    """Balance a passive pole with a single cart force on differentiable DexUni MuJoCo.

    Ported from the Isaac Lab v3 CartPole formulation onto the managed
    :class:`DifferentiableEnv` contract so ``embodichain train-rl`` runs paired
    CG-SHAC, eager SHAC, AHAC, and PPO on the exact same scene.
    """

    _supports_replay = True

    FORCE_SCALE: float = 100.0
    MAX_FORCE: float = 400.0
    CART_LIMIT: float = 3.0

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise ValueError(
                "DiffCartPole-v1 requires managed dynamics differentiation."
            )
        robot_cfg = self.cfg.robot
        assert isinstance(robot_cfg, RobotCfg)
        if (
            robot_cfg.source is not None
            or robot_cfg.urdf_cfg is not None
            or robot_cfg.fpath
        ):
            raise ValueError("DiffCartPole-v1 owns its CartPole URDF.")
        robot_cfg.fpath = str(_CARTPOLE_URDF)
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        del kwargs
        self.active_joint_ids = list(range(self.robot.dof))
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32
        )
        return self.robot

    @staticmethod
    def _resolve_mj_id(mj_model: Any, obj_type: int, count: int, name: str) -> int:
        import mujoco

        exact = int(mujoco.mj_name2id(mj_model, obj_type, name))
        if exact >= 0:
            return exact
        matches = [
            idx
            for idx in range(count)
            if (full := mujoco.mj_id2name(mj_model, obj_type, idx) or "") == name
            or full.endswith(f"_{name}")
            or full.endswith(f"/{name}")
            or f"/{name}_" in full
        ]
        if len(matches) != 1:
            names = [mujoco.mj_id2name(mj_model, obj_type, i) for i in range(count)]
            raise KeyError(
                f"Expected unique match for {name!r}, found {matches} in {names}"
            )
        return matches[0]

    def _init_sim_state(self, **kwargs: Any) -> None:
        super()._init_sim_state(**kwargs)
        import mujoco

        service = self._executor.service
        assert service is not None
        mj_model = service.adjoint._model
        self._nq = int(mj_model.nq)
        self._nv = int(mj_model.nv)
        self._nu = int(mj_model.nu)
        self._n_mov_bodies = int(mj_model.nbody) - 1

        j_cart = self._resolve_mj_id(
            mj_model, mujoco.mjtObj.mjOBJ_JOINT, int(mj_model.njnt), "slider_to_cart"
        )
        j_pole = self._resolve_mj_id(
            mj_model, mujoco.mjtObj.mjOBJ_JOINT, int(mj_model.njnt), "cart_to_pole"
        )
        self._q_cart = int(mj_model.jnt_qposadr[j_cart])
        self._q_pole = int(mj_model.jnt_qposadr[j_pole])
        self._v_cart = int(mj_model.jnt_dofadr[j_cart])
        self._v_pole = int(mj_model.jnt_dofadr[j_pole])

        cart_body = self._resolve_mj_id(
            mj_model, mujoco.mjtObj.mjOBJ_BODY, int(mj_model.nbody), "cart"
        )
        self._cart_wrench_slot = cart_body - 1
        self._init_span = torch.tensor(
            [1.0, math.pi / 4.0, 0.5, math.pi / 4.0],
            dtype=torch.float32,
            device=self.device,
        )

        with torch.no_grad():
            preview_rng = torch.Generator(device=self.device).manual_seed(0)
            custom_phys = self._initial_physical_state(
                self._all_env_ids, preview_rng, self._executor.initial
            )
            if custom_phys is not None:
                self._state = custom_phys
            self._task_state = self._initial_task_state(self._all_env_ids, preview_rng)
            self._obs = self._observe(self._state, self._task_state)

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        if not hasattr(self, "_q_cart"):
            return None
        del ids, base
        samples = (
            torch.empty(
                (self.num_envs, 4), dtype=torch.float32, device=self.device
            ).uniform_(-1.0, 1.0, generator=rng)
            * self._init_span
        )
        st = torch.zeros(
            (self.num_envs, self._nq + self._nv),
            dtype=torch.float32,
            device=self.device,
        )
        st[:, self._q_cart] = samples[:, 0]
        st[:, self._q_pole] = samples[:, 1]
        st[:, self._nq + self._v_cart] = samples[:, 2]
        st[:, self._nq + self._v_pole] = samples[:, 3]
        return self._functional_state_from_mujoco(st)

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        del state
        fy = (self.FORCE_SCALE * action[:, 0]).clamp(-self.MAX_FORCE, self.MAX_FORCE)
        zeros = torch.zeros_like(fy)
        cart_wrench = torch.stack((zeros, fy, zeros, zeros, zeros, zeros), dim=-1)
        wrench = torch.zeros(
            (self.num_envs, self._n_mov_bodies, 6),
            dtype=action.dtype,
            device=action.device,
        )
        wrench[:, self._cart_wrench_slot, :] = cart_wrench
        target = torch.zeros(
            (self.num_envs, self._nu),
            dtype=action.dtype,
            device=action.device,
        )
        return {"target": target, "wrench": wrench}

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        del task
        if not hasattr(self, "_nq"):
            return torch.zeros(
                (self.num_envs, 4), dtype=torch.float32, device=self.device
            )
        mj = state.history["mujoco_state"]
        qpos = mj[:, : self._nq]
        qvel = mj[:, self._nq :]
        return torch.stack(
            (
                qpos[:, self._q_cart],
                qpos[:, self._q_pole],
                qvel[:, self._v_cart],
                qvel[:, self._v_pole],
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
        del previous, action
        mj = successor.history["mujoco_state"]
        qpos = mj[:, : self._nq]
        qvel = mj[:, self._nq :]
        x = qpos[:, self._q_cart]
        raw_angle = qpos[:, self._q_pole]
        speed = qvel[:, self._v_cart]
        omega = qvel[:, self._v_pole]

        angle = torch.atan2(torch.sin(raw_angle), torch.cos(raw_angle))
        term = x.abs() > self.CART_LIMIT
        penalty = angle.square() + 0.01 * speed.abs() + 0.005 * omega.abs()
        edge = (x.abs() / self.CART_LIMIT).clamp(0.0, 1.0).square()
        reward = (1.0 - 3.0 * term.float() - penalty - edge) / 60.0

        truncated = torch.zeros_like(term)
        success = (~term) & (angle.abs() < 0.25)
        info: dict[str, Any] = {
            "angle": angle.detach().abs(),
            "success": success.detach(),
        }
        return reward, term, truncated, task, info
