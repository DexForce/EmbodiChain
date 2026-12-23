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

    The default reward adds a smooth penalty for approaching the end of the
    rail to the Isaac Lab reward. ``env.extensions.isaaclab_reward`` leaves it
    out. The optional training cost ``env.extensions.cart_centering``
    discourages large cart speeds and displacement during early exploration.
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

    def _setup_differentiation(self) -> None:
        view = self.dynamics_view
        self._q_cart = view.joint_qpos_index("slider_to_cart")
        self._q_pole = view.joint_qpos_index("cart_to_pole")
        self._v_cart = view.joint_dof_index("slider_to_cart")
        self._v_pole = view.joint_dof_index("cart_to_pole")
        self._cart_wrench_slot = view.body_wrench_slot("cart")
        self._init_span = torch.tensor(
            [1.0, math.pi / 4.0, 0.5, math.pi / 4.0],
            dtype=torch.float32,
            device=self.device,
        )
        extensions = self.cfg.extensions or {}
        self._isaaclab_reward = bool(extensions.get("isaaclab_reward", False))
        self._cart_centering = bool(extensions.get("cart_centering", False))

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        del ids, base
        view = self.dynamics_view
        samples = (
            torch.empty(
                (self.num_envs, 4), dtype=torch.float32, device=self.device
            ).uniform_(-1.0, 1.0, generator=rng)
            * self._init_span
        )
        st = view.empty_mujoco_state()
        st[:, self._q_cart] = samples[:, 0]
        st[:, self._q_pole] = samples[:, 1]
        st[:, view.nq + self._v_cart] = samples[:, 2]
        st[:, view.nq + self._v_pole] = samples[:, 3]
        return self._functional_state_from_mujoco(st)

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        del state
        view = self.dynamics_view
        fy = (self.FORCE_SCALE * action[:, 0]).clamp(-self.MAX_FORCE, self.MAX_FORCE)
        zeros = torch.zeros_like(fy)
        cart_wrench = torch.stack((zeros, fy, zeros, zeros, zeros, zeros), dim=-1)
        return {
            "target": view.zero_targets(dtype=action.dtype),
            "wrench": view.body_wrench_tensor(self._cart_wrench_slot, cart_wrench),
        }

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        del task
        view = self.dynamics_view
        qpos = view.qpos(state)
        qvel = view.qvel(state)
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
        view = self.dynamics_view
        qpos = view.qpos(successor)
        qvel = view.qvel(successor)
        x = qpos[:, self._q_cart]
        raw_angle = qpos[:, self._q_pole]
        speed = qvel[:, self._v_cart]
        omega = qvel[:, self._v_pole]

        angle = torch.atan2(torch.sin(raw_angle), torch.cos(raw_angle))
        term = x.abs() > self.CART_LIMIT
        penalty = angle.square() + 0.01 * speed.abs() + 0.005 * omega.abs()
        reward = 1.0 - 3.0 * term.float() - penalty
        if not self._isaaclab_reward:
            reward = reward - (x.abs() / self.CART_LIMIT).clamp(0.0, 1.0).square()
        reward = reward / 60.0
        if self._cart_centering and not self._isaaclab_reward:
            reward = reward - (0.25 * speed.square() + 1.5 * x.square()) / 60.0

        truncated = torch.zeros_like(term)
        success = (~term) & (angle.abs() < 0.25)
        info: dict[str, Any] = {
            "angle": angle.detach().abs(),
            "success": success.detach(),
        }
        return reward, term, truncated, task, info
