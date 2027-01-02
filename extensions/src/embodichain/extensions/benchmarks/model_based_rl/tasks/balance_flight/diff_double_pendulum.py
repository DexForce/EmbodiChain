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

"""Keep a cart double pendulum upright, following the Isaac Lab cart double pendulum task."""

# Task equations adapted from Isaac Lab v3.0.0 (BSD-3-Clause).
from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks._smooth_reward import (
    bound_charge,
    soft_bound,
    soft_gate,
)
from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.utils.registration import register_env

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim.objects import Robot

__all__ = ["DiffCartDoublePendulumEnv"]


def _wrap(angle: torch.Tensor) -> torch.Tensor:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@register_env(
    "DiffCartDoublePendulum-v1", supports_rl=True, supports_handwritten_demo=False
)
class DiffCartDoublePendulumEnv(DifferentiableEnv):
    """One policy drives the cart force and the elbow torque of a double pendulum.

    Isaac Lab trains this task with one agent per actuator and identical
    rewards. This environment exposes both actions to a single policy and adds
    the two identical rewards. An episode succeeds when it reaches the time
    limit with both links within 15 degrees of upright for the last second.

    The default reward replaces the hard upright bonus of the Isaac Lab reward
    with a soft gate and adds a smooth penalty for approaching the end of the
    rail. ``env.extensions.isaaclab_reward`` selects the Isaac Lab reward.

    ``env.extensions.bound_charge`` prices the two termination bounds for
    methods that learn from the reward gradient alone. A terminated episode
    loses the reward of its remaining steps, which that gradient does not show.
    With the option, each step is charged for moving the cart towards the end
    of the rail or the first link towards horizontal and refunded for moving
    back (see :func:`~embodichain.extensions.benchmarks.model_based_rl.tasks._smooth_reward.bound_charge`),
    so in the discounted return of the learner an episode that ends on a bound
    pays what the reward of one balanced episode, charged on its last step,
    would cost, whatever path it took. ``discount`` has to be the discount of
    that learner: the plain sum of the charges is not that amount.
    """

    _supports_replay = True

    CART_FORCE: float = 100.0
    ELBOW_TORQUE: float = 50.0
    EFFORT_LIMIT: float = 400.0
    CART_LIMIT: float = 3.0
    UPRIGHT: float = math.pi / 12

    def _declare_robot(self, **kwargs: Any) -> Robot:
        robot = self.cfg.robot
        if robot.source is not None or robot.urdf_cfg is not None or robot.fpath:
            raise ValueError("DiffCartDoublePendulum-v1 owns its URDF.")
        robot.fpath = str(
            Path(__file__).parents[1]
            / "configs/balance_flight/diff_double_pendulum/cart_double_pendulum.urdf"
        )
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        self.single_action_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(2,), dtype=np.float32
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        view = self.dynamics_view
        self._cart, self._pole, self._pendulum = (
            view.body_wrench_slot("cart"),
            view.body_wrench_slot("pole"),
            view.body_wrench_slot("pendulum"),
        )
        self._bodies = view.num_movable_bodies
        self._control_dt = self.cfg.sim_steps_per_control * float(
            self.sim.sim_config.physics_dt
        )
        self._required = round(1.0 / self._control_dt)
        options = (self.cfg.extensions or {}).get("bound_charge")
        unknown = set(options or {}) - {"discount"}
        if unknown:
            raise ValueError(f"Unknown bound_charge options: {sorted(unknown)}.")
        self._charge_discount = (
            None if options is None else float(options.get("discount", 1.0))
        )
        # Reward of an episode that stays balanced: four unit terms per step, paid
        # to both agents.
        self._stake = 8.0 * self._control_dt * int(self.cfg.max_episode_steps)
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
        state = self.dynamics_view.empty_mujoco_state()
        draw = torch.rand((self.num_envs, 2), device=self.device, generator=rng)
        state[:, 1:3] = (2.0 * draw - 1.0) * (math.pi / 4)
        return self._functional_state_from_mujoco(state)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        del rng
        zeros = torch.zeros(ids.numel(), device=self.device)
        return {"steps": zeros, "upright_steps": zeros.clone()}

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        del state
        force = (self.CART_FORCE * action[:, 0]).clamp(
            -self.EFFORT_LIMIT, self.EFFORT_LIMIT
        )
        torque = (self.ELBOW_TORQUE * action[:, 1]).clamp(
            -self.EFFORT_LIMIT, self.EFFORT_LIMIT
        )
        # The differentiable step takes drive targets and body wrenches. The rail runs
        # along world y and both hinges turn about world x, so a force on the cart and
        # an equal and opposite torque pair on the two links equal the joint efforts.
        wrench = action.new_zeros((self.num_envs, self._bodies, 6))
        wrench[:, self._cart, 1] = force
        wrench[:, self._pendulum, 3] = torque
        wrench[:, self._pole, 3] = -torque
        return {"wrench": wrench}

    def reference_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        """Return the motor commands the source MuJoCo model takes for ``action``."""
        scale = action.new_tensor((self.CART_FORCE, self.ELBOW_TORQUE))
        return (scale * action).clamp(-self.EFFORT_LIMIT, self.EFFORT_LIMIT)

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        del task
        x, pole, elbow, speed, pole_rate, elbow_rate = self.dynamics_view.mujoco_state(
            state
        ).unbind(1)
        pole, elbow = _wrap(pole), _wrap(elbow)
        # Cart agent first, then pendulum agent. The observed sum is not re-wrapped.
        return torch.stack(
            (x, speed, pole, pole_rate, pole + elbow, elbow, elbow_rate), 1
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
        x, pole, elbow, speed, pole_rate, elbow_rate = self.dynamics_view.mujoco_state(
            successor
        ).unbind(1)
        terminated = (x.abs() > self.CART_LIMIT) | (pole.abs() > math.pi / 2)
        charge = None
        if self._charge_discount is not None:
            before = self.dynamics_view.mujoco_state(previous)
            discount = self._charge_discount
            charge = self._stake * (
                bound_charge(
                    before[:, 0].abs(), x.abs(), 0.0, self.CART_LIMIT, discount
                )
                + bound_charge(
                    before[:, 1].abs(), pole.abs(), 0.0, math.pi / 2, discount
                )
            )
        steps = task["steps"] + 1.0
        timeout = steps >= self.max_episode_steps
        pole, tip = _wrap(pole), _wrap(pole + elbow)
        upright = (pole.abs() <= self.UPRIGHT) & (tip.abs() <= self.UPRIGHT)
        upright_steps = torch.where(
            upright, task["upright_steps"] + 1.0, torch.zeros_like(steps)
        )
        if self._isaaclab_reward:
            standing = upright.float()
            edge = torch.zeros_like(standing)
        else:
            standing = soft_gate(pole.abs(), self.UPRIGHT, 0.0) * soft_gate(
                tip.abs(), self.UPRIGHT, 0.0
            )
            edge = soft_bound(x.abs(), 0.0, self.CART_LIMIT)
        fell = terminated.float()
        shared = (
            (1.0 - fell)
            - 2.0 * fell
            + pole.cos()
            + tip.cos()
            - 0.01 * speed.abs()
            - 0.01 * pole_rate.abs()
            - 0.01 * (pole_rate + elbow_rate).abs()
            + standing
            - edge
            - 0.01 * action.square().sum(1)
        ) * self._control_dt
        info = {
            "success": (
                timeout & ~terminated & (upright_steps >= self._required)
            ).detach(),
            "tip_angle": tip.detach().abs(),
        }
        next_task = {"steps": steps, "upright_steps": upright_steps.detach()}
        # Both agents of the original task receive this same reward.
        reward = shared + shared
        if charge is not None:
            reward = reward - charge
        return (
            reward,
            terminated,
            torch.zeros_like(terminated),
            next_task,
            info,
        )
