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

"""Hold position with the ARL Robot 1 multirotor, following the Isaac Lab ARL task."""

# Task and motor equations adapted from Isaac Lab v3.0.0 (BSD-3-Clause).
# Inertial data of ARL Robot 1 from NTNU ARL (BSD-3-Clause).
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

__all__ = ["DiffArlHoverEnv"]


def _rotation(quat: torch.Tensor) -> torch.Tensor:
    """Convert WXYZ quaternions to rotation matrices."""
    w, x, y, z = (quat / quat.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).unflatten(-1, (3, 3))


@register_env("DiffArlHover-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffArlHoverEnv(DifferentiableEnv):
    """Four rotor thrust commands on a free rigid body.

    The policy commands a thrust of ``3 * action + 3`` N per rotor. Each rotor
    follows its command through a first-order speed response that is advanced
    at every physics interval, so the thrust and its direction change inside
    one control step. An episode succeeds at the time limit.
    """

    _supports_replay = True
    _interval_control = True

    #: Roll, pitch and yaw moment per unit thrust of each rotor.
    MOMENT_ARMS: tuple[tuple[float, ...], ...] = (
        (-0.13, -0.13, 0.13, 0.13),
        (-0.13, 0.13, 0.13, -0.13),
        (-0.07, 0.07, -0.07, 0.07),
    )
    #: Range of the rotor spin-up time constant and of the thrust coefficient.
    SPIN_UP: tuple[float, float] = (0.05, 0.08)
    THRUST_COEFFICIENT: tuple[float, float] = (9.26312e-6, 1.826312e-5)
    SPIN_DOWN: float = 0.005
    START_SPEED_SQUARED: float = 40000.0

    def _declare_robot(self, **kwargs: Any) -> Robot:
        robot = self.cfg.robot
        if robot.source is not None or robot.urdf_cfg is not None or robot.fpath:
            raise ValueError("DiffArlHover-v1 owns its multirotor URDF.")
        robot.fpath = str(
            Path(__file__).parents[1]
            / "configs/tasks/classic_control/diff_arl_hover/arl_robot_1.urdf"
        )
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        self.single_action_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(4,), dtype=np.float32
        )
        return self.robot

    def _init_sim_state(self, **kwargs: Any) -> None:
        super()._init_sim_state(**kwargs)
        self._arms = torch.tensor(self.MOMENT_ARMS, device=self.device)
        self._dt = float(self.sim.sim_config.physics_dt)
        self._home = self._executor.initial.history["mujoco_state"].detach().clone()
        with torch.no_grad():
            rng = torch.Generator(device=self.device).manual_seed(0)
            self._state = self._initial_physical_state(
                self._all_env_ids, rng, self._executor.initial
            )
            self._task_state = self._initial_task_state(self._all_env_ids, rng)
            self._obs = self._observe(self._state, self._task_state)

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        if not hasattr(self, "_home"):
            return None
        del ids, base
        draw = 2.0 * torch.rand((self.num_envs, 12), device=self.device, generator=rng)
        draw = draw - 1.0
        half = draw[:, 3:6] * (math.pi / 12.0)
        sr, sp, sy = half.sin().unbind(1)
        cr, cp, cy = half.cos().unbind(1)
        quat = torch.stack(
            (
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ),
            1,
        )
        spin = (draw[:, None, 9:12] @ _rotation(quat)).squeeze(1)
        state = torch.cat(
            (self._home[:, :3] + draw[:, :3], quat, 0.2 * draw[:, 6:9], 0.2 * spin), 1
        )
        return self._functional_state_from_mujoco(state)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        def draw(low: float, high: float) -> torch.Tensor:
            unit = torch.rand((ids.numel(), 4), device=self.device, generator=rng)
            return low + (high - low) * unit

        spin_up = draw(*self.SPIN_UP)
        coefficient = draw(*self.THRUST_COEFFICIENT)
        return {
            "steps": torch.zeros(ids.numel(), device=self.device),
            "action": torch.zeros((ids.numel(), 4), device=self.device),
            "spin_up": spin_up,
            "coefficient": coefficient,
            "thrust": self.START_SPEED_SQUARED * coefficient,
        }

    def _map_interval_action(
        self,
        state: FunctionalSolverState,
        action: torch.Tensor,
        task: dict[str, torch.Tensor],
        interval: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        del interval
        desired = (3.0 * action + 3.0).clamp(0.0, 6.0).clamp(0.1, 10.0)
        coefficient, thrust = task["coefficient"], task["thrust"]
        # Rotors slow down faster than they spin up.
        lag = torch.where(desired < thrust, self.SPIN_DOWN, task["spin_up"])
        rate = 1.0 / (self._dt + lag)
        speed = (thrust / coefficient).clamp_min(0.0).sqrt()
        error = (desired / coefficient).sqrt() - speed
        bound = lambda value: value.clamp(-1.0e5, 1.0e5)
        k1 = bound(rate * error)
        k2 = bound(rate * (error - 0.5 * self._dt * k1))
        k3 = bound(rate * (error - 0.5 * self._dt * k2))
        k4 = bound(rate * (error - self._dt * k3))
        speed = speed + self._dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        thrust = coefficient * speed.square()
        applied = thrust.clamp(0.1, 10.0)
        rot = _rotation(state.history["mujoco_state"][:, 3:7])
        force = rot[:, :, 2] * applied.sum(1, keepdim=True)
        moment = (rot @ (applied @ self._arms.T).unsqueeze(-1)).squeeze(-1)
        wrench = torch.cat((force, moment), 1).unsqueeze(1)
        return {"wrench": wrench}, {**task, "thrust": thrust}

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        x = state.history["mujoco_state"]
        if not hasattr(self, "_home"):
            # The base class previews an observation before the task is set up.
            return x.new_zeros((self.num_envs, 17))
        rot = _rotation(x[:, 3:7])
        return torch.cat(
            (
                x[:, :3] - self._home[:, :3],
                x[:, 4:7],
                x[:, 3:4],
                (x[:, None, 7:10] @ rot).squeeze(1),
                x[:, 10:13],
                task["action"],
            ),
            1,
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
        x = successor.history["mujoco_state"]
        offset = x[:, :3] - self._home[:, :3]
        fell = offset[:, 2] < -3.0
        steps = task["steps"] + 1.0
        timeout = steps >= self.max_episode_steps
        rot = _rotation(x[:, 3:7])
        yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        distance_squared = offset.square().sum(1)
        # The upstream flat-orientation term has a positive weight.
        score = (
            25.0 * torch.exp(-distance_squared / 2.25)
            + rot[:, 2, :2].square().sum(1)
            + 2.0 * torch.exp(-yaw.square())
            + 2.5 * torch.exp(-x[:, 7:10].square().sum(1) / 4.0)
            + 10.0 * torch.exp(-x[:, 10:13].square().sum(1) / 100.0)
        )
        change = (action - task["action"]).square() + action.square()
        cost = 0.05 * change.sum(1) + 5.0 * fell.float()
        next_task = {**task, "steps": steps, "action": action}
        info = {
            "success": (timeout & ~fell).detach(),
            "distance": distance_squared.detach().sqrt(),
        }
        return 0.1 * (score - cost), fell, torch.zeros_like(fell), next_task, info
