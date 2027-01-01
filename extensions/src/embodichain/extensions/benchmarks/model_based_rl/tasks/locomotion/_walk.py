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

"""Shared run-forward task of the ant and humanoid, following Isaac Lab locomotion."""

# Task equations adapted from Isaac Lab v3.0.0 (BSD-3-Clause).
from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import gymnasium as gym
import numpy as np
import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks._smooth_reward import (
    soft_bound,
    soft_gate,
)
from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.sim.cfg import (
    NewtonCollisionPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
)

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim.objects import Robot

__all__ = ["DiffWalkEnv"]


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


class DiffWalkEnv(DifferentiableEnv):
    """Run toward a far target along world x with a floating-base walker.

    A subclass names its URDF, the joints in policy order and the drive target
    per unit action. An episode starts with every joint within ``RESET_ANGLE``
    of the rest pose and ``RESET_RATE`` of rest, and ends early when the torso
    drops below ``FLOOR``. It succeeds when it reaches the time limit at least
    ``ADVANCE`` metres further along world x than it started.

    ``env.extensions.isaaclab_reward`` selects the reward of the Isaac Lab
    task. The default reward differs from it in three places, so that it has a
    gradient where the Isaac Lab reward is flat: the upright bonus is a soft
    gate, a torso below its standing height is penalized before it reaches
    ``FLOOR``, and progress weighs ``PROGRESS`` instead of 1. The ant also
    weighs the joint power differently (``POWER_COST``).
    """

    _supports_replay = True

    URDF: ClassVar[str]
    JOINTS: ClassVar[tuple[str, ...]]
    #: Drive target for a unit action, per joint.
    COMMAND: ClassVar[tuple[float, ...]]
    #: Relative motor strength, per joint, used by the power and limit costs.
    GEAR: ClassVar[tuple[float, ...]]
    REST: ClassVar[tuple[float, ...]]
    FLOOR: ClassVar[float]
    ALIVE: ClassVar[float]
    FALL_PENALTY: ClassVar[float]
    EFFORT_COST: ClassVar[float]
    POWER_COST: ClassVar[float]
    #: Weight of the joint power in the Isaac Lab reward.
    ISAACLAB_POWER_COST: ClassVar[float]
    LIMIT_COST: ClassVar[float]
    LIMIT_START: ClassVar[float]
    TURN_RATE_SCALE: ClassVar[float]
    JOINT_RATE_SCALE: ClassVar[float]
    TARGET: ClassVar[tuple[float, float]] = (1000.0, 0.0)
    #: Weight of the speed towards the target in the default reward.
    PROGRESS: ClassVar[float] = 2.0
    #: Distance along world x that counts as running, about 1 m/s over the episode.
    ADVANCE: ClassVar[float] = 15.0
    #: Largest reset offset of a joint angle [rad] and of a joint rate [rad/s].
    RESET_ANGLE: ClassVar[float] = 0.2
    RESET_RATE: ClassVar[float] = 0.1

    def _setup_scene(self, **kwargs: Any) -> None:
        if self.cfg.sim_cfg.ground_plane_attrs is None:
            self.cfg.sim_cfg.ground_plane_attrs = RigidBodyPhysicsCfg(
                collision_props=NewtonCollisionPropertiesCfg(condim=3),
                material_props=NewtonRigidBodyMaterialCfg(
                    static_friction=1.0,
                    dynamic_friction=1.0,
                    solref=(0.02, 1.0),
                    solimp=(0.9, 0.95, 0.001, 0.5, 2.0),
                ),
            )
        super()._setup_scene(**kwargs)

    def _declare_robot(self, **kwargs: Any) -> Robot:
        robot = self.cfg.robot
        if robot.source is not None or robot.urdf_cfg is not None or robot.fpath:
            raise ValueError(f"{type(self).__name__} owns its URDF.")
        robot.fpath = str(Path(__file__).parents[1] / "configs" / self.URDF)
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        self.single_action_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(len(self.JOINTS),), dtype=np.float32
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        view = self.dynamics_view
        self._nq = view.nq
        self._qadr = view.joint_qpos_indices(self.JOINTS)
        self._dadr = self._nq + view.joint_dof_indices(self.JOINTS)
        self._lo, self._hi = view.joint_limits(self.JOINTS)
        # Drive target column of each declared actuator, taken from its joint. The
        # view resolves position drives only and the ant uses velocity drives, so
        # the actuator-to-joint table is read from the compiled model.
        service = self._executor.service
        model = service.adjoint._model
        joints = [int(model.jnt_qposadr[j]) for j in range(model.njnt)]
        declared = self.cfg.differentiation.actuator_names
        actuators = [service.param_spec.actuator_names.index(a) for a in declared]
        address = self._qadr.tolist()
        self._column = torch.tensor(
            [address.index(joints[int(model.actuator_trnid[a, 0])]) for a in actuators],
            device=self.device,
        )
        new = lambda values: torch.tensor(values, device=self.device)
        self._command, self._gear = new(self.COMMAND), new(self.GEAR)
        self._goal = new(self.TARGET)
        self._control_dt = self.cfg.sim_steps_per_control * float(
            self.sim.sim_config.physics_dt
        )
        home = view.mujoco_state(self._state).detach().clone()
        home[:, self._qadr] = new(self.REST)
        # A host float: reading a tensor element is not allowed in a captured step.
        self._stand_height = float(home[0, 2])
        self._home = home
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
        # Isaac Lab offsets every joint angle and rate uniformly at reset and
        # clamps the angles to the joint range. The root starts at rest.
        draw = torch.rand(
            (self.num_envs, 2, len(self.JOINTS)), device=self.device, generator=rng
        )
        offset = 2.0 * draw - 1.0
        home = self._home.clone()
        angle = home[:, self._qadr] + self.RESET_ANGLE * offset[:, 0]
        home[:, self._qadr] = angle.clamp(self._lo, self._hi)
        home[:, self._dadr] = self.RESET_RATE * offset[:, 1]
        return self._functional_state_from_mujoco(home)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        del rng
        zeros = lambda *shape: torch.zeros(shape, device=self.device)
        return {
            "steps": zeros(ids.numel()),
            "action": zeros(ids.numel(), len(self.JOINTS)),
        }

    def reference_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        """Return the motor commands the source MuJoCo model takes for ``action``."""
        return action.clamp(-1.0, 1.0)

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        del state
        target = action.clamp(-1.0, 1.0) * self._command
        return {"target": target[:, self._column]}

    def _features(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        rot = _rotation(x[:, 3:7])
        away = self._goal - (x[:, :2] - self._home[:, :2])
        distance = away.norm(dim=1)
        heading = (rot[:, :2, 0] * away).sum(1) / distance.clamp_min(1.0e-9)
        joint = 2.0 * (x[:, self._qadr] - self._lo) / (self._hi - self._lo) - 1.0
        return rot, away, distance, heading, joint

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        x = self.dynamics_view.mujoco_state(state)
        rot, away, _, heading, joint = self._features(x)
        yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        roll = torch.atan2(rot[:, 2, 1], rot[:, 2, 2])
        bearing = torch.atan2(away[:, 1], away[:, 0]) - yaw
        bearing = (bearing + math.pi) % (2 * math.pi) - math.pi
        speed = x[:, self._nq : self._nq + 6]
        return torch.cat(
            (
                x[:, 2:3],
                (speed[:, None, :3] @ rot).squeeze(1),
                speed[:, 3:] * self.TURN_RATE_SCALE,
                torch.stack((yaw, roll, bearing, rot[:, 2, 2], heading), 1),
                joint,
                x[:, self._dadr] * self.JOINT_RATE_SCALE,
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
        x = self.dynamics_view.mujoco_state(successor)
        start = self.dynamics_view.mujoco_state(previous)
        rot, away, distance, heading, joint = self._features(x)
        _, away_before, before, _, _ = self._features(start)
        # Distance covered towards the goal, ``before - distance``, written
        # without subtracting two kilometre-scale numbers: in single precision
        # that difference only resolves 0.06 mm, which hides small changes.
        moved = x[:, :2] - start[:, :2]
        progress = (moved * (away_before + away)).sum(1) / (before + distance)
        progress = progress / self._control_dt
        height = x[:, 2]
        fell = height < self.FLOOR
        steps = task["steps"] + 1.0
        timeout = steps >= self.max_episode_steps
        power = (action * x[:, self._dadr] * self._gear).abs().sum(1)
        over = ((joint.abs() - self.LIMIT_START) / (1.0 - self.LIMIT_START)).relu()
        if self._isaaclab_reward:
            power_cost = self.ISAACLAB_POWER_COST
            score = (
                progress
                + self.ALIVE * (~fell).float()
                + 0.1 * (rot[:, 2, 2] > 0.93).float()
                + 0.5 * (heading / 0.8).clamp_max(1.0)
            )
        else:
            power_cost = self.POWER_COST
            upright = soft_gate(rot[:, 2, 2], 0.93, 1.0)
            score = (
                self.PROGRESS * progress
                + self.ALIVE * (~fell).float()
                - self.ALIVE * soft_bound(height, self._stand_height, self.FLOOR)
                + 0.1 * upright
                + 0.5 * (heading / 0.8).clamp_max(1.0)
            )
        cost = (
            self.EFFORT_COST * action.square().sum(1)
            + power_cost * power
            + self.LIMIT_COST * (over * self._gear).sum(1)
        )
        reward = (score - cost) * self._control_dt - self.FALL_PENALTY * fell.float()
        next_task = {"steps": steps, "action": action}
        forward = (x[:, 0] - self._home[:, 0]).detach()
        info = {
            "success": timeout & ~fell & (forward >= self.ADVANCE),
            "height": height.detach(),
            "forward": forward,
        }
        return reward, fell, torch.zeros_like(fell), next_task, info
