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

import copy
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import gymnasium as gym
import numpy as np
import torch

from embodichain.extensions.tasks.utils.smooth_reward import soft_bound, soft_gate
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

    A subclass names its URDF, the joints in policy order, the drive target per
    unit action and the feet whose incoming wrench is observed. An episode ends
    early when the torso drops below ``FLOOR`` and succeeds at the time limit.
    """

    _supports_replay = True

    URDF: ClassVar[str]
    JOINTS: ClassVar[tuple[str, ...]]
    #: Drive target for a unit action, per joint.
    COMMAND: ClassVar[tuple[float, ...]]
    #: Relative motor strength, per joint, used by the power and limit costs.
    GEAR: ClassVar[tuple[float, ...]]
    REST: ClassVar[tuple[float, ...]]
    FEET: ClassVar[tuple[str, ...]]
    #: Sensor frame of each foot in its link frame, as WXYZ quaternions.
    FOOT_FRAMES: ClassVar[tuple[tuple[float, float, float, float], ...]]
    #: Sensor origin offset along the foot link z axis.
    FOOT_OFFSET: ClassVar[float] = 0.0
    FLOOR: ClassVar[float]
    ALIVE: ClassVar[float]
    FALL_PENALTY: ClassVar[float]
    EFFORT_COST: ClassVar[float]
    POWER_COST: ClassVar[float]
    LIMIT_COST: ClassVar[float]
    LIMIT_START: ClassVar[float]
    TURN_RATE_SCALE: ClassVar[float]
    JOINT_RATE_SCALE: ClassVar[float]
    WRENCH_SCALE: ClassVar[float]
    TARGET: ClassVar[tuple[float, float]] = (1000.0, 0.0)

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
        robot.fpath = str(Path(__file__).parents[1] / "configs/tasks" / self.URDF)
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        self.single_action_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(len(self.JOINTS),), dtype=np.float32
        )
        return self.robot

    def _init_sim_state(self, **kwargs: Any) -> None:
        super()._init_sim_state(**kwargs)
        import mujoco

        service = self._executor.service
        model = service.adjoint._model

        def find(kind: Any, count: int, name: str) -> int:
            names = [mujoco.mj_id2name(model, kind, i) or "" for i in range(count)]
            (match,) = [i for i, n in enumerate(names) if n.endswith(f"_{name}")]
            return match

        joints = [find(mujoco.mjtObj.mjOBJ_JOINT, model.njnt, j) for j in self.JOINTS]
        self._nq = int(model.nq)
        self._qadr = torch.tensor(model.jnt_qposadr[joints], device=self.device)
        self._dadr = self._nq + torch.tensor(
            model.jnt_dofadr[joints], device=self.device
        )
        lo, hi = torch.tensor(
            model.jnt_range[joints], dtype=torch.float32, device=self.device
        ).unbind(-1)
        self._lo, self._hi = lo, hi
        # Drive target column of each declared actuator, taken from its joint.
        declared = self.cfg.differentiation.actuator_names
        actuators = [service.param_spec.actuator_names.index(a) for a in declared]
        self._column = torch.tensor(
            [joints.index(int(model.actuator_trnid[a, 0])) for a in actuators],
            device=self.device,
        )
        new = lambda values: torch.tensor(values, device=self.device)
        self._command, self._gear = new(self.COMMAND), new(self.GEAR)
        self._feet = new(
            [find(mujoco.mjtObj.mjOBJ_BODY, model.nbody, f) for f in self.FEET]
        )
        self._foot_frame = _rotation(new(self.FOOT_FRAMES))
        self._goal = new(self.TARGET)
        self._control_dt = self.cfg.sim_steps_per_control * float(
            self.sim.sim_config.physics_dt
        )
        home = self._executor.initial.history["mujoco_state"].detach().clone()
        home[:, self._qadr] = new(self.REST)
        # The engine turns on fixed-order sums, and those read a counter back to
        # the host, which a captured step forbids. The foot wrench is only
        # observed, so it is computed with the ordinary sums on a model view
        # that leaves the engine's own model untouched.
        model = self._executor.service.adjoint._solver.mujoco_solver.mjw_model
        self._wrench_model = copy.copy(model)
        self._wrench_model.opt = copy.copy(model.opt)
        self._wrench_model.opt.deterministic = 0
        # A host float: reading a tensor element is not allowed in a captured step.
        self._stand_height = float(home[0, 2])
        self._home = home
        with torch.no_grad():
            rng = torch.Generator(device=self.device).manual_seed(0)
            self._state = self._initial_physical_state(
                self._all_env_ids, rng, self._executor.initial
            )
            self._task_state = self._initial_task_state(self._all_env_ids, rng)
            self._obs = self._observe(self._state, self._task_state)
            # Load the kernels of the wrench read before any step is captured.
            self._foot_wrench()

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        if not hasattr(self, "_home"):
            return None
        del ids, base
        count = len(self.JOINTS)
        draw = (
            2.0
            * torch.rand((self.num_envs, 2 * count), device=self.device, generator=rng)
            - 1.0
        )
        state = self._home.clone()
        rest = self._home[:, self._qadr]
        state[:, self._qadr] = (rest + 0.2 * draw[:, :count]).clamp(self._lo, self._hi)
        state[:, self._dadr] = 0.1 * draw[:, count:]
        return self._functional_state_from_mujoco(state)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        del rng
        zeros = lambda *shape: torch.zeros(shape, device=self.device)
        return {
            "steps": zeros(ids.numel()),
            "action": zeros(ids.numel(), len(self.JOINTS)),
            "foot_wrench": zeros(ids.numel(), 6 * len(self.FEET)),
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

    @torch.no_grad()
    def _foot_wrench(self) -> torch.Tensor:
        """Read the wrench each foot receives from its parent, in the sensor frame."""
        import mujoco_warp as mjw
        import warp as wp

        adjoint = self._executor.service.adjoint
        data = adjoint._solver.mujoco_solver.mjw_data
        caller = torch.cuda.current_stream()
        stream = (
            adjoint._warp_stream
            if caller == adjoint.capture_stream
            else wp.stream_from_torch(caller)
        )
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            mjw.rne_postconstraint(self._wrench_model, data)
        feet = len(self.FEET)
        wrench = wp.to_torch(data.cfrc_int).index_select(1, self._feet)
        rot = wp.to_torch(data.xmat).index_select(1, self._feet)
        rot = rot.view(self.num_envs, feet, 3, 3)
        # Move the wrench from the subtree centre of mass to the sensor origin.
        centre = wp.to_torch(data.subtree_com)[:, 1:2]
        origin = wp.to_torch(data.xpos).index_select(1, self._feet)
        origin = origin + self.FOOT_OFFSET * rot[:, :, :, 2]
        torque, force = wrench.split(3, -1)
        torque = torque + torch.linalg.cross(centre - origin, force)
        return (torch.stack((force, torque), 2) @ (rot @ self._foot_frame)).flatten(1)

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
        x = state.history["mujoco_state"]
        if not hasattr(self, "_home"):
            # The base class previews an observation before the model is indexed.
            size = 12 + 3 * len(self.JOINTS) + 6 * len(self.FEET)
            return x.new_zeros((self.num_envs, size))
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
                task["foot_wrench"] * self.WRENCH_SCALE,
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
        x = successor.history["mujoco_state"]
        start = previous.history["mujoco_state"]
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
        upright = soft_gate(rot[:, 2, 2], 0.93, 1.0)
        power = (action * x[:, self._dadr] * self._gear).abs().sum(1)
        over = ((joint.abs() - self.LIMIT_START) / (1.0 - self.LIMIT_START)).relu()
        score = (
            progress
            + self.ALIVE * (~fell).float()
            - self.ALIVE * soft_bound(height, self._stand_height, self.FLOOR)
            + 0.1 * upright
            + 0.5 * (heading / 0.8).clamp_max(1.0)
        )
        cost = (
            self.EFFORT_COST * action.square().sum(1)
            + self.POWER_COST * power
            + self.LIMIT_COST * (over * self._gear).sum(1)
        )
        reward = (score - cost) * self._control_dt - self.FALL_PENALTY * fell.float()
        next_task = {
            "steps": steps,
            "action": action,
            "foot_wrench": self._foot_wrench(),
        }
        info = {"success": (timeout & ~fell).detach(), "height": height.detach()}
        return reward, fell, torch.zeros_like(fell), next_task, info
