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
"""Fly the ARL Robot 1 multirotor to a goal through a room of box obstacles."""

# Task, controller and motor equations adapted from Isaac Lab v3.0.0 (BSD-3-Clause).
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch
from torch.nn.functional import normalize

from embodichain.extensions.tasks.classic_control.diff_arl_hover import (
    DiffArlHoverEnv,
    _rotation,
)
from embodichain.extensions.tasks.utils.smooth_reward import soft_bound
from embodichain.lab.gym.utils.registration import register_env

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim.objects import Robot

__all__ = ["DiffArlNavEnv"]

# Full size of each wall and its centre as a fraction of the room.
_WALLS = (
    ((12.0, 0.2, 6.0), (0.5, 1.0, 0.5)),
    ((12.0, 0.2, 6.0), (0.5, 0.0, 0.5)),
    ((0.2, 8.0, 6.0), (0.0, 0.5, 0.5)),
    ((0.2, 8.0, 6.0), (1.0, 0.5, 0.5)),
    ((12.0, 8.0, 0.2), (0.5, 0.5, 0.0)),
    ((12.0, 8.0, 0.2), (0.5, 0.5, 1.0)),
)
# Full size of each obstacle shape and the room fractions its centre is drawn between.
_OBSTACLES = (
    ((0.1, 1.2, 3.0), (0.3, 0.05, 0.05), (0.85, 0.95, 0.95)),
    ((0.1, 0.5, 0.5), (0.3, 0.05, 0.05), (0.85, 0.9, 0.9)),
    ((0.1, 1.0, 1.0), (0.3, 0.05, 0.05), (0.85, 0.9, 0.9)),
    ((0.4, 0.4, 0.4), (0.3, 0.05, 0.05), (0.85, 0.9, 0.9)),
    ((0.1, 0.1, 2.0), (0.3, 0.05, 0.05), (0.85, 0.9, 0.9)),
)


@register_env("DiffArlNav-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffArlNavEnv(DiffArlHoverEnv):
    """Velocity commands that fly a multirotor to a goal behind random boxes.

    The policy commands a forward speed, a climb angle and a yaw rate. A
    geometric velocity controller turns the command into four rotor thrusts
    at every physics interval, and the rotors follow them with the lag of
    :class:`DiffArlHoverEnv`. The observation is the goal direction and the
    body state followed by a coarse depth image.

    The walls and obstacles do not move and an episode ends at the first
    touch, so they are not part of the physics model: a touch is the airframe
    sphere reaching a box, and the depth image is cast against the same boxes.
    Positions are measured from the room centre at floor level.

    An episode succeeds when it reaches the time limit without a touch and
    within :attr:`GOAL_RADIUS` of the goal. Each world carries an obstacle
    level that rises after an episode that ends near the goal and falls after
    a touch away from it; set :attr:`fixed_level` to hold one density.
    """

    ROOM: tuple[float, float, float] = (12.0, 8.0, 6.0)
    #: Number of obstacle slots and the range of slots in use over the levels.
    SLOTS: int = 40
    ACTIVE: tuple[int, int] = (20, 40)
    LEVELS: int = 10
    #: Bounding sphere of the airframe and propellers.
    RADIUS: float = 0.2
    #: Clearance below which the smooth touch penalty starts.
    MARGIN: float = 0.5
    GOAL_RADIUS: float = 1.5
    #: Rows and columns of the depth image, its range and the camera mount.
    DEPTH_SHAPE: tuple[int, int] = (18, 32)
    DEPTH_RANGE: float = 10.0
    CAMERA_OFFSET: tuple[float, float, float] = (0.15, 0.0, 0.04)
    STATE_DIM: int = 16
    #: Principal inertia of the airframe in the task URDF, used by the controller.
    INERTIA: tuple[float, float, float] = (0.013404, 0.014404, 0.013804)
    GRAVITY: float = 9.81
    #: Lower and upper velocity, attitude and body-rate gains of the controller.
    GAINS: tuple[tuple[tuple[float, ...], tuple[float, ...]], ...] = (
        ((2.5, 2.5, 1.5), (3.5, 3.5, 2.0)),
        ((1.6, 1.6, 0.25), (1.85, 1.85, 0.4)),
        ((0.4, 0.4, 0.075), (0.5, 0.5, 0.09)),
    )

    #: Obstacle level used for every episode, or ``None`` to follow the outcomes.
    fixed_level: int | None = None

    def _setup_robot(self, **kwargs: Any) -> Robot:
        self.single_action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(3,), dtype=np.float32
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        super()._setup_differentiation()
        new = self._home.new_tensor
        allocation = torch.cat((torch.ones_like(self._arms[:1]), self._arms), 0)
        self._allocation_inverse = torch.linalg.inv(allocation)
        self._mass = self.dynamics_view.body_mass("base_link")
        self._weight = new((0.0, 0.0, self.GRAVITY * self._mass))
        self._inertia = new(self.INERTIA)
        self._gains = new(self.GAINS)
        room = new(self.ROOM)
        # Room coordinates start at the centre of the floor.
        centre = new((0.5, 0.5, 0.0)) * room
        shapes = [_OBSTACLES[i % len(_OBSTACLES)] for i in range(self.SLOTS)]
        self._half = 0.5 * new([w[0] for w in _WALLS] + [s[0] for s in shapes])
        self._wall_position = new([w[1] for w in _WALLS]) * room - centre
        self._slot_low = new([s[1] for s in shapes]) * room - centre
        self._slot_high = new([s[2] for s in shapes]) * room - centre
        rows, cols = self.DEPTH_SHAPE
        u = ((torch.arange(cols, device=self.device) + 0.5) / cols - 0.5) * (
            0.36 / 0.193
        )
        v = ((torch.arange(rows, device=self.device) + 0.5) / rows - 0.5) * (
            0.21 / 0.193
        )
        # Rays leave the camera along body x with unit forward component.
        self._rays = torch.stack(
            (
                torch.ones((rows, cols), device=self.device),
                -u.expand(rows, cols),
                -v[:, None].expand(rows, cols),
            ),
            -1,
        ).reshape(-1, 3)
        self._camera = new(self.CAMERA_OFFSET)

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        del ids, base
        draw = 2.0 * torch.rand((self.num_envs, 10), device=self.device, generator=rng)
        draw = draw - 1.0
        position = torch.stack(
            (-4.75 + 0.25 * draw[:, 0], 3.0 * draw[:, 1], 3.0 + 2.0 * draw[:, 2]), 1
        )
        half = draw[:, 3] * (math.pi / 12.0)
        zero = torch.zeros_like(half)
        quat = torch.stack((half.cos(), zero, zero, half.sin()), 1)
        spin = (draw[:, None, 7:10] @ _rotation(quat)).squeeze(1)
        state = torch.cat(
            (self._home[:, :3] + position, quat, 0.2 * draw[:, 4:7], 0.2 * spin), 1
        )
        return self._functional_state_from_mujoco(state)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        count, device = ids.numel(), self.device

        def draw(*shape: int) -> torch.Tensor:
            return torch.rand((count, *shape), device=device, generator=rng)

        spin_up = self.SPIN_UP[0] + (self.SPIN_UP[1] - self.SPIN_UP[0]) * draw(4)
        low, high = self.THRUST_COEFFICIENT
        coefficient = low + (high - low) * draw(4)
        gains = self._gains[:, 0] + draw(3, 3) * (self._gains[:, 1] - self._gains[:, 0])
        unit = draw(3)
        target = torch.stack(
            (4.0 + unit[:, 0], 6.0 * unit[:, 1] - 3.0, 1.0 + 4.0 * unit[:, 2]), 1
        )
        # The previous episode of each world moves its obstacle level.
        previous = getattr(self, "_task_state", None)
        if previous is None:
            level = torch.zeros(count, dtype=torch.long, device=device)
        else:
            level = previous["level"][ids] + previous["outcome"][ids]
            level = level.clamp(0, self.LEVELS - 1)
        if self.fixed_level is not None:
            level = torch.full_like(level, self.fixed_level)
        least, most = self.ACTIVE
        active = (least + level.float() / self.LEVELS * (most - least)).long()
        rank = draw(self.SLOTS).argsort(1).argsort(1)
        position = self._slot_low + draw(self.SLOTS, 3) * (
            self._slot_high - self._slot_low
        )
        quat = normalize(
            torch.randn((count, self.SLOTS, 4), device=device, generator=rng), dim=-1
        )
        walls = len(_WALLS)
        wall_rotation = torch.eye(3, device=device).expand(count, walls, 3, 3)
        return {
            "steps": torch.zeros(count, device=device),
            "action": torch.zeros((count, 3), device=device),
            "spin_up": spin_up,
            "coefficient": coefficient,
            "thrust": self.START_SPEED_SQUARED * coefficient,
            "velocity_gain": gains[:, 0],
            "attitude_gain": gains[:, 1],
            "rate_gain": gains[:, 2],
            "target": target,
            "level": level,
            "outcome": torch.zeros_like(level),
            "box_position": torch.cat(
                (self._wall_position.expand(count, -1, -1), position), 1
            ),
            "box_rotation": torch.cat((wall_rotation, _rotation(quat)), 1),
            "box_active": torch.cat(
                (
                    torch.ones((count, walls), dtype=torch.bool, device=device),
                    rank < active[:, None],
                ),
                1,
            ),
        }

    @staticmethod
    def _command(action: torch.Tensor) -> torch.Tensor:
        """Map the policy output to a velocity in the heading frame and a yaw rate."""
        a = action.clamp(-1.0, 1.0)
        speed = a[:, 0] + 1.0
        climb = (3.14 / 4.0) * a[:, 1]
        return torch.stack(
            (
                speed * climb.cos(),
                torch.zeros_like(speed),
                speed * climb.sin(),
                a[:, 2] * (3.14 / 3.0),
            ),
            1,
        )

    def _controller_wrench(
        self,
        x: torch.Tensor,
        rot: torch.Tensor,
        command: torch.Tensor,
        task: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Collective thrust and body torque of the geometric velocity controller."""
        yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        roll = torch.atan2(rot[:, 2, 1], rot[:, 2, 2])
        sin_pitch = (-rot[:, 2, 0]).clamp(-1.0, 1.0)
        cos_pitch = (1.0 - sin_pitch.square()).clamp_min(0.0).sqrt()
        cy, sy = yaw.cos(), yaw.sin()
        velocity = torch.stack(
            (
                cy * command[:, 0] - sy * command[:, 1],
                sy * command[:, 0] + cy * command[:, 1],
                command[:, 2],
            ),
            1,
        )
        force = task["velocity_gain"] * (velocity - x[:, 7:10]) * self._mass
        force = force + self._weight
        thrust = (force * rot[:, :, 2]).sum(1)
        b3 = force / (force.norm(dim=1, keepdim=True) + 1e-12)
        heading = torch.stack((cy, sy, torch.zeros_like(cy)), 1)
        b2 = torch.linalg.cross(b3, heading)
        b2 = b2 / (b2.norm(dim=1, keepdim=True) + 1e-12)
        b1 = torch.linalg.cross(b2, b3)
        error = rot.transpose(1, 2) @ torch.stack((b1, b2, b3), 2)
        skew = error.transpose(1, 2) - error
        tilt = 0.5 * torch.stack((-skew[:, 1, 2], skew[:, 0, 2], -skew[:, 0, 1]), 1)
        rate = command[:, 3]
        spin = torch.stack(
            (
                -sin_pitch * rate,
                roll.sin() * cos_pitch * rate,
                (roll.cos() * cos_pitch * rate).clamp(-math.pi / 3, math.pi / 3),
            ),
            1,
        )
        omega = x[:, 10:13]
        torque = (
            -task["attitude_gain"] * tilt
            - task["rate_gain"] * (omega - spin)
            + torch.linalg.cross(omega, self._inertia * omega)
        )
        return torch.cat((thrust[:, None], torque), 1)

    def _map_interval_action(
        self,
        state: FunctionalSolverState,
        action: torch.Tensor,
        task: dict[str, torch.Tensor],
        interval: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        del interval
        x = self.dynamics_view.mujoco_state(state)
        rot = _rotation(x[:, 3:7])
        wrench = self._controller_wrench(x, rot, self._command(action), task)
        desired = (wrench @ self._allocation_inverse.T).clamp(0.1, 10.0)
        return self._rotor_response(rot, desired, task)

    def _clearance(
        self, position: torch.Tensor, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Gap between the airframe sphere and the nearest wall or obstacle."""
        offset = (position[:, None, :] - task["box_position"]).unsqueeze(-2)
        local = (offset @ task["box_rotation"]).squeeze(-2)
        q = local.abs() - self._half
        outside = (q.clamp_min(0.0).square().sum(-1) + 1e-12).sqrt()
        distance = outside + q.max(-1).values.clamp_max(0.0)
        distance = torch.where(task["box_active"], distance, self.DEPTH_RANGE)
        return distance.min(1).values - self.RADIUS

    @torch.no_grad()
    def _depth(
        self, position: torch.Tensor, rot: torch.Tensor, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Depth along the camera axis on a coarse pinhole grid, scaled to [0, 1].

        The image is a sensor reading without a gradient: a rollout is
        differentiated through the other terms of the observation and through
        the dynamics, not through what the camera sees after a move.
        """
        rows = []
        for start in range(0, position.shape[0], 1024):
            s = slice(start, start + 1024)
            eye = position[s] + (rot[s] @ self._camera).squeeze(-1)
            frame = task["box_rotation"][s].transpose(2, 3)
            origin = frame @ (eye[:, None, :] - task["box_position"][s]).unsqueeze(-1)
            origin = origin.squeeze(-1)[:, :, None]
            ray = torch.einsum("nbij,rj->nbri", frame @ rot[s, None], self._rays)
            ray = torch.where(ray.abs() < 1e-9, 1e-9, ray)
            half = self._half[None, :, None]
            first, second = (-half - origin) / ray, (half - origin) / ray
            near = torch.minimum(first, second).max(-1).values.clamp_min(0.0)
            far = torch.maximum(first, second).min(-1).values
            hit = (far >= near) & task["box_active"][s, :, None]
            depth = torch.where(hit, near, self.DEPTH_RANGE)
            rows.append(depth.min(1).values.clamp_max(self.DEPTH_RANGE))
        depth = torch.cat(rows) / self.DEPTH_RANGE
        # Readings closer than the sensor can resolve are marked invalid.
        return torch.where(depth < 0.02, -1.0, depth)

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        x = self.dynamics_view.mujoco_state(state)
        position = x[:, :3] - self._home[:, :3]
        rot = _rotation(x[:, 3:7])
        to_goal = ((task["target"] - position).unsqueeze(1) @ rot).squeeze(1)
        distance = to_goal.norm(dim=1, keepdim=True)
        roll = torch.atan2(rot[:, 2, 1], rot[:, 2, 2])
        pitch = torch.asin((-rot[:, 2, 0]).clamp(-1.0, 1.0))
        return torch.cat(
            (
                to_goal / (distance + 1e-8),
                distance,
                roll[:, None],
                pitch[:, None],
                (x[:, None, 7:10] @ rot).squeeze(1),
                x[:, 10:13],
                self._command(task["action"]),
                self._depth(position, rot, task),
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
        x = self.dynamics_view.mujoco_state(successor)
        position = x[:, :3] - self._home[:, :3]
        clearance = self._clearance(position, task)
        touch = clearance < 0.0
        steps = task["steps"] + 1.0
        timeout = steps >= self.max_episode_steps
        to_goal = task["target"] - position
        distance_squared = to_goal.square().sum(1)
        distance = (distance_squared + 1e-12).sqrt()
        toward = (x[:, 7:10] * to_goal).sum(1) / (distance + 1e-8)
        level = task["level"]
        score = (1.0 + level.float() / self.LEVELS) * (
            2.0 * torch.exp(-distance_squared / 49.0)
            + 4.0 * torch.exp(-distance_squared / 0.25)
            + 0.5 * toward
        )
        change = (action - task["action"]).square() + action.square()
        cost = (
            0.05 * change.sum(1)
            + 100.0 * touch.float()
            # Smooth counterpart of the touch termination.
            + 10.0 * soft_bound(clearance, self.MARGIN, 0.0)
        )
        close = distance.detach() < self.GOAL_RADIUS
        # The obstacle level moves only when the episode ends at this step.
        outcome = close.long() - (touch & ~close).long()
        outcome = torch.where(touch | timeout, outcome, torch.zeros_like(outcome))
        next_task = {**task, "steps": steps, "action": action, "outcome": outcome}
        info = {
            "success": (timeout & ~touch & close).detach(),
            "distance": distance.detach(),
            "level": level.float(),
        }
        return 0.1 * (score - cost), touch, torch.zeros_like(touch), next_task, info
