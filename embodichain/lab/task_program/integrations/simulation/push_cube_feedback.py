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

"""Measured geometry for the visual PushCube feedback program.

This module supplies geometric targets, never inverse kinematics, controller
commands, physics advancement or learning. The Atomic Skill owns the conversion
from an observed target to a bounded full-joint command.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from weakref import proxy

import torch

if TYPE_CHECKING:
    from embodichain.lab.sim.atomic_skills.invocation import ResolvedSkillRequest
    from embodichain.lab.sim.atomic_skills.state import PlanningContext
    from embodichain.lab.sim.atomic_skills.primitives.observed_cartesian import (
        ResolvedCartesianFeedback,
    )

__all__: list[str] = []


@dataclass(frozen=True, slots=True)
class _PushCubeFeedbackGeometry:
    """Task geometry in the same arena frame as the reference demonstration."""

    approach_distance: float = 0.08
    approach_height: float = 0.18
    contact_height: float = 0.025
    target_radius: float = 0.035
    lateral_tolerance: float = 0.012

    def resolve(
        self,
        cube: torch.Tensor,
        goal: torch.Tensor,
        tcp: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Resolve approach, reacquisition, pushing or a terminal clearance hold.

        Inputs are owned by the caller. No hidden phase or demonstration clock
        participates in the target choice. A side slip or a tool in front of the
        cube causes a high reacquisition path rather than continued blind pushing.
        """
        if cube.shape != goal.shape or cube.shape != tcp.shape:
            raise ValueError("Push feedback poses must have identical shapes")
        if cube.ndim != 3 or cube.shape[-2:] != (4, 4):
            raise ValueError("Push feedback expects batched 4x4 arena poses")
        if any(
            value.device != cube.device or value.dtype != cube.dtype
            for value in (goal, tcp)
        ):
            raise ValueError("Push feedback poses must share dtype and device")

        cp, gp, tp = cube[:, :3, 3], goal[:, :3, 3], tcp[:, :3, 3]
        delta = gp[:, :2] - cp[:, :2]
        distance = torch.linalg.vector_norm(delta, dim=-1)
        direction = delta / distance[:, None].clamp_min(1e-8)
        fallback = torch.zeros_like(direction)
        fallback[:, 0] = 1
        direction = torch.where((distance > 1e-8)[:, None], direction, fallback)
        tool_offset = tp[:, :2] - cp[:, :2]
        axial = (tool_offset * direction).sum(-1)
        lateral = torch.linalg.vector_norm(
            tool_offset - axial[:, None] * direction, dim=-1
        )
        finite = torch.isfinite(
            torch.cat((cube.flatten(1), goal.flatten(1), tcp.flatten(1)), -1)
        ).all(-1)
        # These are declared recovery limits, not a changed physical task metric.
        available = finite & (cp[:, 2] >= -0.05) & (cp[:, 2] <= 0.25)
        available &= (cp[:, 0] >= -0.85) & (cp[:, 0] <= 0.20) & (cp[:, 1].abs() <= 0.55)
        goal_reached = (
            (distance < self.target_radius) & (cp[:, 2] >= 0) & (cp[:, 2] <= 0.08)
        )

        goal_rotation = torch.diag(cube.new_tensor([-1.0, 1.0, -1.0]))
        relative_rotation = goal_rotation @ tcp[:, :3, :3].transpose(-1, -2)
        angle = torch.acos(
            ((relative_rotation.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(
                -1, 1
            )
        )
        oriented = angle < 0.15

        behind = cp[:, :2] - self.approach_distance * direction
        # A closed tool already behind the cube may continue contact even though
        # the cube has moved away from the initial approach point.
        corridor = (
            (lateral < self.lateral_tolerance) & (axial >= -0.12) & (axial <= -0.012)
        )
        low = tp[:, 2] < self.contact_height + 0.018
        contact = corridor & low & oriented & ~goal_reached
        # Remain in descent within the measured behind-cube corridor. A small
        # sphere around one approach point caused descent/lift oscillation under
        # ordinary native tracking error while the tool was still safely behind.
        descend = corridor & (axial <= -0.035) & oriented & ~goal_reached
        target = tcp.clone()
        target[:, :3, :3] = goal_rotation
        target[:, :2, 3] = behind
        target[:, 2, 3] = self.approach_height
        raise_first = (tp[:, 2] < 0.13) & ~contact & ~descend & ~goal_reached
        target[raise_first, :2, 3] = tp[raise_first, :2]
        target[descend, 2, 3] = self.contact_height
        target[contact, :2, 3] = cp[contact, :2] + 0.04 * direction[contact]
        target[contact, 2, 3] = self.contact_height
        # Completed task behavior remains queryable to the full 300-control bound.
        target[goal_reached] = tcp[goal_reached]
        target[goal_reached, 2, 3] = torch.maximum(
            tp[goal_reached, 2], cube.new_tensor(self.approach_height)
        )
        grip = cube.new_zeros(cube.shape[0])
        phase = torch.where(
            goal_reached, 3, torch.where(contact, 2, torch.where(descend, 1, 0))
        )
        return (
            target,
            grip,
            available,
            {
                "phase": phase,
                "goal_distance": distance,
                "lateral_error": lateral,
                "axial_offset": axial,
                "goal_reached": goal_reached,
                "orientation_error": angle,
                "reacquiring": ~contact & ~descend & ~goal_reached,
            },
        )


def _push_cube_physical_state(
    cube: torch.Tensor,
    goal: torch.Tensor,
    *,
    success_threshold: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Evaluate the pinned visual task's distance, height and fall predicates.

    This deliberately uses the reference radius 0.1 m rather than the teacher's
    stricter stopping target. Program completion is not physical task success.
    """
    distance = torch.linalg.vector_norm(cube[:, :2, 3] - goal[:, :2, 3], dim=-1)
    height = cube[:, 2, 3]
    success = (distance < success_threshold) & (height >= 0.0) & (height <= 0.08)
    return (
        success,
        height < -0.05,
        {"distance_to_goal": distance, "cube_height": height},
    )


class _PushCubeFeedbackSource:
    """Read the bound visual scene and resolve current-state geometry only."""

    def __init__(self, environment: Any) -> None:
        # The registration's historical lowerers must not retain a closed host.
        self.env = proxy(environment.unwrapped)
        self.geometry = _PushCubeFeedbackGeometry()
        self.diagnostics: dict[str, torch.Tensor] = {}

    def resolve(
        self, request: ResolvedSkillRequest, context: PlanningContext
    ) -> ResolvedCartesianFeedback:
        """Resolve a fresh desired TCP from the acknowledged physical state."""
        from embodichain.lab.sim.atomic_skills.bindings import JointPositionTarget
        from embodichain.lab.sim.atomic_skills.primitives.observed_cartesian import (
            ResolvedCartesianFeedback,
        )

        motion = request.binding.endpoint("primary", "motion").require_target(
            JointPositionTarget
        )
        selected = context.env_ids.tolist()
        names = [self.env.robot.joint_names[index] for index in motion.joint_ids]
        solver = self.env.robot.get_solver(motion.control_part)
        order = [names.index(name) for name in solver.joint_names]
        tcp = self.env.robot.compute_fk(
            context.robot.qpos[:, list(motion.joint_ids)][:, order],
            name=motion.control_part,
            env_ids=selected,
            to_matrix=True,
        )
        cube = self.env.sim.get_rigid_object("cube").get_local_pose(to_matrix=True)[
            selected
        ]
        goal = self.env.goal_pose[selected]
        target, _, available, self.diagnostics = self.geometry.resolve(cube, goal, tcp)
        phase_names = ("approach", "descend", "push", "settle")
        return ResolvedCartesianFeedback(
            target_pose=target,
            open_gripper=torch.zeros_like(available),
            available=available,
            position_limit=target.new_full(target.shape[:1], 0.012),
            phase=phase_names[int(self.diagnostics["phase"][0])],
        )

    def physical_state(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Read independent physical success without consulting program progress."""
        return _push_cube_physical_state(
            self.env.sim.get_rigid_object("cube").get_local_pose(to_matrix=True),
            self.env.goal_pose,
        )
