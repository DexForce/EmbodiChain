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

"""Bounded current-state Cartesian feedback under the Atomic execution lifecycle."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar, Protocol, runtime_checkable
import torch
from scipy.spatial.transform import Rotation

from embodichain.lab.sim.atomic_skills.bindings import JointPositionTarget
from embodichain.lab.sim.atomic_skills.control import (
    JointPositionCommand,
    OPEN_COMMAND,
    GRASP_COMMAND,
)
from embodichain.lab.sim.atomic_skills.core import AtomicSkill
from embodichain.lab.sim.atomic_skills.continuation import PlanContinuationResult
from embodichain.lab.sim.atomic_skills.invocation import (
    SkillOptions,
    ResolvedSkillRequest,
)
from embodichain.lab.sim.atomic_skills.plans import SkillPlan, TimedTrajectory
from embodichain.lab.sim.atomic_skills.state import PlanningContext
from embodichain.lab.sim.atomic_skills.requirements import (
    SkillBindingContract,
    CARTESIAN_POSE_CAPABILITY,
    FORWARD_KINEMATICS_CAPABILITY,
    BATCH_INVERSE_KINEMATICS_CAPABILITY,
)
from embodichain.lab.sim.atomic_skills.primitives._binding_contracts import (
    make_manipulation_slot,
)


@dataclass(frozen=True, slots=True, eq=False)
class ResolvedCartesianFeedback:
    """Owned observed geometry, never joint plans or physical-success claims.

    Args:
        target_pose: Desired arena TCP pose, shaped B x 4 x 4.
        open_gripper: Measured-state-selected semantic opening command, shaped B.
        available: Explicit finite supported-state mask, shaped B.
        position_limit: Positive per-control translation limit in metres, shaped B.
        phase: Audit-only physical phase; never a student observation.
    """

    target_pose: torch.Tensor
    open_gripper: torch.Tensor
    available: torch.Tensor
    position_limit: torch.Tensor
    phase: str

    def __post_init__(self) -> None:
        b = self.target_pose.shape[0]
        if self.target_pose.shape != (b, 4, 4):
            raise ValueError("Cartesian geometry must have shape (B,4,4)")
        for name in ("open_gripper", "available"):
            value = getattr(self, name)
            if value.dtype != torch.bool or value.shape != (b,):
                raise ValueError(f"{name} must be a B boolean mask")
        if self.position_limit.shape != (b,) or not bool(
            (torch.isfinite(self.position_limit) & (self.position_limit > 0)).all()
        ):
            raise ValueError("position_limit must be finite positive B values")
        if not isinstance(self.phase, str) or not self.phase:
            raise ValueError("A physical phase audit name is required")
        for name in ("target_pose", "open_gripper", "available", "position_limit"):
            object.__setattr__(self, name, getattr(self, name).detach().clone())


@runtime_checkable
class CartesianFeedbackSource(Protocol):
    """Engine-bound observation adapter: no plans, commands or physics steps."""

    def resolve(
        self, request: ResolvedSkillRequest, context: PlanningContext
    ) -> ResolvedCartesianFeedback:
        """Resolve fresh geometry against exactly the supplied observed robot state."""
        ...


@dataclass(frozen=True, slots=True)
class ObservedCartesianGoal:
    """One bounded observed invocation, selected by an engine-local source ID."""

    source: str
    controls: int

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("A bound Cartesian feedback source is required")
        if type(self.controls) is not int or not 1 <= self.controls <= 256:
            raise ValueError("controls must be an integer in [1,256]")


@dataclass(frozen=True, slots=True)
class _CartesianContinuation:
    position: int
    limit: int
    phase_name: str

    def snapshot(self) -> _CartesianContinuation:
        return replace(self)


class ObservedCartesianControl(AtomicSkill[ObservedCartesianGoal, SkillOptions]):
    """Produce one full-joint DLS command from every acknowledged observation.

    This skill owns control generation. Task-specific sources supply geometry only.
    A consumed student command advances the same observation lifecycle; it never
    credits an unexecuted proposal or commits an invented held-object relation.
    """

    skill_id: ClassVar[str] = "observed_cartesian_control"
    GoalType: ClassVar[type] = ObservedCartesianGoal
    OptionsType: ClassVar[type] = SkillOptions
    agent_visible: ClassVar[bool] = True
    binding_contract: ClassVar[SkillBindingContract] = SkillBindingContract(
        slots=(
            make_manipulation_slot(
                "primary",
                motion_capabilities=frozenset(
                    {
                        CARTESIAN_POSE_CAPABILITY,
                        FORWARD_KINEMATICS_CAPABILITY,
                        BATCH_INVERSE_KINEMATICS_CAPABILITY,
                    }
                ),
                grasp_commands={
                    OPEN_COMMAND: JointPositionCommand,
                    GRASP_COMMAND: JointPositionCommand,
                },
            ),
        )
    )

    def _plan(
        self, request: ResolvedSkillRequest, context: PlanningContext
    ) -> SkillPlan:
        self.require_goal(request)
        return self._observed_plan(request, context, 1)

    def _observed_plan(
        self, request: ResolvedSkillRequest, context: PlanningContext, position: int
    ) -> SkillPlan:
        if context.batch_size != 1:
            raise ValueError(
                "The qualified observed Cartesian implementation requires B=1"
            )
        goal = self.require_goal(request)
        if (
            request.recovery_policy.max_replans
            or request.recovery_policy.max_skill_retries
        ):
            raise ValueError(
                "Fresh observed continuation cannot replay partial invocations"
            )
        if request.motion_policy.dynamic_collision_mode != "off":
            raise ValueError(
                "Native contact feedback requires explicitly qualified collision mode off"
            )
        source = self.planning_services.cartesian_feedback_source(goal.source)
        resolved = source.resolve(request, context)
        if not isinstance(resolved, ResolvedCartesianFeedback):
            raise TypeError("Geometry source returned an invalid observation value")
        arm = request.binding.endpoint("primary", "motion").require_target(
            JointPositionTarget
        )
        hand = request.binding.endpoint("primary", "grasp").require_target(
            JointPositionTarget
        )
        qpos = context.robot.qpos
        ids = list(arm.joint_ids)
        selected = qpos[:, ids]
        solver = self.robot.get_solver(arm.control_part)
        names = [self.robot.joint_names[i] for i in ids]
        order = [names.index(name) for name in solver.joint_names]
        inverse = [solver.joint_names.index(name) for name in names]
        current = self.robot.compute_fk(
            selected[:, order],
            name=arm.control_part,
            env_ids=context.env_ids,
            to_matrix=True,
        )
        delta = resolved.target_pose[:, :3, 3] - current[:, :3, 3]
        delta *= torch.minimum(
            torch.ones_like(resolved.position_limit),
            resolved.position_limit / delta.norm(dim=-1).clamp_min(1e-12),
        )[:, None]
        rotvec = torch.as_tensor(
            Rotation.from_matrix(
                (resolved.target_pose[:, :3, :3] @ current[:, :3, :3].mT)
                .detach()
                .cpu()
                .numpy()
            ).as_rotvec(),
            device=qpos.device,
            dtype=qpos.dtype,
        )
        rotvec *= torch.minimum(
            torch.ones_like(resolved.position_limit),
            0.12 / rotvec.norm(dim=-1).clamp_min(1e-12),
        )[:, None]
        # Solver columns have solver order; root/TCP adjustment uses arena coordinates.
        jacobian = solver.get_jacobian(selected[:, order])
        root = self.robot.get_link_pose(
            solver.root_link_name, env_ids=context.env_ids, to_matrix=True
        )[:, :3, :3]
        arena = torch.empty_like(jacobian)
        arena[:, :3] = root @ jacobian[:, :3]
        arena[:, 3:] = root @ jacobian[:, 3:]
        tcp = torch.as_tensor(solver.tcp_xpos, device=qpos.device, dtype=qpos.dtype)
        offset = ((current[:, :3, :3] @ tcp[:3, :3].T) @ tcp[:3, 3]).unsqueeze(1)
        arena[:, :3] += torch.cross(arena[:, 3:].mT, offset, dim=-1).mT
        error = torch.cat((delta, rotvec), -1)
        transpose = arena.mT
        increment = (
            transpose
            @ torch.linalg.solve(
                arena @ transpose
                + 0.01**2 * torch.eye(6, device=qpos.device, dtype=qpos.dtype),
                error[..., None],
            )
        ).squeeze(-1)[:, inverse]
        # Bound commands by the native velocity/position contract without stepping physics.
        cap = (
            self.robot.get_qvel_limits(joint_ids=ids, env_ids=context.env_ids)
            * context.require_control_dt()
        )
        increment = increment.clamp(-cap, cap)
        limits = self.robot.get_qpos_limits(joint_ids=ids, env_ids=context.env_ids)
        target = qpos.clone()
        target[:, ids] = (selected + increment).clamp(limits[..., 0], limits[..., 1])
        endpoint = request.binding.endpoint("primary", "grasp")
        opened = endpoint.joint_positions(
            OPEN_COMMAND, num_envs=1, device=qpos.device, dtype=qpos.dtype
        )
        closed = endpoint.joint_positions(
            GRASP_COMMAND, num_envs=1, device=qpos.device, dtype=qpos.dtype
        )
        target[:, list(hand.joint_ids)] = torch.where(
            resolved.open_gripper[:, None], opened, closed
        )
        available = resolved.available & torch.isfinite(target).all(-1)
        if context.planning_mask is not None:
            available &= context.planning_mask
        trajectory = TimedTrajectory(
            target[:, None],
            torch.zeros_like(target[:, None]),
            None,
            torch.full(
                (1, 1),
                context.require_control_dt(),
                device=qpos.device,
                dtype=torch.float64,
            ),
            context.env_ids,
        )
        plan = self.build_plan(
            request,
            context,
            success=available,
            trajectory=trajectory,
            replannable=False,
            segment_lengths={resolved.phase: 1},
        )
        return replace(
            plan,
            continuation=_CartesianContinuation(
                position, goal.controls, resolved.phase
            ),
        )

    def continue_plan(
        self,
        request: ResolvedSkillRequest,
        context: PlanningContext,
        plan: SkillPlan,
        active_mask: torch.Tensor,
    ) -> PlanContinuationResult:
        cursor = plan.continuation
        if not isinstance(cursor, _CartesianContinuation):
            raise TypeError("Invalid observed Cartesian continuation")
        next_plan = (
            self._observed_plan(request, context, cursor.position + 1)
            if cursor.position < cursor.limit and bool(active_mask.any())
            else None
        )
        return PlanContinuationResult(active_mask, next_plan)


__all__ = [
    "CartesianFeedbackSource",
    "ResolvedCartesianFeedback",
    "ObservedCartesianGoal",
    "ObservedCartesianControl",
]
