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

"""Registered, fixed-grasp transport with an explicit group of parallel jaws."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch

from .._grasp_selection import grasp_commands
from ..bindings import JointPositionTarget
from ..effects import StateDelta
from ..goals import resolve_pose_goal
from ..invocation import ResolvedSkillRequest
from ..plans import PlannerDiagnostics, SkillPlan, TimedTrajectory
from ..runtime import _CooperativePlanner
from ..state import PlanningContext
from ..trajectory_ops import translate_pose_world
from ._helpers import require_shared_task_state_key
from .coordinated_pickment import (
    CoordinatedPickment,
    CoordinatedPickGoal,
    CoordinatedPickmentOptions,
    _transport_contract,
)

__all__: list[str] = []


@dataclass(frozen=True, slots=True)
class _Carrier:
    """Parallel-jaw calibration in metres and newtons per finger."""

    object_to_eef: tuple[float, ...]
    contact_position_m: float
    stiffness_n_m: float
    max_normal_n: float
    weight: float
    patch_half_extents_m: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class _LoadSharing:
    """The ordered roles and load model for one registration."""

    carriers: tuple[_Carrier, ...]
    com_m: tuple[float, ...]
    friction: float
    reserve: float
    preload_n: float
    admittance_m_ns: float = 0.0005

    @property
    def slots(self) -> tuple[str, ...]:
        return tuple(f"carrier_{i}" for i in range(len(self.carriers)))


def _team_skill(sharing: _LoadSharing) -> type[CoordinatedPickment]:
    """Specialize the binding contract locally without changing the built-in skill."""

    class _BoundTeam(_TeamTransport):
        binding_contract = _transport_contract(sharing.slots)
        load = sharing

    return _BoundTeam


class _TeamTransport(CoordinatedPickment):
    """Pick, carry and release with all roles on a common control clock."""

    load: ClassVar[_LoadSharing]

    def _plan(
        self,
        request: ResolvedSkillRequest[CoordinatedPickGoal, CoordinatedPickmentOptions],
        context: PlanningContext,
    ) -> SkillPlan:
        generator = self.motion_generator
        opts = request.skill_options
        if not isinstance(generator, _CooperativePlanner) or not opts.release:
            raise ValueError("Group transport requires obstacle avoidance and release")
        if (
            opts.paired_object_to_eef is not None
            or request.goal.object_initial_pose is not None
        ):
            raise ValueError(
                "Group transport needs observed poses and one grasp per carrier"
            )
        current = context.last_qpos
        initial = self._resolve_object_initial_pose(request.goal, context)
        goal = self._resolve_pose(
            resolve_pose_goal(
                request.goal.object_target_pose, context, name="object_target_pose"
            ),
            "object_target_pose",
        )
        segments = self._compute_segment_lengths(
            request.motion_policy.sample_count, opts
        )
        resume = generator._resume_qpos
        if resume is not None:
            segments.update(approach=0, close=0, lift=0)
        active = torch.ones_like(context.env_ids, dtype=torch.bool)
        if context.planning_mask is not None:
            active &= context.planning_mask

        hands = []
        resources = set()
        for slot in self.load.slots:
            motion = request.binding.endpoint(slot, "motion")
            grasp = request.binding.endpoint(slot, "grasp")
            resource = require_shared_task_state_key(motion, grasp, participant=slot)
            if resource in resources:
                raise ValueError("Each carrier requires its own task-state resource")
            resources.add(resource)
            arm = motion.require_target(JointPositionTarget)
            hand = grasp.require_target(JointPositionTarget)
            opened, closed = grasp_commands(
                grasp,
                num_envs=self.num_envs,
                device=self.device,
                dtype=current.dtype,
            )
            hands.append((arm, hand, opened, closed))
        squeeze, diagnostics = generator._plan_grip(
            context,
            request,
            self.load,
            active,
            torch.stack([h[-1].amax(dim=1) for h in hands], dim=1),
        )
        total = sum(segments.values())
        full = current[:, None, :].expand(-1, total, -1).clone()
        approach = segments["approach"]
        start = approach + segments["close"]
        end = start + segments["lift"] + segments["move"]
        release = end + segments["hold"]
        retreat = release + segments["release"]
        q = current.clone()
        opened_hands = []
        for i, (arm, hand, opened, closed) in enumerate(hands):
            a, h = list(arm.joint_ids), list(hand.joint_ids)
            # Finger coordinates increase with aperture. Never exceed the
            # configured closing stroke even if a load would require more.
            command = squeeze[:, i, None].expand_as(opened)
            active &= ((command >= closed - 1.0e-7) & (command < opened)).all(dim=1)
            command = torch.maximum(command, closed)
            if resume is None:
                grasp_pose = initial @ current.new_tensor(
                    self.load.carriers[i].object_to_eef
                ).reshape(4, 4)
                poses = torch.stack(
                    (self._compute_pre_grasp_xpos(grasp_pose, opts), grasp_pose), dim=1
                )
                active, arm_path = self._plan_masked_arm_trajectory(
                    arm.control_part,
                    current[:, a],
                    poses,
                    approach,
                    active,
                    env_ids=context.env_ids,
                )
                full[:, :approach, a] = arm_path
                full[:, :approach, h] = self._interpolate_qpos(
                    current[:, h], opened, approach
                )
                full[:, approach:start, a] = arm_path[:, -1:]
                full[:, approach:start, h] = self._interpolate_qpos(
                    opened, command, segments["close"]
                )
                q[:, a] = arm_path[:, -1]
            else:
                command = resume[:, h]
            q[:, h] = command
            opened_hands.append((arm, h, opened, command))

        active, path = generator._plan_carry(
            context, request, q, initial, goal, active, segments
        )
        full[:, start:end] = path
        full[:, end:] = path[:, -1:]
        for arm, h, opened, command in opened_hands:
            a = list(arm.joint_ids)
            final = path[:, -1, a]
            pose = self.robot.compute_fk(
                final, name=arm.control_part, env_ids=context.env_ids, to_matrix=True
            )
            above = translate_pose_world(
                pose, current.new_tensor([0.0, 0.0, opts.retreat_distance])
            )
            active, retreat_path = self._plan_masked_arm_trajectory(
                arm.control_part,
                final,
                above[:, None],
                segments["retreat"],
                active,
                env_ids=context.env_ids,
            )
            full[:, release:retreat, h] = self._interpolate_qpos(
                command, opened, segments["release"]
            )
            full[:, retreat:, h] = opened[:, None]
            full[:, retreat:, a] = retreat_path
        full[~active] = current[~active, None]
        return self.build_plan(
            request,
            context,
            success=active,
            trajectory=TimedTrajectory.from_uniform_step(
                full, env_ids=context.env_ids, step_dt=context.require_control_dt()
            ),
            expected_effects=StateDelta(
                held_object_updates={key: None for key in sorted(resources)}
            ),
            segment_lengths=segments,
            diagnostics=PlannerDiagnostics(
                backend=self.planning_services.planner_name,
                metadata={"load_sharing": diagnostics},
            ),
            scene_dependency_monitor_until={
                request.goal.semantics.entity_id: (approach + 1) // 2
            },
        )
