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

"""Ground scene-relative material slice routes for MoveEndEffector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar
from xml.etree import ElementTree

import numpy as np
import torch

from embodichain.compute.geometry._material_slice import _slice_frames, _slice_transit
from embodichain.lab.sim.atomic_skills import (
    EndEffectorPoseGoal,
    JointPositionTarget,
    MoveEndEffector,
    MoveEndEffectorOptions,
    SceneEntityPose,
)
from embodichain.lab.sim.atomic_skills.goals import resolve_pose_goal
from embodichain.lab.sim.utility.gripper_binding import _fixed_transform
from embodichain.lab.task_program.compiler.lowering import (
    RegisteredSemanticLowerer,
    SemanticLowering,
)
from embodichain.lab.task_program.language.semantic_contracts import (
    SemanticCallContract,
)
from embodichain.lab.task_program.semantics.scene import SceneObjectRef

from ._configured_services import _MOVE_END_EFFECTOR_CALL_ID

if TYPE_CHECKING:
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.atomic_skills import AtomicSkillEngine, PlanningContext
    from embodichain.lab.sim.objects import Robot
    from embodichain.lab.sim.objects.deformable import DeformableObject
    from embodichain.lab.task_program.semantics.calls import RegisteredSemanticCall
    from embodichain.lab.task_program.semantics.integration import (
        BoundSemanticCall,
        SceneManifest,
    )
    from embodichain.lab.task_program.semantics.scene import SceneRegistry

__all__: list[str] = []


@dataclass(frozen=True, slots=True)
class _MaterialSliceFactory:
    """Own the support and material selection plus a geometric stroke recipe."""

    call_id: ClassVar[str] = _MOVE_END_EFFECTOR_CALL_ID
    revision: ClassVar[str] = "material_slice_1"
    target_descriptor: ClassVar = MoveEndEffector.descriptor()

    support_id: str
    material_uid: str
    slice_fractions: tuple[float, ...]
    approach_clearance: float
    retract_clearance: float
    support_clearance: float
    draw_distance: float
    separation_distance: float
    contact_speed: float
    transit_speed: float

    @property
    def target_names(self) -> tuple[str, ...]:
        """Return the shared approach, one selector per slice, and the settle target."""
        return (
            "approach",
            *(f"slice_{index + 1}" for index in range(len(self.slice_fractions))),
            "settle",
        )

    @property
    def argument_contract(self) -> SemanticCallContract:
        """Constrain the selected slice and require the tool-holding hand to be free."""
        return SemanticCallContract(
            {"target": self.target_names}, {}, preconditions=("primary_free",)
        )

    def validate_scene_declaration(self, scene: SceneManifest) -> None:
        scene.resolve(self.support_id, expected_type=SceneObjectRef)

    def create(
        self,
        *,
        simulation: SimulationManager,
        robot: Robot,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> _MaterialSliceLowerer:
        """Bind the live support and cuttable volume to the existing Cartesian skill."""
        from embodichain.lab.sim.shapes import CubeCfg

        if engine.robot is not robot:
            raise ValueError("Material slicing requires the engine's exact robot.")
        support_ref = scene_registry.resolve(
            self.support_id, expected_type=SceneObjectRef
        )
        provider = scene_registry.lookup(support_ref).state_provider
        support = getattr(provider, "entity", None)
        if (
            support is None
            or simulation.get_rigid_object(support.uid) is not support
            or not isinstance(support.cfg.shape, CubeCfg)
        ):
            raise ValueError("Material slicing requires a cuboid rigid support.")

        material = simulation.get_deformable_object(self.material_uid)
        if material is None:
            raise ValueError(f"Material volume {self.material_uid!r} is unavailable.")
        cohesion = getattr(getattr(material.cfg, "model", None), "cohesion", None)
        if cohesion is None or cohesion["articulation"] != robot.uid:
            raise ValueError(
                "Material slicing requires a cuttable volume with a robot-mounted blade."
            )

        return _MaterialSliceLowerer(
            self,
            material,
            simulation,
            robot,
            support_ref.entity_id,
            support.cfg.shape.size[2] * 0.5,
            cohesion["link"],
            np.asarray(cohesion["edge"]),
        )


class _MaterialSliceLowerer(RegisteredSemanticLowerer):
    """Ground targets from current particle and support measurements."""

    call_id: ClassVar[str] = _MOVE_END_EFFECTOR_CALL_ID
    target_descriptor: ClassVar = MoveEndEffector.descriptor()
    requires_unoccupied_slots: ClassVar[tuple[str, ...]] = ("primary",)

    def __init__(
        self,
        recipe: _MaterialSliceFactory,
        material: DeformableObject,
        simulation: SimulationManager,
        robot: Robot,
        support_id: str,
        support_top: float,
        blade_link: str,
        edge: np.ndarray,
    ) -> None:
        self._recipe = recipe
        self._material = material
        self._simulation = simulation
        self._robot = robot
        self._support_id = support_id
        self._support_top = support_top
        self._blade_link = blade_link
        self._edge = edge
        self._robot_urdf = ElementTree.parse(Path(robot.cfg.fpath)).getroot()

    def lower(
        self,
        call: RegisteredSemanticCall,
        *,
        context: PlanningContext,
        bound: BoundSemanticCall,
        option_template: MoveEndEffectorOptions,
    ) -> SemanticLowering:
        """Produce arena-frame TCP goals for the selected blade stroke."""
        if (
            type(option_template) is not MoveEndEffectorOptions
            or not option_template.preserve_cartesian_samples
        ):
            raise ValueError("Material slicing requires preserved Cartesian samples.")
        recipe = self._recipe
        arguments = dict(call.arguments)
        target = arguments.get("target")
        if set(arguments) != {"target"} or target not in recipe.target_names:
            raise ValueError("Material slicing requires a declared target selector.")

        if target == "approach":
            fraction, phase = recipe.slice_fractions[0], "approach"
        elif target == "settle":
            fraction, phase = recipe.slice_fractions[-1], "settle"
        else:
            index = recipe.target_names.index(target) - 1
            fraction = recipe.slice_fractions[index]
            phase = "first_slice" if index == 0 else "slice"

        endpoint = bound.binding.skill_binding.endpoint("primary", "motion")
        motion = endpoint.require_target(JointPositionTarget)
        part = motion.control_part
        solver = self._robot.get_solver(part)
        if solver is None:
            raise ValueError("The selected arm needs a solver and a tool frame.")
        end_from_blade = _fixed_transform(
            self._robot_urdf, solver.end_link_name, self._blade_link
        )
        blade_from_tcp = np.linalg.solve(end_from_blade, solver.get_tcp())

        board_poses = (
            resolve_pose_goal(
                SceneEntityPose(self._support_id), context, name="slice_support_pose"
            )
            .detach()
            .cpu()
            .numpy()
        )
        rows = context.env_ids.to(self._simulation.arena_offsets.device)
        points = (
            (
                self._material.data.nodal_pos_w[rows]
                - self._simulation.arena_offsets[rows, None]
            )
            .detach()
            .cpu()
            .numpy()
        )
        env_ids = context.env_ids.tolist()
        starts = (
            self._robot.compute_fk(
                context.robot.qpos[:, list(motion.joint_ids)],
                name=part,
                env_ids=env_ids,
                to_matrix=True,
            )
            .detach()
            .cpu()
            .numpy()
        )
        control_dt = context.require_control_dt()
        active = (
            [True] * len(env_ids)
            if context.planning_mask is None
            else context.planning_mask.tolist()
        )
        routes: list[np.ndarray] = []
        failures: dict[int, str] = {}
        for row, (board, particles, start) in enumerate(
            zip(board_poses, points, starts, strict=True)
        ):
            if not active[row]:
                routes.append(start[None])
                continue
            local = (particles - board[:3, 3]) @ board[:3, :3]
            reference = None
            if phase == "slice":
                # Use the cohesion graph that also supplies fragment counts.
                cut = self._simulation._material_point_cuts[recipe.material_uid][
                    env_ids[row]
                ]
                labels, _ = cut.components()
                reference = (cut.rest, labels)
            try:
                frames = _slice_frames(
                    local,
                    self._edge,
                    self._support_top,
                    fraction,
                    approach_clearance=recipe.approach_clearance,
                    retract_clearance=recipe.retract_clearance,
                    support_clearance=recipe.support_clearance,
                    draw_distance=recipe.draw_distance,
                    separation_distance=recipe.separation_distance,
                    contact_speed=recipe.contact_speed,
                    transit_speed=recipe.transit_speed,
                    control_dt=control_dt,
                    phase=phase,
                    reference=reference,
                )
            except ValueError as error:
                routes.append(start[None])
                failures[env_ids[row]] = str(error)
                continue
            targets = board @ frames @ blade_from_tcp
            entry = _slice_transit(start, targets[0], recipe.transit_speed, control_dt)
            routes.append(np.concatenate((entry, targets[1:])))
        length = max(len(route) for route in routes)
        routes = [
            np.concatenate((route, np.repeat(route[-1:], length - len(route), axis=0)))
            for route in routes
        ]
        goals = torch.as_tensor(
            np.stack(routes),
            dtype=context.robot.qpos.dtype,
            device=context.robot.qpos.device,
        )
        return SemanticLowering(
            goal=EndEffectorPoseGoal(goals), failed_preconditions=failures
        )
