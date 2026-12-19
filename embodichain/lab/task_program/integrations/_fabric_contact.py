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
"""Bind PickUp and Place to observed fabric landmarks and pinch contacts."""

from __future__ import annotations
from dataclasses import dataclass
from typing import ClassVar, TYPE_CHECKING

import torch
from embodichain.lab.sim.motion.planners.utils import interpolate_xpos_batched

from embodichain.lab.sim.atomic_skills import (
    CoordinatedPlacement,
    ContactPickUpGoal,
    ContactPlaceGoal,
    PickUp,
    Place,
)
from embodichain.lab.sim.atomic_skills.primitives.coordinated_placement import (
    CoordinatedPlacementGoal,
    _CoordinatedContactGoal,
)
from embodichain.lab.sim.atomic_skills.primitives.contact import (
    ContactPhase,
    ContactPostcondition,
    ResolvedContactPhase,
)
from embodichain.lab.task_program.compiler.lowering import (
    RegisteredSemanticLowerer,
    SemanticLowering,
)
from embodichain.lab.task_program.language.semantic_contracts import (
    SemanticCallContract,
)

if TYPE_CHECKING:
    from embodichain.lab.sim.atomic_skills import (
        AtomicSkillEngine,
        PlanningContext,
        ResolvedSkillRequest,
        SkillOptions,
    )
    from embodichain.lab.sim.atomic_skills.primitives.contact import ContactContinuation
    from embodichain.lab.task_program.semantics import (
        SceneRegistry,
        RegisteredSemanticCall,
        BoundSemanticCall,
    )
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.objects import Robot
__all__: list[str] = []


@dataclass(frozen=True, slots=True)
class _ContactRegion:
    name: str
    nodes: tuple[int, ...]
    yaw: float
    clearance: float
    operation: str
    edge_clearance: float = 0.0


@dataclass(frozen=True, slots=True)
class _FabricFactory:
    material_uid: str
    regions: tuple[_ContactRegion, ...]
    release_steps: int
    revision: ClassVar[str] = "1"
    call_id: ClassVar[str]

    def __post_init__(self) -> None:
        if not self.regions or len({r.name for r in self.regions}) != len(self.regions):
            raise ValueError("Fabric operations require distinct named regions.")
        for r in self.regions:
            if r.edge_clearance and r.operation != "retract":
                raise ValueError("Only fabric retraction supports edge clearance.")
            if r.operation not in self.operations or (
                r.operation != "release" and not r.nodes
            ):
                raise ValueError(
                    "Invalid fabric contact operation or missing landmark."
                )

    @property
    def argument_contract(self) -> SemanticCallContract:
        return SemanticCallContract(
            required={"target": tuple(r.name for r in self.regions)},
            optional={},
            preconditions=("primary_free",),
        )

    def create(
        self,
        *,
        simulation: SimulationManager,
        robot: Robot,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> RegisteredSemanticLowerer:
        if engine.robot is not robot:
            raise ValueError("Fabric observations require the engine robot.")
        cloth = simulation.get_deformable_object(self.material_uid)
        if cloth is None:
            raise ValueError("Fabric material must be a loaded deformable.")
        n = cloth.data.nodal_pos_w.shape[1]
        if any(max(r.nodes, default=-1) >= n for r in self.regions):
            raise ValueError("Fabric landmark is outside the simulation mesh.")
        source = _FabricSource(self, simulation, robot, cloth)
        engine.planning_services.register_contact_source(self.call_id, source)
        return self.lowerer(source)


class _FabricSource:
    """Observe live cloth geometry without stepping physics or moving particles."""

    def __init__(self, cfg, simulation, robot, cloth):
        self.cfg = cfg
        self.simulation = simulation
        self.robot = robot
        self.cloth = cloth
        self.regions = {r.name: r for r in cfg.regions}

    def _edge_direction(
        self, region: _ContactRegion, context: PlanningContext
    ) -> torch.Tensor:
        """Point from the observed fabric interior toward the released contact."""
        rows = context.env_ids.to(self.simulation.arena_offsets.device)
        xy = self.cloth.data.nodal_pos_w.index_select(0, rows)[..., :2]
        offset = xy[:, list(region.nodes)].mean(1) - xy.mean(1)
        return torch.nn.functional.normalize(offset, dim=-1, eps=1.0e-6)

    def _landmark(self, region, context):
        rows = context.env_ids.to(self.simulation.arena_offsets.device)
        xyz = self.cloth.data.nodal_pos_w.index_select(0, rows)
        return xyz[:, list(region.nodes)].mean(1) - self.simulation.arena_offsets[rows]

    def resolve(
        self,
        phase: ContactPhase,
        request: ResolvedSkillRequest,
        context: PlanningContext,
        active_mask: torch.Tensor,
    ) -> ResolvedContactPhase:
        slot = "primary"
        if (
            isinstance(request.goal, CoordinatedPlacementGoal)
            and request.goal.contact is not None
        ):
            slot = (
                "placing" if phase.target == request.goal.contact.placing else "support"
            )
        motion = request.binding.endpoint(slot, "motion").target
        grip = request.binding.endpoint(slot, "grasp")
        held = self.robot.get_qpos(target=True).index_select(0, context.env_ids)
        batch = context.batch_size
        valid = active_mask.clone()
        region = self.regions[phase.target]
        data = {}
        if phase.kind == "joint":
            opened = grip.joint_positions(
                "open", num_envs=batch, device=held.device, dtype=held.dtype
            )
            ids = list(grip.target.joint_ids)
            # The cloth can hold the pads apart. Start opening at the
            # observed gap, as required by the joint velocity check.
            start = context.robot.qpos[:, ids].to(held)
            w = torch.linspace(
                0, 1, self.cfg.release_steps + 1, device=held.device, dtype=held.dtype
            )[1:]
            values = torch.lerp(start[:, None], opened[:, None], w[None, :, None])
            data["open"] = opened
            data["ids"] = torch.tensor(ids, device=held.device)
        elif phase.kind == "grasp":
            p = self._landmark(region, context).to(held)
            yaw = held.new_tensor(region.yaw)
            c, s = yaw.cos(), yaw.sin()
            values = (
                torch.eye(4, device=held.device, dtype=held.dtype)
                .expand(batch, -1, -1)
                .clone()
            )
            values[:, 0, 0] = c
            values[:, 0, 1] = s
            values[:, 1, 0] = s
            values[:, 1, 1] = -c
            values[:, 2, 2] = -1.0
            values[:, :3, 3] = p
            values[:, 2, 3] += region.clearance
            data["closed_qpos"] = grip.joint_positions(
                "grasp", num_envs=batch, device=held.device, dtype=held.dtype
            )
            data["initial_z"] = p[:, 2]
            data["lift"] = request.skill_options.lift_height
        else:
            tcp = self.robot.compute_fk(
                context.robot.qpos[:, list(motion.joint_ids)],
                name=motion.control_part,
                env_ids=context.env_ids.tolist(),
                to_matrix=True,
            )
            goal = tcp.clone()
            edge = None
            if region.edge_clearance:
                # A folded seam can wrap around the open fingertip. Clear it
                # tangentially before moving up from the support plane.
                # Slide parallel to the open pads. A retreat across the jaw
                # gap can sweep the released seam back into the opposite pad.
                outward = self._edge_direction(region, context).to(held)
                jaw = tcp[:, :2, 0]
                tangent = torch.stack((-jaw[:, 1], jaw[:, 0]), dim=1)
                tangent = torch.nn.functional.normalize(tangent, dim=1, eps=1.0e-6)
                projection = (tangent * outward).sum(dim=1, keepdim=True)
                direction = torch.where(
                    projection.abs() < 1.0e-5, outward, projection.sign() * tangent
                )
                edge = direction * region.edge_clearance
                goal[:, :2, 3] += edge
                goal[:, 2, 3] += region.clearance
            elif region.operation == "retract":
                goal[:, :3, 3] -= tcp[:, :3, 2] * region.clearance
            else:
                goal[:, :3, 3] = self._landmark(region, context).to(held)
                goal[:, 2, 3] += region.clearance
            distance = torch.linalg.vector_norm(goal[:, :3, 3] - tcp[:, :3, 3], dim=1)
            if edge is not None:
                distance = distance.new_full(
                    distance.shape,
                    2 * max(region.edge_clearance, abs(region.clearance)),
                )
            # Both contacts are frictional. Limit the carry speed while the
            # hem stretches across the garment to avoid pulling the cuffs out.
            speed = (
                0.16
                if slot != "primary"
                else (0.52 if region.operation == "carry" else 0.25)
            )
            count = max(
                3,
                int(
                    torch.ceil(
                        distance.max() / (speed * context.require_control_dt())
                    ).item()
                ),
            )
            w = torch.linspace(0, 1, count + 1, device=held.device, dtype=held.dtype)[
                1:
            ]
            if region.operation != "retract":
                # Lean toward the destination instead of forcing the wrist vertically
                # above the far side of the garment.
                part = motion.control_part
                root = self.robot.cfg.solver_cfg[part].root_link_name
                base = self.robot.get_link_pose(
                    link_name=root,
                    env_ids=context.env_ids.tolist(),
                    to_matrix=True,
                )
                axis = goal[:, :3, 3] - base[:, :3, 3]
                # Keep a two-hand pinch closer to the surface normal. Opening
                # angled jaws against tension can catch the folded layer.
                axis[:, 2] = -0.65 if slot == "primary" else -1.45
                z = torch.nn.functional.normalize(axis, dim=-1)
                y = torch.nn.functional.normalize(
                    torch.linalg.cross(z, tcp[:, :3, 0]), dim=-1
                )
                goal[:, :3, :3] = torch.stack((torch.linalg.cross(y, z), y, z), dim=2)
            values = interpolate_xpos_batched(tcp, goal, count + 1)[:, 1:]
            if edge is not None:
                # The tangent is horizontal on release and vertical at clearance.
                values[:, :, :2, 3] = (
                    tcp[:, None, :2, 3]
                    + (w * (2 - w))[None, :, None] * edge[:, None, :]
                )
                values[:, :, 2, 3] = tcp[:, None, 2, 3] + region.clearance * w.square()
            elif slot != "primary":
                # Carry a folded edge over the lower layer, easing horizontal
                # travel near each end. Keep the arc independent of the gap
                # at release, so the cloth can land without a long free fall.
                arc = torch.sin(torch.pi * w)
                fraction = (1.0 - torch.cos(torch.pi * w)) * 0.5
                delta = goal[:, :3, 3] - tcp[:, :3, 3]
                values[:, :, :2, 3] = tcp[:, None, :2, 3] + (
                    delta[:, None, :2] * fraction[None, :, None]
                )
                values[:, :, 2, 3] += (
                    0.25
                    * torch.linalg.vector_norm(delta[:, :2], dim=-1, keepdim=True)
                    * arc
                )
            elif region.operation != "retract":
                values[:, :, 2, 3] += (
                    4
                    * w
                    * (1 - w)
                    * (distance[:, None] * 0.32).clamp_max(region.clearance)
                )
        return ResolvedContactPhase(
            values,
            held,
            valid,
            "grasp" if phase.kind == "joint" else "motion",
            tuple(data.items()),
        )

    def begin(
        self,
        cursor: ContactContinuation,
        context: PlanningContext,
        active_mask: torch.Tensor,
    ) -> None:
        """Each phase is derived from its own snapshot, with no mutable reference."""

    def hold_steps(self, target: str) -> int:
        if target != "release":
            raise ValueError("Unknown fabric settle request.")
        return self.cfg.release_steps

    def finish(
        self,
        cursor: ContactContinuation,
        context: PlanningContext,
        active_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[str, ...]]:
        data = dict(cursor.resolved.data)
        accepted = active_mask.clone()
        if cursor.phase.kind == "grasp":
            observed = self._landmark(self.regions[cursor.phase_name], context)
            accepted &= observed[:, 2] - data["initial_z"] >= 0.5 * data["lift"]
        elif cursor.phase.kind == "joint":
            accepted &= (context.robot.qpos[:, data["ids"]] - data["open"]).abs().amax(
                1
            ) < 0.01
        failures = (active_mask & ~accepted).nonzero().flatten().tolist()
        return accepted, tuple(
            f"Fabric contact failed for {cursor.phase_name} in row {r}"
            for r in failures
        )


class _FabricLowerer(RegisteredSemanticLowerer):
    preserves_symbolic_state: ClassVar[bool] = True

    def __init__(self, source):
        self.source = source

    def lower(
        self,
        call: RegisteredSemanticCall,
        *,
        context: PlanningContext,
        bound: BoundSemanticCall,
        option_template: SkillOptions,
    ) -> SemanticLowering:
        key = call.arguments["target"]
        operation = self.source.regions[key].operation
        if operation == "pinch":
            return SemanticLowering(
                goal=ContactPickUpGoal(self.call_id, (ContactPhase("grasp", key),))
            )
        phases = []
        if operation != "release":
            phases.append(ContactPhase("pose", key))
        if operation in ("place", "release"):
            phases.append(
                ContactPhase("joint", key, (ContactPostcondition("hold", "release"),))
            )
        return SemanticLowering(goal=ContactPlaceGoal(self.call_id, tuple(phases)))


class _PinchLowerer(_FabricLowerer):
    call_id: ClassVar[str] = "simulation.pick_fabric"
    target_descriptor: ClassVar = PickUp.descriptor()


class _FoldLowerer(_FabricLowerer):
    call_id: ClassVar[str] = "simulation.place_fabric"
    target_descriptor: ClassVar = Place.descriptor()


class _FabricPickFactory(_FabricFactory):
    call_id: ClassVar[str] = _PinchLowerer.call_id
    target_descriptor: ClassVar = _PinchLowerer.target_descriptor
    lowerer: ClassVar = _PinchLowerer
    operations: ClassVar = ("pinch",)


class _FabricPlaceFactory(_FabricFactory):
    call_id: ClassVar[str] = _FoldLowerer.call_id
    target_descriptor: ClassVar = _FoldLowerer.target_descriptor
    lowerer: ClassVar = _FoldLowerer
    operations: ClassVar = ("place", "carry", "release", "retract")


class _PairedFoldLowerer(_FabricLowerer):
    call_id: ClassVar[str] = "simulation.fold_fabric"
    target_descriptor: ClassVar = CoordinatedPlacement.descriptor()

    def lower(
        self,
        call: RegisteredSemanticCall,
        *,
        context: PlanningContext,
        bound: BoundSemanticCall,
        option_template: SkillOptions,
    ) -> SemanticLowering:
        left, right = call.arguments["placing_target"], call.arguments["support_target"]
        if left == right:
            raise ValueError("A coordinated fold requires two distinct regions.")
        return SemanticLowering(
            goal=CoordinatedPlacementGoal(
                None, None, contact=_CoordinatedContactGoal(self.call_id, left, right)
            )
        )


class _PairedFoldFactory(_FabricFactory):
    call_id: ClassVar[str] = _PairedFoldLowerer.call_id
    target_descriptor: ClassVar = _PairedFoldLowerer.target_descriptor
    lowerer: ClassVar = _PairedFoldLowerer
    operations: ClassVar = ("carry",)

    @property
    def argument_contract(self) -> SemanticCallContract:
        targets = tuple(r.name for r in self.regions)
        return SemanticCallContract(
            required={"placing_target": targets, "support_target": targets},
            optional={},
            resource_slots=("placing", "support"),
        )
