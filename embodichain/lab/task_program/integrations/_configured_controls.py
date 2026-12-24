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

"""Configured typed control calls; all geometry remains runtime-owned."""

from __future__ import annotations
from dataclasses import dataclass
from typing import ClassVar
from embodichain.lab.sim.atomic_skills import (
    SkillOptions,
    AtomicSkillEngine,
    ObjectSemantics,
    PlanningContext,
    SceneEntityPose,
    SkillDescriptor,
    Press,
    PressGoal,
    PressOptions,
    Twist,
    TwistGoal,
    TwistOptions,
    OpenDoor,
    OpenDoorGoal,
    OpenDoorOptions,
)
from embodichain.lab.sim.affordance.interactions import (
    PressAffordance,
    TwistAffordance,
    OpenDoorAffordance,
)
from embodichain.lab.task_program.compiler.lowering import (
    RegisteredSemanticLowerer,
    SemanticLowering,
)
from embodichain.lab.task_program.semantics import (
    BoundSemanticCall,
    RegisteredSemanticCall,
    SceneRegistry,
    SceneLinkRef,
    SceneObjectRef,
    SceneArticulationRef,
)
from embodichain.lab.task_program.language.semantic_contracts import (
    validate_semantic_call_payload,
)
from .extensions import RegisteredSemanticLowererFactory

__all__: list[str] = []
_TYPES = {
    "simulation.press": (Press, PressGoal, PressOptions, PressAffordance),
    "simulation.twist": (Twist, TwistGoal, TwistOptions, TwistAffordance),
    "simulation.open_door": (
        OpenDoor,
        OpenDoorGoal,
        OpenDoorOptions,
        OpenDoorAffordance,
    ),
}


class _ControlLowerer(RegisteredSemanticLowerer):
    preserves_symbolic_state: ClassVar[bool] = True

    def __init__(self, semantics: dict[str, ObjectSemantics]) -> None:
        self._semantics = semantics

    def lower(
        self,
        call: RegisteredSemanticCall,
        *,
        context: PlanningContext,
        bound: BoundSemanticCall,
        option_template: SkillOptions,
    ) -> SemanticLowering:
        resource = bound.binding.resources.get("primary")
        if resource is None or "motion" not in resource.endpoints:
            raise ValueError("Control call requires a bound primary motion endpoint")
        state_key = resource.endpoints["motion"].task_state_key
        if context.task.get_held_object(state_key) is not None:
            raise ValueError("Control call requires the selected hand to be free")
        if call.semantic_id != self.call_id:
            raise ValueError("Control call identity differs from its lowerer")
        validate_semantic_call_payload(
            {
                "kind": "registered",
                "call_id": self.call_id,
                "arguments": dict(call.arguments),
                "resources": dict(call.resources),
            }
        )
        _, goal_type, options_type, _ = _TYPES[self.call_id]
        if type(option_template) is not options_type:
            raise TypeError("Control call has incompatible options")
        object_id = call.arguments["object"]
        if object_id not in self._semantics:
            raise ValueError(f"Control object {object_id!r} is not configured")
        kwargs = dict(
            semantics=self._semantics[object_id], target_pose=SceneEntityPose(object_id)
        )
        if self.call_id == "simulation.open_door":
            kwargs["open_fraction"] = 1.0 if call.arguments["state"] == "open" else 0.0
        return SemanticLowering(goal=goal_type(**kwargs))


class _PressLowerer(_ControlLowerer):
    call_id: ClassVar[str] = "simulation.press"
    target_descriptor: ClassVar[SkillDescriptor] = Press.descriptor()


class _TwistLowerer(_ControlLowerer):
    call_id: ClassVar[str] = "simulation.twist"
    target_descriptor: ClassVar[SkillDescriptor] = Twist.descriptor()


class _OpenDoorLowerer(_ControlLowerer):
    call_id: ClassVar[str] = "simulation.open_door"
    target_descriptor: ClassVar[SkillDescriptor] = OpenDoor.descriptor()


@dataclass(frozen=True, slots=True)
class _ControlLowererFactory(RegisteredSemanticLowererFactory):
    object_affordances: tuple[tuple[str, str], ...]
    call_id: ClassVar[str]
    _lowerer_type: ClassVar[type[_ControlLowerer]]
    revision: ClassVar[str] = "1"

    def __post_init__(self) -> None:
        if type(self.object_affordances) is not tuple or not self.object_affordances:
            raise ValueError(
                "Control calls require immutable object/affordance bindings"
            )
        seen = set()
        for pair in self.object_affordances:
            if (
                type(pair) is not tuple
                or len(pair) != 2
                or any(not isinstance(v, str) or not v.strip() for v in pair)
                or pair[0] in seen
            ):
                raise ValueError(
                    "Control object/affordance bindings must be unique nonempty pairs"
                )
            seen.add(pair[0])

    def create(
        self,
        *,
        simulation: object,
        robot: object,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> RegisteredSemanticLowerer:
        del simulation
        if engine.robot is not robot:
            raise ValueError("Control factory requires the engine's exact robot")
        semantics = {}
        for object_id, affordance_id in self.object_affordances:
            value = scene_registry.object_semantics(object_id, affordance=affordance_id)
            if type(value.affordance) is not _TYPES[self.call_id][3]:
                raise TypeError("Control affordance does not match the Atomic Skill")
            semantics[object_id] = value
        return self._lowerer_type(semantics)


@dataclass(frozen=True, slots=True)
class _PressLowererFactory(_ControlLowererFactory):
    call_id: ClassVar[str] = _PressLowerer.call_id
    target_descriptor: ClassVar[SkillDescriptor] = _PressLowerer.target_descriptor
    _lowerer_type: ClassVar[type[_ControlLowerer]] = _PressLowerer


@dataclass(frozen=True, slots=True)
class _TwistLowererFactory(_ControlLowererFactory):
    call_id: ClassVar[str] = _TwistLowerer.call_id
    target_descriptor: ClassVar[SkillDescriptor] = _TwistLowerer.target_descriptor
    _lowerer_type: ClassVar[type[_ControlLowerer]] = _TwistLowerer


@dataclass(frozen=True, slots=True)
class _OpenDoorLowererFactory(_ControlLowererFactory):
    call_id: ClassVar[str] = _OpenDoorLowerer.call_id
    target_descriptor: ClassVar[SkillDescriptor] = _OpenDoorLowerer.target_descriptor
    _lowerer_type: ClassVar[type[_ControlLowerer]] = _OpenDoorLowerer


@dataclass(frozen=True, slots=True)
class _LinkPressFactory(RegisteredSemanticLowererFactory):
    """Bind contact geometry in the live link frame, independent of reset pose."""

    contacts: tuple[tuple[str, tuple[float, ...], tuple[float, ...]], ...]
    call_id: ClassVar[str] = _PressLowerer.call_id
    target_descriptor: ClassVar[SkillDescriptor] = _PressLowerer.target_descriptor
    revision: ClassVar[str] = "1"

    def __post_init__(self) -> None:
        if not self.contacts or len({row[0] for row in self.contacts}) != len(
            self.contacts
        ):
            raise ValueError("Press requires unique, nonempty link contacts.")
        if any(sum(x * x for x in axis) <= 1e-12 for _, axis, _ in self.contacts):
            raise ValueError("Press contact axis must be nonzero.")

    def create(
        self,
        *,
        simulation: object,
        robot: object,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> RegisteredSemanticLowerer:
        import torch

        if engine.robot is not robot:
            raise ValueError("Press requires the engine's exact robot.")
        semantics = {}
        for link, axis, point in self.contacts:
            ref = scene_registry.resolve(link)
            if not isinstance(ref, (SceneLinkRef, SceneObjectRef)):
                raise TypeError("Press requires a rigid object or articulation link.")
            semantics[link] = ObjectSemantics(
                entity_id=ref.entity_id,
                geometry={},
                affordance=PressAffordance(
                    press_axis=torch.tensor(axis, dtype=torch.float32),
                    press_position=point,
                ),
            )
        return _PressLowerer(semantics)


@dataclass(frozen=True, slots=True)
class _TwistContactFactory(RegisteredSemanticLowererFactory):
    """Bind contact geometry in the live object frame, independent of reset pose."""

    contacts: tuple[
        tuple[str, tuple[float, ...], tuple[float, ...], tuple[float, ...], float], ...
    ]
    call_id: ClassVar[str] = _TwistLowerer.call_id
    target_descriptor: ClassVar[SkillDescriptor] = _TwistLowerer.target_descriptor
    revision: ClassVar[str] = "1"

    def __post_init__(self) -> None:
        if not self.contacts or len({row[0] for row in self.contacts}) != len(
            self.contacts
        ):
            raise ValueError("Twist requires unique, nonempty object contacts.")
        if any(sum(x * x for x in axis) <= 1e-12 for _, axis, *_ in self.contacts):
            raise ValueError("Twist contact axis must be nonzero.")

    def create(
        self,
        *,
        simulation: object,
        robot: object,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> RegisteredSemanticLowerer:
        import torch

        if engine.robot is not robot:
            raise ValueError("Twist requires the engine's exact robot.")
        semantics = {}
        for link, axis, origin, point, roll in self.contacts:
            ref = scene_registry.resolve(link)
            if not isinstance(ref, SceneObjectRef):
                raise TypeError("Twist requires a rigid object with a local axis.")
            semantics[link] = ObjectSemantics(
                entity_id=ref.entity_id,
                geometry={},
                affordance=TwistAffordance(
                    twist_axis=torch.tensor(axis, dtype=torch.float32),
                    axis_origin=origin,
                    grasp_position=point,
                    grasp_roll=roll,
                ),
            )
        return _TwistLowerer(semantics)


@dataclass(frozen=True, slots=True)
class _HingeControlFactory(RegisteredSemanticLowererFactory):
    """Read hinge geometry and joint limits from the bound articulation."""

    link: str
    articulation_id: str
    articulation_simulation_uid: str
    opening_direction: int
    call_id: ClassVar[str] = _OpenDoorLowerer.call_id
    target_descriptor: ClassVar[SkillDescriptor] = _OpenDoorLowerer.target_descriptor
    revision: ClassVar[str] = "1"

    def __post_init__(self) -> None:
        if self.opening_direction not in (-1, 1):
            raise ValueError("Opening direction must be -1 or 1.")

    def create(
        self,
        *,
        simulation: object,
        robot: object,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> RegisteredSemanticLowerer:
        if engine.robot is not robot:
            raise ValueError("Door control requires the engine's exact robot.")
        registration = scene_registry.lookup(self.link, expected_type=SceneLinkRef)
        if registration.parent != SceneArticulationRef(self.articulation_id):
            raise ValueError("Door link must belong to the configured articulation.")
        if not registration.native_name:
            raise ValueError("Door link requires a native name.")
        articulation = simulation.get_articulation(self.articulation_simulation_uid)
        if articulation is None:
            raise ValueError("Door articulation is missing.")
        hinge = OpenDoorAffordance.from_articulation(
            articulation,
            registration.native_name,
            opening_direction=self.opening_direction,
        )
        return _OpenDoorLowerer(
            {
                self.link: ObjectSemantics(
                    entity_id=self.link, geometry={}, affordance=hinge
                )
            }
        )
