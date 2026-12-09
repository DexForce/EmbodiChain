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
from dataclasses import dataclass, replace
import math
from typing import ClassVar

import torch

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
    SceneArticulationRef,
    SceneLinkRef,
    SceneRegistry,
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


class _PressPointLowerer(_PressLowerer):
    """Press with the stroke measured for each press point, where it has one."""

    def __init__(
        self,
        semantics: dict[str, ObjectSemantics],
        press_distances: dict[str, float],
    ) -> None:
        super().__init__(semantics)
        self._press_distances = press_distances

    def lower(
        self,
        call: RegisteredSemanticCall,
        *,
        context: PlanningContext,
        bound: BoundSemanticCall,
        option_template: SkillOptions,
    ) -> SemanticLowering:
        lowering = super().lower(
            call, context=context, bound=bound, option_template=option_template
        )
        distance = self._press_distances.get(call.arguments["object"])
        if distance is None:
            return lowering
        return SemanticLowering(
            goal=lowering.goal,
            skill_options=replace(option_template, press_distance=distance),
        )


class _TwistLowerer(_ControlLowerer):
    call_id: ClassVar[str] = "simulation.twist"
    target_descriptor: ClassVar[SkillDescriptor] = Twist.descriptor()


class _OpenDoorLowerer(_ControlLowerer):
    call_id: ClassVar[str] = "simulation.open_door"
    target_descriptor: ClassVar[SkillDescriptor] = OpenDoor.descriptor()


def _checked_identifier(value: object, name: str) -> str:
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty string without outer whitespace.")
    return value


def _checked_vector(value: object, name: str, *, nonzero: bool) -> tuple[float, ...]:
    if (
        type(value) is not tuple
        or len(value) != 3
        or any(type(item) not in (int, float) for item in value)
        or not all(math.isfinite(item) for item in value)
    ):
        raise ValueError(f"{name} must contain three finite numbers.")
    vector = tuple(float(item) for item in value)
    if nonzero and math.sqrt(sum(item * item for item in vector)) <= 1.0e-6:
        raise ValueError(f"{name} must be non-zero.")
    return vector


@dataclass(frozen=True, slots=True)
class _PressPointBinding:
    """An explicit press point on one scene entity, in that entity's frame.

    The press needs no joint: ``press_axis`` points into the surface and
    ``press_position`` is the contact point. ``press_distance``, when set,
    replaces the call's press distance for this point only, so parts that give
    way by different amounts are each pressed by their own stroke.
    """

    object_id: str
    press_axis: tuple[float, float, float]
    press_position: tuple[float, float, float]
    press_distance: float | None = None

    def __post_init__(self) -> None:
        _checked_identifier(self.object_id, "object")
        object.__setattr__(
            self,
            "press_axis",
            _checked_vector(self.press_axis, "press_axis", nonzero=True),
        )
        object.__setattr__(
            self,
            "press_position",
            _checked_vector(self.press_position, "press_position", nonzero=False),
        )
        if self.press_distance is not None:
            if (
                type(self.press_distance) not in (int, float)
                or not math.isfinite(self.press_distance)
                or self.press_distance <= 0.0
            ):
                raise ValueError("press_distance must be a positive finite number.")
            object.__setattr__(self, "press_distance", float(self.press_distance))


@dataclass(frozen=True, slots=True)
class _OpenDoorLinkBinding:
    """A handle link whose hinge is resolved from the live articulation."""

    object_id: str
    articulation_id: str
    articulation_simulation_uid: str
    hinge_joint_name: str | None = None
    opening_direction: int = 1

    def __post_init__(self) -> None:
        _checked_identifier(self.object_id, "object")
        _checked_identifier(self.articulation_id, "articulation_id")
        _checked_identifier(
            self.articulation_simulation_uid, "articulation_simulation_uid"
        )
        if self.hinge_joint_name is not None:
            _checked_identifier(self.hinge_joint_name, "hinge_joint_name")
        if type(self.opening_direction) is not int or self.opening_direction not in (
            -1,
            1,
        ):
            raise ValueError("opening_direction must be either -1 or 1.")


@dataclass(frozen=True, slots=True)
class _ControlLowererFactory(RegisteredSemanticLowererFactory):
    object_affordances: tuple[tuple[str, str], ...] = ()
    call_id: ClassVar[str]
    _lowerer_type: ClassVar[type[_ControlLowerer]]
    revision: ClassVar[str] = "1"

    def _inline_object_ids(self) -> tuple[str, ...]:
        """Objects whose affordance this factory builds itself."""
        return ()

    def __post_init__(self) -> None:
        inline = self._inline_object_ids()
        if type(self.object_affordances) is not tuple or not (
            self.object_affordances or inline
        ):
            raise ValueError(
                "Control calls require immutable object/affordance bindings"
            )
        seen = set(inline)
        if len(seen) != len(inline):
            raise ValueError("Control object bindings must be unique")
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

    def _inline_semantics(
        self,
        *,
        simulation: object,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> dict[str, ObjectSemantics]:
        """Build semantics for the factory-owned bindings."""
        del simulation, scene_registry, engine
        return {}

    def create(
        self,
        *,
        simulation: object,
        robot: object,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> RegisteredSemanticLowerer:
        if engine.robot is not robot:
            raise ValueError("Control factory requires the engine's exact robot")
        semantics = {}
        for object_id, affordance_id in self.object_affordances:
            value = scene_registry.object_semantics(object_id, affordance=affordance_id)
            if type(value.affordance) is not _TYPES[self.call_id][3]:
                raise TypeError("Control affordance does not match the Atomic Skill")
            semantics[object_id] = value
        semantics.update(
            self._inline_semantics(
                simulation=simulation, scene_registry=scene_registry, engine=engine
            )
        )
        return self._create_lowerer(semantics)

    def _create_lowerer(
        self, semantics: dict[str, ObjectSemantics]
    ) -> RegisteredSemanticLowerer:
        """Build the lowerer over the resolved object semantics."""
        return self._lowerer_type(semantics)


@dataclass(frozen=True, slots=True)
class _PressLowererFactory(_ControlLowererFactory):
    call_id: ClassVar[str] = _PressLowerer.call_id
    target_descriptor: ClassVar[SkillDescriptor] = _PressLowerer.target_descriptor
    _lowerer_type: ClassVar[type[_ControlLowerer]] = _PressLowerer


@dataclass(frozen=True, slots=True, kw_only=True)
class _PressPointLowererFactory(_PressLowererFactory):
    """Register explicit press points without changing affordance-only revisions."""

    revision: ClassVar[str] = "2"

    press_points: tuple[_PressPointBinding, ...]

    def _inline_object_ids(self) -> tuple[str, ...]:
        if type(self.press_points) is not tuple or any(
            type(value) is not _PressPointBinding for value in self.press_points
        ):
            raise TypeError("press_points must be an exact tuple of press points")
        return tuple(value.object_id for value in self.press_points)

    def _inline_semantics(
        self,
        *,
        simulation: object,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> dict[str, ObjectSemantics]:
        del simulation
        result = {}
        for point in self.press_points:
            entity_id = scene_registry.lookup(point.object_id).ref.entity_id
            result[point.object_id] = ObjectSemantics(
                label="press_target",
                entity_id=entity_id,
                geometry={},
                affordance=PressAffordance(
                    press_axis=torch.tensor(
                        point.press_axis, dtype=torch.float32, device=engine.device
                    ),
                    press_position=point.press_position,
                ),
            )
        return result

    def _create_lowerer(
        self, semantics: dict[str, ObjectSemantics]
    ) -> RegisteredSemanticLowerer:
        return _PressPointLowerer(
            semantics,
            {
                point.object_id: point.press_distance
                for point in self.press_points
                if point.press_distance is not None
            },
        )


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


@dataclass(frozen=True, slots=True, kw_only=True)
class _OpenDoorLinkLowererFactory(_OpenDoorLowererFactory):
    """Register handle links without changing affordance-only revisions."""

    revision: ClassVar[str] = "2"

    articulation_links: tuple[_OpenDoorLinkBinding, ...]

    def _inline_object_ids(self) -> tuple[str, ...]:
        if type(self.articulation_links) is not tuple or any(
            type(value) is not _OpenDoorLinkBinding for value in self.articulation_links
        ):
            raise TypeError(
                "articulation_links must be an exact tuple of link bindings"
            )
        return tuple(value.object_id for value in self.articulation_links)

    def _inline_semantics(
        self,
        *,
        simulation: object,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> dict[str, ObjectSemantics]:
        del engine
        result = {}
        for link in self.articulation_links:
            registration = scene_registry.lookup(
                link.object_id, expected_type=SceneLinkRef
            )
            if registration.parent != SceneArticulationRef(link.articulation_id):
                raise ValueError(
                    f"Configured link {link.object_id!r} must belong to "
                    f"articulation {link.articulation_id!r}."
                )
            native_link_name = registration.native_name
            if type(native_link_name) is not str or not native_link_name:
                raise RuntimeError(
                    f"Configured link {link.object_id!r} has no native link name."
                )
            get_articulation = getattr(simulation, "get_articulation", None)
            if not callable(get_articulation):
                raise TypeError("simulation must provide get_articulation().")
            articulation = get_articulation(link.articulation_simulation_uid)
            if articulation is None:
                raise RuntimeError(
                    "Configured OpenDoor requires articulation "
                    f"{link.articulation_simulation_uid!r}."
                )
            result[link.object_id] = ObjectSemantics(
                label="articulation_link",
                entity_id=registration.ref.entity_id,
                geometry={},
                affordance=OpenDoorAffordance.from_articulation(
                    articulation,
                    native_link_name,
                    hinge_joint_name=link.hinge_joint_name,
                    opening_direction=link.opening_direction,
                ),
            )
        return result
