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

"""Static workflow analysis and JIT semantic-call lowering."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import Enum
import math
from types import MappingProxyType
from typing import ClassVar, TypeVar
from uuid import uuid4

import torch

from embodichain.utils.math import pose_inv

from embodichain.lab.sim.affordance import (
    Affordance,
)
from embodichain.lab.sim.atomic_skills import (
    SkillControlOverrides,
    SkillInvocation,
    SkillOptions,
    GraspGoal,
    HandOverGoal,
    HandOverOptions,
    HeldObjectState,
    PickUpOptions,
    PlaceGoal,
    PlaceOptions,
    PhaseEffectGateRequirement,
    PlanningContext,
    PoseGoalValue,
    SceneEntityPose,
    SkillDescriptor,
)
from embodichain.lab.sim.atomic_skills.goals import resolve_pose_goal
from embodichain.lab.sim.atomic_skills.primitives.pick_up import (
    HandoverExchangeScreen,
)
from embodichain.lab.task_program.semantics.calls import (
    HandOver,
    MoveHeldObjectCall,
    SemanticRelativePose,
    Pick,
    Place,
    RegisteredSemanticCall,
    SemanticCallSpec,
    SemanticPose,
)
from embodichain.lab.task_program.semantics.effects import (
    CONTACT_EFFECT_CHANNEL,
    CONSTRAINT_EFFECT_CHANNEL,
    POSE_RELATION_EFFECT_CHANNEL,
    BinaryEffectClause,
    BinaryEvidenceKind,
    CompositeEffectMonitorFactory,
    CoordinatedHeldObjectCleanupExpectation,
    EffectClause,
    EffectMonitor,
    EffectMonitorRef,
    EffectMonitorRegistry,
    EffectEvidenceSourceRef,
    EffectStateExpectation,
    HeldObjectRelation,
    HeldObjectStateExpectation,
    PoseRelationClause,
    PoseRelationExpectation,
    ScalarEffectClause,
    ScalarExpectation,
    SemanticEffectKind,
    SemanticEffectSpec,
    SymbolicStateKey,
)
from embodichain.lab.task_program.semantics.integration import (
    BoundSemanticCall,
    BoundSemanticIntegration,
    PathPart,
    SemanticDiagnostic,
    SemanticValidationError,
)
from embodichain.lab.task_program.semantics.profiles import EffectAssurance
from embodichain.lab.task_program.semantics.scene import (
    ContainerAffordance,
    PLACEMENT_TARGET_AFFORDANCE_REVISION,
    PLACE_IN_AFFORDANCE_CAPABILITY,
    PLACE_ON_AFFORDANCE_CAPABILITY,
    SceneAffordanceRef,
    SceneObjectRef,
    SupportSurfaceAffordance,
)
from embodichain.lab.task_program.semantics._validation import (
    validate_identifier as _validate_identifier,
)

OptionT = TypeVar("OptionT", bound=SkillOptions)


def _diagnostic(
    code: str,
    path: tuple[PathPart, ...],
    message: str,
    candidates: tuple[str, ...] = (),
) -> SemanticValidationError:
    """Build one pathful semantic compiler error."""
    return SemanticValidationError(SemanticDiagnostic(code, path, message, candidates))


@dataclass(frozen=True, slots=True)
class SemanticRelationTarget:
    """Statically selected relation affordance awaiting typed grounding."""

    capability: str
    affordance: SceneAffordanceRef
    payload_type: type[Affordance]
    payload_revision: str

    def __post_init__(self) -> None:
        _validate_identifier(self.capability, field_name="relation capability")
        if type(self.affordance) is not SceneAffordanceRef:
            raise TypeError("affordance must be exactly SceneAffordanceRef.")
        if not isinstance(self.payload_type, type) or not issubclass(
            self.payload_type, Affordance
        ):
            raise TypeError("payload_type must be an Affordance subclass.")
        _validate_identifier(
            self.payload_revision,
            field_name="relation payload_revision",
        )

    @property
    def grounder_key(self) -> tuple[str, type[Affordance], str]:
        """Return the exact typed/versioned grounder lookup key."""
        return self.capability, self.payload_type, self.payload_revision


class RelationTargetGrounder(ABC):
    """Shared implementation that converts one relation into object pose."""

    capability: ClassVar[str]
    affordance_type: ClassVar[type[Affordance]]
    affordance_revision: ClassVar[str]

    @abstractmethod
    def ground(
        self,
        relation: SemanticRelationTarget,
        *,
        affordance: Affordance,
        context: PlanningContext,
    ) -> PoseGoalValue:
        """Return an object-space target from current state and typed payload.

        Args:
            relation: Statically selected relation metadata.
            affordance: Owned exact-type affordance payload.
            context: Latest immutable planning observation.

        Returns:
            Direct or scene-relative desired object pose.
        """


class SupportSurfaceRelationTargetGrounder(RelationTargetGrounder):
    """Ground a declared support target frame to a late-bound object pose."""

    capability: ClassVar[str] = PLACE_ON_AFFORDANCE_CAPABILITY
    affordance_type: ClassVar[type[Affordance]] = SupportSurfaceAffordance
    affordance_revision: ClassVar[str] = PLACEMENT_TARGET_AFFORDANCE_REVISION

    def ground(
        self,
        relation: SemanticRelationTarget,
        *,
        affordance: Affordance,
        context: PlanningContext,
    ) -> SceneEntityPose:
        """Return the current support-relative target frame."""
        del context
        if type(affordance) is not SupportSurfaceAffordance:
            raise TypeError("affordance must be exactly SupportSurfaceAffordance.")
        return SceneEntityPose(
            relation.affordance.entity_id,
            minimum_confidence=affordance.minimum_confidence,
        )


class ContainerRelationTargetGrounder(RelationTargetGrounder):
    """Ground a declared container target frame to a late-bound object pose."""

    capability: ClassVar[str] = PLACE_IN_AFFORDANCE_CAPABILITY
    affordance_type: ClassVar[type[Affordance]] = ContainerAffordance
    affordance_revision: ClassVar[str] = PLACEMENT_TARGET_AFFORDANCE_REVISION

    def ground(
        self,
        relation: SemanticRelationTarget,
        *,
        affordance: Affordance,
        context: PlanningContext,
    ) -> SceneEntityPose:
        """Return the release frame offset along the target's local z-axis."""
        if type(affordance) is not ContainerAffordance:
            raise TypeError("affordance must be exactly ContainerAffordance.")
        relative_pose = None
        if affordance.release_clearance > 0.0:
            relative_pose = torch.eye(
                4,
                dtype=context.robot.qpos.dtype,
                device=context.robot.qpos.device,
            )
            relative_pose[2, 3] = affordance.release_clearance
        return SceneEntityPose(
            relation.affordance.entity_id,
            relative_pose=relative_pose,
            minimum_confidence=affordance.minimum_confidence,
        )


@dataclass(frozen=True, slots=True)
class SemanticObjectTarget:
    """One object-space look-ahead target.

    Exactly one source is set. Relation targets remain late-bound and require
    an explicitly installed typed/versioned grounder. Orientation preservation
    records the downstream placement policy so pickup feasibility checks use
    the same object target that placement will eventually lower.
    ``approach_clearance`` is the world-z distance above the target from which
    the downstream call approaches it; a pickup that screens downstream
    approaches also requires that raised pose to be reachable.
    """

    pose: SemanticPose | SemanticRelativePose | SceneEntityPose | None = None
    relation: SemanticRelationTarget | None = None
    preserve_current_object_orientation: bool = False
    approach_clearance: float = 0.0

    def __post_init__(self) -> None:
        selected = sum(value is not None for value in (self.pose, self.relation))
        if selected != 1:
            raise ValueError(
                "SemanticObjectTarget requires exactly one of pose or relation."
            )
        if self.pose is not None:
            if type(self.pose) in (SemanticPose, SemanticRelativePose):
                object.__setattr__(self, "pose", self.pose.snapshot())
            elif type(self.pose) is SceneEntityPose:
                object.__setattr__(self, "pose", self.pose.snapshot())
            else:
                raise TypeError(
                    "pose must be exactly SemanticPose, SceneEntityPose, or None."
                )
        if self.relation is not None and (
            type(self.relation) is not SemanticRelationTarget
        ):
            raise TypeError("relation must be exactly SemanticRelationTarget or None.")
        if type(self.preserve_current_object_orientation) is not bool:
            raise TypeError("preserve_current_object_orientation must be a bool.")
        if (
            isinstance(self.approach_clearance, bool)
            or not isinstance(self.approach_clearance, (int, float))
            or not math.isfinite(self.approach_clearance)
            or self.approach_clearance < 0.0
        ):
            raise ValueError("approach_clearance must be finite and non-negative.")


def _raised_pose_goal(target: PoseGoalValue, height: float) -> PoseGoalValue:
    """Return a pose goal translated by ``height`` along world z.

    A late-bound scene pose stays late-bound: the offset is added to its world
    displacement.
    """
    if isinstance(target, torch.Tensor):
        raised = target.clone()
        raised[..., 2, 3] += height
        return raised
    offset = torch.tensor([0.0, 0.0, height], dtype=torch.float32)
    if target.world_displacement is not None:
        offset = target.world_displacement + offset.to(target.world_displacement)
    return replace(target, world_displacement=offset)


@dataclass(frozen=True, slots=True)
class SemanticEffectDependency:
    """A consumer's verified-held-state dependency on an earlier call."""

    producer_index: int | None
    consumer_index: int
    object: SceneObjectRef

    def __post_init__(self) -> None:
        if self.producer_index is not None and (
            type(self.producer_index) is not int or self.producer_index < 0
        ):
            raise ValueError("producer_index must be non-negative or None.")
        if type(self.consumer_index) is not int or self.consumer_index < 0:
            raise ValueError("consumer_index must be non-negative.")
        if self.producer_index is not None and (
            self.producer_index >= self.consumer_index
        ):
            raise ValueError("producer_index must precede consumer_index.")
        if type(self.object) is not SceneObjectRef:
            raise TypeError("object must be exactly SceneObjectRef.")


@dataclass(frozen=True, slots=True)
class AnalyzedSemanticCall:
    """One statically linked call plus workflow-derived lowering metadata."""

    index: int
    bound: BoundSemanticCall
    effect_kind: SemanticEffectKind
    effect_assurance: EffectAssurance
    symbolic_writes: frozenset[SymbolicStateKey] = frozenset()
    opaque_symbolic_effect: bool = False
    effect_monitor_ref: EffectMonitorRef | None = None
    downstream_object_targets: tuple[SemanticObjectTarget, ...] = ()
    handover_source_pick_object_part: str | None = None
    handover_after_pick: BoundSemanticCall | None = None
    requires_verified_held_object: bool = False
    requires_fresh_observation: bool = True
    policy_preset_id: str | None = None
    handover_from_held: bool = False

    def __post_init__(self) -> None:
        if type(self.index) is not int or self.index < 0:
            raise ValueError("index must be a non-negative integer.")
        if type(self.bound) is not BoundSemanticCall:
            raise TypeError("bound must be exactly BoundSemanticCall.")
        if not isinstance(self.effect_kind, SemanticEffectKind):
            raise TypeError("effect_kind must be a SemanticEffectKind.")
        if not isinstance(self.effect_assurance, EffectAssurance):
            raise TypeError("effect_assurance must be an EffectAssurance.")
        if type(self.symbolic_writes) is not frozenset or not all(
            type(write) is SymbolicStateKey for write in self.symbolic_writes
        ):
            raise TypeError(
                "symbolic_writes must be an exact frozenset of "
                "SymbolicStateKey values."
            )
        if type(self.opaque_symbolic_effect) is not bool:
            raise TypeError("opaque_symbolic_effect must be a bool.")
        if self.opaque_symbolic_effect and self.symbolic_writes:
            raise ValueError(
                "Opaque symbolic effects cannot also claim inferred exact keys."
            )
        if self.effect_monitor_ref is not None:
            if not isinstance(self.effect_monitor_ref, EffectMonitorRef):
                raise TypeError(
                    "effect_monitor_ref must be an EffectMonitorRef or None."
                )
            object.__setattr__(
                self,
                "effect_monitor_ref",
                self.effect_monitor_ref.snapshot(),
            )
        targets = tuple(self.downstream_object_targets)
        if not all(type(target) is SemanticObjectTarget for target in targets):
            raise TypeError(
                "downstream_object_targets must contain exact "
                "SemanticObjectTarget values."
            )
        object.__setattr__(self, "downstream_object_targets", targets)
        if self.handover_source_pick_object_part is not None and (
            type(self.handover_source_pick_object_part) is not str
            or not self.handover_source_pick_object_part
        ):
            raise TypeError(
                "handover_source_pick_object_part must be a non-empty string "
                "or None."
            )
        if self.handover_after_pick is not None and (
            type(self.handover_after_pick) is not BoundSemanticCall
        ):
            raise TypeError("handover_after_pick must be a BoundSemanticCall or None.")
        if type(self.requires_verified_held_object) is not bool:
            raise TypeError("requires_verified_held_object must be a bool.")
        if type(self.requires_fresh_observation) is not bool:
            raise TypeError("requires_fresh_observation must be a bool.")
        if self.policy_preset_id is not None:
            _validate_identifier(self.policy_preset_id, field_name="policy_preset_id")
            if self.policy_preset_id != self.bound.preset.preset_id:
                raise ValueError(
                    "Occurrence preset must match the freshly linked call."
                )
        if type(self.handover_from_held) is not bool:
            raise TypeError("handover_from_held must be a bool.")

    @property
    def call(self) -> SemanticCallSpec:
        """Return the canonical linked semantic call."""
        return self.bound.linked.call


@dataclass(frozen=True, slots=True, init=False)
class SemanticWorkflow:
    """Factory-owned immutable result of static workflow analysis."""

    workflow_id: str
    calls: tuple[AnalyzedSemanticCall, ...]
    effect_dependencies: tuple[SemanticEffectDependency, ...] = ()
    engine_owner_id: str = field(repr=False, compare=False, default="")
    skill_catalog_revision: int = field(repr=False, compare=False, default=0)
    compiler_id: str = field(repr=False, compare=False, default="")

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Reject construction outside :class:`SemanticCallCompiler`."""
        del args, kwargs
        raise TypeError(
            "SemanticWorkflow values are created by " "SemanticCallCompiler.analyze()."
        )

    @classmethod
    def _create(
        cls,
        *,
        workflow_id: str,
        calls: tuple[AnalyzedSemanticCall, ...],
        effect_dependencies: tuple[SemanticEffectDependency, ...],
        engine_owner_id: str,
        skill_catalog_revision: int,
        compiler_id: str,
    ) -> SemanticWorkflow:
        """Create one owned workflow after compiler analysis."""
        instance = object.__new__(cls)
        object.__setattr__(instance, "workflow_id", workflow_id)
        object.__setattr__(instance, "calls", calls)
        object.__setattr__(instance, "effect_dependencies", effect_dependencies)
        object.__setattr__(instance, "engine_owner_id", engine_owner_id)
        object.__setattr__(
            instance,
            "skill_catalog_revision",
            skill_catalog_revision,
        )
        object.__setattr__(instance, "compiler_id", compiler_id)
        instance.__post_init__()
        return instance

    def __post_init__(self) -> None:
        _validate_identifier(self.workflow_id, field_name="workflow_id")
        calls = tuple(self.calls)
        if not calls:
            raise ValueError("SemanticWorkflow requires at least one call.")
        if not all(type(call) is AnalyzedSemanticCall for call in calls):
            raise TypeError("calls must contain exact AnalyzedSemanticCall values.")
        if tuple(call.index for call in calls) != tuple(range(len(calls))):
            raise ValueError("SemanticWorkflow call indices must be contiguous.")
        dependencies = tuple(self.effect_dependencies)
        if not all(
            type(dependency) is SemanticEffectDependency for dependency in dependencies
        ):
            raise TypeError(
                "effect_dependencies must contain exact "
                "SemanticEffectDependency values."
            )
        _validate_identifier(self.engine_owner_id, field_name="engine_owner_id")
        _validate_identifier(self.compiler_id, field_name="compiler_id")
        if type(self.skill_catalog_revision) is not int or (
            self.skill_catalog_revision < 0
        ):
            raise ValueError("skill_catalog_revision must be non-negative.")
        object.__setattr__(self, "calls", calls)
        object.__setattr__(self, "effect_dependencies", dependencies)


@dataclass(frozen=True, slots=True)
class RegisteredHeldObjectEffect:
    """One registered held relation with optional acquisition or release phases.

    Acquisition phases use the existing verified gate and planned-effect guard.
    Attached retention-only phases guard an existing verified input hold without
    declaring a new acquisition gate.
    Empty phase declarations preserve terminal-only extension behavior.

    Args:
        expectation_id: Unique expectation within this effect contract.
        relation: Required terminal attachment or detachment.
        object_id: Canonical scene object identity.
        slot_id: Bound Atomic Skill resource slot owning the relation.
        allow_missing_detached_baseline: Allow a composite skill that acquires
            and releases internally to start without an incoming verified hold.
        acquire_before_segment: Optional exact Atomic plan segment preceded by
            a verified acquisition gate.
        retain_during_segments: Ordered unique segments guarded against loss.
            Acquisition starts at its gate; release retains the verified input hold.
        release_before_segment: Optional exact segment preceded by verified
            detachment, such as retracting after relative placement.
    """

    expectation_id: str
    relation: HeldObjectRelation
    object_id: str
    slot_id: str
    allow_missing_detached_baseline: bool = False
    acquire_before_segment: str | None = None
    retain_during_segments: tuple[str, ...] = ()
    release_before_segment: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        for field_name in ("expectation_id", "object_id", "slot_id"):
            _validate_identifier(
                getattr(self, field_name),
                field_name=f"RegisteredHeldObjectEffect.{field_name}",
            )
        if not isinstance(self.relation, HeldObjectRelation):
            raise TypeError("relation must be a HeldObjectRelation.")
        if type(self.allow_missing_detached_baseline) is not bool:
            raise TypeError("allow_missing_detached_baseline must be a bool.")
        if (
            self.allow_missing_detached_baseline
            and self.relation is not HeldObjectRelation.DETACHED
        ):
            raise ValueError(
                "Only detached relations may allow a missing verified baseline."
            )
        if type(self.retain_during_segments) is not tuple:
            raise TypeError("retain_during_segments must be an exact tuple.")
        segments = self.retain_during_segments
        acquiring = self.acquire_before_segment is not None
        releasing = self.release_before_segment is not None
        if acquiring and releasing:
            raise ValueError(
                "A held relation cannot declare both acquisition and release gates."
            )
        if (acquiring or releasing) and not segments:
            raise ValueError(
                "Registered phase checks require both a gate and retention phases."
            )
        if (
            segments
            and not (acquiring or releasing)
            and self.relation is not HeldObjectRelation.ATTACHED
        ):
            raise ValueError(
                "Retention without a gate requires an attached input hold."
            )
        if acquiring:
            if self.relation is not HeldObjectRelation.ATTACHED:
                raise ValueError(
                    "Only attached effects can declare acquisition phases."
                )
            _validate_identifier(
                self.acquire_before_segment, field_name="acquire_before_segment"
            )
            if segments[0] != self.acquire_before_segment:
                raise ValueError(
                    "Retention phases must start at acquisition and be unique."
                )
        if releasing:
            if (
                self.relation is not HeldObjectRelation.DETACHED
                or self.allow_missing_detached_baseline
            ):
                raise ValueError(
                    "Release phase checks require an incoming verified hold."
                )
            _validate_identifier(
                self.release_before_segment, field_name="release_before_segment"
            )
            if self.release_before_segment in segments:
                raise ValueError("Release boundary cannot retain the released object.")
        for segment in segments:
            _validate_identifier(segment, field_name="retain_during_segments")
        if len(set(segments)) != len(segments):
            raise ValueError("Retention phases must be unique.")
        object.__setattr__(self, "retain_during_segments", segments)


@dataclass(frozen=True, slots=True)
class RegisteredSemanticEffect:
    """Declarative registered-call effect grounded by the canonical compiler.

    Args:
        effect_kind: Semantic effect category. Attachment, release and transfer
            enforce their respective held-relation combinations.
        held_objects: Unique held relations addressed by expectation and slot.

    These declarations select measured expectations and do not themselves
    establish physical success or change the bound preset's effect assurance.
    """

    effect_kind: SemanticEffectKind
    held_objects: tuple[RegisteredHeldObjectEffect, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.effect_kind, SemanticEffectKind):
            raise TypeError("effect_kind must be a SemanticEffectKind.")
        held_objects = tuple(self.held_objects)
        if not held_objects or not all(
            type(value) is RegisteredHeldObjectEffect for value in held_objects
        ):
            raise TypeError(
                "held_objects must contain RegisteredHeldObjectEffect values."
            )
        if len({value.expectation_id for value in held_objects}) != len(held_objects):
            raise ValueError("Registered effect expectation IDs must be unique.")
        if len({value.slot_id for value in held_objects}) != len(held_objects):
            raise ValueError("Registered effect resource slots must be unique.")
        if sum(bool(value.retain_during_segments) for value in held_objects) > 1:
            raise ValueError("Registered effects support one phased held relation.")
        relations = {value.relation for value in held_objects}
        if self.effect_kind is SemanticEffectKind.ATTACH and relations != {
            HeldObjectRelation.ATTACHED
        }:
            raise ValueError("An attach contract requires attached relations.")
        if self.effect_kind is SemanticEffectKind.RELEASE and relations != {
            HeldObjectRelation.DETACHED
        }:
            raise ValueError("A release contract requires detached relations.")
        if self.effect_kind is SemanticEffectKind.TRANSFER and relations != {
            HeldObjectRelation.ATTACHED,
            HeldObjectRelation.DETACHED,
        }:
            raise ValueError(
                "A transfer contract requires attached and detached relations."
            )
        object.__setattr__(self, "held_objects", held_objects)


@dataclass(frozen=True, slots=True)
class SemanticLowering:
    """Registered-lowerer output wrapped by compiler-owned invocation policy."""

    goal: object
    skill_options: SkillOptions | None = None
    control_overrides: SkillControlOverrides = field(
        default_factory=SkillControlOverrides
    )
    registered_effect: RegisteredSemanticEffect | None = None

    failed_preconditions: Mapping[int, str] = field(default_factory=dict)
    """Measured grounding failures by physical environment ID."""

    def __post_init__(self) -> None:
        failures = dict(self.failed_preconditions)
        if any(
            type(env_id) is not int
            or env_id < 0
            or not isinstance(reason, str)
            or not reason
            for env_id, reason in failures.items()
        ):
            raise ValueError("Grounding failures require physical env IDs and reasons.")
        object.__setattr__(self, "failed_preconditions", MappingProxyType(failures))
        if self.skill_options is not None and not isinstance(
            self.skill_options, SkillOptions
        ):
            raise TypeError("skill_options must be an SkillOptions or None.")
        if type(self.control_overrides) is not SkillControlOverrides:
            raise TypeError("control_overrides must be exactly SkillControlOverrides.")
        if (
            self.registered_effect is not None
            and type(self.registered_effect) is not RegisteredSemanticEffect
        ):
            raise TypeError(
                "registered_effect must be a RegisteredSemanticEffect or None."
            )


class RegisteredSemanticLowerer(ABC):
    """Explicitly installed implementation for one registered call ID."""

    call_id: ClassVar[str]
    target_descriptor: ClassVar[SkillDescriptor]
    effect_contract_kind: ClassVar[SemanticEffectKind | None] = None
    preserves_symbolic_state: ClassVar[bool] = False
    """Whether the call leaves compiler-owned symbolic ``TaskState`` unchanged.

    The default is deliberately opaque.  A lowerer may opt in only when it has
    no registered effect contract and its execution cannot attach, detach, or
    transfer a held object.  This declaration does not make the call
    transparent to geometric pickup look-ahead; that remains governed by
    :meth:`pick_lookahead_targets`.
    """

    requires_unoccupied_slots: ClassVar[tuple[str, ...]] = ()
    """Bound resource slots that must hold no verified object before lowering.

    Grounding rejects the call when a listed slot's logical state key holds an
    object in any eligible environment. The default declares no requirement.
    Use it for calls that carry no payload and therefore install no
    held-object retention guard or terminal attachment check.
    """

    def pick_lookahead_targets(
        self,
        call: RegisteredSemanticCall,
        *,
        picked_object: SceneObjectRef,
        bound: BoundSemanticCall,
        previous_target: SemanticObjectTarget | None,
    ) -> tuple[SemanticObjectTarget, ...] | None:
        """Declare retained-object poses used to screen an earlier pickup.

        ``None`` keeps the registered call opaque and stops pickup look-ahead.
        Each item in an exact tuple is an object pose that the selected grasp
        must make reachable. Calls without a release/transfer effect certify
        that they retain ``picked_object`` on their bound ``primary`` resource;
        a release/transfer call contributes its terminal target and ends the
        chain. ``previous_target`` is the latest pose declared earlier in the
        retained chain. An empty tuple therefore means retained attachment
        without an additional pose target.

        Args:
            call: Registered semantic call being analyzed.
            picked_object: Object selected by the earlier pickup.
            bound: Linked call with its resolved preset and resources.
            previous_target: Latest object target in the retained chain, if any.

        Returns:
            Exact retained-object targets, an empty tuple for target-free
            retention, or ``None`` to stop look-ahead propagation.
        """
        del call, picked_object, bound, previous_target
        return None

    @abstractmethod
    def lower(
        self,
        call: RegisteredSemanticCall,
        *,
        context: PlanningContext,
        bound: BoundSemanticCall,
        option_template: SkillOptions,
    ) -> SemanticLowering:
        """Lower a registered value with one owned typed option template.

        The lowerer must return :class:`SemanticLowering` with
        ``skill_options=None``. The supplied template is an owned read-only
        input for goal grounding; the selected policy preset remains the sole
        owner of action options.
        """


@dataclass(frozen=True, slots=True)
class HandOverPoseTargets:
    """Embodiment-owned final delivery target for handover."""

    final: SemanticObjectTarget

    def __post_init__(self) -> None:
        if type(self.final) is not SemanticObjectTarget:
            raise TypeError("final must be exactly SemanticObjectTarget.")


class HandOverPoseProvider(ABC):
    """Integration extension that selects robot-appropriate handover poses."""

    provider_id: ClassVar[str]

    @abstractmethod
    def resolve(
        self,
        call: HandOver,
        *,
        context: PlanningContext,
        bound: BoundSemanticCall,
    ) -> HandOverPoseTargets:
        """Return the embodiment-owned final object-space target.

        Args:
            call: Canonical handover semantic value.
            context: Latest immutable planning observation.
            bound: Engine/profile-bound handover call.

        Returns:
            Final delivery target. The unified primitive derives its transfer
            pose internally from the bound arm roots.
        """


class HeldObjectGuardBaseline(str, Enum):
    """Source of the verified pose baseline used by an in-flight guard."""

    VERIFIED_TASK_STATE = "verified_task_state"
    PLANNED_EFFECT = "planned_effect"


@dataclass(frozen=True, slots=True)
class GroundedHeldObjectGuard:
    """One grounded, phase-scoped physical invariant for a held object.

    Named trajectory segments only activate observation of the invariant; they
    do not create an independent planning, timeout, or recovery boundary.  The
    enclosing atomic skill continues to own the recovery budget.
    """

    guard_id: str
    active_segments: tuple[str, ...]
    baseline: HeldObjectGuardBaseline
    effect_spec: SemanticEffectSpec
    effect_monitor: EffectMonitor = field(repr=False, compare=False)
    invalidation_task_state_keys: tuple[str, ...]
    retry_action: bool

    def __post_init__(self) -> None:
        _validate_identifier(self.guard_id, field_name="guard_id")
        segments = tuple(self.active_segments)
        if not segments or len(set(segments)) != len(segments):
            raise ValueError(
                "active_segments must contain unique non-empty segment names."
            )
        for segment in segments:
            _validate_identifier(segment, field_name="active segment")
        if not isinstance(self.baseline, HeldObjectGuardBaseline):
            raise TypeError("baseline must be a HeldObjectGuardBaseline.")
        if not isinstance(self.effect_spec, SemanticEffectSpec):
            raise TypeError("effect_spec must be a SemanticEffectSpec.")
        if self.effect_spec.effect_kind is not SemanticEffectKind.ATTACH:
            raise ValueError("A held-object guard must observe an attach effect.")
        expectations = tuple(
            value
            for value in self.effect_spec.state_expectations
            if type(value) is HeldObjectStateExpectation
        )
        if len(expectations) != 1 or expectations[0].relation is not (
            HeldObjectRelation.ATTACHED
        ):
            raise ValueError(
                "A held-object guard must contain one attached expectation."
            )
        if not isinstance(self.effect_monitor, EffectMonitor):
            raise TypeError("effect_monitor must be an EffectMonitor.")
        invalidation_keys = tuple(self.invalidation_task_state_keys)
        if not invalidation_keys or len(set(invalidation_keys)) != len(
            invalidation_keys
        ):
            raise ValueError(
                "invalidation_task_state_keys must contain unique non-empty keys."
            )
        for key in invalidation_keys:
            _validate_identifier(key, field_name="invalidation task-state key")
        if type(self.retry_action) is not bool:
            raise TypeError("retry_action must be a bool.")
        object.__setattr__(self, "active_segments", segments)
        object.__setattr__(self, "effect_spec", self.effect_spec.snapshot())
        object.__setattr__(
            self,
            "invalidation_task_state_keys",
            invalidation_keys,
        )

    @property
    def task_state_key(self) -> str:
        """Return the single held-object relation observed by this guard."""
        expectation = self.effect_spec.state_expectations[0]
        assert type(expectation) is HeldObjectStateExpectation
        return expectation.task_state_key


@dataclass(frozen=True, slots=True)
class GroundedPhaseEffectGate:
    """One independently monitored physical-effect segment-entry gate.

    Args:
        gate_id: Invocation-local stable gate identity.
        segment_name: Named trajectory segment blocked by the gate.
        effect_spec: Single-expectation physical observation contract.
        effect_monitor: Fresh monitor instance owned only by this gate.
        retry_action: Whether contradiction may retry the enclosing action.
    """

    gate_id: str
    segment_name: str
    effect_spec: SemanticEffectSpec
    effect_monitor: EffectMonitor = field(repr=False, compare=False)
    retry_action: bool = True

    def __post_init__(self) -> None:
        _validate_identifier(self.gate_id, field_name="gate_id")
        _validate_identifier(self.segment_name, field_name="segment_name")
        if not isinstance(self.effect_spec, SemanticEffectSpec):
            raise TypeError("effect_spec must be a SemanticEffectSpec.")
        physical_ids = {clause.expectation_id for clause in self.effect_spec.clauses}
        if (
            len(self.effect_spec.state_expectations) != 1
            or len(physical_ids) != 1
            or next(iter(physical_ids))
            != self.effect_spec.state_expectations[0].expectation_id
        ):
            raise ValueError(
                "A phase-effect gate must own exactly one physically observed "
                "state expectation."
            )
        if not isinstance(self.effect_monitor, EffectMonitor):
            raise TypeError("effect_monitor must be an EffectMonitor.")
        if type(self.retry_action) is not bool:
            raise TypeError("retry_action must be a bool.")
        object.__setattr__(self, "effect_spec", self.effect_spec.snapshot())

    @property
    def requirement(self) -> PhaseEffectGateRequirement:
        """Return the core-owned blocking requirement for this monitor."""
        return PhaseEffectGateRequirement(
            gate_id=self.gate_id,
            segment_name=self.segment_name,
        )


@dataclass(frozen=True, slots=True, init=False)
class GroundedSemanticCall:
    """Factory-owned call lowered from the latest observed context."""

    analyzed: AnalyzedSemanticCall
    invocation: SkillInvocation
    effect_spec: SemanticEffectSpec | None
    effect_monitor: EffectMonitor | None = field(repr=False, compare=False)
    effect_guards: tuple[GroundedHeldObjectGuard, ...]
    effect_gates: tuple[GroundedPhaseEffectGate, ...]
    failed_preconditions: Mapping[int, str]
    _eligible_mask: torch.Tensor = field(repr=False, compare=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Reject construction outside :class:`SemanticCallCompiler`."""
        del args, kwargs
        raise TypeError(
            "GroundedSemanticCall values are created by "
            "SemanticCallCompiler.ground()."
        )

    @classmethod
    def _create(
        cls,
        *,
        analyzed: AnalyzedSemanticCall,
        invocation: SkillInvocation,
        effect_spec: SemanticEffectSpec | None,
        effect_monitor: EffectMonitor | None,
        effect_guards: tuple[GroundedHeldObjectGuard, ...],
        effect_gates: tuple[GroundedPhaseEffectGate, ...],
        failed_preconditions: Mapping[int, str],
        eligible_mask: torch.Tensor,
    ) -> GroundedSemanticCall:
        """Create one compiler-owned grounded result."""
        instance = object.__new__(cls)
        object.__setattr__(instance, "analyzed", analyzed)
        object.__setattr__(instance, "invocation", invocation)
        object.__setattr__(instance, "effect_spec", effect_spec)
        object.__setattr__(instance, "effect_monitor", effect_monitor)
        object.__setattr__(instance, "effect_guards", tuple(effect_guards))
        object.__setattr__(instance, "effect_gates", tuple(effect_gates))
        object.__setattr__(
            instance,
            "failed_preconditions",
            MappingProxyType(dict(failed_preconditions)),
        )
        object.__setattr__(instance, "_eligible_mask", eligible_mask.clone())
        instance.__post_init__()
        return instance

    def __post_init__(self) -> None:
        if type(self.analyzed) is not AnalyzedSemanticCall:
            raise TypeError("analyzed must be exactly AnalyzedSemanticCall.")
        if type(self.invocation) is not SkillInvocation:
            raise TypeError("invocation must be exactly SkillInvocation.")
        if self.invocation.skill_id != self.analyzed.bound.linked.descriptor.skill_id:
            raise ValueError("invocation skill_id must match the analyzed call.")
        if (self.effect_spec is None) != (self.effect_monitor is None):
            raise ValueError(
                "effect_spec and effect_monitor must either both be set or both be None."
            )
        if self.effect_spec is not None:
            if not isinstance(self.effect_spec, SemanticEffectSpec):
                raise TypeError("effect_spec must be a SemanticEffectSpec or None.")
            if not isinstance(self.effect_monitor, EffectMonitor):
                raise TypeError("effect_monitor must be an EffectMonitor or None.")
            if self.effect_spec.semantic_id != self.analyzed.call.semantic_id:
                raise ValueError(
                    "effect_spec semantic_id must match the analyzed call."
                )
            object.__setattr__(self, "effect_spec", self.effect_spec.snapshot())
        guards = tuple(self.effect_guards)
        if not all(type(value) is GroundedHeldObjectGuard for value in guards):
            raise TypeError(
                "effect_guards must contain exact GroundedHeldObjectGuard values."
            )
        guard_ids = [value.guard_id for value in guards]
        if len(set(guard_ids)) != len(guard_ids):
            raise ValueError("Grounded held-object guard IDs must be unique.")
        if guards and self.effect_spec is None:
            raise ValueError("Held-object guards require a terminal effect spec.")
        object.__setattr__(self, "effect_guards", guards)
        gates = tuple(self.effect_gates)
        if not all(type(value) is GroundedPhaseEffectGate for value in gates):
            raise TypeError(
                "effect_gates must contain exact GroundedPhaseEffectGate values."
            )
        gate_ids = [value.gate_id for value in gates]
        gate_segments = [value.segment_name for value in gates]
        if len(set(gate_ids)) != len(gate_ids):
            raise ValueError("Grounded phase-effect gate IDs must be unique.")
        if len(set(gate_segments)) != len(gate_segments):
            raise ValueError(
                "At most one grounded phase-effect gate may block each segment."
            )
        if tuple(value.requirement for value in gates) != (
            self.invocation.phase_effect_gates
        ):
            raise ValueError(
                "Grounded phase-effect gates must match invocation requirements."
            )
        if gates and self.effect_spec is None:
            raise ValueError("Phase-effect gates require a terminal effect spec.")
        object.__setattr__(self, "effect_gates", gates)
        if not isinstance(self._eligible_mask, torch.Tensor):
            raise TypeError("eligible_mask must be a torch.Tensor.")
        if self._eligible_mask.dtype != torch.bool or self._eligible_mask.dim() != 1:
            raise ValueError("eligible_mask must be a one-dimensional bool tensor.")
        if self._eligible_mask.numel() == 0:
            raise ValueError("eligible_mask must contain at least one environment.")

    @property
    def eligible_mask(self) -> torch.Tensor:
        """Return an owned mask that the execution session must preserve."""
        return self._eligible_mask.clone()


def _held_transport_lowering(object_id: str, target: PoseGoalValue) -> SemanticLowering:
    """Construct the common typed goal and exact retained-attachment contract."""
    from embodichain.lab.sim.atomic_skills import HeldObjectPoseGoal

    return SemanticLowering(
        goal=HeldObjectPoseGoal(target, object_id=object_id),
        registered_effect=RegisteredSemanticEffect(
            effect_kind=SemanticEffectKind.ATTACH,
            held_objects=(
                RegisteredHeldObjectEffect(
                    expectation_id="primary",
                    relation=HeldObjectRelation.ATTACHED,
                    object_id=object_id,
                    slot_id="primary",
                    retain_during_segments=("transport",),
                ),
            ),
        ),
    )


class _TypedMoveHeldObjectLowerer(RegisteredSemanticLowerer):
    """Use the existing registered retention lifecycle for built-in transport."""

    call_id = "move_held_object"
    from embodichain.lab.sim.atomic_skills import MoveHeldObject as _Skill

    target_descriptor = _Skill.descriptor()
    effect_contract_kind = SemanticEffectKind.ATTACH

    def lower(
        self,
        call: MoveHeldObjectCall,
        *,
        context: PlanningContext,
        bound: BoundSemanticCall,
        option_template: SkillOptions,
    ) -> SemanticLowering:
        from embodichain.lab.sim.atomic_skills.goals import resolve_pose_goal

        target = (
            call.at.to_goal()
            if type(call.at) is SemanticRelativePose
            else call.at.to_matrix()
        )
        # Freeze relative targets at this occurrence's initial observation. Atomic
        # recovery retains this goal rather than following a moving reference.
        target = resolve_pose_goal(target, context, name="move_held_object.at")
        return _held_transport_lowering(call.object.entity_id, target)

    def pick_lookahead_targets(
        self,
        call: MoveHeldObjectCall,
        *,
        picked_object: SceneObjectRef,
        bound: BoundSemanticCall,
        previous_target: SemanticObjectTarget | None,
    ) -> tuple[SemanticObjectTarget, ...] | None:
        if call.object != picked_object:
            return None
        return (SemanticObjectTarget(pose=call.at),)


_HOLD_ENDPOINT_IDS = ("motion", "grasp")
"""Resource endpoints that carry or address a held-object relation."""

_PLACE_SKILL_ID = "place"
"""Atomic Skill that opens the hand at a landing pose before it retreats."""


class SemanticCallCompiler:
    """Analyze semantic workflows and JIT-lower exactly one call at a time."""

    def __init__(
        self,
        integration: BoundSemanticIntegration,
        *,
        registered_lowerers: Iterable[RegisteredSemanticLowerer] = (),
        relation_grounders: Iterable[RelationTargetGrounder] = (),
        handover_pose_providers: Iterable[HandOverPoseProvider] = (),
        effect_monitor_registry: EffectMonitorRegistry | None = None,
    ) -> None:
        """Install immutable semantic lowering and grounding registries.

        Args:
            integration: Exact live scene, engine, and robot-profile binding.
            registered_lowerers: Explicit implementations for registered calls.
            relation_grounders: Exact capability/payload/revision dispatch entries.
            handover_pose_providers: Named embodiment-owned handover providers.
            effect_monitor_registry: Versioned semantic-effect monitor factories.
        """
        if type(integration) is not BoundSemanticIntegration:
            raise TypeError("integration must be exactly BoundSemanticIntegration.")
        if isinstance(registered_lowerers, (str, bytes)):
            raise TypeError("registered_lowerers must be an iterable of lowerers.")
        try:
            supplied_lowerers = tuple(registered_lowerers)
        except TypeError as exc:
            raise TypeError(
                "registered_lowerers must be an iterable of lowerers."
            ) from exc
        lowerers: dict[str, RegisteredSemanticLowerer] = {}
        for lowerer in supplied_lowerers:
            if not isinstance(lowerer, RegisteredSemanticLowerer):
                raise TypeError(
                    "registered_lowerers must contain RegisteredSemanticLowerer "
                    "instances."
                )
            call_id = _validate_identifier(
                getattr(type(lowerer), "call_id", None),
                field_name="RegisteredSemanticLowerer.call_id",
            )
            if call_id in lowerers:
                raise ValueError(f"Duplicate registered lowerer {call_id!r}.")
            try:
                descriptor = integration.manifest.call_catalog.discover(call_id)
            except KeyError as exc:
                raise ValueError(
                    f"Lowerer {call_id!r} has no registered semantic descriptor."
                ) from exc
            if descriptor.spec_type is not RegisteredSemanticCall:
                raise ValueError(
                    f"Lowerer {call_id!r} cannot replace curated call semantics."
                )
            target_descriptor = getattr(type(lowerer), "target_descriptor", None)
            if type(target_descriptor) is not SkillDescriptor or (
                target_descriptor != descriptor.target_descriptor
            ):
                raise ValueError(
                    f"Lowerer {call_id!r} target_descriptor must exactly match "
                    "the registered catalog target."
                )
            preserves_symbolic_state = getattr(
                type(lowerer), "preserves_symbolic_state", None
            )
            if type(preserves_symbolic_state) is not bool:
                raise TypeError(
                    f"Lowerer {call_id!r} preserves_symbolic_state must be a bool."
                )
            if preserves_symbolic_state and lowerer.effect_contract_kind is not None:
                raise ValueError(
                    f"Lowerer {call_id!r} cannot both preserve symbolic state and "
                    "declare an effect contract."
                )
            unoccupied_slots = getattr(type(lowerer), "requires_unoccupied_slots", None)
            if type(unoccupied_slots) is not tuple:
                raise TypeError(
                    f"Lowerer {call_id!r} requires_unoccupied_slots must be a tuple."
                )
            binding_contract = target_descriptor.binding_contract
            known_slots = () if binding_contract is None else binding_contract.slot_ids
            if len(set(unoccupied_slots)) != len(unoccupied_slots) or any(
                slot_id not in known_slots for slot_id in unoccupied_slots
            ):
                raise ValueError(
                    f"Lowerer {call_id!r} requires_unoccupied_slots must name "
                    f"unique target skill slots from {known_slots!r}."
                )
            lowerers[call_id] = lowerer
        if isinstance(relation_grounders, (str, bytes)):
            raise TypeError("relation_grounders must be an iterable of grounders.")
        try:
            supplied_grounders = tuple(relation_grounders)
        except TypeError as exc:
            raise TypeError(
                "relation_grounders must be an iterable of grounders."
            ) from exc
        normalized_grounders: dict[
            tuple[str, type[Affordance], str], RelationTargetGrounder
        ] = {}
        for grounder in supplied_grounders:
            if not isinstance(grounder, RelationTargetGrounder):
                raise TypeError(
                    "relation_grounders must contain RelationTargetGrounder "
                    "instances."
                )
            grounder_type = type(grounder)
            capability = _validate_identifier(
                getattr(grounder_type, "capability", None),
                field_name="RelationTargetGrounder.capability",
            )
            affordance_type = getattr(grounder_type, "affordance_type", None)
            if not isinstance(affordance_type, type) or not issubclass(
                affordance_type, Affordance
            ):
                raise TypeError(
                    "RelationTargetGrounder.affordance_type must be an "
                    "Affordance subclass."
                )
            revision = _validate_identifier(
                getattr(grounder_type, "affordance_revision", None),
                field_name="RelationTargetGrounder.affordance_revision",
            )
            key = (capability, affordance_type, revision)
            if key in normalized_grounders:
                raise ValueError(f"Duplicate relation grounder key {key!r}.")
            normalized_grounders[key] = grounder
        if isinstance(handover_pose_providers, (str, bytes)):
            raise TypeError("handover_pose_providers must be an iterable of providers.")
        try:
            supplied_handover_providers = tuple(handover_pose_providers)
        except TypeError as exc:
            raise TypeError(
                "handover_pose_providers must be an iterable of providers."
            ) from exc
        normalized_handover_providers: dict[str, HandOverPoseProvider] = {}
        for provider in supplied_handover_providers:
            if not isinstance(provider, HandOverPoseProvider):
                raise TypeError(
                    "handover_pose_providers must contain "
                    "HandOverPoseProvider instances."
                )
            provider_id = _validate_identifier(
                getattr(type(provider), "provider_id", None),
                field_name="HandOverPoseProvider.provider_id",
            )
            if provider_id in normalized_handover_providers:
                raise ValueError(f"Duplicate handover pose provider {provider_id!r}.")
            normalized_handover_providers[provider_id] = provider
        self._integration = integration
        self._compiler_id = uuid4().hex
        lowerers["move_held_object"] = _TypedMoveHeldObjectLowerer()
        self._registered_lowerers = MappingProxyType(lowerers)
        self._relation_grounders = MappingProxyType(normalized_grounders)
        self._handover_pose_providers = MappingProxyType(normalized_handover_providers)
        selected_monitor_registry = (
            EffectMonitorRegistry((CompositeEffectMonitorFactory(),))
            if effect_monitor_registry is None
            else effect_monitor_registry
        )
        if not isinstance(selected_monitor_registry, EffectMonitorRegistry):
            raise TypeError(
                "effect_monitor_registry must be an EffectMonitorRegistry or None."
            )
        self._effect_monitor_registry = selected_monitor_registry

    @property
    def integration(self) -> BoundSemanticIntegration:
        """Return the exact live integration used for linking and grounding."""
        return self._integration

    @property
    def registered_lowerers(self) -> Mapping[str, RegisteredSemanticLowerer]:
        """Return installed registered-call lowerers by stable call ID."""
        return self._registered_lowerers

    @property
    def relation_grounders(
        self,
    ) -> Mapping[tuple[str, type[Affordance], str], RelationTargetGrounder]:
        """Return exact typed/versioned relation grounders."""
        return self._relation_grounders

    @property
    def handover_pose_providers(self) -> Mapping[str, HandOverPoseProvider]:
        """Return installed handover pose providers by stable provider ID."""
        return self._handover_pose_providers

    @property
    def effect_monitor_registry(self) -> EffectMonitorRegistry:
        """Return the immutable versioned effect-monitor factory registry."""
        return self._effect_monitor_registry

    def analyze(
        self,
        calls: Iterable[SemanticCallSpec],
        *,
        workflow_id: str = "semantic_workflow",
        path: tuple[PathPart, ...] = ("workflow",),
        preset_ids: tuple[str | None, ...] | None = None,
    ) -> SemanticWorkflow:
        """Statically link calls and infer look-ahead/effect dependencies.

        Args:
            calls: Ordered exact semantic call values.
            workflow_id: Stable caller-selected workflow identifier.
            path: Root diagnostic path.
            preset_ids: Optional occurrence-aligned named selections. A ``None``
                entry retains normal integration policy and runner ownership.

        Returns:
            Factory-owned provider-free workflow analysis.

        Raises:
            SemanticValidationError: If linking, grounding capabilities, or
                object-state flow are invalid.
        """
        _validate_identifier(workflow_id, field_name="workflow_id")
        self._assert_current(path=("integration", "robot_profile"))
        if isinstance(calls, (str, bytes)):
            raise TypeError("calls must be an iterable of semantic call values.")
        try:
            supplied = tuple(calls)
        except TypeError as exc:
            raise TypeError(
                "calls must be an iterable of semantic call values."
            ) from exc
        if not supplied:
            raise ValueError("Semantic workflow requires at least one call.")
        allowed_types = (
            Pick,
            Place,
            HandOver,
            MoveHeldObjectCall,
            RegisteredSemanticCall,
        )
        if not all(type(call) in allowed_types for call in supplied):
            raise TypeError("calls must contain exact supported semantic call values.")

        if preset_ids is None:
            selections = (None,) * len(supplied)
        elif type(preset_ids) is tuple and len(preset_ids) == len(supplied):
            selections = preset_ids
            for selection in selections:
                if selection is not None:
                    _validate_identifier(selection, field_name="preset_ids")
        else:
            raise ValueError(
                "preset_ids must be an exact tuple aligned with workflow calls."
            )

        bound_calls: list[BoundSemanticCall] = []
        for index, call in enumerate(supplied):
            if type(call) in (RegisteredSemanticCall, MoveHeldObjectCall) and (
                call.call_id not in self._registered_lowerers
            ):
                raise _diagnostic(
                    "semantic_lowerer_not_installed",
                    (*path, index, "kind"),
                    f"Registered semantic call {call.call_id!r} has no explicitly "
                    "installed compiler lowerer.",
                    tuple(self._registered_lowerers),
                )
            bound_calls.append(
                self._integration.link_call(
                    call,
                    path=(*path, index, "call"),
                    **(
                        {"preset_id": selections[index]}
                        if selections[index] is not None
                        else {}
                    ),
                )
            )
        for index, bound in enumerate(bound_calls):
            call = bound.linked.call
            if type(call) is HandOver and call.final_target is None:
                self._require_handover_pose_provider(
                    call,
                    path=(*path, index, "call"),
                )
            if type(call) is Place and call.at is None:
                target = self._relation_target(bound)
                assert target.relation is not None
                destination_registration = self._integration.scene_registry.lookup(
                    target.relation.affordance,
                    expected_type=SceneAffordanceRef,
                )
                if destination_registration.parent == call.object:
                    raise _diagnostic(
                        "place_self_reference",
                        (*path, index, "call", "destination"),
                        f"Object {call.object.entity_id!r} cannot be placed in a "
                        "relation to its own affordance.",
                    )
                self._require_relation_grounder(
                    target.relation,
                    path=(*path, index, "call", "destination"),
                )

        dependencies: list[SemanticEffectDependency] = []
        latest_holder: dict[str, tuple[int, str]] = {}
        analyzed: list[AnalyzedSemanticCall] = []
        for index, bound in enumerate(bound_calls):
            call = bound.linked.call
            requires_held = type(call) is Place
            handover_from_held = False
            if type(call) is Pick:
                previous = latest_holder.get(call.object.entity_id)
                if previous is not None:
                    raise _diagnostic(
                        "invalid_object_state_flow",
                        (*path, index, "call", "object"),
                        f"Object {call.object.entity_id!r} is already acquired by "
                        f"call {previous[0]} without an intervening release.",
                    )
                effect_kind = SemanticEffectKind.ATTACH
                latest_holder[call.object.entity_id] = (
                    index,
                    bound.binding.resource_ids["primary"],
                )
            elif type(call) is Place:
                producer = latest_holder.get(call.object.entity_id)
                selected_resource = bound.binding.resource_ids["primary"]
                if producer is not None and producer[1] != selected_resource:
                    raise _diagnostic(
                        "held_resource_mismatch",
                        (*path, index, "call", "resources", "primary"),
                        f"Place selects resource {selected_resource!r}, but the "
                        f"verified producer selects {producer[1]!r}.",
                        (producer[1],),
                    )
                effect_kind = SemanticEffectKind.RELEASE
                dependencies.append(
                    SemanticEffectDependency(
                        producer_index=None if producer is None else producer[0],
                        consumer_index=index,
                        object=call.object,
                    )
                )
                latest_holder.pop(call.object.entity_id, None)
            elif type(call) is HandOver:
                previous = latest_holder.get(call.object.entity_id)
                source_resource = bound.binding.resource_ids["source"]
                destination_resource = bound.binding.resource_ids["destination"]
                options = bound.preset.skill_option_template(call.semantic_id)
                if type(options) is not HandOverOptions:
                    raise AssertionError("Linked HandOver has incompatible options.")
                if options.release_at_target:
                    if previous is not None:
                        raise _diagnostic(
                            "invalid_object_state_flow",
                            (*path, index, "call", "object"),
                            "Pickup-to-release HandOver requires a free source; "
                            "a retained handover must explicitly select "
                            "release_at_target=False in its policy preset.",
                        )
                    effect_kind = SemanticEffectKind.RELEASE
                else:
                    if previous is not None and previous[1] != source_resource:
                        raise _diagnostic(
                            "held_resource_mismatch",
                            (*path, index, "call", "resources", "source"),
                            f"HandOver source resource {source_resource!r} does not "
                            f"match the verified holder {previous[1]!r} from call "
                            f"{previous[0]}.",
                            (previous[1],),
                        )
                    if source_resource == destination_resource:
                        raise _diagnostic(
                            "resource_alias",
                            (*path, index, "call", "resources"),
                            "HandOver source and destination resources must differ.",
                        )
                    dependencies.append(
                        SemanticEffectDependency(
                            producer_index=None if previous is None else previous[0],
                            consumer_index=index,
                            object=call.object,
                        )
                    )
                    # The preset explicitly selects transfer from an incoming
                    # verified hold. Isolated workflows validate that hold at
                    # grounding; they never rewrite a preset from live state.
                    effect_kind = SemanticEffectKind.TRANSFER
                    handover_from_held = True
                    requires_held = True
                    latest_holder[call.object.entity_id] = (
                        index,
                        destination_resource,
                    )
            elif type(call) is MoveHeldObjectCall:
                producer = latest_holder.get(call.object.entity_id)
                selected = bound.binding.resource_ids["primary"]
                if producer is not None and producer[1] != selected:
                    raise _diagnostic(
                        "held_resource_mismatch",
                        (*path, index, "call", "resources", "primary"),
                        "Transport selects a different resource from the verified producer.",
                    )
                if bound.preset.effect_assurance is not EffectAssurance.VERIFIED:
                    raise _diagnostic(
                        "transport_requires_verified_effect",
                        (*path, index, "call"),
                        "Typed held-object transport requires verified effects.",
                    )
                requires_held = True
                effect_kind = SemanticEffectKind.ATTACH
                dependencies.append(
                    SemanticEffectDependency(
                        producer_index=None if producer is None else producer[0],
                        consumer_index=index,
                        object=call.object,
                    )
                )
                latest_holder[call.object.entity_id] = (index, selected)
            else:
                effect_kind = SemanticEffectKind.REGISTERED
                lowerer = self._registered_lowerers[call.call_id]
                if not lowerer.preserves_symbolic_state:
                    # Registered extensions are fail-closed unless their installed
                    # lowerer explicitly declares an effectless symbolic contract.
                    latest_holder.clear()
            if type(call) is Pick:
                downstream_targets = self._downstream_targets(index, bound_calls)
            elif type(call) is HandOver:
                downstream_targets = self._downstream_targets(
                    index, bound_calls, holder_slot="destination"
                )
            else:
                downstream_targets = ()
            handover_source_pick_object_part = (
                self._handover_source_pick_object_part(index, bound_calls)
                if type(call) is Pick
                else None
            )
            handover_after_pick = (
                self._handover_after_pick(index, bound_calls)
                if type(call) is Pick
                else None
            )
            effect_monitor_ref = self._effect_monitor_ref(
                bound,
                path=(*path, index, "effect_monitor"),
            )
            symbolic_writes, opaque_symbolic_effect = self._static_symbolic_writes(
                bound,
                path=(*path, index, "call"),
            )
            analyzed.append(
                AnalyzedSemanticCall(
                    index=index,
                    bound=bound,
                    effect_kind=effect_kind,
                    effect_assurance=bound.preset.effect_assurance,
                    policy_preset_id=selections[index],
                    symbolic_writes=symbolic_writes,
                    opaque_symbolic_effect=opaque_symbolic_effect,
                    effect_monitor_ref=effect_monitor_ref,
                    downstream_object_targets=downstream_targets,
                    handover_source_pick_object_part=(handover_source_pick_object_part),
                    handover_after_pick=handover_after_pick,
                    requires_verified_held_object=requires_held,
                    handover_from_held=handover_from_held,
                )
            )
        return SemanticWorkflow._create(
            workflow_id=workflow_id,
            calls=tuple(analyzed),
            effect_dependencies=tuple(dependencies),
            engine_owner_id=self._integration.engine.binding_owner_id,
            skill_catalog_revision=self._integration.engine.skill_catalog_revision,
            compiler_id=self._compiler_id,
        )

    def _static_symbolic_writes(
        self,
        bound: BoundSemanticCall,
        *,
        path: tuple[PathPart, ...],
    ) -> tuple[frozenset[SymbolicStateKey], bool]:
        """Return exact provider-free ``TaskState`` keys for one linked call.

        Curated calls own these contracts.  Registered calls remain an opaque
        physical-effect boundary unless their installed lowerer explicitly
        declares that it preserves symbolic state; lowering arguments are never
        guessed. Conditional coordinated-held cleanup is likewise omitted
        because its exact pair keys depend on verified input ``TaskState``.
        """
        call = bound.linked.call
        if type(call) in (Pick, Place, MoveHeldObjectCall):
            return (
                frozenset(
                    {
                        SymbolicStateKey.held_object(
                            self._participant_task_state_key(
                                bound,
                                slot_id="primary",
                                path=(*path, "resources", "primary"),
                            )
                        )
                    }
                ),
                False,
            )
        if type(call) is HandOver:
            return (
                frozenset(
                    SymbolicStateKey.held_object(
                        self._participant_task_state_key(
                            bound,
                            slot_id=slot_id,
                            path=(*path, "resources", slot_id),
                        )
                    )
                    for slot_id in ("source", "destination")
                ),
                False,
            )
        if type(call) in (RegisteredSemanticCall, MoveHeldObjectCall):
            lowerer = self._registered_lowerers[call.call_id]
            return frozenset(), not lowerer.preserves_symbolic_state
        raise AssertionError(f"Unsupported linked call {type(call).__name__}.")

    @staticmethod
    def _participant_task_state_key(
        bound: BoundSemanticCall,
        *,
        slot_id: str,
        path: tuple[PathPart, ...],
    ) -> str:
        """Resolve the exact held-object key shared by participant endpoints."""
        resource = bound.binding.resources.get(slot_id)
        if resource is None:
            raise _diagnostic(
                "missing_effect_resource",
                path,
                f"Held-object effects require bound resource slot {slot_id!r}.",
                tuple(bound.binding.resources),
            )
        motion_endpoint = resource.endpoints.get("motion")
        grasp_endpoint = resource.endpoints.get("grasp")
        if motion_endpoint is None or grasp_endpoint is None:
            raise _diagnostic(
                "missing_effect_endpoint",
                (*path, "endpoints"),
                "Held-object effects require bound motion and grasp endpoints.",
                tuple(resource.endpoints),
            )
        task_state_key = motion_endpoint.task_state_key
        assert isinstance(task_state_key, str)
        if grasp_endpoint.task_state_key != task_state_key:
            raise _diagnostic(
                "effect_state_key_mismatch",
                (*path, "task_state_key"),
                "Motion and grasp endpoints for one participant must share one "
                "logical task-state key.",
            )
        return task_state_key

    def ground(
        self,
        workflow: SemanticWorkflow,
        call_index: int,
        context: PlanningContext,
        *,
        eligible_mask: torch.Tensor | None = None,
        invocation_id: str | None = None,
        revision: int = 0,
        path: tuple[PathPart, ...] = ("workflow",),
    ) -> GroundedSemanticCall:
        """Lower one analyzed call from the latest immutable observation.

        Args:
            workflow: Factory-owned workflow created by this compiler.
            call_index: Zero-based call index to lower.
            context: Latest immutable planning observation.
            eligible_mask: Rows still eligible to execute this call.
            invocation_id: Optional execution identity distinct from a cached
                analysis address. Defaults to the workflow ID and call index.
            revision: Monotonic revision for re-grounding the same invocation.
            path: Root diagnostic path.

        Returns:
            Compiler-owned invocation and execution eligibility.

        Raises:
            SemanticValidationError: If workflow ownership, live integration,
                grounding, or verified state is invalid.
        """
        if type(workflow) is not SemanticWorkflow:
            raise TypeError("workflow must be exactly SemanticWorkflow.")
        if type(call_index) is not int or not 0 <= call_index < len(workflow.calls):
            raise IndexError(f"call_index {call_index!r} is outside the workflow.")
        if type(context) is not PlanningContext:
            raise TypeError("context must be exactly PlanningContext.")
        if type(revision) is not int or revision < 0:
            raise ValueError("revision must be a non-negative integer.")
        if invocation_id is not None:
            _validate_identifier(invocation_id, field_name="invocation_id")
        self._assert_workflow_current(workflow, path=path)
        self._validate_context(context)
        eligible = self._normalize_eligible_mask(eligible_mask, context)
        analyzed = workflow.calls[call_index]
        call = analyzed.call
        if type(call) is HandOver and analyzed.handover_from_held:
            self._require_held_object(
                analyzed,
                context,
                eligible,
                slot_id="source",
                path=(*path, call_index, "call", "object"),
            )
        if type(call) in (RegisteredSemanticCall, MoveHeldObjectCall):
            self._require_unoccupied_slots(
                analyzed, context, eligible, path=(*path, call_index, "call")
            )
        invocation, lowering = self.lower_invocation(
            analyzed,
            context,
            eligible,
            path=path,
            invocation_id=(
                invocation_id
                if invocation_id is not None
                else f"{workflow.workflow_id}:{call_index}"
            ),
            revision=revision,
        )
        if type(call) in (RegisteredSemanticCall, MoveHeldObjectCall):
            self._validate_registered_held_effects(
                analyzed, lowering, context, eligible, path=(*path, call_index, "call")
            )
        effect_spec = self._ground_effect_spec(
            analyzed,
            invocation,
            context,
            lowering=lowering,
            path=(*path, call_index, "effect"),
        )
        if (
            lowering.registered_effect is not None
            and any(
                item.acquire_before_segment is not None
                for item in lowering.registered_effect.held_objects
            )
            and (effect_spec is None or analyzed.effect_monitor_ref is None)
        ):
            raise _diagnostic(
                "registered_acquisition_requires_verified_effect",
                (*path, call_index, "effect_gates"),
                "Registered acquisition phases require a verified effect monitor.",
            )
        if (
            lowering.registered_effect is not None
            and any(
                item.relation is HeldObjectRelation.ATTACHED
                and item.retain_during_segments
                and item.acquire_before_segment is None
                for item in lowering.registered_effect.held_objects
            )
            and (effect_spec is None or analyzed.effect_monitor_ref is None)
        ):
            raise _diagnostic(
                "registered_retention_requires_verified_effect",
                (*path, call_index, "effect_guards"),
                "Registered retained transport requires a verified effect monitor.",
            )
        effect_monitor: EffectMonitor | None = None
        if effect_spec is not None and analyzed.effect_monitor_ref is not None:
            try:
                effect_monitor = self._effect_monitor_registry.create(
                    effect_spec,
                    analyzed.effect_monitor_ref,
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise _diagnostic(
                    "effect_monitor_creation_failed",
                    (*path, call_index, "effect_monitor"),
                    f"Could not create the grounded effect monitor: {exc}",
                ) from exc
        effect_guards = self._ground_held_object_guards(
            analyzed,
            effect_spec,
            context,
            registered_effect=lowering.registered_effect,
            path=(*path, call_index, "effect_guards"),
        )
        effect_gates = self._ground_phase_effect_gates(
            analyzed,
            effect_spec,
            registered_effect=lowering.registered_effect,
            path=(*path, call_index, "effect_gates"),
        )
        if effect_gates:
            invocation = replace(
                invocation,
                phase_effect_gates=tuple(value.requirement for value in effect_gates),
            )
        failures = lowering.failed_preconditions
        if failures:
            if not failures.keys() <= set(context.env_ids.tolist()):
                raise ValueError(
                    "Grounding failures must refer to selected environment IDs."
                )
            failures = {
                i: failures[i]
                for i in context.env_ids[eligible].tolist()
                if i in failures
            }
        return GroundedSemanticCall._create(
            analyzed=analyzed,
            invocation=invocation,
            effect_spec=effect_spec,
            effect_monitor=effect_monitor,
            effect_guards=effect_guards,
            effect_gates=effect_gates,
            failed_preconditions=failures,
            eligible_mask=eligible,
        )

    def lower_invocation(
        self,
        analyzed: AnalyzedSemanticCall,
        context: PlanningContext,
        eligible: torch.Tensor,
        *,
        path: tuple[PathPart, ...],
        invocation_id: str,
        revision: int = 0,
    ) -> tuple[SkillInvocation, SemanticLowering]:
        """Resolve goal, endpoint overrides and options for planning or offline preparation.

        Args:
            analyzed: Call linked by this compiler to the selected preset and resources.
            context: Measured robot, scene and task state for this invocation.
            eligible: Boolean mask of rows available to the lowerer.
            path: Root diagnostic path for the call.
            invocation_id: Host-owned occurrence identifier.
            revision: Grounding revision for this occurrence.

        Returns:
            The invocation and its lowerer's effect declarations. Execution uses
            :meth:`ground` to check held-object evidence and install phase gates.
        """
        call = analyzed.call
        if type(call) is Pick:
            lowering = self._lower_pick(analyzed, context)
        elif type(call) is Place:
            lowering = self._lower_place(analyzed, context, eligible, path=path)
        elif type(call) is HandOver:
            lowering = self._lower_handover(analyzed, context, path=path)
        elif type(call) in (RegisteredSemanticCall, MoveHeldObjectCall):
            lowering = self._lower_registered(
                analyzed, replace(context, planning_mask=eligible), path=path
            )
        else:  # pragma: no cover - exact workflow construction prevents this
            raise AssertionError(f"Unsupported analyzed call {type(call).__name__}.")

        if lowering.skill_options is None:
            raise AssertionError(
                "Semantic lowering must resolve a non-None action-options value."
            )
        bound = analyzed.bound
        invocation = SkillInvocation(
            skill_id=bound.linked.descriptor.skill_id,
            goal=lowering.goal,
            binding=bound.binding.skill_binding,
            motion_policy=bound.preset.motion_policy_for(
                bound.linked.descriptor.skill_id
            ),
            tracking_policy=bound.preset.tracking_policy,
            recovery_policy=bound.preset.recovery_policy,
            skill_options=lowering.skill_options,
            control_overrides=lowering.control_overrides,
            invocation_id=invocation_id,
            revision=revision,
        )
        return invocation, lowering

    def _assert_current(self, *, path: tuple[PathPart, ...]) -> None:
        """Reject a compiler after the engine skill catalog changes."""
        try:
            self._integration.robot_profile.assert_current()
        except RuntimeError as exc:
            raise _diagnostic(
                "semantic_catalog_stale",
                path,
                str(exc),
            ) from exc

    def _assert_workflow_current(
        self,
        workflow: SemanticWorkflow,
        *,
        path: tuple[PathPart, ...],
    ) -> None:
        """Ensure a workflow belongs to this still-current engine revision."""
        self._assert_current(path=("integration", "robot_profile"))
        engine = self._integration.engine
        if workflow.engine_owner_id != engine.binding_owner_id:
            raise _diagnostic(
                "semantic_workflow_owner_mismatch",
                path,
                "The workflow belongs to a different action engine.",
            )
        if workflow.compiler_id != self._compiler_id:
            raise _diagnostic(
                "semantic_program_stale",
                path,
                "The workflow belongs to a different compiler/grounder registry.",
            )
        if workflow.skill_catalog_revision != engine.skill_catalog_revision:
            raise _diagnostic(
                "semantic_catalog_stale",
                path,
                "The installed Atomic Skill catalog changed after workflow "
                "analysis.",
            )

    @staticmethod
    def _normalize_eligible_mask(
        eligible_mask: torch.Tensor | None,
        context: PlanningContext,
    ) -> torch.Tensor:
        """Return one owned per-row eligibility mask."""
        if eligible_mask is None:
            return torch.ones(
                context.batch_size,
                dtype=torch.bool,
                device=context.robot.qpos.device,
            )
        if not isinstance(eligible_mask, torch.Tensor):
            raise TypeError("eligible_mask must be a torch.Tensor or None.")
        if eligible_mask.dtype != torch.bool or eligible_mask.shape != (
            context.batch_size,
        ):
            raise ValueError(
                "eligible_mask must be a bool tensor matching the context batch."
            )
        if eligible_mask.device != context.robot.qpos.device:
            raise ValueError("eligible_mask must use the context device.")
        return eligible_mask.clone()

    def _validate_context(self, context: PlanningContext) -> None:
        """Require the grounding observation to match the bound engine batch."""
        engine = self._integration.engine
        if context.robot.robot_dof != engine.robot.dof:
            raise ValueError(
                "PlanningContext robot_dof must match the compiler engine, "
                f"got {context.robot.robot_dof} and {engine.robot.dof}."
            )
        engine._validate_context(context)

    def _effect_monitor_ref(
        self,
        bound: BoundSemanticCall,
        *,
        path: tuple[PathPart, ...],
    ) -> EffectMonitorRef | None:
        """Resolve one preset-owned exact monitor reference without creating it."""
        semantic_id = bound.linked.call.semantic_id
        monitor_ref = bound.preset.effect_monitors.get(semantic_id)
        if bound.preset.effect_assurance is EffectAssurance.PROJECTED:
            if monitor_ref is not None:  # pragma: no cover - preset validates this
                raise AssertionError("Projected presets cannot select monitors.")
            return None
        if monitor_ref is None:
            if type(bound.linked.call) in {Pick, Place, HandOver}:
                raise _diagnostic(
                    "missing_effect_monitor",
                    path,
                    f"Verified preset {bound.preset.preset_id!r} requires an "
                    f"effect monitor for curated call {semantic_id!r}.",
                )
            if type(bound.linked.call) in (RegisteredSemanticCall, MoveHeldObjectCall):
                lowerer = self._registered_lowerers.get(bound.linked.call.call_id)
                if lowerer is not None and lowerer.effect_contract_kind is not None:
                    raise _diagnostic(
                        "missing_effect_monitor",
                        path,
                        f"Verified preset {bound.preset.preset_id!r} requires an "
                        f"effect monitor for registered call {semantic_id!r}.",
                    )
            return None
        if type(bound.linked.call) in (RegisteredSemanticCall, MoveHeldObjectCall):
            lowerer = self._registered_lowerers.get(bound.linked.call.call_id)
            if lowerer is None or lowerer.effect_contract_kind is None:
                raise _diagnostic(
                    "registered_effect_contract_not_installed",
                    path,
                    f"Registered semantic call {semantic_id!r} selects an effect "
                    "monitor but no declarative effect contract is installed.",
                )
        try:
            self._effect_monitor_registry.validate_ref(monitor_ref)
        except KeyError as exc:
            available = tuple(
                f"{monitor_id}@{revision}"
                for monitor_id, revision in self._effect_monitor_registry.factories
            )
            raise _diagnostic(
                "effect_monitor_not_installed",
                path,
                f"Effect monitor {monitor_ref.monitor_id!r} revision "
                f"{monitor_ref.revision!r} is not installed.",
                available,
            ) from exc
        except (TypeError, ValueError) as exc:
            raise _diagnostic(
                "invalid_effect_monitor_config",
                path,
                f"Effect monitor {monitor_ref.monitor_id!r} revision "
                f"{monitor_ref.revision!r} has invalid configuration: {exc}",
            ) from exc
        return monitor_ref.snapshot()

    def _downstream_targets(
        self,
        pick_index: int,
        bound_calls: list[BoundSemanticCall],
        *,
        holder_slot: str = "primary",
    ) -> tuple[SemanticObjectTarget, ...]:
        """Propagate object targets until the picked object is released.

        Args:
            holder_slot: Slot of the call at ``pick_index`` whose resource
                holds the object afterwards: ``destination`` for a handover.
        """
        pick = bound_calls[pick_index].linked.call
        assert type(pick) in (Pick, HandOver)
        object_id = pick.object.entity_id
        holder = bound_calls[pick_index].binding.resource_ids[holder_slot]
        targets: list[SemanticObjectTarget] = []
        for index in range(pick_index + 1, len(bound_calls)):
            bound = bound_calls[index]
            call = bound.linked.call
            if type(call) in (RegisteredSemanticCall, MoveHeldObjectCall):
                lowerer = self._registered_lowerers[call.call_id]
                if bound.binding.resource_ids.get("primary") != holder:
                    # Another arm's call that declares no effect on symbolic
                    # state, such as parking an idle arm, leaves the held
                    # object's next targets in place.
                    if lowerer.preserves_symbolic_state:
                        continue
                    break
                registered_targets = lowerer.pick_lookahead_targets(
                    call,
                    picked_object=pick.object,
                    bound=bound,
                    previous_target=targets[-1] if targets else None,
                )
                if registered_targets is None:
                    break
                if type(registered_targets) is not tuple or not all(
                    type(target) is SemanticObjectTarget
                    for target in registered_targets
                ):
                    raise TypeError(
                        "RegisteredSemanticLowerer.pick_lookahead_targets() must "
                        "return an exact tuple of SemanticObjectTarget values or "
                        "None."
                    )
                targets.extend(registered_targets)
                if lowerer.effect_contract_kind in {
                    SemanticEffectKind.RELEASE,
                    SemanticEffectKind.TRANSFER,
                }:
                    break
                continue
            call_object = getattr(call, "object", None)
            if type(call_object) is not SceneObjectRef or (
                call_object.entity_id != object_id
            ):
                continue
            if type(call) is Pick:
                break
            if type(call) is HandOver:
                break
            if type(call) is Place:
                if (
                    holder_slot != "primary"
                    and bound.binding.resource_ids.get("primary") != holder
                ):
                    break
                place_options = bound.preset.skill_option_template(call.semantic_id)
                if type(place_options) is not PlaceOptions:
                    raise AssertionError(
                        "Linked place call has a non-PlaceOptions template."
                    )
                if call.at is not None:
                    target = SemanticObjectTarget(pose=call.at)
                else:
                    target = self._relation_target(bound)
                targets.append(
                    replace(
                        target,
                        preserve_current_object_orientation=(
                            place_options.preserve_current_object_orientation
                        ),
                        approach_clearance=place_options.approach_clearance,
                    )
                )
                break
        return tuple(targets)

    def _handover_source_pick_object_part(
        self,
        pick_index: int,
        bound_calls: list[BoundSemanticCall],
    ) -> str | None:
        """Choose a source grasp that leaves the next handover side exposed."""
        pick = bound_calls[pick_index].linked.call
        assert type(pick) is Pick
        object_id = pick.object.entity_id
        for index in range(pick_index + 1, len(bound_calls)):
            bound = bound_calls[index]
            call = bound.linked.call
            call_object = getattr(call, "object", None)
            if type(call_object) is not SceneObjectRef or (
                call_object.entity_id != object_id
            ):
                continue
            if type(call) is not HandOver:
                return None
            handover_options = bound.preset.skill_option_template(call.semantic_id)
            if type(handover_options) is not HandOverOptions:
                raise AssertionError(
                    "Linked handover call has a non-HandOverOptions template."
                )
            receive_part = self._handover_receive_part(
                handover_options,
                self._downstream_targets(index, bound_calls, holder_slot="destination"),
            )
            return {
                "bottom": "top",
                "top": "bottom",
                "center": "center",
            }[receive_part]
        return None

    @staticmethod
    def _handover_receive_part(
        options: HandOverOptions,
        receiver_targets: tuple[SemanticObjectTarget, ...],
    ) -> str:
        """Return the object part the receiving hand takes.

        A receiver that screens what it does next and then sets the object
        down takes its top part, so the support stays clear of its fingers.
        """
        if options.screen_downstream_targets and receiver_targets:
            return "top"
        return options.receive_pick_object_part

    @staticmethod
    def _handover_after_pick(
        pick_index: int,
        bound_calls: list[BoundSemanticCall],
    ) -> BoundSemanticCall | None:
        """Return the handover that next moves the picked object from its arm."""
        pick = bound_calls[pick_index].linked.call
        assert type(pick) is Pick
        resource = bound_calls[pick_index].binding.resource_ids.get("primary")
        for bound in bound_calls[pick_index + 1 :]:
            call = bound.linked.call
            call_object = getattr(call, "object", None)
            if type(call_object) is not SceneObjectRef or (
                call_object.entity_id != pick.object.entity_id
            ):
                continue
            if (
                type(call) is HandOver
                and bound.binding.resource_ids.get("source") == resource
            ):
                return bound
            return None
        return None

    def _handover_exchange_screen(
        self,
        bound: BoundSemanticCall,
        context: PlanningContext,
        *,
        path: tuple[PathPart, ...],
    ) -> HandoverExchangeScreen | None:
        """Describe the exchange of a handover for the preceding pickup."""
        from embodichain.lab.task_program.semantics.profiles import (
            ControlPartEndpoint,
        )

        call = bound.linked.call
        assert type(call) is HandOver
        receiver = bound.binding.resources.get("destination")
        motion = None if receiver is None else receiver.endpoints.get("motion")
        if motion is None or not isinstance(motion.endpoint, ControlPartEndpoint):
            return None
        if call.final_target is not None:
            final_target = SemanticObjectTarget(pose=call.final_target)
        else:
            _, provider = self._require_handover_pose_provider(call, path=path)
            final_target = self._resolve_handover_targets(
                provider, call, context=context, bound=bound
            ).final
        final = resolve_pose_goal(
            self._ground_object_target(final_target, context),
            context,
            name="handover_target_pose",
        )
        if not isinstance(final, torch.Tensor):
            return None
        options = bound.preset.skill_option_template(call.semantic_id)
        if type(options) is not HandOverOptions:
            raise AssertionError(
                "Linked handover call has a non-HandOverOptions template."
            )
        return HandoverExchangeScreen(
            receiver_control_part=motion.endpoint.control_part,
            minimum_height=final[..., 2, 3],
            retreat_distance=options.retreat_distance,
            lift_height=options.lift_height,
            toward_arm_roots=options.exchange_toward_arm_roots,
        )

    def _lower_pick(
        self,
        analyzed: AnalyzedSemanticCall,
        context: PlanningContext,
    ) -> SemanticLowering:
        """Lower object-centric pickup and its downstream look-ahead."""
        call = analyzed.call
        assert type(call) is Pick
        grasp_ref = analyzed.bound.linked.affordances.get("grasp")
        if grasp_ref is None:
            raise AssertionError("Linked pick call lacks a grasp affordance.")
        semantics = self._integration.scene_registry.object_semantics(
            call.object,
            affordance=grasp_ref,
        )
        option_template = self._skill_option_template(analyzed, PickUpOptions)
        downstream_targets: list[PoseGoalValue] = []
        for target in analyzed.downstream_object_targets:
            grounded_target = self._ground_object_target(target, context)
            if target.preserve_current_object_orientation:
                grounded_target = self._target_with_observed_object_orientation(
                    grounded_target,
                    object_id=call.object.entity_id,
                    context=context,
                )
            if (
                option_template.screen_downstream_approach
                and target.approach_clearance > 0.0
            ):
                # The downstream call reaches the target through the pose
                # above it, so that pose is visited, and screened, first.
                downstream_targets.append(
                    _raised_pose_goal(grounded_target, target.approach_clearance)
                )
            downstream_targets.append(grounded_target)
        return SemanticLowering(
            goal=GraspGoal(semantics=semantics),
            skill_options=replace(
                option_template,
                pick_object_part=(
                    analyzed.handover_source_pick_object_part
                    or option_template.pick_object_part
                ),
                downstream_object_target_poses=tuple(downstream_targets),
                handover_exchange=(
                    self._handover_exchange_screen(
                        analyzed.handover_after_pick,
                        context,
                        path=("handover", analyzed.index),
                    )
                    if analyzed.handover_after_pick is not None
                    and option_template.screen_downstream_approach
                    else option_template.handover_exchange
                ),
            ),
        )

    def _lower_place(
        self,
        analyzed: AnalyzedSemanticCall,
        context: PlanningContext,
        eligible: torch.Tensor,
        *,
        path: tuple[PathPart, ...],
    ) -> SemanticLowering:
        """Convert an object-space place target using verified held state."""
        call = analyzed.call
        assert type(call) is Place
        task_state_key, held = self._require_held_object(
            analyzed,
            context,
            eligible,
            slot_id="primary",
            path=(*path, analyzed.index, "call", "object"),
        )
        del task_state_key
        option_template = self._skill_option_template(analyzed, PlaceOptions)
        if call.at is not None:
            object_target = self._broadcast_pose(
                self._ground_object_target(SemanticObjectTarget(pose=call.at), context),
                context,
                name="Place.at",
            )
        else:
            object_target = self._ground_object_target(
                self._relation_target(analyzed.bound),
                context,
            )
        if option_template.preserve_current_object_orientation:
            object_target = self._target_with_observed_object_orientation(
                object_target,
                object_id=call.object.entity_id,
                context=context,
            )
        xpos: PoseGoalValue = self._compose_object_to_eef(
            object_target,
            held.object_to_eef,
            context,
        )
        return SemanticLowering(
            goal=PlaceGoal(xpos=xpos, supports=self._destination_owners(analyzed)),
            skill_options=option_template,
        )

    def _destination_owners(self, analyzed: AnalyzedSemanticCall) -> tuple[str, ...]:
        """Return the entities a relation placement sets its object on or into.

        These are the owners of the destination affordance: the support or
        container object, and for a link destination its articulation.
        """
        affordance_ref = analyzed.bound.linked.affordances.get("destination")
        if affordance_ref is None:
            return ()
        registry = self._integration.scene_registry
        owners: list[str] = []
        parent = registry.lookup(
            affordance_ref, expected_type=SceneAffordanceRef
        ).parent
        while parent is not None and parent.entity_id not in owners:
            owners.append(parent.entity_id)
            parent = registry.lookup(parent).parent
        return tuple(owners)

    def _lower_handover(
        self,
        analyzed: AnalyzedSemanticCall,
        context: PlanningContext,
        *,
        path: tuple[PathPart, ...],
    ) -> SemanticLowering:
        """Lower the unified pickup-to-release handover atomic skill."""
        call = analyzed.call
        assert type(call) is HandOver
        grasp_ref = analyzed.bound.linked.affordances.get("receiver_grasp")
        if grasp_ref is None:
            raise AssertionError("Linked handover lacks receiver grasp affordance.")
        semantics = self._integration.scene_registry.object_semantics(
            call.object,
            affordance=grasp_ref,
        )
        if call.final_target is not None:
            final_target = SemanticObjectTarget(pose=call.final_target)
        else:
            _, provider = self._require_handover_pose_provider(
                call,
                path=(*path, analyzed.index, "call"),
            )
            targets = self._resolve_handover_targets(
                provider,
                call,
                context=context,
                bound=analyzed.bound,
            )
            # The primitive now derives its central transfer pose from the two
            # bound arm roots, so only the provider's final pose is consumed.
            final_target = targets.final
        final = self._ground_object_target(final_target, context)
        option_template = self._skill_option_template(analyzed, HandOverOptions)
        if option_template.screen_downstream_targets:
            option_template = replace(
                option_template,
                receive_pick_object_part=self._handover_receive_part(
                    option_template, analyzed.downstream_object_targets
                ),
                downstream_object_target_poses=self._grounded_downstream_targets(
                    analyzed, call.object.entity_id, context
                ),
            )
        return SemanticLowering(
            goal=HandOverGoal(semantics=semantics, target_pose=final),
            skill_options=option_template,
        )

    def _grounded_downstream_targets(
        self,
        analyzed: AnalyzedSemanticCall,
        object_id: str,
        context: PlanningContext,
    ) -> tuple[PoseGoalValue, ...]:
        """Ground look-ahead targets, each preceded by its approach pose."""
        poses: list[PoseGoalValue] = []
        for target in analyzed.downstream_object_targets:
            grounded = self._ground_object_target(target, context)
            if target.preserve_current_object_orientation:
                grounded = self._target_with_observed_object_orientation(
                    grounded, object_id=object_id, context=context
                )
            if target.approach_clearance > 0.0:
                poses.append(_raised_pose_goal(grounded, target.approach_clearance))
            poses.append(grounded)
        return tuple(poses)

    def _lower_registered(
        self,
        analyzed: AnalyzedSemanticCall,
        context: PlanningContext,
        *,
        path: tuple[PathPart, ...],
    ) -> SemanticLowering:
        """Invoke one explicitly installed registered-call lowerer."""
        call = analyzed.call
        assert type(call) in (RegisteredSemanticCall, MoveHeldObjectCall)
        lowerer = self._registered_lowerers.get(call.call_id)
        if lowerer is None:
            raise _diagnostic(
                "semantic_lowerer_not_installed",
                (*path, analyzed.index, "call", "kind"),
                f"No lowerer is installed for {call.call_id!r}.",
                tuple(self._registered_lowerers),
            )
        descriptor = analyzed.bound.linked.descriptor
        target = descriptor.target_descriptor
        assert target is not None
        option_template = self._skill_option_template(
            analyzed,
            target.options_type,
        )
        lowering = lowerer.lower(
            call,
            context=context,
            bound=analyzed.bound,
            option_template=deepcopy(option_template),
        )
        if type(lowering) is not SemanticLowering:
            raise TypeError(
                "RegisteredSemanticLowerer.lower() must return exactly "
                "SemanticLowering."
            )
        expected_goal_types = (
            target.goal_type
            if isinstance(target.goal_type, tuple)
            else (target.goal_type,)
        )
        if type(lowering.goal) not in expected_goal_types:
            raise TypeError(
                f"Lowerer {call.call_id!r} produced {type(lowering.goal).__name__}; "
                f"target skill {target.skill_id!r} expects {target.goal_type!r}."
            )
        if lowering.skill_options is not None:
            raise TypeError(
                f"Lowerer {call.call_id!r} must not return skill_options; "
                "the selected policy preset owns action options."
            )
        expected_effect_kind = lowerer.effect_contract_kind
        actual_effect = lowering.registered_effect
        if (expected_effect_kind is None) != (actual_effect is None):
            raise TypeError(
                f"Lowerer {call.call_id!r} effect contract does not match its "
                "declared effect_contract_kind."
            )
        if (
            expected_effect_kind is not None
            and actual_effect is not None
            and actual_effect.effect_kind is not expected_effect_kind
        ):
            raise TypeError(
                f"Lowerer {call.call_id!r} produced an incompatible effect kind."
            )
        return replace(lowering, skill_options=deepcopy(option_template))

    @staticmethod
    def _skill_option_template(
        analyzed: AnalyzedSemanticCall,
        expected_type: type[OptionT],
    ) -> OptionT:
        """Return one owned exact template selected by semantic call ID."""
        semantic_id = analyzed.call.semantic_id
        try:
            template = analyzed.bound.preset.skill_option_template(semantic_id)
        except KeyError as exc:  # pragma: no cover - static linking owns this check
            raise AssertionError(
                f"Linked call {semantic_id!r} has no action-option template."
            ) from exc
        if type(template) is not expected_type:
            raise AssertionError(
                f"Linked call {semantic_id!r} has {type(template).__name__}; "
                f"expected exact {expected_type.__name__}."
            )
        return template

    def _ground_effect_spec(
        self,
        analyzed: AnalyzedSemanticCall,
        invocation: SkillInvocation,
        context: PlanningContext,
        *,
        lowering: SemanticLowering,
        path: tuple[PathPart, ...],
    ) -> SemanticEffectSpec | None:
        """Ground typed symbolic state and raw-evidence clauses."""
        if analyzed.effect_monitor_ref is None:
            return None
        call = analyzed.call
        state_expectations: list[EffectStateExpectation] = []
        clauses: list[EffectClause] = []
        effect_kind = analyzed.effect_kind
        if type(call) is Pick:
            expectation, grounded_clauses = self._ground_held_effect(
                analyzed,
                expectation_id="destination",
                relation=HeldObjectRelation.ATTACHED,
                slot_id="primary",
                object_id=call.object.entity_id,
                context=context,
                path=(*path, "state_expectations", "destination"),
            )
            state_expectations.append(expectation)
            clauses.extend(grounded_clauses)
            state_expectations.extend(
                self._coordinated_cleanup_expectations(
                    context,
                    task_state_keys=(expectation.task_state_key,),
                )
            )
        elif type(call) is Place:
            expectation, grounded_clauses = self._ground_held_effect(
                analyzed,
                expectation_id="source",
                relation=HeldObjectRelation.DETACHED,
                slot_id="primary",
                object_id=call.object.entity_id,
                context=context,
                path=(*path, "state_expectations", "source"),
            )
            state_expectations.append(expectation)
            clauses.extend(grounded_clauses)
            state_expectations.extend(
                self._coordinated_cleanup_expectations(
                    context,
                    task_state_keys=(expectation.task_state_key,),
                )
            )
        elif type(call) is HandOver:
            source_relation = HeldObjectRelation.DETACHED
            destination_relation = (
                HeldObjectRelation.ATTACHED
                if analyzed.handover_from_held
                else HeldObjectRelation.DETACHED
            )
            source, source_clauses = self._ground_held_effect(
                analyzed,
                expectation_id="source",
                relation=source_relation,
                slot_id="source",
                object_id=call.object.entity_id,
                context=context,
                path=(*path, "state_expectations", "source"),
                allow_missing_detached_baseline=True,
            )
            destination, destination_clauses = self._ground_held_effect(
                analyzed,
                expectation_id="destination",
                relation=destination_relation,
                slot_id="destination",
                object_id=call.object.entity_id,
                context=context,
                path=(*path, "state_expectations", "destination"),
                allow_missing_detached_baseline=True,
            )
            state_expectations.extend((source, destination))
            clauses.extend((*source_clauses, *destination_clauses))
        elif type(call) in (RegisteredSemanticCall, MoveHeldObjectCall):
            contract = lowering.registered_effect
            if contract is None:
                raise _diagnostic(
                    "registered_effect_contract_not_grounded",
                    path,
                    f"Registered semantic call {call.semantic_id!r} selected a "
                    "monitor but its lowerer produced no effect contract.",
                )
            effect_kind = contract.effect_kind
            for item in contract.held_objects:
                expectation, grounded_clauses = self._ground_held_effect(
                    analyzed,
                    expectation_id=item.expectation_id,
                    relation=item.relation,
                    slot_id=item.slot_id,
                    object_id=item.object_id,
                    context=context,
                    path=(*path, "state_expectations", item.expectation_id),
                    allow_missing_detached_baseline=(
                        item.allow_missing_detached_baseline
                    ),
                )
                state_expectations.append(expectation)
                clauses.extend(grounded_clauses)
        else:  # pragma: no cover - exact workflow construction prevents this
            raise AssertionError(f"Unsupported analyzed call {type(call).__name__}.")
        return SemanticEffectSpec(
            semantic_id=call.semantic_id,
            effect_kind=effect_kind,
            skill_id=invocation.skill_id,
            invocation_id=invocation.invocation_id,
            invocation_revision=invocation.revision,
            env_ids=context.env_ids,
            state_expectations=tuple(state_expectations),
            clauses=tuple(clauses),
        )

    def _require_unoccupied_slots(
        self,
        analyzed: AnalyzedSemanticCall,
        context: PlanningContext,
        eligible: torch.Tensor,
        *,
        path: tuple[PathPart, ...],
    ) -> None:
        """Reject declared payload-free calls while an eligible row holds an object."""
        lowerer = self._registered_lowerers.get(analyzed.call.call_id)
        if lowerer is None:
            return
        for slot_id in lowerer.requires_unoccupied_slots:
            resource = analyzed.bound.binding.resources[slot_id]
            endpoint = resource.endpoints.get("motion")
            if endpoint is None:
                raise _diagnostic(
                    "missing_effect_endpoint",
                    (*path, "resources", slot_id, "motion"),
                    "An unoccupied-resource check requires a bound motion endpoint.",
                    tuple(resource.endpoints),
                )
            task_state_key = endpoint.task_state_key
            assert isinstance(task_state_key, str)
            # Aliases of the same physical manipulator keep separate state keys.
            # Compare only the endpoints that move or hold; holds are keyed by
            # motion endpoints, and auxiliary endpoints must not join them.
            own = [
                resource.endpoints[endpoint_id]
                for endpoint_id in _HOLD_ENDPOINT_IDS
                if endpoint_id in resource.endpoints
            ]
            state_keys = {task_state_key}
            for candidate in self._integration.robot_profile.resources.values():
                holder = candidate.endpoints.get("motion")
                if holder is None:
                    continue
                if any(
                    mine.conflicts_with(candidate.endpoints[endpoint_id])
                    for endpoint_id in _HOLD_ENDPOINT_IDS
                    if endpoint_id in candidate.endpoints
                    for mine in own
                ):
                    state_keys.add(holder.task_state_key)
            occupied = torch.zeros_like(eligible)
            holders = []
            for key in sorted(state_keys):
                held = context.task.held_object_mask(key)
                if (held & eligible).any():
                    holders.append(key)
                occupied |= held
            for keys, coordinated in context.task.coordinated_held_objects.items():
                if state_keys.intersection(keys):
                    assert coordinated.env_mask is not None
                    if (coordinated.env_mask & eligible).any():
                        holders.extend(key for key in keys if key in state_keys)
                    occupied |= coordinated.env_mask
            occupied &= eligible
            if occupied.any():
                raise _diagnostic(
                    "unoccupied_resource_required",
                    (*path, "resources", slot_id),
                    f"Call {analyzed.call.semantic_id!r} carries no payload, but "
                    f"logical state keys {sorted(set(holders))!r} of the bound "
                    "manipulator hold a verified object in an eligible "
                    "environment. Move held objects with the verified "
                    "held-object transport call.",
                    tuple(
                        str(value)
                        for value in context.env_ids[occupied]
                        .detach()
                        .to("cpu")
                        .tolist()
                    ),
                )

    def _validate_registered_held_effects(
        self,
        analyzed: AnalyzedSemanticCall,
        lowering: SemanticLowering,
        context: PlanningContext,
        eligible: torch.Tensor,
        *,
        path: tuple[PathPart, ...],
    ) -> None:
        """Require exact eligible input holds for registered release or retention."""
        contract = lowering.registered_effect
        if contract is None:
            return
        for item in contract.held_objects:
            release = (
                item.relation is HeldObjectRelation.DETACHED
                and not item.allow_missing_detached_baseline
            )
            retain = (
                item.relation is HeldObjectRelation.ATTACHED
                and bool(item.retain_during_segments)
                and item.acquire_before_segment is None
            )
            if not (release or retain):
                continue
            self._require_held_object(
                analyzed,
                context,
                eligible,
                slot_id=item.slot_id,
                object_id=item.object_id,
                path=(*path, "registered_effect", item.expectation_id),
            )

    def _ground_phase_effect_gates(
        self,
        analyzed: AnalyzedSemanticCall,
        effect_spec: SemanticEffectSpec | None,
        *,
        registered_effect: RegisteredSemanticEffect | None = None,
        path: tuple[PathPart, ...],
    ) -> tuple[GroundedPhaseEffectGate, ...]:
        """Ground built-in gates and explicitly declared registered acquisition."""
        monitor_ref = analyzed.effect_monitor_ref
        if effect_spec is None or monitor_ref is None:
            return ()
        call = analyzed.call
        if type(call) is Pick:
            definitions = (
                (
                    "destination_acquired",
                    "lift",
                    "destination",
                    HeldObjectRelation.ATTACHED,
                ),
            )
        elif type(call) is Place:
            definitions = (
                (
                    "source_released",
                    "retract",
                    "source",
                    HeldObjectRelation.DETACHED,
                ),
            )
        elif type(call) is HandOver:
            if analyzed.handover_from_held:
                definitions = (
                    (
                        "destination_acquired",
                        "handover_release",
                        "destination",
                        HeldObjectRelation.ATTACHED,
                    ),
                )
            else:
                definitions = (
                    (
                        "source_acquired",
                        "pickup_transport",
                        "source",
                        HeldObjectRelation.ATTACHED,
                    ),
                    (
                        "destination_acquired",
                        "handover_release",
                        "destination",
                        HeldObjectRelation.ATTACHED,
                    ),
                    (
                        "source_released",
                        "place",
                        "source",
                        HeldObjectRelation.DETACHED,
                    ),
                )
        elif (
            type(call) in (RegisteredSemanticCall, MoveHeldObjectCall)
            and registered_effect is not None
        ):
            definitions = tuple(
                (
                    f"{item.expectation_id}_acquired",
                    item.acquire_before_segment,
                    item.expectation_id,
                    HeldObjectRelation.ATTACHED,
                )
                for item in registered_effect.held_objects
                if item.acquire_before_segment is not None
            ) + tuple(
                (
                    f"{item.expectation_id}_released",
                    item.release_before_segment,
                    item.expectation_id,
                    HeldObjectRelation.DETACHED,
                )
                for item in registered_effect.held_objects
                if item.release_before_segment is not None
            )
        else:
            return ()

        gates: list[GroundedPhaseEffectGate] = []
        for gate_id, segment_name, expectation_id, relation in definitions:
            gate_spec = self._single_held_expectation_effect_spec(
                effect_spec,
                expectation_id=expectation_id,
                relation=relation,
            )
            if (
                relation is HeldObjectRelation.DETACHED
                and effect_spec.skill_id == _PLACE_SKILL_ID
            ):
                # At the landing pose an open gripper can still surround the object.
                # Verify opening before retreat; verify separation at the terminal.
                # This holds for every call lowered to Place, including
                # registered ones such as relative placement.

                gate_spec = replace(
                    gate_spec,
                    clauses=tuple(
                        clause
                        for clause in gate_spec.clauses
                        if isinstance(clause, BinaryEffectClause)
                    ),
                )
            try:
                monitor = self._effect_monitor_registry.create(
                    gate_spec,
                    monitor_ref,
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise _diagnostic(
                    "effect_gate_monitor_creation_failed",
                    (*path, gate_id),
                    f"Could not create phase-effect gate monitor: {exc}",
                ) from exc
            gates.append(
                GroundedPhaseEffectGate(
                    gate_id=gate_id,
                    segment_name=segment_name,
                    effect_spec=gate_spec,
                    effect_monitor=monitor,
                    retry_action=True,
                )
            )
        return tuple(gates)

    def _single_held_expectation_effect_spec(
        self,
        terminal_spec: SemanticEffectSpec,
        *,
        expectation_id: str,
        relation: HeldObjectRelation,
    ) -> SemanticEffectSpec:
        """Project one terminal held relation into an independent gate spec."""
        expectation = terminal_spec.state_expectation(expectation_id)
        if type(expectation) is not HeldObjectStateExpectation:
            raise TypeError("Phase-effect gates require held-object expectations.")
        if relation is HeldObjectRelation.ATTACHED and expectation.relation is (
            HeldObjectRelation.DETACHED
        ):
            return self._attached_guard_effect_spec(
                terminal_spec,
                expectation_id=expectation_id,
            )
        if expectation.relation is not relation:
            raise ValueError(
                f"Cannot project held-object expectation {expectation_id!r} from "
                f"{expectation.relation.value!r} to {relation.value!r}."
            )
        clauses = tuple(
            clause
            for clause in terminal_spec.clauses
            if clause.expectation_id == expectation_id
        )
        if not clauses:
            raise ValueError(
                f"Held-object expectation {expectation_id!r} has no physical clauses."
            )
        effect_kind = (
            SemanticEffectKind.ATTACH
            if relation is HeldObjectRelation.ATTACHED
            else SemanticEffectKind.RELEASE
        )
        return SemanticEffectSpec(
            semantic_id=terminal_spec.semantic_id,
            effect_kind=effect_kind,
            skill_id=terminal_spec.skill_id,
            invocation_id=terminal_spec.invocation_id,
            invocation_revision=terminal_spec.invocation_revision,
            env_ids=terminal_spec.env_ids,
            state_expectations=(expectation,),
            clauses=clauses,
        )

    def _ground_held_object_guards(
        self,
        analyzed: AnalyzedSemanticCall,
        effect_spec: SemanticEffectSpec | None,
        context: PlanningContext,
        *,
        registered_effect: RegisteredSemanticEffect | None = None,
        path: tuple[PathPart, ...],
    ) -> tuple[GroundedHeldObjectGuard, ...]:
        """Ground built-in holds and explicit registered acquisition retention.

        The guard observes only named action segments whose commanded motion
        assumes that a particular endpoint still holds the object.  It never
        creates or repairs a physical relation.

        Args:
            analyzed: Statically linked semantic call.
            effect_spec: Grounded terminal effect contract for the call.
            context: Latest planning context used to validate verified baselines.
            registered_effect: Explicit extension acquisition declaration, if any.
            path: Diagnostic path for monitor-construction failures.

        Returns:
            Independent guard monitors in deterministic phase order.
        """
        monitor_ref = analyzed.effect_monitor_ref
        if effect_spec is None or monitor_ref is None:
            return ()

        call = analyzed.call
        definitions: tuple[
            tuple[
                str,
                str,
                tuple[str, ...],
                HeldObjectGuardBaseline,
                tuple[str, ...],
                bool,
            ],
            ...,
        ]
        if type(call) is Pick:
            destination = self._held_expectation(effect_spec, "destination")
            definitions = (
                (
                    "destination_attached",
                    destination.expectation_id,
                    ("lift",),
                    HeldObjectGuardBaseline.PLANNED_EFFECT,
                    (destination.task_state_key,),
                    True,
                ),
            )
        elif type(call) is Place:
            source = self._held_expectation(effect_spec, "source")
            self._validate_guard_verified_baseline(source, context)
            definitions = (
                (
                    "source_attached",
                    source.expectation_id,
                    ("approach",),
                    HeldObjectGuardBaseline.VERIFIED_TASK_STATE,
                    (source.task_state_key,),
                    False,
                ),
            )
        elif type(call) is HandOver:
            source = self._held_expectation(effect_spec, "source")
            destination = self._held_expectation(effect_spec, "destination")
            if analyzed.handover_from_held:
                definitions = (
                    (
                        "source_attached",
                        source.expectation_id,
                        (
                            "transfer",
                            "receive_approach",
                            "receive_close",
                            "receive_hold",
                        ),
                        HeldObjectGuardBaseline.VERIFIED_TASK_STATE,
                        (source.task_state_key,),
                        True,
                    ),
                    (
                        "destination_attached",
                        destination.expectation_id,
                        ("handover_release", "source_retreat"),
                        HeldObjectGuardBaseline.PLANNED_EFFECT,
                        (source.task_state_key, destination.task_state_key),
                        False,
                    ),
                )
            else:
                preset = analyzed.bound.preset
                retry_source_loss = (
                    preset.recovery_policy.max_skill_retries > 0
                    or preset.workflow_recovery_policy.max_recovery_attempts == 0
                )
                definitions = (
                    (
                        "source_attached",
                        source.expectation_id,
                        ("pickup_transport", "receive_approach", "receive_close"),
                        HeldObjectGuardBaseline.PLANNED_EFFECT,
                        (source.task_state_key,),
                        retry_source_loss,
                    ),
                    (
                        "destination_attached",
                        destination.expectation_id,
                        ("handover_release", "place"),
                        HeldObjectGuardBaseline.PLANNED_EFFECT,
                        (source.task_state_key, destination.task_state_key),
                        True,
                    ),
                )
        elif (
            type(call) in (RegisteredSemanticCall, MoveHeldObjectCall)
            and registered_effect is not None
        ):
            definitions = tuple(
                (
                    f"{item.expectation_id}_attached",
                    item.expectation_id,
                    item.retain_during_segments,
                    (
                        HeldObjectGuardBaseline.PLANNED_EFFECT
                        if item.acquire_before_segment is not None
                        else HeldObjectGuardBaseline.VERIFIED_TASK_STATE
                    ),
                    (
                        self._held_expectation(
                            effect_spec, item.expectation_id
                        ).task_state_key,
                    ),
                    item.acquire_before_segment is not None,
                )
                for item in registered_effect.held_objects
                if item.retain_during_segments
            )
        else:
            return ()

        guards: list[GroundedHeldObjectGuard] = []
        for (
            guard_id,
            expectation_id,
            active_segments,
            baseline,
            invalidation_keys,
            retry_action,
        ) in definitions:
            guard_spec = self._attached_guard_effect_spec(
                effect_spec,
                expectation_id=expectation_id,
            )
            if baseline is HeldObjectGuardBaseline.VERIFIED_TASK_STATE:
                self._validate_guard_verified_baseline(
                    self._held_expectation(guard_spec, expectation_id), context
                )
            try:
                monitor = self._effect_monitor_registry.create(
                    guard_spec,
                    monitor_ref,
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise _diagnostic(
                    "effect_guard_monitor_creation_failed",
                    (*path, guard_id),
                    f"Could not create held-object guard monitor: {exc}",
                ) from exc
            guards.append(
                GroundedHeldObjectGuard(
                    guard_id=guard_id,
                    active_segments=active_segments,
                    baseline=baseline,
                    effect_spec=guard_spec,
                    effect_monitor=monitor,
                    invalidation_task_state_keys=invalidation_keys,
                    retry_action=retry_action,
                )
            )
        return tuple(guards)

    @staticmethod
    def _held_expectation(
        spec: SemanticEffectSpec,
        expectation_id: str,
    ) -> HeldObjectStateExpectation:
        """Resolve one exact held-object expectation from an effect spec."""
        expectation = spec.state_expectation(expectation_id)
        if type(expectation) is not HeldObjectStateExpectation:
            raise ValueError(
                f"Effect expectation {expectation_id!r} is not held-object state."
            )
        return expectation

    @staticmethod
    def _validate_guard_verified_baseline(
        expectation: HeldObjectStateExpectation,
        context: PlanningContext,
    ) -> None:
        """Require the task state to own the guard's verified relation."""
        held = context.task.get_held_object(expectation.task_state_key)
        if held is None or held.semantics.entity_id != expectation.object_id:
            raise ValueError(
                f"Held-object guard {expectation.expectation_id!r} requires "
                f"verified object {expectation.object_id!r} under task-state key "
                f"{expectation.task_state_key!r}."
            )

    @staticmethod
    def _attached_guard_effect_spec(
        terminal_spec: SemanticEffectSpec,
        *,
        expectation_id: str,
    ) -> SemanticEffectSpec:
        """Project one terminal expectation into an attached invariant."""
        terminal_expectation = terminal_spec.state_expectation(expectation_id)
        if type(terminal_expectation) is not HeldObjectStateExpectation:
            raise TypeError("Held-object guards require held-object expectations.")
        attached = replace(
            terminal_expectation,
            relation=HeldObjectRelation.ATTACHED,
        )
        clauses: list[EffectClause] = []
        for clause in terminal_spec.clauses:
            if clause.expectation_id != expectation_id:
                continue
            if type(clause) is PoseRelationClause:
                clauses.append(
                    PoseRelationClause(
                        clause_id=clause.clause_id,
                        expectation_id=clause.expectation_id,
                        source=clause.source,
                        expectation=PoseRelationExpectation.MATCHED,
                    )
                )
            elif type(clause) is BinaryEffectClause:
                clauses.append(replace(clause, expected=True))
            elif type(clause) is ScalarEffectClause:
                clauses.append(replace(clause, expectation=ScalarExpectation.PRESENT))
            else:
                raise TypeError(
                    "Held-object guards support pose, binary, and scalar clauses."
                )
        if not clauses:
            raise ValueError(
                f"Held-object expectation {expectation_id!r} has no physical clauses."
            )
        return SemanticEffectSpec(
            semantic_id=terminal_spec.semantic_id,
            effect_kind=SemanticEffectKind.ATTACH,
            skill_id=terminal_spec.skill_id,
            invocation_id=terminal_spec.invocation_id,
            invocation_revision=terminal_spec.invocation_revision,
            env_ids=terminal_spec.env_ids,
            state_expectations=(attached,),
            clauses=tuple(clauses),
        )

    @staticmethod
    def _coordinated_cleanup_expectations(
        context: PlanningContext,
        *,
        task_state_keys: tuple[str, ...],
    ) -> tuple[CoordinatedHeldObjectCleanupExpectation, ...]:
        """Declare the exact coordinated relations a primitive must remove."""
        related = set(task_state_keys)
        return tuple(
            CoordinatedHeldObjectCleanupExpectation(
                expectation_id=f"cleanup:{resources[0]}:{resources[1]}",
                task_state_keys=resources,
            )
            for resources in context.task.coordinated_held_objects
            if not set(resources).isdisjoint(related)
        )

    @staticmethod
    def _effect_source(
        sources: Mapping[str, EffectEvidenceSourceRef],
        channel: str,
        *,
        path: tuple[PathPart, ...],
    ) -> EffectEvidenceSourceRef:
        """Resolve one exact endpoint-owned observation source."""
        source = sources.get(channel)
        if source is None:
            raise _diagnostic(
                "missing_effect_source",
                (*path, "effect_sources", channel),
                f"The endpoint does not expose required effect channel {channel!r}.",
                tuple(sources),
            )
        return source.snapshot()

    def _ground_held_effect(
        self,
        analyzed: AnalyzedSemanticCall,
        *,
        expectation_id: str,
        relation: HeldObjectRelation,
        slot_id: str,
        object_id: str,
        context: PlanningContext,
        path: tuple[PathPart, ...],
        allow_missing_detached_baseline: bool = False,
    ) -> tuple[HeldObjectStateExpectation, tuple[EffectClause, ...]]:
        """Bind one held-object state relation to generic endpoint sources."""
        resource = analyzed.bound.binding.resources[slot_id]
        motion_endpoint = resource.endpoints.get("motion")
        grasp_endpoint = resource.endpoints.get("grasp")
        if motion_endpoint is None or grasp_endpoint is None:
            raise _diagnostic(
                "missing_effect_endpoint",
                (*path, "endpoints"),
                "Held-object effects require bound motion and grasp endpoints.",
                tuple(resource.endpoints),
            )
        task_state_key = motion_endpoint.task_state_key
        assert isinstance(task_state_key, str)
        if grasp_endpoint.task_state_key != task_state_key:
            raise _diagnostic(
                "effect_state_key_mismatch",
                (*path, "task_state_key"),
                "Motion and grasp endpoints for one participant must share one "
                "logical task-state key.",
            )
        baseline: torch.Tensor | None = None
        if relation is HeldObjectRelation.DETACHED:
            held = context.task.get_held_object(task_state_key)
            if held is not None and held.semantics.entity_id == object_id:
                baseline = held.object_to_eef
            elif not allow_missing_detached_baseline:
                raise _diagnostic(
                    "verified_held_object_required",
                    (*path, "baseline"),
                    f"Detached relation requires verified object {object_id!r} "
                    f"held under logical state key {task_state_key!r}.",
                )
        state_expectation = HeldObjectStateExpectation(
            expectation_id=expectation_id,
            relation=relation,
            object_id=object_id,
            slot_id=slot_id,
            resource_id=resource.resource_id,
            task_state_key=task_state_key,
        )
        binary_channel = (
            CONSTRAINT_EFFECT_CHANNEL
            if CONSTRAINT_EFFECT_CHANNEL in grasp_endpoint.effect_sources
            else CONTACT_EFFECT_CHANNEL
        )
        binary_source = self._effect_source(
            grasp_endpoint.effect_sources,
            binary_channel,
            path=(*path, "grasp"),
        )
        clauses: list[EffectClause] = []
        if relation is HeldObjectRelation.ATTACHED or baseline is not None:
            pose_source = self._effect_source(
                motion_endpoint.effect_sources,
                POSE_RELATION_EFFECT_CHANNEL,
                path=(*path, "motion"),
            )
            clauses.append(
                PoseRelationClause(
                    clause_id=f"{expectation_id}.pose",
                    expectation_id=expectation_id,
                    source=pose_source,
                    expectation=(
                        PoseRelationExpectation.MATCHED
                        if relation is HeldObjectRelation.ATTACHED
                        else PoseRelationExpectation.SEPARATED
                    ),
                    baseline_object_to_endpoint=baseline,
                )
            )
        binary_kind = (
            BinaryEvidenceKind.CONSTRAINT
            if binary_channel == CONSTRAINT_EFFECT_CHANNEL
            else BinaryEvidenceKind.CONTACT
        )
        binary_clause = BinaryEffectClause(
            clause_id=f"{expectation_id}.{binary_kind.value}",
            expectation_id=expectation_id,
            source=binary_source,
            evidence_kind=binary_kind,
            expected=relation is HeldObjectRelation.ATTACHED,
        )
        clauses.append(binary_clause)
        return state_expectation, tuple(clauses)

    def _relation_target(
        self,
        bound: BoundSemanticCall,
    ) -> SemanticObjectTarget:
        """Describe a linked placement relation without observing providers."""
        call = bound.linked.call
        assert type(call) is Place and call.at is None
        capability = (
            PLACE_ON_AFFORDANCE_CAPABILITY
            if call.on is not None
            else PLACE_IN_AFFORDANCE_CAPABILITY
        )
        affordance_ref = bound.linked.affordances.get("destination")
        if affordance_ref is None:
            raise AssertionError("Linked relation place lacks destination affordance.")
        registration = self._integration.scene_registry.lookup(
            affordance_ref,
            expected_type=SceneAffordanceRef,
        )
        if registration.affordance is None or registration.affordance_revision is None:
            raise AssertionError(
                "Capability-bearing relation affordance lacks payload metadata."
            )
        return SemanticObjectTarget(
            relation=SemanticRelationTarget(
                capability=capability,
                affordance=affordance_ref,
                payload_type=type(registration.affordance),
                payload_revision=registration.affordance_revision,
            )
        )

    def _require_relation_grounder(
        self,
        relation: SemanticRelationTarget | None,
        *,
        path: tuple[PathPart, ...],
    ) -> RelationTargetGrounder:
        """Resolve one exact relation grounder or fail during static analysis."""
        assert relation is not None
        grounder = self._relation_grounders.get(relation.grounder_key)
        if grounder is None:
            candidates = tuple(
                f"{capability}:{payload_type.__name__}:{revision}"
                for capability, payload_type, revision in self._relation_grounders
            )
            raise _diagnostic(
                "relation_grounder_not_installed",
                path,
                "No relation target grounder is installed for "
                f"{relation.capability!r}, {relation.payload_type.__name__}, "
                f"revision {relation.payload_revision!r}.",
                candidates,
            )
        return grounder

    def _ground_object_target(
        self,
        target: SemanticObjectTarget,
        context: PlanningContext,
    ) -> PoseGoalValue:
        """Ground a direct pose or dispatch one typed relation grounder."""
        if type(target.pose) is SemanticRelativePose:
            from embodichain.lab.sim.atomic_skills.goals import resolve_pose_goal

            return resolve_pose_goal(target.pose.to_goal(), context, name="target")
        if type(target.pose) is SemanticPose:
            return target.pose.to_matrix()
        if type(target.pose) is SceneEntityPose:
            return target.pose
        relation = target.relation
        assert relation is not None
        grounder = self._require_relation_grounder(
            relation,
            path=("relation", relation.affordance.entity_id),
        )
        registration = self._integration.scene_registry.lookup(
            relation.affordance,
            expected_type=SceneAffordanceRef,
        )
        affordance = registration.affordance
        assert affordance is not None
        if (
            type(affordance) is not relation.payload_type
            or registration.affordance_revision != relation.payload_revision
            or relation.capability not in registration.affordance_capabilities
        ):
            raise TypeError(
                "Semantic relation target does not match the exact live "
                "affordance type, capability, and revision."
            )
        pose_goal = grounder.ground(
            relation,
            affordance=affordance,
            context=context,
        )
        if type(pose_goal) is not SceneEntityPose and not isinstance(
            pose_goal, torch.Tensor
        ):
            raise TypeError(
                "RelationTargetGrounder.ground() must return a torch.Tensor or "
                "exact SceneEntityPose."
            )
        return pose_goal

    def _require_handover_pose_provider(
        self,
        call: HandOver,
        *,
        path: tuple[PathPart, ...],
    ) -> tuple[str, HandOverPoseProvider]:
        """Resolve the profile-selected named handover grounding provider."""
        provider_id = (
            self._integration.robot_profile.source_profile.grounding_providers.get(
                call.semantic_id
            )
        )
        if provider_id is None:
            raise _diagnostic(
                "handover_grounding_unconfigured",
                path,
                "The robot profile must select a named grounding provider for "
                f"semantic call {call.semantic_id!r}.",
                tuple(self._handover_pose_providers),
            )
        provider = self._handover_pose_providers.get(provider_id)
        if provider is None:
            raise _diagnostic(
                "handover_grounding_provider_not_installed",
                path,
                f"Robot profile selects handover provider {provider_id!r}, but "
                "the compiler did not install it.",
                tuple(self._handover_pose_providers),
            )
        return provider_id, provider

    @staticmethod
    def _resolve_handover_targets(
        provider: HandOverPoseProvider,
        call: HandOver,
        *,
        context: PlanningContext,
        bound: BoundSemanticCall,
    ) -> HandOverPoseTargets:
        """Run one provider and validate its exact result type."""
        targets = provider.resolve(call, context=context, bound=bound)
        if type(targets) is not HandOverPoseTargets:
            raise TypeError(
                "HandOverPoseProvider.resolve() must return exactly "
                "HandOverPoseTargets."
            )
        return targets

    def _compose_object_to_eef(
        self,
        object_target: PoseGoalValue,
        object_to_eef: torch.Tensor,
        context: PlanningContext,
    ) -> PoseGoalValue:
        """Compose a relation-grounded object target with verified held state."""
        if isinstance(object_target, torch.Tensor):
            return torch.bmm(
                self._broadcast_pose(object_target, context, name="relation target"),
                object_to_eef,
            )
        relative = object_target.relative_pose
        if relative is None:
            composed = object_to_eef.clone()
        else:
            composed = torch.bmm(
                self._broadcast_pose(relative, context, name="relation offset"),
                object_to_eef,
            )
        return SceneEntityPose(
            object_target.entity_id,
            relative_pose=composed,
            minimum_confidence=object_target.minimum_confidence,
            world_displacement=object_target.world_displacement,
            world_orientation=object_target.world_orientation,
        )

    def _target_with_observed_object_orientation(
        self,
        object_target: PoseGoalValue,
        *,
        object_id: str,
        context: PlanningContext,
    ) -> PoseGoalValue:
        """Keep a place target's position while retaining live object rotation."""
        try:
            observed_entity = context.scene.entities[object_id]
        except KeyError as exc:
            raise KeyError(
                f"Place orientation preservation references unknown object "
                f"{object_id!r}."
            ) from exc
        if observed_entity.confidence <= 0.0:
            raise ValueError(
                f"Place orientation preservation requires positive confidence for "
                f"object {object_id!r}."
            )
        observed_object_pose = resolve_pose_goal(
            SceneEntityPose(object_id),
            context,
            name="Place observed object",
        )
        target_pose = resolve_pose_goal(
            object_target,
            context,
            name="Place object target",
        )
        target_pose = self._broadcast_pose(
            target_pose,
            context,
            name="Place object target",
        ).clone()
        target_pose[:, :3, :3] = observed_object_pose[:, :3, :3]
        if isinstance(object_target, torch.Tensor):
            return target_pose
        if object_target.relative_pose is None:
            return SceneEntityPose(
                object_target.entity_id,
                minimum_confidence=object_target.minimum_confidence,
                world_displacement=object_target.world_displacement,
                world_orientation=observed_object_pose[:, :3, :3],
            )

        parent_pose = resolve_pose_goal(
            SceneEntityPose(
                object_target.entity_id,
                minimum_confidence=object_target.minimum_confidence,
            ),
            context,
            name="Place target parent",
        )
        relative_pose = torch.bmm(pose_inv(parent_pose), target_pose)
        return SceneEntityPose(
            object_target.entity_id,
            relative_pose=relative_pose,
            minimum_confidence=object_target.minimum_confidence,
        )

    def _require_held_object(
        self,
        analyzed: AnalyzedSemanticCall,
        context: PlanningContext,
        eligible: torch.Tensor,
        *,
        slot_id: str,
        object_id: str | None = None,
        path: tuple[PathPart, ...],
    ) -> tuple[str, HeldObjectState]:
        """Resolve the logical participant key and verify held-object identity."""
        resource = analyzed.bound.binding.resources[slot_id]
        endpoint = resource.endpoints.get("motion")
        if endpoint is None:
            raise _diagnostic(
                "missing_effect_endpoint",
                (*path, "resources", slot_id, "motion"),
                "The semantic lowerer requires a bound motion endpoint.",
                tuple(resource.endpoints),
            )
        task_state_key = endpoint.task_state_key
        assert isinstance(task_state_key, str)
        held = context.task.get_held_object(task_state_key)
        if object_id is None:
            call_object = getattr(analyzed.call, "object", None)
            assert type(call_object) is SceneObjectRef
            object_id = call_object.entity_id
        if held is None or held.semantics.entity_id != object_id:
            raise _diagnostic(
                "verified_held_object_required",
                path,
                f"Call requires verified object {object_id!r} held by "
                f"logical state key {task_state_key!r}.",
            )
        assert held.env_mask is not None
        missing = eligible & ~held.env_mask
        if missing.any():
            missing_env_ids = tuple(
                str(value)
                for value in context.env_ids[missing].detach().to("cpu").tolist()
            )
            raise _diagnostic(
                "verified_held_object_required",
                path,
                f"Object {object_id!r} is not verified as held in "
                "every eligible environment.",
                missing_env_ids,
            )
        return task_state_key, held

    @staticmethod
    def _broadcast_pose(
        pose: torch.Tensor,
        context: PlanningContext,
        *,
        name: str,
    ) -> torch.Tensor:
        """Move and broadcast one object-space pose to the planning batch."""
        pose = pose.to(device=context.robot.qpos.device, dtype=torch.float32)
        if pose.shape == (4, 4):
            return pose.unsqueeze(0).expand(context.batch_size, -1, -1).clone()
        if pose.shape != (context.batch_size, 4, 4):
            raise ValueError(
                f"{name} must have shape (4, 4) or " f"({context.batch_size}, 4, 4)."
            )
        return pose.clone()


__all__: list[str] = []
