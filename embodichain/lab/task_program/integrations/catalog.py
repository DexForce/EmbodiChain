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

"""Immutable task-registration catalog for declarative Task Programs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import weakref
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
import hashlib
import json
import math
from _thread import LockType
from threading import Lock
from types import MappingProxyType
from typing import Any, ClassVar, TYPE_CHECKING, cast
import torch

from embodichain.lab.evaluation import CompiledEvaluation
from embodichain.lab.evaluation._recording import _is_segment_start_field
from embodichain.lab.gym.envs.settling import DynamicSettleMonitorCfg
from embodichain.lab.sim.affordance import (
    Affordance,
)
from embodichain.lab.sim.atomic_skills import (
    AtomicSkillEngine,
    EndpointTrackingFeedbackAddress,
    GRASP_CAPABILITY,
    JOINT_POSITION_CHANNEL,
    SceneProvider,
    SkillDescriptor,
)
from embodichain.lab.sim.atomic_skills.primitives import (
    BUILTIN_SKILL_TYPES,
    CoordinatedPickment,
)
from embodichain.lab.sim.atomic_skills.tracking import (
    FeedbackTerminalAcceptance,
    TrackingRuntime,
)
from embodichain.lab.task_program.semantics import (
    CONTACT_EFFECT_CHANNEL,
    CONSTRAINT_EFFECT_CHANNEL,
    ControlPartEndpoint,
    ControlPartEvidenceAddress,
    FORCE_EFFECT_CHANNEL,
    JOINT_STATE_EFFECT_CHANNEL,
    PLACE_IN_AFFORDANCE_CAPABILITY,
    PLACE_ON_AFFORDANCE_CAPABILITY,
    POSE_RELATION_EFFECT_CHANNEL,
    BoundRobotSkillProfile,
    EffectEvidenceProvider,
    EffectAssurance,
    Place,
    RobotSkillProfile,
    RegisteredSemanticCall,
    ResourceEndpoint,
    ResourceEndpointAdapter,
    SceneAffordanceRef,
    SceneArticulationRef,
    SceneEntityRef,
    SceneLinkRef,
    SceneManifest,
    SceneObjectRef,
    SceneRegistry,
    SemanticCallCatalog,
    SemanticIntegrationManifest,
    builtin_semantic_call_catalog,
)
from embodichain.lab.task_program.compiler.lowering import (
    _ObjectStateFlow,
    ContainerRelationTargetGrounder,
    HandOverPoseProvider,
    RegisteredSemanticLowerer,
    RelationTargetGrounder,
    SupportSurfaceRelationTargetGrounder,
)
from embodichain.lab.task_program.semantics.effects import (
    COMPOSITE_EFFECT_MONITOR_ID,
    COMPOSITE_EFFECT_MONITOR_REVISION,
    CompositeEffectMonitorFactory,
    EffectMonitorRegistry,
)
from embodichain.lab.task_program.runtime.parallel_executor import (
    ParallelCommandSafetyValidator,
)

from embodichain.lab.task_program.language.schema import (
    ConditionValidatorCfg,
    TaskProgramCfg,
    TaskProgramIntegrationCfg,
    PostPolicyCfg,
    RegisteredSemanticCallCfg,
    SemanticCallCfg,
    ValidatorCfg,
)
from embodichain.lab.task_program.compiler import (
    CompiledTaskProgram,
    TaskProgramCompiler,
)
from embodichain.lab.task_program.language.decoder import (
    ConfigPath,
    TaskProgramValidationError,
    SceneReferenceRole,
)
from embodichain.lab.gym.envs.task_program.bridge import RuntimeTransportActionEncoder
from .extensions import (
    ControlPartEvidenceProviderDeclaration,
    ControlPartEvidenceProviderFactory,
    EndpointAdapterDeclaration,
    ParallelCommandSafetyValidatorFactory,
    ParallelSafetyDeclaration,
    RegisteredSemanticLowererDeclaration,
    RegisteredSemanticLowererFactory,
    RegisteredSemanticLowererSceneValidator,
    RuntimeTransportDeclaration,
    StandardExtensionDeclarations,
    build_standard_extension_declarations,
    validate_immutable_extension_declaration,
)
from .simulation import SimulationRobotSkillProfileBinding, SimulationSceneBinding
from .simulation.policies import (
    SimulationSettleMonitorCfg,
    default_simulation_settle_presets,
)
from .simulation.stability import (
    SimulationStabilityConditionCfg,
    SimulationJointStabilityConditionCfg,
)

_CATALOG_FINGERPRINT_SCHEMA_VERSION = 4
_POST_POLICY_KINDS = frozenset({"wait_stable"})
_VALIDATOR_KINDS = frozenset(
    {
        "articulation_joint_position",
        "object_near_relative_target",
        "object_near_target",
        "object_lifted",
        "object_relative_position",
        "object_upright",
    }
)


class IntegrationFingerprintMismatch(RuntimeError):
    """Raised when a live integration no longer matches its registration."""


def _qualified_name(value: type[object] | object) -> str:
    """Return a stable fully-qualified type name."""
    value_type = value if isinstance(value, type) else type(value)
    module = value_type.__module__
    if module == "embodichain.lab.sim.affordance.interactions":
        # Published registration fingerprints use the original affordance type IDs.
        from embodichain.lab.sim.atomic_skills import affordance as legacy

        if getattr(legacy, value_type.__qualname__, None) is value_type:
            module = legacy.__name__
    return f"{module}.{value_type.__qualname__}"


def _canonical_value(value: object) -> object:
    """Convert provider-free declarations to deterministic JSON values."""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Fingerprint metadata cannot contain non-finite floats.")
        return value
    if isinstance(value, CompiledEvaluation):
        return {"evaluation_graph": value.identity}
    if isinstance(value, Enum):
        return {
            "type": _qualified_name(value),
            "value": _canonical_value(value.value),
        }
    if isinstance(value, type):
        return {"type": _qualified_name(value)}
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
        return {
            "tensor_dtype": str(tensor.dtype),
            "tensor_shape": list(tensor.shape),
            "tensor_value": tensor.tolist(),
        }
    if isinstance(value, Mapping):
        normalized: dict[str, object] = {}
        for key, nested in value.items():
            if type(key) is not str:
                raise TypeError("Fingerprint mapping keys must be exact strings.")
            normalized[key] = _canonical_value(nested)
        return {key: normalized[key] for key in sorted(normalized)}
    if isinstance(value, (tuple, list)):
        return [_canonical_value(nested) for nested in value]
    if isinstance(value, (set, frozenset)):
        normalized = [_canonical_value(nested) for nested in value]
        return sorted(
            normalized,
            key=lambda item: json.dumps(
                item,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ),
        )
    if is_dataclass(value):
        from embodichain.lab.sim.atomic_skills.policies import RecoveryPolicy

        metadata = {
            data_field.name: _canonical_value(getattr(value, data_field.name))
            for data_field in fields(value)
            if not (
                getattr(value, data_field.name) is None
                and (
                    data_field.metadata.get("omit_none_from_provenance")
                    or (
                        type(value) is RecoveryPolicy
                        and data_field.name == "planning_budget"
                    )
                )
            )
        }
        from embodichain.lab.sim.atomic_skills.policies import MotionPolicy

        from embodichain.lab.sim.atomic_skills.core import SkillDescriptor
        from embodichain.lab.sim.atomic_skills.primitives.hand_over import (
            HandOverOptions,
        )
        from embodichain.lab.sim.atomic_skills.primitives.place import PlaceOptions
        from embodichain.lab.sim.atomic_skills.primitives.pick_up import PickUpOptions
        from embodichain.lab.sim.atomic_skills.primitives.slide import SlideOptions

        if (
            type(value) is SkillDescriptor
            and not value.supports_segment_motion_recovery
        ):
            metadata.pop("supports_segment_motion_recovery")
        from embodichain.lab.sim.atomic_skills.tracking import TrackingPolicy

        if type(value) is TrackingPolicy and not value.boundary_reference_bridge:
            metadata.pop("boundary_reference_bridge")
        if type(value) is TrackingPolicy and not value.boundary_stop:
            for key in (
                "boundary_stop",
                "boundary_position_tolerance",
                "boundary_velocity_tolerance",
                "boundary_timeout",
            ):
                metadata.pop(key)
        if type(value) is MotionPolicy:
            if value.final_velocity_rejection == "hold":
                metadata.pop("final_velocity_rejection")
            # An inactive phase-path extension preserves existing registration seals.
            if not value.phase_paths:
                metadata.pop("phase_paths")
        # Inactive additions do not change an existing integration's identity.
        from embodichain.lab.sim.atomic_skills.primitives.move_joints import (
            MoveJointsOptions,
        )
        from embodichain.lab.sim.atomic_skills.primitives.move_end_effector import (
            MoveEndEffectorOptions,
        )

        if type(value) is SimulationSceneBinding and not value.cables:
            metadata.pop("cables")
        if type(value) is MoveJointsOptions:
            if not value.preserve_samples:
                metadata.pop("preserve_samples")
            if not value.preserve_velocity_samples:
                metadata.pop("preserve_velocity_samples")
        if (
            type(value) is MoveEndEffectorOptions
            and not value.preserve_cartesian_samples
        ):
            metadata.pop("preserve_cartesian_samples")
        if type(value) is RecoveryPolicy and value.retry_all_failed_plans is True:
            metadata.pop("retry_all_failed_plans")
        if isinstance(value, PickUpOptions) and value.initial_lift_height == 0.0:
            metadata.pop("initial_lift_height")
        if isinstance(value, PickUpOptions) and value.cartesian_lift is False:
            metadata.pop("cartesian_lift")
        if isinstance(value, PickUpOptions) and not value.prefer_least_joint_motion:
            metadata.pop("prefer_least_joint_motion")
        if (
            isinstance(value, PickUpOptions)
            and not value.prefer_least_joint_motion_within_pair
        ):
            metadata.pop("prefer_least_joint_motion_within_pair")
        if isinstance(value, PickUpOptions) and value.least_motion_candidates == 32:
            metadata.pop("least_motion_candidates")
        if isinstance(value, PickUpOptions) and not value.joint_motion_weights:
            metadata.pop("joint_motion_weights")
        if isinstance(value, HandOverOptions) and value.grasp_retract_distance == 0.0:
            metadata.pop("grasp_retract_distance")
        if isinstance(value, HandOverOptions):
            for name in (
                "pickup_prefer_least_joint_motion_within_pair",
                "receive_prefer_least_joint_motion",
                "receive_prefer_least_joint_motion_within_pair",
            ):
                if not metadata[name]:
                    metadata.pop(name)
        if isinstance(value, PlaceOptions) and value.cartesian_approach is False:
            metadata.pop("cartesian_approach")
        if isinstance(value, PlaceOptions) and value.release_settle_duration == 0.0:
            metadata.pop("release_settle_duration")
        if isinstance(value, PlaceOptions) and value.approach_lift_height is None:
            metadata.pop("approach_lift_height")
        if isinstance(value, SlideOptions) and value.push_approach_offset is None:
            metadata.pop("push_approach_offset")
        return {"type": _qualified_name(value), "fields": metadata}
    raise TypeError(
        "Registration fingerprint metadata contains unsupported value type "
        f"{_qualified_name(value)!r}. Values must be complete declarative data; "
        "live or opaque objects cannot be fingerprinted by type alone."
    )


def _provider_fingerprint_declaration(provider: object) -> object:
    """Return the complete canonical declaration for one validated provider."""
    if is_dataclass(provider):
        return provider
    return {"provider_type": _qualified_name(provider)}


def _canonical_json(value: object) -> str:
    """Encode one declaration using the versioned canonical JSON form."""
    return json.dumps(
        _canonical_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _digest(payload: object) -> str:
    """Return the SHA-256 digest for one canonical declaration payload."""
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _snapshot_settle_presets(
    values: Mapping[
        str,
        DynamicSettleMonitorCfg
        | SimulationStabilityConditionCfg
        | SimulationJointStabilityConditionCfg,
    ],
) -> Mapping[
    str,
    DynamicSettleMonitorCfg
    | SimulationStabilityConditionCfg
    | SimulationJointStabilityConditionCfg,
]:
    """Own one strict named settle-preset table."""
    if not isinstance(values, Mapping) or not values:
        raise ValueError("settle_presets must be a non-empty mapping.")
    normalized: dict[
        str,
        DynamicSettleMonitorCfg
        | SimulationStabilityConditionCfg
        | SimulationJointStabilityConditionCfg,
    ] = {}
    for preset_id, preset in values.items():
        if (
            type(preset_id) is not str
            or not preset_id
            or preset_id != preset_id.strip()
        ):
            raise ValueError(
                "Settle preset IDs must be non-empty strings without outer "
                "whitespace."
            )
        if not isinstance(preset, DynamicSettleMonitorCfg) and type(preset) not in (
            SimulationStabilityConditionCfg,
            SimulationJointStabilityConditionCfg,
        ):
            raise TypeError(
                "settle_presets require dynamic monitors or typed stability conditions."
            )
        normalized[preset_id] = preset.snapshot()
    return MappingProxyType(normalized)


def _exact_identifier(value: object, *, field_name: str) -> str:
    """Validate one exact catalog identifier."""
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(
            f"{field_name} must be a non-empty string without outer whitespace."
        )
    return value


def _relation_grounder_key(
    grounder: RelationTargetGrounder,
) -> tuple[str, type[Affordance], str]:
    """Return the compiler-compatible exact key for one relation grounder."""
    grounder_type = type(grounder)
    capability = _exact_identifier(
        getattr(grounder_type, "capability", None),
        field_name="RelationTargetGrounder.capability",
    )
    affordance_type = getattr(grounder_type, "affordance_type", None)
    if not isinstance(affordance_type, type) or not issubclass(
        affordance_type,
        Affordance,
    ):
        raise TypeError(
            "RelationTargetGrounder.affordance_type must be an Affordance subclass."
        )
    revision = _exact_identifier(
        getattr(grounder_type, "affordance_revision", None),
        field_name="RelationTargetGrounder.affordance_revision",
    )
    return capability, affordance_type, revision


def _relation_grounder_order_key(
    grounder: RelationTargetGrounder,
) -> tuple[str, str, str]:
    """Return one totally ordered rendering of a relation-grounder key."""
    capability, affordance_type, revision = _relation_grounder_key(grounder)
    return capability, _qualified_name(affordance_type), revision


def _snapshot_relation_grounders(
    values: tuple[RelationTargetGrounder, ...],
) -> tuple[RelationTargetGrounder, ...]:
    """Validate and own one immutable relation-grounder tuple."""
    if type(values) is not tuple:
        raise TypeError("relation_grounders must be an exact tuple.")
    seen: set[tuple[str, type[Affordance], str]] = set()
    for grounder in values:
        if not isinstance(grounder, RelationTargetGrounder):
            raise TypeError(
                "relation_grounders must contain RelationTargetGrounder instances."
            )
        validate_immutable_extension_declaration(
            grounder,
            field_name="relation_grounders",
        )
        key = _relation_grounder_key(grounder)
        if key in seen:
            raise ValueError(f"Duplicate relation grounder key {key!r}.")
        seen.add(key)
    return tuple(values)


def _builtin_relation_grounders(
    scene_binding: SimulationSceneBinding,
) -> tuple[RelationTargetGrounder, ...]:
    """Install standard grounders for declared production relation bindings."""
    values: list[RelationTargetGrounder] = []
    if scene_binding.support_surfaces:
        values.append(SupportSurfaceRelationTargetGrounder())
    if scene_binding.containers:
        values.append(ContainerRelationTargetGrounder())
    return tuple(values)


def _configured_relation_grounders(
    scene_binding: SimulationSceneBinding,
    values: tuple[RelationTargetGrounder, ...],
) -> tuple[RelationTargetGrounder, ...]:
    """Remove standard grounders already materialized on a registration.

    ``SimulationTaskProgramRegistration`` exposes the complete grounder tuple,
    including the scene-derived standard entries.  Immutable registration
    transforms commonly use :func:`dataclasses.replace`, which feeds that
    exposed tuple back through the constructor.  Treat one exact instance of a
    standard grounder as already installed so those transforms remain
    idempotent while duplicate custom declarations still fail below.
    """
    builtins = _builtin_relation_grounders(scene_binding)
    builtin_by_key = {
        _relation_grounder_key(grounder): grounder for grounder in builtins
    }
    consumed: set[tuple[str, type[Affordance], str]] = set()
    configured: list[RelationTargetGrounder] = []
    for grounder in values:
        key = _relation_grounder_key(grounder)
        builtin = builtin_by_key.get(key)
        if builtin is not None and type(grounder) is type(builtin):
            if key not in consumed:
                consumed.add(key)
                continue
        configured.append(grounder)
    return tuple(configured)


def _snapshot_relation_grounder_keys(
    values: frozenset[tuple[str, type[Affordance], str]],
) -> frozenset[tuple[str, type[Affordance], str]]:
    """Validate immutable provider-free relation-grounder lookup keys."""
    if type(values) is not frozenset:
        raise TypeError("relation_grounder_keys must be an exact frozenset.")
    normalized: set[tuple[str, type[Affordance], str]] = set()
    for key in values:
        if type(key) is not tuple or len(key) != 3:
            raise TypeError("relation_grounder_keys must contain exact 3-tuple values.")
        capability, affordance_type, revision = key
        _exact_identifier(capability, field_name="relation grounder capability")
        if not isinstance(affordance_type, type) or not issubclass(
            affordance_type,
            Affordance,
        ):
            raise TypeError(
                "relation grounder affordance types must be Affordance subclasses."
            )
        _exact_identifier(revision, field_name="relation grounder revision")
        normalized.add((capability, affordance_type, revision))
    return frozenset(normalized)


def _handover_pose_provider_id(provider: HandOverPoseProvider) -> str:
    """Return the compiler-compatible class ID for one hand-over provider."""
    return _exact_identifier(
        getattr(type(provider), "provider_id", None),
        field_name="HandOverPoseProvider.provider_id",
    )


def _snapshot_handover_pose_providers(
    values: tuple[HandOverPoseProvider, ...],
) -> tuple[HandOverPoseProvider, ...]:
    """Validate and own one immutable hand-over-provider tuple."""
    if type(values) is not tuple:
        raise TypeError("handover_pose_providers must be an exact tuple.")
    seen: set[str] = set()
    for provider in values:
        if not isinstance(provider, HandOverPoseProvider):
            raise TypeError(
                "handover_pose_providers must contain HandOverPoseProvider instances."
            )
        validate_immutable_extension_declaration(
            provider,
            field_name="handover_pose_providers",
        )
        provider_id = _handover_pose_provider_id(provider)
        if provider_id in seen:
            raise ValueError(f"Duplicate handover pose provider {provider_id!r}.")
        seen.add(provider_id)
    return tuple(values)


def _validate_standard_call_catalog(
    call_catalog: SemanticCallCatalog,
    lowerer_declarations: Mapping[str, RegisteredSemanticLowererDeclaration],
) -> None:
    """Require exact built-ins and factory coverage for every registered call."""
    builtins = builtin_semantic_call_catalog(include_transport=True).descriptors
    registered_call_ids: set[str] = set()
    for descriptor in call_catalog.descriptors.values():
        if descriptor.spec_type is RegisteredSemanticCall:
            registered_call_ids.add(descriptor.call_id)
            continue
        expected = builtins.get(descriptor.call_id)
        if expected != descriptor:
            raise ValueError(
                f"Semantic call {descriptor.call_id!r} does not match its exact "
                "curated descriptor."
            )
    declared_call_ids = set(lowerer_declarations)
    if registered_call_ids != declared_call_ids:
        raise ValueError(
            "Registered semantic call descriptors and lowerer factories must "
            "cover exactly the same call IDs; "
            f"missing={sorted(registered_call_ids - declared_call_ids)}, "
            f"unused={sorted(declared_call_ids - registered_call_ids)}."
        )


def _validate_standard_effect_monitors(profile: RobotSkillProfile) -> None:
    """Require every preset to use the exact built-in effect-monitor factory."""
    registry = EffectMonitorRegistry((CompositeEffectMonitorFactory(),))
    builtin_key = (
        COMPOSITE_EFFECT_MONITOR_ID,
        COMPOSITE_EFFECT_MONITOR_REVISION,
    )
    for preset_id, preset in profile.presets.items():
        for semantic_id, monitor_ref in preset.effect_monitors.items():
            key = monitor_ref.monitor_id, monitor_ref.revision
            if key != builtin_key:
                raise ValueError(
                    f"Preset {preset_id!r} semantic call {semantic_id!r} selects "
                    f"non-built-in effect monitor {key!r}; the standard "
                    "simulation registration supports only {builtin_key!r}."
                )
            try:
                registry.validate_ref(monitor_ref)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Preset {preset_id!r} semantic call {semantic_id!r} has an "
                    "invalid built-in effect-monitor declaration."
                ) from exc


def _validate_standard_tracking_metrics(profile: RobotSkillProfile) -> None:
    """Resolve every reachable metric through the exact built-in evaluator table."""
    evaluators = TrackingRuntime.with_builtins().evaluators
    for preset_id, preset in profile.presets.items():
        policy = preset.tracking_policy
        metric_groups = []
        if policy.in_flight is not None:
            metric_groups.append(("in_flight", policy.in_flight.metrics))
        if isinstance(policy.terminal, FeedbackTerminalAcceptance):
            metric_groups.append(("terminal", policy.terminal.metrics))
        for phase, metrics in metric_groups:
            for metric in metrics:
                try:
                    evaluators.resolve(metric)
                except (KeyError, TypeError, ValueError) as exc:
                    key = metric.metric_id, metric.revision, _qualified_name(metric)
                    raise ValueError(
                        f"Preset {preset_id!r} {phase} tracking metric {key!r} "
                        "has no exact built-in evaluator in the standard "
                        "simulation registration."
                    ) from exc


def _planning_contracts(factories):
    from embodichain.lab.task_program.language.semantic_contracts import (
        SemanticCallContract,
    )

    result = {}
    for factory in factories:
        declared = getattr(factory, "argument_contract", None)
        if declared is not None:
            if type(declared) is not SemanticCallContract:
                raise TypeError(
                    "argument_contract must be exactly SemanticCallContract"
                )
            result[factory.call_id] = declared
        elif hasattr(factory, "role_ids"):
            result[factory.call_id] = SemanticCallContract(
                {role: "entity" for role in factory.role_ids},
                {},
                preconditions=(
                    ("object_held_by_primary",)
                    if getattr(factory, "initial_held_role", None) is not None
                    else (
                        ("primary_free",)
                        if hasattr(factory, "initial_held_role")
                        else ("asset_defined_entry_state",)
                    )
                ),
                effects=(
                    ("attach:" + factory.terminal_held_role,)
                    if factory.terminal_held_role
                    else (("release",) if factory.release_on_exit else ())
                ),
            )
        elif factory.call_id == "simulation.move_held_object":
            from embodichain.lab.task_program.language.semantic_contracts import (
                semantic_planning_catalog,
            )

            declaration = semantic_planning_catalog()["calls"][factory.call_id]
            result[factory.call_id] = SemanticCallContract(
                declaration["required"],
                declaration["optional"] if hasattr(factory, "routes") else {},
                preconditions=("object_held_by_primary",),
                effects=("retain_attachment",) if hasattr(factory, "routes") else (),
            )
    return MappingProxyType(result)


@dataclass(frozen=True, slots=True)
class TaskProgramIntegrationCatalog:
    """Provider-free integration directory owned by one task registration."""

    supports_link_references: ClassVar[bool] = True
    """Validate relative-position references as objects or articulation links."""

    scene_registry_id: str
    robot_profile_id: str
    scene: SceneManifest
    robot_profile: RobotSkillProfile
    call_catalog: SemanticCallCatalog
    relation_grounder_keys: frozenset[tuple[str, type[Affordance], str]]
    settle_preset_ids: frozenset[str]
    endpoint_adapter_declarations: Mapping[
        type[ResourceEndpoint], EndpointAdapterDeclaration
    ]
    runtime_transport_declarations: tuple[RuntimeTransportDeclaration, ...]
    parallel_safety_declaration: ParallelSafetyDeclaration | None
    control_part_evidence_declaration: ControlPartEvidenceProviderDeclaration | None
    registered_semantic_lowerer_declarations: Mapping[
        str, RegisteredSemanticLowererDeclaration
    ]
    fingerprint: str
    _required_skills: Mapping[str, SkillDescriptor] = field(
        repr=False,
        compare=False,
    )
    pose_delta_settle_preset_ids: frozenset[str] = field(
        default_factory=frozenset, kw_only=True
    )
    """Presets explicitly selecting consecutive rigid-pose measurements."""
    rigid_settle_entity_ids: frozenset[str] = field(
        default_factory=frozenset, kw_only=True
    )
    """Native rigid-object identities and affordances resolving to those objects."""
    call_contracts: Mapping[str, Any] = field(default_factory=dict, kw_only=True)
    call_declaration_factories: Mapping[str, Any] = field(
        default_factory=dict, kw_only=True
    )
    demo_skill_calls: Mapping[str, str] = field(default_factory=dict, kw_only=True)
    condition_settle_entities: Mapping[str, str] = field(
        default_factory=dict, kw_only=True
    )
    """Immutable preset-to-entity binding for declared geometric conditions."""

    evaluation_conditions: Mapping[str, CompiledEvaluation] = field(
        default_factory=dict, kw_only=True
    )
    """Named deployment rules bound to raw observation fields."""

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "evaluation_conditions",
            _snapshot_evaluation_conditions(self.evaluation_conditions),
        )
        for name in (
            "call_contracts",
            "call_declaration_factories",
            "demo_skill_calls",
        ):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        for field_name in ("scene_registry_id", "robot_profile_id"):
            value = getattr(self, field_name)
            if type(value) is not str or not value or value != value.strip():
                raise ValueError(f"{field_name} must be an exact identifier.")
        if type(self.scene) is not SceneManifest:
            raise TypeError("scene must be exactly SceneManifest.")
        if type(self.robot_profile) is not RobotSkillProfile:
            raise TypeError("robot_profile must be exactly RobotSkillProfile.")
        if type(self.call_catalog) is not SemanticCallCatalog:
            raise TypeError("call_catalog must be exactly SemanticCallCatalog.")
        object.__setattr__(
            self,
            "relation_grounder_keys",
            _snapshot_relation_grounder_keys(self.relation_grounder_keys),
        )
        extensions = StandardExtensionDeclarations(
            endpoint_adapters=self.endpoint_adapter_declarations,
            runtime_transports=self.runtime_transport_declarations,
            parallel_safety=self.parallel_safety_declaration,
            control_part_evidence=self.control_part_evidence_declaration,
            registered_semantic_lowerers=(
                self.registered_semantic_lowerer_declarations
            ),
        )
        profile_endpoint_types = frozenset(
            type(endpoint)
            for resource in self.robot_profile.resources.values()
            for endpoint in resource.endpoints.values()
        )
        if profile_endpoint_types != frozenset(extensions.endpoint_adapters):
            raise ValueError(
                "endpoint_adapter_declarations must cover every exact robot "
                "profile endpoint type and no others."
            )
        object.__setattr__(
            self,
            "endpoint_adapter_declarations",
            extensions.endpoint_adapters,
        )
        object.__setattr__(
            self,
            "runtime_transport_declarations",
            extensions.runtime_transports,
        )
        object.__setattr__(
            self,
            "parallel_safety_declaration",
            extensions.parallel_safety,
        )
        object.__setattr__(
            self,
            "control_part_evidence_declaration",
            extensions.control_part_evidence,
        )
        object.__setattr__(
            self,
            "registered_semantic_lowerer_declarations",
            extensions.registered_semantic_lowerers,
        )
        if self.robot_profile.profile_id != self.robot_profile_id:
            raise ValueError("robot_profile_id must match robot_profile.profile_id.")
        preset_ids = frozenset(self.settle_preset_ids)
        if not preset_ids:
            raise ValueError("settle_preset_ids must not be empty.")
        object.__setattr__(self, "settle_preset_ids", preset_ids)
        for name in ("pose_delta_settle_preset_ids", "rigid_settle_entity_ids"):
            values = frozenset(getattr(self, name))
            for value in values:
                _exact_identifier(value, field_name=name)
            object.__setattr__(self, name, values)
        if not self.pose_delta_settle_preset_ids <= preset_ids:
            raise ValueError(
                "Pose-delta presets must belong to the settle-preset table."
            )
        conditions = dict(self.condition_settle_entities)
        if not set(conditions) <= preset_ids:
            raise ValueError(
                "Condition presets must belong to the settle-preset table."
            )
        for key, value in conditions.items():
            _exact_identifier(key, field_name="condition preset")
            _exact_identifier(value, field_name="condition entity")
        object.__setattr__(
            self, "condition_settle_entities", MappingProxyType(conditions)
        )

        if (
            type(self.fingerprint) is not str
            or len(self.fingerprint) != 64
            or any(
                character not in "0123456789abcdef" for character in self.fingerprint
            )
        ):
            raise ValueError("fingerprint must be a lowercase SHA-256 digest.")
        object.__setattr__(
            self,
            "_required_skills",
            MappingProxyType(dict(self._required_skills)),
        )

    def validate_integration(
        self,
        integration: TaskProgramIntegrationCfg,
        *,
        path: ConfigPath,
    ) -> None:
        """Validate exact scene, profile, and runtime-preset selection."""
        del path
        if integration.scene_registry != self.scene_registry_id:
            raise ValueError(
                f"Expected scene_registry {self.scene_registry_id!r}, got "
                f"{integration.scene_registry!r}."
            )
        if integration.robot_profile != self.robot_profile_id:
            raise ValueError(
                f"Expected robot_profile {self.robot_profile_id!r}, got "
                f"{integration.robot_profile!r}."
            )
        if integration.runtime_preset not in self.robot_profile.presets:
            raise KeyError(
                f"Unknown runtime preset {integration.runtime_preset!r}; available "
                f"presets are {sorted(self.robot_profile.presets)}."
            )

    def validate_semantic_call(
        self,
        call: SemanticCallCfg,
        *,
        path: ConfigPath,
    ) -> None:
        """Validate that the semantic call is present in the integration catalog."""
        call_id = call.call_id if type(call) is RegisteredSemanticCallCfg else call.kind
        self.call_catalog.discover(call_id)
        if type(call) is RegisteredSemanticCallCfg and call_id in self.call_contracts:
            from embodichain.lab.task_program.language.semantic_contracts import (
                validate_semantic_call_payload,
            )

            validate_semantic_call_payload(
                {
                    "kind": "registered",
                    "call_id": call_id,
                    "arguments": dict(call.arguments),
                    "resources": dict(call.resources),
                },
                contracts=self.call_contracts,
            )
            contract = self.call_contracts[call_id]
            for name, rule in {
                **dict(contract.required),
                **dict(contract.optional),
            }.items():
                if name in call.arguments and rule in {"entity", "part", "affordance"}:
                    self.scene.resolve(
                        call.arguments[name],
                        expected_type=(
                            SceneAffordanceRef
                            if rule == "affordance"
                            else SceneEntityRef
                        ),
                        path=(*path, "arguments", name),
                    )
            factory = self.call_declaration_factories.get(call_id)
            if factory is not None and hasattr(factory, "routes"):
                self._transport_object_id(factory.routes, call.arguments)
            elif factory is not None and hasattr(factory, "target_id"):
                if call.arguments != {"target": factory.target_id}:
                    raise ValueError(
                        "MoveHeldObject must select its configured target."
                    )
            elif factory is not None and hasattr(factory, "role_ids"):
                for role, identifier in call.arguments.items():
                    self.scene.resolve(
                        identifier,
                        expected_type=SceneObjectRef,
                        path=(*path, "arguments", role),
                    )

    @staticmethod
    def _transport_object_id(
        routes: tuple[HeldObjectTransportRoute, ...], arguments: Mapping[str, object]
    ) -> str:
        """Resolve the carried object from the same route used for validation."""
        route = next(
            (r for r in routes if r.target_id == arguments.get("target")), None
        )
        if route is None or arguments.get("object", route.object_id) != route.object_id:
            raise ValueError(
                "MoveHeldObject call does not match a configured object-target route."
            )
        if "reference" in arguments and arguments["reference"] != getattr(
            route.pose, "entity_id", None
        ):
            raise ValueError(
                "MoveHeldObject reference does not match the configured target."
            )
        return route.object_id

    def semantic_planning_catalog(
        self, *, preset_id: str | None = None
    ) -> dict[str, Any]:
        """Return provider-free contracts for a selected execution policy.

        Args:
            preset_id: Optional policy selection. Omission uses per-skill/profile
                defaults, or the sole declared policy when unambiguous.

        Returns:
            Owned argument rules, availability, effects and extension metadata.
        """
        from embodichain.lab.task_program.language.semantic_contracts import (
            semantic_planning_catalog,
            SemanticCallContract,
        )

        defaults = semantic_planning_catalog()["calls"]
        contracts = dict(self.call_contracts)
        for cid in self.call_catalog.descriptors:
            if cid not in contracts and cid in defaults:
                spec = defaults[cid]
                contracts[cid] = SemanticCallContract(
                    spec["required"],
                    spec["optional"],
                    tuple(spec["resource_slots"]),
                    preconditions=tuple(spec.get("preconditions", ())),
                    effects=(spec["effect"],) if "effect" in spec else (),
                )
        result = semantic_planning_catalog(contracts)
        for cid, descriptor in self.call_catalog.descriptors.items():
            if cid in result["calls"]:
                result["calls"][cid].setdefault("skill", descriptor.skill_id)
                result["calls"][cid].setdefault(
                    "runtime_bindings", ["resource_profile"]
                )
                selected = (
                    preset_id
                    or self.robot_profile.skill_presets.get(descriptor.skill_id)
                    or self.robot_profile.default_preset
                    or (
                        next(iter(self.robot_profile.presets))
                        if len(self.robot_profile.presets) == 1
                        else None
                    )
                )
                enabled = (
                    selected is not None
                    and cid
                    in self.robot_profile.presets[selected].skill_option_templates
                )
                result["calls"][cid]["available"] = enabled
                if cid == "hand_over" and enabled:
                    options = self.robot_profile.presets[
                        selected
                    ].skill_option_template(cid)
                    release = options.release_at_target
                    result["calls"][cid]["required_policy"] = {
                        "release_at_target": release
                    }
                    result["calls"][cid]["planning_restrictions"] = {
                        "explicit_resources": []
                    }
                    if release:
                        result["calls"][cid]["effect"] = "release"
                        result["calls"][cid]["effects"] = ["release"]
                        result["calls"][cid]["preconditions"] = [
                            "object_unheld",
                            "source_free",
                            "destination_free",
                        ]
                factory = self.call_declaration_factories.get(cid)
                if factory is not None:
                    result["calls"][cid]["revision"] = factory.revision
                retained_transport = cid == "move_held_object" or (
                    cid == "simulation.move_held_object" and hasattr(factory, "routes")
                )
                demo_effect = (
                    factory is not None
                    and hasattr(factory, "role_ids")
                    and (
                        factory.terminal_held_role is not None
                        or factory.release_on_exit
                    )
                )
                if retained_transport or demo_effect:
                    result["calls"][cid]["required_effect_assurance"] = "verified"
                    result["calls"][cid]["available"] = bool(
                        enabled
                        and self.robot_profile.presets[selected].effect_assurance
                        is EffectAssurance.VERIFIED
                        and cid in self.robot_profile.presets[selected].effect_monitors
                    )
                if factory is not None and hasattr(factory, "role_ids"):
                    result["calls"][cid]["runtime_bindings"] = [
                        "resource_profile",
                        "demo_skill_asset",
                        "occurrence_source",
                        "measured_execution",
                    ]
                    result["calls"][cid][
                        "terminal_held_role"
                    ] = factory.terminal_held_role
                    result["calls"][cid]["release_on_exit"] = factory.release_on_exit
                    if hasattr(factory, "initial_held_role"):
                        result["calls"][cid][
                            "initial_held_role"
                        ] = factory.initial_held_role
        result["opaque_calls"] = {
            cid: {
                "skill": descriptor.skill_id,
                "resource_slots": list(descriptor.binding_contract.slot_ids),
                "argument_contract_available": False,
            }
            for cid, descriptor in self.call_catalog.descriptors.items()
            if cid not in result["calls"]
        }
        return result

    def validate_call_payload(
        self, payload: dict[str, Any], *, preset_id: str | None = None
    ) -> dict[str, Any]:
        """Validate canonical argument shapes against this deployment's catalog.

        Resource defaults remain profile-owned; program preflight resolves actual
        scene references, targets and effective resource compatibility.
        """
        from embodichain.lab.task_program.language.semantic_contracts import (
            SemanticCallContract,
            validate_semantic_call_payload,
        )

        metadata = self.semantic_planning_catalog(preset_id=preset_id)["calls"]
        cid = (
            payload.get("call_id")
            if payload.get("kind") == "registered"
            else payload.get("kind")
        )
        if cid in metadata and not metadata[cid].get("available", False):
            raise ValueError(
                f"Semantic call {cid!r} is not enabled by the selected profile."
            )
        contracts = {
            cid: SemanticCallContract(
                value["required"], value["optional"], tuple(value["resource_slots"])
            )
            for cid, value in metadata.items()
        }
        return validate_semantic_call_payload(payload, contracts=contracts)

    def _validate_place_relation_grounder(
        self,
        call: Place,
        *,
        affordance: SceneAffordanceRef,
        path: ConfigPath,
    ) -> None:
        """Require the exact linked relation-affordance grounder pre-sim."""
        if call.on is not None:
            capability = PLACE_ON_AFFORDANCE_CAPABILITY
            relation_field = "on"
        elif call.inside is not None:
            capability = PLACE_IN_AFFORDANCE_CAPABILITY
            relation_field = "inside"
        else:
            return
        entry = self.scene.lookup(
            affordance,
            expected_type=SceneAffordanceRef,
            path=(*path, relation_field),
        )
        payload_type = entry.affordance_payload_type
        revision = entry.affordance_revision
        if payload_type is None or revision is None:
            raise TaskProgramValidationError(
                "incomplete_relation_affordance_declaration",
                (*path, relation_field),
                f"Relation affordance {affordance.entity_id!r} must declare an "
                "exact payload type and revision.",
            )
        key = (capability, payload_type, revision)
        if key not in self.relation_grounder_keys:
            rendered_key = (
                capability,
                _qualified_name(payload_type),
                revision,
            )
            raise TaskProgramValidationError(
                "relation_grounder_not_registered",
                (*path, relation_field),
                f"No task-registration relation grounder matches linked "
                f"affordance {affordance.entity_id!r} with key {rendered_key!r}.",
            )

    def validate_scene_reference(
        self,
        reference: str,
        *,
        role: SceneReferenceRole,
        path: ConfigPath,
    ) -> None:
        """Validate one typed scene reference against its declared role."""
        expected: dict[str, tuple[type[SceneEntityRef], ...]] = {
            "entity": (SceneEntityRef,),
            "object": (SceneObjectRef,),
            "articulation": (SceneArticulationRef,),
            "affordance": (SceneAffordanceRef,),
            "object_or_affordance": (SceneObjectRef, SceneAffordanceRef),
            "object_or_link": (SceneObjectRef, SceneLinkRef),
        }
        expected_types = expected.get(role)
        if expected_types is None:
            raise ValueError(f"Unsupported scene reference role {role!r}.")
        resolved = self.scene.resolve(reference, path=path)
        if not isinstance(resolved, expected_types):
            raise TypeError(
                f"Scene reference {reference!r} is {type(resolved).__name__}, "
                f"not one of {tuple(value.__name__ for value in expected_types)}."
            )

    def validate_post_policy(
        self,
        policy: PostPolicyCfg,
        *,
        path: ConfigPath,
    ) -> None:
        """Validate one registered post-policy kind and named preset."""
        if policy.kind == "hold":
            self.scene.resolve(
                policy.object, expected_type=SceneObjectRef, path=(*path, "object")
            )
            return
        if policy.kind not in _POST_POLICY_KINDS:
            raise KeyError(
                f"Unknown post-policy kind {policy.kind!r}; available kinds are "
                f"{sorted(_POST_POLICY_KINDS)}."
            )
        if policy.preset not in self.settle_preset_ids:
            raise KeyError(
                f"Unknown settle preset {policy.preset!r}; available presets are "
                f"{sorted(self.settle_preset_ids)}."
            )
        if policy.preset in self.pose_delta_settle_preset_ids:
            entity = self.scene.resolve(policy.entity, path=(*path, "entity"))
            if entity.entity_id not in self.rigid_settle_entity_ids:
                raise TaskProgramValidationError(
                    "unsupported_pose_delta_settle_target",
                    path,
                    "Pose-delta settling requires an explicitly bound native rigid object.",
                )
        if policy.preset in self.condition_settle_entities:
            entity = self.scene.resolve(policy.entity, path=(*path, "entity"))
            if entity.entity_id != self.condition_settle_entities[policy.preset]:
                raise TaskProgramValidationError(
                    "stability_condition_target_mismatch",
                    path,
                    "The wait-stable entity differs from its declared condition.",
                )

    def validate_validator(
        self,
        validator: ValidatorCfg,
        *,
        path: ConfigPath,
    ) -> None:
        """Validate one registered segment-validator kind."""
        if type(validator) is ConditionValidatorCfg:
            if validator.ref not in self.evaluation_conditions:
                raise TaskProgramValidationError(
                    "unknown_evaluation_condition",
                    (*path, "ref"),
                    f"Unknown deployment evaluation condition {validator.ref!r}.",
                )
            return
        if validator.kind not in _VALIDATOR_KINDS:
            raise KeyError(
                f"Unknown validator kind {validator.kind!r}; available kinds are "
                f"{sorted(_VALIDATOR_KINDS)}."
            )

    def preflight(
        self, program: TaskProgramCfg, *, strict_contracts: bool = False
    ) -> CompiledTaskProgram:
        """Compile and statically link with errors located in authored input."""
        from dataclasses import replace
        from embodichain.lab.task_program.language.decoder import TaskProgramConfigError
        from embodichain.lab.task_program.semantics.integration import (
            SemanticValidationError,
        )

        normalized = getattr(program, "__authoring_source_map__", None)
        try:
            return self._preflight(program, strict_contracts=strict_contracts)
        except TaskProgramConfigError as error:
            if normalized is None or getattr(error, "_authored", False):
                raise
            raise type(error)(
                error.code, normalized.original_path(error.path), error.message
            ) from error
        except SemanticValidationError as error:
            if normalized is None:
                raise
            diagnostic = error.diagnostic
            raise SemanticValidationError(
                replace(diagnostic, path=normalized.original_path(diagnostic.path))
            ) from error

    def _check_registered_state(
        self,
        flow: _ObjectStateFlow,
        call: RegisteredSemanticCall,
        resources: Mapping[str, str],
        path: ConfigPath,
        index: int,
    ) -> bool:
        """Check declared inputs and report whether known holds survive this call."""
        contract = self.call_contracts.get(call.call_id)
        if contract is not None:
            primary = resources.get("primary")
            if "primary_free" in contract.preconditions:
                flow.require_free(primary, "primary", path)
            if "object_held_by_primary" in contract.preconditions:
                factory = self.call_declaration_factories.get(call.call_id)
                role = getattr(factory, "initial_held_role", None)
                object_id = None
                if role is not None:
                    object_id = self.scene.resolve(
                        call.arguments[role],
                        expected_type=SceneObjectRef,
                        path=(*path, "arguments", role),
                    ).entity_id
                elif hasattr(factory, "routes"):
                    object_id = self._transport_object_id(
                        factory.routes, call.arguments
                    )
                holder = flow.require_held(
                    object_id,
                    primary,
                    "primary",
                    path,
                    object_path=(*path, "arguments", role or "target"),
                )
                if contract.effects == ("retain_attachment",):
                    if object_id is not None:
                        flow.record_hold(object_id, holder, index)
                    return True
        declaration = self.registered_semantic_lowerer_declarations[call.call_id]
        return (
            getattr(declaration.factory_type, "preserves_symbolic_state", False) is True
        )

    def _preflight(
        self, program: TaskProgramCfg, *, strict_contracts: bool = False
    ) -> CompiledTaskProgram:
        """Compile and statically link every expanded semantic call."""
        self.validate_integration(program.integration, path=("integration",))
        compiled = TaskProgramCompiler(
            self.scene, evaluation_conditions=self.evaluation_conditions
        ).compile(program, strict_contracts=strict_contracts)
        manifest = SemanticIntegrationManifest(
            scene=self.scene,
            robot_profile=self.robot_profile,
            call_catalog=self.call_catalog,
            runtime_preset=program.integration.runtime_preset,
        )
        flow = _ObjectStateFlow()
        for segment in compiled.iter_segments():
            for policy in segment.post_policies:
                if (
                    policy.cfg.kind == "hold"
                    and self.robot_profile.presets[
                        program.integration.runtime_preset
                    ].effect_assurance
                    is not EffectAssurance.VERIFIED
                ):
                    raise TaskProgramValidationError(
                        "hold_requires_verified_effect",
                        policy.source_path,
                        "Hold requires verified effect assurance.",
                    )
                if (
                    policy.cfg.kind == "hold"
                    or policy.cfg.preset in self.pose_delta_settle_preset_ids
                    or policy.cfg.preset in self.condition_settle_entities
                ):
                    self.validate_post_policy(policy.cfg, path=policy.source_path)
            from embodichain.lab.task_program.compiler.program import (
                CompiledObjectNearTargetValidator,
            )
            from embodichain.lab.task_program.semantics.calls import (
                SemanticRelativePose,
            )

            for validator in segment.validators:
                if (
                    type(validator) is CompiledObjectNearTargetValidator
                    and type(validator.target_pose) is SemanticRelativePose
                ):
                    if segment.parallel_block is not None or not any(
                        getattr(item.call, "object", None) == validator.object
                        and any(
                            selection == validator.target_selection
                            for selection in item.target_selections
                        )
                        for item in segment.calls
                    ):
                        raise TaskProgramValidationError(
                            "unbound_relative_acceptance_target",
                            validator.source_path,
                            "Scene-relative acceptance requires a matching sequential call target in this segment.",
                        )
            if (
                segment.parallel_block is not None
                and self.parallel_safety_declaration is None
            ):
                raise TaskProgramValidationError(
                    "parallel_safety_factory_not_registered",
                    segment.parallel_block.source_path,
                    "Parallel execution requires a task-registration-owned "
                    "physical safety-validator factory.",
                )
            # Parallel calls are flattened in branch order. Do not carry a
            # sequential hold into a branch, across siblings or past the join.
            parallel = segment.parallel_block
            branch_starts = (
                {branch.calls[0].call_index for branch in parallel.branches}
                if parallel is not None
                else set()
            )
            linked_calls = []
            for call in segment.calls:
                linked, resources = manifest._link_call_with_resources(
                    call.call, path=call.source_path
                )
                if call.call.semantic_id == "move_held_object":
                    preset = self.robot_profile.presets[linked.preset_id]
                    if (
                        preset.effect_assurance is not EffectAssurance.VERIFIED
                        or "move_held_object" not in preset.effect_monitors
                    ):
                        raise TaskProgramValidationError(
                            "transport_requires_verified_effect",
                            call.source_path,
                            "Typed transport requires verified assurance and an effect monitor.",
                        )
                if call.call_index in branch_starts:
                    flow = _ObjectStateFlow()
                preserves_state = False
                if type(linked.call) is RegisteredSemanticCall:
                    preserves_state = self._check_registered_state(
                        flow, linked.call, resources, call.source_path, call.call_index
                    )
                flow.advance(
                    linked.call,
                    index=call.call_index,
                    resources=resources,
                    preset=self.robot_profile.presets[linked.preset_id],
                    path=call.source_path,
                    preserves_state=preserves_state,
                )
                linked_calls.append(linked)
                if type(linked.call) is Place and linked.call.at is None:
                    destination = linked.affordances.get("destination")
                    if destination is None:
                        raise AssertionError(
                            "Linked relation Place call lacks a destination "
                            "affordance."
                        )
                    self._validate_place_relation_grounder(
                        linked.call,
                        affordance=destination,
                        path=call.source_path,
                    )
            if parallel is not None:
                flow = _ObjectStateFlow()
            if segment.contract is not None:
                for index, evidence in enumerate(segment.contract.outcomes):
                    if evidence.assurance != "verified":
                        continue
                    linked = linked_calls[evidence.ref]
                    preset = self.robot_profile.presets[linked.preset_id]
                    if (
                        preset.effect_assurance.value != "verified"
                        or linked.call.semantic_id not in preset.effect_monitors
                    ):
                        raise TaskProgramValidationError(
                            "incompatible_segment_assurance",
                            (
                                *segment.source_path,
                                "contract",
                                "outcomes",
                                index,
                                "assurance",
                            ),
                            "Verified evidence requires a configured verifying call effect monitor.",
                        )
        return compiled

    def validate_engine(self, engine: AtomicSkillEngine) -> None:
        """Require the live engine to expose every statically selected skill."""
        if not isinstance(engine, AtomicSkillEngine):
            raise TypeError("engine must be an AtomicSkillEngine.")
        for skill_id, expected in self._required_skills.items():
            actual = engine.skill_catalog.get(skill_id)
            if actual != expected:
                raise IntegrationFingerprintMismatch(
                    f"Live skill {skill_id!r} differs from the registered "
                    "semantic target descriptor."
                )

    def validate_bound_endpoint_extensions(
        self,
        bound_profile: BoundRobotSkillProfile,
    ) -> None:
        """Match every live resolved endpoint to its fingerprinted declaration."""
        if type(bound_profile) is not BoundRobotSkillProfile:
            raise TypeError("bound_profile must be exactly BoundRobotSkillProfile.")
        bound_profile.assert_current()
        if bound_profile.profile_id != self.robot_profile_id:
            raise IntegrationFingerprintMismatch(
                "The bound robot profile ID differs from the registered profile."
            )

        transport_owner_by_target_type = {
            target_type: transport
            for transport in self.runtime_transport_declarations
            for target_type in transport.target_types
        }
        expected_resource_ids = frozenset(self.robot_profile.resources)
        live_resource_ids = frozenset(bound_profile.resources)
        if live_resource_ids != expected_resource_ids:
            raise IntegrationFingerprintMismatch(
                "Bound robot resource IDs differ from the registered profile; "
                f"expected {sorted(expected_resource_ids)}, "
                f"got {sorted(live_resource_ids)}."
            )
        for resource_id, resource in bound_profile.resources.items():
            expected_resource = self.robot_profile.resources[resource_id]
            if resource.resource_id != expected_resource.resource_id:
                raise IntegrationFingerprintMismatch(
                    f"Bound resource {resource_id!r} declaration ID differs from "
                    "the registered profile."
                )
            if resource.members != expected_resource.members:
                raise IntegrationFingerprintMismatch(
                    f"Bound resource {resource_id!r} members differ from the "
                    "registered profile."
                )
            expected_endpoint_ids = frozenset(expected_resource.endpoints)
            live_endpoint_ids = frozenset(resource.endpoints)
            if live_endpoint_ids != expected_endpoint_ids:
                raise IntegrationFingerprintMismatch(
                    f"Bound resource {resource_id!r} endpoint IDs differ from the "
                    f"registered profile; expected {sorted(expected_endpoint_ids)}, "
                    f"got {sorted(live_endpoint_ids)}."
                )
            for endpoint_id, endpoint in resource.endpoints.items():
                location = f"{resource_id}.{endpoint_id}"
                expected_endpoint = expected_resource.endpoints[endpoint_id]
                if type(endpoint.endpoint) is not type(expected_endpoint) or (
                    _canonical_json(endpoint.endpoint)
                    != _canonical_json(expected_endpoint)
                ):
                    raise IntegrationFingerprintMismatch(
                        f"Bound endpoint {location!r} declaration differs from the "
                        "registered robot profile."
                    )
                endpoint_type = type(endpoint.endpoint)
                declaration = self.endpoint_adapter_declarations.get(endpoint_type)
                if declaration is None:
                    raise IntegrationFingerprintMismatch(
                        f"Bound endpoint {location!r} has undeclared exact type "
                        f"{_qualified_name(endpoint_type)!r}."
                    )
                if endpoint.adapter_id != declaration.adapter_id:
                    raise IntegrationFingerprintMismatch(
                        f"Bound endpoint {location!r} adapter ID "
                        f"{endpoint.adapter_id!r} differs from registered "
                        f"{declaration.adapter_id!r}."
                    )

                target = endpoint.runtime_target
                target_type = type(target)
                if target_type not in declaration.runtime_target_types:
                    raise IntegrationFingerprintMismatch(
                        f"Bound endpoint {location!r} resolved undeclared exact "
                        f"runtime target type {_qualified_name(target_type)!r}."
                    )
                owner = transport_owner_by_target_type.get(target_type)
                if owner is None or owner.transport_id not in (
                    declaration.runtime_transport_ids
                ):
                    raise IntegrationFingerprintMismatch(
                        f"Bound endpoint {location!r} target type has no registered "
                        "adapter transport owner."
                    )
                if target.transport_id != owner.transport_id:
                    raise IntegrationFingerprintMismatch(
                        f"Bound endpoint {location!r} live transport "
                        f"{target.transport_id!r} differs from target type owner "
                        f"{owner.transport_id!r}."
                    )

                feedback_keys = frozenset(
                    (binding.source.provider_id, binding.source.revision)
                    for binding in endpoint.tracking_channels.values()
                )
                if feedback_keys != declaration.tracking_feedback_source_keys:
                    raise IntegrationFingerprintMismatch(
                        f"Bound endpoint {location!r} tracking-feedback routes "
                        "differ from its registered adapter declaration."
                    )
                projector_keys = frozenset(
                    (binding.projector.projector_id, binding.projector.revision)
                    for binding in endpoint.tracking_channels.values()
                )
                if projector_keys != declaration.tracking_projector_keys:
                    raise IntegrationFingerprintMismatch(
                        f"Bound endpoint {location!r} tracking-projector routes "
                        "differ from its registered adapter declaration."
                    )
                evidence_keys = frozenset(
                    (source.provider_id, source.revision)
                    for source in endpoint.effect_sources.values()
                )
                if evidence_keys != declaration.effect_evidence_source_keys:
                    raise IntegrationFingerprintMismatch(
                        f"Bound endpoint {location!r} effect-evidence routes "
                        "differ from its registered adapter declaration."
                    )
                if endpoint_type is ControlPartEndpoint:
                    control_part = endpoint.endpoint.control_part
                    if getattr(target, "control_part", None) != control_part:
                        raise IntegrationFingerprintMismatch(
                            f"Bound endpoint {location!r} runtime target addresses "
                            "a different control part."
                        )
                    if frozenset(endpoint.tracking_channels) != frozenset(
                        {JOINT_POSITION_CHANNEL}
                    ):
                        raise IntegrationFingerprintMismatch(
                            f"Bound endpoint {location!r} must expose exactly the "
                            "built-in joint-position tracking channel."
                        )
                    tracking = endpoint.tracking_channels[JOINT_POSITION_CHANNEL]
                    feedback_address = tracking.source.address
                    if type(feedback_address) is not EndpointTrackingFeedbackAddress:
                        raise IntegrationFingerprintMismatch(
                            f"Bound endpoint {location!r} must use the exact "
                            "built-in endpoint tracking address."
                        )
                    if (
                        feedback_address.channel_id != JOINT_POSITION_CHANNEL
                        or type(feedback_address.target) is not target_type
                        or _canonical_json(feedback_address.target)
                        != _canonical_json(target)
                    ):
                        raise IntegrationFingerprintMismatch(
                            f"Bound endpoint {location!r} tracking address differs "
                            "from its runtime target or channel."
                        )

                    expected_effect_channels = {
                        POSE_RELATION_EFFECT_CHANNEL,
                        JOINT_STATE_EFFECT_CHANNEL,
                    }
                    if GRASP_CAPABILITY in endpoint.endpoint.capabilities:
                        expected_effect_channels.update(
                            {
                                CONTACT_EFFECT_CHANNEL,
                                CONSTRAINT_EFFECT_CHANNEL,
                                FORCE_EFFECT_CHANNEL,
                            }
                        )
                    if frozenset(endpoint.effect_sources) != frozenset(
                        expected_effect_channels
                    ):
                        raise IntegrationFingerprintMismatch(
                            f"Bound endpoint {location!r} effect-evidence channels "
                            "differ from the exact built-in control-part routes."
                        )
                    for channel, source in endpoint.effect_sources.items():
                        address = source.address
                        if (
                            type(address) is not ControlPartEvidenceAddress
                            or address.control_part != control_part
                            or address.channel != channel
                        ):
                            raise IntegrationFingerprintMismatch(
                                f"Bound endpoint {location!r} effect-evidence "
                                f"address for channel {channel!r} differs from its "
                                "control part or channel."
                            )
                elif endpoint.tracking_channels or endpoint.effect_sources:
                    raise IntegrationFingerprintMismatch(
                        f"Bound custom endpoint {location!r} exposes closed-loop "
                        "routes forbidden by the C1 standard runtime."
                    )


def _snapshot_evaluation_conditions(
    value: Mapping[str, CompiledEvaluation],
) -> Mapping[str, CompiledEvaluation]:
    snapshot = dict(value)
    for ref, spec in snapshot.items():
        _exact_identifier(ref, field_name="evaluation condition ref")
        if type(spec) is not CompiledEvaluation:
            raise TypeError(
                "Evaluation conditions must be bound rules or compiled graphs."
            )
        if spec.roots != (ref,):
            raise ValueError("A compiled condition must export the named root.")
    return MappingProxyType(snapshot)


def _registration_payload(
    *,
    scene_binding: SimulationSceneBinding,
    scene: SceneManifest,
    robot_profile_binding: SimulationRobotSkillProfileBinding,
    robot_profile: RobotSkillProfile,
    call_catalog: SemanticCallCatalog,
    settle_presets: Mapping[
        str,
        DynamicSettleMonitorCfg
        | SimulationStabilityConditionCfg
        | SimulationJointStabilityConditionCfg,
    ],
    relation_grounder_keys: frozenset[tuple[str, type[Affordance], str]],
    relation_grounders: tuple[RelationTargetGrounder, ...],
    handover_pose_providers: tuple[HandOverPoseProvider, ...],
    extensions: StandardExtensionDeclarations,
    endpoint_adapters: tuple[ResourceEndpointAdapter, ...],
    runtime_transports: tuple[RuntimeTransportActionEncoder, ...],
    parallel_safety_factory: ParallelCommandSafetyValidatorFactory | None,
    control_part_evidence_factory: ControlPartEvidenceProviderFactory | None,
    registered_semantic_lowerer_factories: tuple[RegisteredSemanticLowererFactory, ...],
    evaluation_conditions: Mapping[str, CompiledEvaluation],
    evaluation_final_refs: tuple[str, ...],
    evaluation_process_refs: tuple[str, ...],
) -> dict[str, object]:
    """Build the versioned canonical fingerprint payload."""
    payload = {
        "schema_version": _CATALOG_FINGERPRINT_SCHEMA_VERSION,
        "scene_binding": scene_binding,
        "scene_manifest": scene.entries,
        "robot_profile_binding": robot_profile_binding,
        "robot_profile": robot_profile,
        "call_descriptors": tuple(
            sorted(
                call_catalog.descriptors.values(),
                key=lambda descriptor: descriptor.call_id,
            )
        ),
        "relation_grounder_keys": relation_grounder_keys,
        "relation_grounders": tuple(
            {
                "key": _relation_grounder_key(grounder),
                "provider": _provider_fingerprint_declaration(grounder),
            }
            for grounder in sorted(
                relation_grounders,
                key=_relation_grounder_order_key,
            )
        ),
        "handover_pose_providers": tuple(
            {
                "provider_id": _handover_pose_provider_id(provider),
                "provider": _provider_fingerprint_declaration(provider),
            }
            for provider in sorted(
                handover_pose_providers,
                key=_handover_pose_provider_id,
            )
        ),
        "standard_extensions": {
            "endpoint_adapters": tuple(
                sorted(
                    extensions.endpoint_adapters.values(),
                    key=lambda declaration: declaration.adapter_id,
                )
            ),
            "runtime_transports": extensions.runtime_transports,
            "parallel_safety": extensions.parallel_safety,
            "control_part_evidence": extensions.control_part_evidence,
            "registered_semantic_lowerers": tuple(
                sorted(
                    extensions.registered_semantic_lowerers.values(),
                    key=lambda declaration: declaration.call_id,
                )
            ),
        },
        "endpoint_adapters": tuple(
            {
                "declaration": extensions.endpoint_adapters[
                    getattr(type(adapter), "endpoint_type")
                ],
                "provider": _provider_fingerprint_declaration(adapter),
            }
            for adapter in sorted(
                endpoint_adapters,
                key=lambda value: getattr(type(value), "adapter_id"),
            )
        ),
        "runtime_transports": tuple(
            {
                "declaration": next(
                    declaration
                    for declaration in extensions.runtime_transports
                    if declaration.transport_id
                    == getattr(type(transport), "transport_id")
                ),
                "provider": _provider_fingerprint_declaration(transport),
            }
            for transport in runtime_transports
        ),
        "parallel_safety_factory": (
            None
            if parallel_safety_factory is None
            else {
                "declaration": extensions.parallel_safety,
                "provider": _provider_fingerprint_declaration(parallel_safety_factory),
            }
        ),
        "control_part_evidence_factory": (
            None
            if control_part_evidence_factory is None
            else {
                "declaration": extensions.control_part_evidence,
                "provider": _provider_fingerprint_declaration(
                    control_part_evidence_factory
                ),
            }
        ),
        "registered_semantic_lowerer_factories": tuple(
            {
                "declaration": extensions.registered_semantic_lowerers[
                    getattr(type(factory), "call_id")
                ],
                "provider": _provider_fingerprint_declaration(factory),
                **(
                    {"argument_contract": factory.argument_contract.to_metadata()}
                    if getattr(factory, "argument_contract", None) is not None
                    else {}
                ),
            }
            for factory in sorted(
                registered_semantic_lowerer_factories,
                key=lambda value: getattr(type(value), "call_id"),
            )
        ),
        "post_policy_kinds": _POST_POLICY_KINDS,
        "settle_presets": settle_presets,
        "validator_kinds": _VALIDATOR_KINDS,
    }
    if evaluation_conditions:
        payload["evaluation"] = {
            "conditions": evaluation_conditions,
            **(
                {"process_constraints": evaluation_process_refs}
                if evaluation_process_refs
                else {}
            ),
            **(
                {"final_acceptance": evaluation_final_refs}
                if evaluation_final_refs
                else {}
            ),
        }
    return payload


@dataclass(frozen=True, slots=True)
class SimulationTaskProgramRegistration:
    """Exact immutable task-owned simulation integration registration."""

    scene_binding: SimulationSceneBinding
    robot_profile_binding: SimulationRobotSkillProfileBinding
    call_catalog: SemanticCallCatalog = field(
        default_factory=builtin_semantic_call_catalog
    )
    settle_presets: Mapping[
        str,
        DynamicSettleMonitorCfg
        | SimulationStabilityConditionCfg
        | SimulationJointStabilityConditionCfg,
    ] = field(default_factory=default_simulation_settle_presets)
    relation_grounders: tuple[RelationTargetGrounder, ...] = ()
    handover_pose_providers: tuple[HandOverPoseProvider, ...] = ()
    endpoint_adapters: tuple[ResourceEndpointAdapter, ...] = ()
    runtime_transports: tuple[RuntimeTransportActionEncoder, ...] = ()
    parallel_safety_factory: ParallelCommandSafetyValidatorFactory | None = None
    control_part_evidence_factory: ControlPartEvidenceProviderFactory | None = None
    registered_semantic_lowerer_factories: tuple[
        RegisteredSemanticLowererFactory, ...
    ] = ()
    evaluation_conditions: Mapping[str, CompiledEvaluation] = field(
        default_factory=dict, kw_only=True
    )
    """Deployment-owned near-target hold rules, keyed by exact reference."""
    evaluation_final_refs: tuple[str, ...] = field(default=(), kw_only=True)
    """Rule references whose instantaneous predicates gate final acceptance."""
    evaluation_process_refs: tuple[str, ...] = field(default=(), kw_only=True)
    """Deployment-owned instantaneous process constraints checked per control step."""
    episode_measurement: _EpisodeMeasurementPlan | None = field(
        default=None, kw_only=True
    )
    """Optional physical measurement declaration identified by evaluation channel bindings."""
    catalog: TaskProgramIntegrationCatalog = field(init=False)
    _parallel_safety_validator_history: list[
        Callable[[], ParallelCommandSafetyValidator | None]
    ] = field(
        init=False,
        repr=False,
        compare=False,
    )
    _parallel_safety_validator_lock: LockType = field(
        init=False,
        repr=False,
        compare=False,
    )
    _control_part_evidence_provider_history: list[EffectEvidenceProvider] = field(
        init=False,
        repr=False,
        compare=False,
    )
    _control_part_evidence_provider_lock: LockType = field(
        init=False,
        repr=False,
        compare=False,
    )
    _registered_semantic_lowerer_history: list[RegisteredSemanticLowerer] = field(
        init=False,
        repr=False,
        compare=False,
    )
    _registered_semantic_lowerer_lock: LockType = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if type(self.scene_binding) is not SimulationSceneBinding:
            raise TypeError("scene_binding must be exactly SimulationSceneBinding.")
        if type(self.robot_profile_binding) is not SimulationRobotSkillProfileBinding:
            raise TypeError(
                "robot_profile_binding must be exactly "
                "SimulationRobotSkillProfileBinding."
            )
        if type(self.call_catalog) is not SemanticCallCatalog:
            raise TypeError("call_catalog must be exactly SemanticCallCatalog.")
        settle_presets = _snapshot_settle_presets(self.settle_presets)
        object.__setattr__(
            self,
            "evaluation_conditions",
            _snapshot_evaluation_conditions(self.evaluation_conditions),
        )
        for key, refs in (
            ("final_acceptance", self.evaluation_final_refs),
            ("process_constraints", self.evaluation_process_refs),
        ):
            if type(refs) is not tuple:
                raise TypeError(f"evaluation.{key} refs must be a tuple.")
            for ref in refs:
                _exact_identifier(ref, field_name=f"evaluation.{key} ref")
                spec = self.evaluation_conditions.get(ref)
                if spec is None:
                    raise ValueError(f"Unknown evaluation.{key} ref {ref!r}.")
                if spec.stateful or any(
                    _is_segment_start_field(field) for field in spec.required_fields
                ):
                    raise ValueError(f"evaluation.{key} requires instantaneous roots.")
            if len(set(refs)) != len(refs):
                raise ValueError(f"evaluation.{key} refs must be unique.")
        rigid_ids = {binding.entity_id for binding in self.scene_binding.rigid_objects}
        reference_ids = (
            rigid_ids
            | {binding.entity_id for binding in self.scene_binding.articulations}
            | {binding.entity_id for binding in self.scene_binding.links}
        )
        articulation_ids = {
            binding.entity_id for binding in self.scene_binding.articulations
        }
        for cfg in settle_presets.values():
            if type(cfg) is SimulationJointStabilityConditionCfg:
                if cfg.entity not in articulation_ids:
                    raise ValueError(
                        "Joint stability requires an explicit articulation binding."
                    )
                continue
            if type(cfg) is not SimulationStabilityConditionCfg:
                continue
            if cfg.entity not in rigid_ids:
                raise ValueError(
                    "Stability condition entities require native rigid bindings."
                )
            if cfg.reference is not None and cfg.reference not in reference_ids:
                raise ValueError(
                    "Stability condition reference is not explicitly bound."
                )
            if (
                cfg.kind in {"stack", "supported_placement", "supported_region"}
                and cfg.reference not in rigid_ids
            ):
                raise ValueError(
                    "Contact support conditions require a native rigid reference."
                )
        object.__setattr__(self, "settle_presets", settle_presets)
        configured_relation_grounders = _configured_relation_grounders(
            self.scene_binding,
            _snapshot_relation_grounders(self.relation_grounders),
        )
        relation_grounders = _snapshot_relation_grounders(
            (
                *_builtin_relation_grounders(self.scene_binding),
                *configured_relation_grounders,
            )
        )
        object.__setattr__(self, "relation_grounders", relation_grounders)
        relation_grounder_keys = frozenset(
            _relation_grounder_key(grounder) for grounder in relation_grounders
        )
        handover_pose_providers = _snapshot_handover_pose_providers(
            self.handover_pose_providers
        )
        object.__setattr__(
            self,
            "handover_pose_providers",
            handover_pose_providers,
        )

        scene = self.scene_binding.declare()
        profile = self.robot_profile_binding.declare()
        _validate_standard_effect_monitors(profile)
        _validate_standard_tracking_metrics(profile)
        extensions = build_standard_extension_declarations(
            profile=profile,
            endpoint_adapters=self.endpoint_adapters,
            runtime_transports=self.runtime_transports,
            parallel_safety_factory=self.parallel_safety_factory,
            control_part_evidence_factory=self.control_part_evidence_factory,
            registered_semantic_lowerer_factories=(
                self.registered_semantic_lowerer_factories
            ),
        )
        _validate_standard_call_catalog(
            self.call_catalog,
            extensions.registered_semantic_lowerers,
        )
        for factory in self.registered_semantic_lowerer_factories:
            if isinstance(factory, RegisteredSemanticLowererSceneValidator):
                factory.validate_scene_declaration(scene)
        selected_handover_provider = profile.grounding_providers.get("hand_over")
        registered_handover_provider_ids = {
            _handover_pose_provider_id(provider) for provider in handover_pose_providers
        }
        if (
            selected_handover_provider is not None
            and selected_handover_provider not in registered_handover_provider_ids
        ):
            raise ValueError(
                "Robot profile selects handover pose provider "
                f"{selected_handover_provider!r}, but the task registration did "
                "not install it."
            )
        builtin_skills = {
            descriptor.skill_id: descriptor
            for action_type in BUILTIN_SKILL_TYPES
            if (descriptor := action_type.descriptor()).agent_visible
            and descriptor.binding_contract is not None
        }
        team = self._cooperative_skill_type()
        if team is not None:
            builtin_skills[team.skill_id] = team.descriptor()
        required_skills: dict[str, SkillDescriptor] = {}
        for descriptor in self.call_catalog.descriptors.values():
            target = descriptor.target_descriptor
            installed = builtin_skills.get(descriptor.skill_id)
            if target is None or installed != target:
                raise ValueError(
                    f"Semantic call {descriptor.call_id!r} targets skill "
                    f"{descriptor.skill_id!r}, which is not installed by the "
                    "standard simulation factory."
                )
            required_skills[descriptor.skill_id] = target

        fingerprint = _digest(
            _registration_payload(
                scene_binding=self.scene_binding,
                scene=scene,
                robot_profile_binding=self.robot_profile_binding,
                robot_profile=profile,
                call_catalog=self.call_catalog,
                evaluation_conditions=self.evaluation_conditions,
                evaluation_final_refs=self.evaluation_final_refs,
                evaluation_process_refs=self.evaluation_process_refs,
                settle_presets=settle_presets,
                relation_grounder_keys=relation_grounder_keys,
                relation_grounders=relation_grounders,
                handover_pose_providers=handover_pose_providers,
                extensions=extensions,
                endpoint_adapters=self.endpoint_adapters,
                runtime_transports=self.runtime_transports,
                parallel_safety_factory=self.parallel_safety_factory,
                control_part_evidence_factory=self.control_part_evidence_factory,
                registered_semantic_lowerer_factories=(
                    self.registered_semantic_lowerer_factories
                ),
            )
        )
        object.__setattr__(
            self,
            "catalog",
            TaskProgramIntegrationCatalog(
                call_contracts=_planning_contracts(
                    self.registered_semantic_lowerer_factories
                ),
                call_declaration_factories=MappingProxyType(
                    {f.call_id: f for f in self.registered_semantic_lowerer_factories}
                ),
                demo_skill_calls=MappingProxyType(
                    {
                        f.alias: f.call_id
                        for f in self.registered_semantic_lowerer_factories
                        if getattr(f, "alias", None) is not None
                    }
                ),
                scene_registry_id=self.scene_binding.registry_id,
                robot_profile_id=self.robot_profile_binding.profile_id,
                scene=scene,
                robot_profile=profile,
                call_catalog=self.call_catalog,
                relation_grounder_keys=relation_grounder_keys,
                settle_preset_ids=frozenset(settle_presets),
                condition_settle_entities={
                    key: cfg.entity
                    for key, cfg in settle_presets.items()
                    if type(cfg)
                    in (
                        SimulationStabilityConditionCfg,
                        SimulationJointStabilityConditionCfg,
                    )
                },
                pose_delta_settle_preset_ids=frozenset(
                    key
                    for key, cfg in settle_presets.items()
                    if isinstance(cfg, SimulationSettleMonitorCfg)
                    and cfg.measurement == "pose_delta"
                ),
                rigid_settle_entity_ids=frozenset(
                    binding.entity_id for binding in self.scene_binding.rigid_objects
                )
                | frozenset(
                    binding.entity_id for binding in self.scene_binding.antipodal_grasps
                ),
                endpoint_adapter_declarations=extensions.endpoint_adapters,
                runtime_transport_declarations=extensions.runtime_transports,
                parallel_safety_declaration=extensions.parallel_safety,
                control_part_evidence_declaration=extensions.control_part_evidence,
                registered_semantic_lowerer_declarations=(
                    extensions.registered_semantic_lowerers
                ),
                fingerprint=fingerprint,
                _required_skills=required_skills,
                evaluation_conditions=self.evaluation_conditions,
            ),
        )
        object.__setattr__(self, "_parallel_safety_validator_history", [])
        object.__setattr__(self, "_parallel_safety_validator_lock", Lock())
        object.__setattr__(self, "_control_part_evidence_provider_history", [])
        object.__setattr__(self, "_control_part_evidence_provider_lock", Lock())
        object.__setattr__(self, "_registered_semantic_lowerer_history", [])
        object.__setattr__(self, "_registered_semantic_lowerer_lock", Lock())

    @property
    def fingerprint(self) -> str:
        """Return the canonical registration fingerprint."""
        return self.catalog.fingerprint

    def _checked_fingerprint_payload(self) -> dict[str, object]:
        scene = self.scene_binding.declare()
        profile = self.robot_profile_binding.declare()
        try:
            _validate_standard_effect_monitors(profile)
            _validate_standard_tracking_metrics(profile)
            extensions = build_standard_extension_declarations(
                profile=profile,
                endpoint_adapters=self.endpoint_adapters,
                runtime_transports=self.runtime_transports,
                parallel_safety_factory=self.parallel_safety_factory,
                control_part_evidence_factory=self.control_part_evidence_factory,
                registered_semantic_lowerer_factories=(
                    self.registered_semantic_lowerer_factories
                ),
            )
            _validate_standard_call_catalog(
                self.call_catalog,
                extensions.registered_semantic_lowerers,
            )
            for factory in self.registered_semantic_lowerer_factories:
                if isinstance(factory, RegisteredSemanticLowererSceneValidator):
                    factory.validate_scene_declaration(scene)
            relation_grounders = _snapshot_relation_grounders(self.relation_grounders)
            relation_grounder_keys = frozenset(
                _relation_grounder_key(grounder) for grounder in relation_grounders
            )
            handover_pose_providers = _snapshot_handover_pose_providers(
                self.handover_pose_providers
            )
            payload = _registration_payload(
                scene_binding=self.scene_binding,
                scene=scene,
                robot_profile_binding=self.robot_profile_binding,
                robot_profile=profile,
                call_catalog=self.call_catalog,
                evaluation_conditions=self.evaluation_conditions,
                evaluation_final_refs=self.evaluation_final_refs,
                evaluation_process_refs=self.evaluation_process_refs,
                settle_presets=self.settle_presets,
                relation_grounder_keys=relation_grounder_keys,
                relation_grounders=relation_grounders,
                handover_pose_providers=handover_pose_providers,
                extensions=extensions,
                endpoint_adapters=self.endpoint_adapters,
                runtime_transports=self.runtime_transports,
                parallel_safety_factory=self.parallel_safety_factory,
                control_part_evidence_factory=self.control_part_evidence_factory,
                registered_semantic_lowerer_factories=(
                    self.registered_semantic_lowerer_factories
                ),
            )
            current = _digest(payload)
        except (TypeError, ValueError) as exc:
            raise IntegrationFingerprintMismatch(
                "Task Program integration provider declaration changed after "
                "task registration."
            ) from exc
        if current != self.fingerprint:
            raise IntegrationFingerprintMismatch(
                "Task Program integration declaration changed after task "
                "registration."
            )
        return payload

    def assert_unchanged(self) -> None:
        """Reject nested declaration drift before live component creation."""
        self._checked_fingerprint_payload()

    def fingerprint_payload(self) -> dict[str, object]:
        """Snapshot the complete validated registration declaration as JSON data.

        Returns:
            Independently owned canonical data whose SHA-256 equals
            :attr:`fingerprint`. Changing the returned data does not change the
            registration or its runtime identity.

        Raises:
            IntegrationFingerprintMismatch: A registered declaration has drifted.
        """
        try:
            payload = cast(
                dict[str, object], _canonical_value(self._checked_fingerprint_payload())
            )
            current = _digest(payload)
        except (TypeError, ValueError) as exc:
            raise IntegrationFingerprintMismatch(
                "Task Program integration declaration changed during snapshot."
            ) from exc
        if current != self.fingerprint:
            raise IntegrationFingerprintMismatch(
                "Task Program integration declaration changed during snapshot."
            )
        return payload

    @property
    def endpoint_adapter_map(
        self,
    ) -> Mapping[type[ResourceEndpoint], ResourceEndpointAdapter]:
        """Return custom live adapters keyed by their exact endpoint type."""
        return MappingProxyType(
            {
                getattr(type(adapter), "endpoint_type"): adapter
                for adapter in self.endpoint_adapters
            }
        )

    def create_registered_semantic_lowerers(
        self,
        *,
        environment: object | None = None,
        simulation: object,
        robot: object,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> tuple[RegisteredSemanticLowerer, ...]:
        """Create fresh live lowerers declared by this registration.

        Args:
            environment: Optional live host for factories exposing the additional
                ``create_for_environment`` hook. Existing factories continue to
                use ``create`` without a host argument.
            simulation: Simulation owning the bound robot.
            robot: Exact robot used by the Atomic Skill engine.
            scene_registry: Exact registered live semantic scene.
            engine: Bound Atomic Skill engine.

        Returns:
            Fresh lowerers with matching call descriptors and runtime ownership.
        """
        self.assert_unchanged()
        if type(scene_registry) is not SceneRegistry:
            raise TypeError("scene_registry must be exactly SceneRegistry.")
        if not isinstance(engine, AtomicSkillEngine):
            raise TypeError("engine must be an AtomicSkillEngine.")
        if engine.robot is not robot:
            raise ValueError("engine and factory must reference the exact same robot.")

        created: list[RegisteredSemanticLowerer] = []
        with self._registered_semantic_lowerer_lock:
            for factory in self.registered_semantic_lowerer_factories:
                call_id = _exact_identifier(
                    getattr(type(factory), "call_id", None),
                    field_name="RegisteredSemanticLowererFactory.call_id",
                )
                create = factory.create
                kwargs = {}
                environment_create = getattr(factory, "create_for_environment", None)
                if callable(environment_create):
                    if environment is None:
                        raise ValueError(
                            "This lowerer requires an environment-owned runtime source."
                        )
                    create = environment_create
                    kwargs["environment"] = environment
                lowerer = create(
                    **kwargs,
                    simulation=simulation,
                    robot=robot,
                    scene_registry=scene_registry,
                    engine=engine,
                )
                if not isinstance(lowerer, RegisteredSemanticLowerer):
                    raise TypeError(
                        "RegisteredSemanticLowererFactory.create() must return a "
                        "RegisteredSemanticLowerer."
                    )
                if any(
                    lowerer is previous
                    for previous in self._registered_semantic_lowerer_history
                ):
                    raise ValueError(
                        "RegisteredSemanticLowererFactory.create() must return a "
                        "fresh lowerer for every runtime assembly owned by this "
                        "registration."
                    )
                descriptor = self.call_catalog.discover(call_id)
                lowerer_type = type(lowerer)
                if getattr(lowerer_type, "call_id", None) != call_id:
                    raise ValueError(
                        "The live registered lowerer call_id must match its "
                        "factory declaration."
                    )
                if (
                    getattr(lowerer_type, "target_descriptor", None)
                    != descriptor.target_descriptor
                ):
                    raise ValueError(
                        f"Live lowerer {call_id!r} target_descriptor must exactly "
                        "match the registered catalog target."
                    )
                if (
                    getattr(type(factory), "preserves_symbolic_state", False) is True
                    and not lowerer_type.preserves_symbolic_state
                ):
                    raise ValueError(
                        f"Live lowerer {call_id!r} must preserve symbolic state as declared."
                    )
                qualification = getattr(type(factory), "feedback_contract", None)
                if getattr(lowerer_type, "feedback_contract", None) != qualification:
                    raise ValueError(
                        "Live feedback contract must match its fingerprinted factory declaration"
                    )
                if qualification is not None:
                    lowerer._qualified_feedback_contract = qualification
                self._registered_semantic_lowerer_history.append(lowerer)
                created.append(lowerer)
        return tuple(created)

    def create_control_part_evidence_provider(
        self,
        *,
        simulation: object,
        robot: object,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
        scene_provider: SceneProvider,
    ) -> EffectEvidenceProvider | None:
        """Create the registration-owned live control-part evidence provider.

        Args:
            simulation: Simulation that owns the selected robot and sensors.
            robot: Exact robot selected by the environment factory.
            scene_registry: Exact live semantic scene registry.
            engine: Atomic-action engine assembled for the robot.
            scene_provider: Shared synchronized live scene provider.

        Returns:
            Fresh registered provider, or ``None`` when no factory is declared.
        """
        self.assert_unchanged()
        factory = self.control_part_evidence_factory
        if factory is None:
            return None
        if type(scene_registry) is not SceneRegistry:
            raise TypeError("scene_registry must be exactly SceneRegistry.")
        if not isinstance(engine, AtomicSkillEngine):
            raise TypeError("engine must be an AtomicSkillEngine.")
        if engine.robot is not robot:
            raise ValueError("engine and factory must reference the exact same robot.")
        if not isinstance(scene_provider, SceneProvider):
            raise TypeError("scene_provider must implement SceneProvider.")
        declaration = self.catalog.control_part_evidence_declaration
        if declaration is None:
            raise AssertionError(
                "A registered control-part evidence factory lost its declaration."
            )
        with self._control_part_evidence_provider_lock:
            provider = factory.create(
                simulation=simulation,
                robot=robot,
                scene_registry=scene_registry,
                engine=engine,
                scene_provider=scene_provider,
            )
            if not isinstance(provider, EffectEvidenceProvider):
                raise TypeError(
                    "control_part_evidence_factory.create() must return an "
                    "EffectEvidenceProvider."
                )
            if (provider.provider_id, provider.revision) != (
                declaration.provider_id,
                declaration.revision,
            ):
                raise ValueError(
                    "The live control-part evidence provider identity must match "
                    "its exact registration declaration."
                )
            if any(
                provider is previous
                for previous in self._control_part_evidence_provider_history
            ):
                raise ValueError(
                    "ControlPartEvidenceProviderFactory.create() must return a "
                    "fresh provider for every runtime assembly owned by this "
                    "registration."
                )
            self._control_part_evidence_provider_history.append(provider)
        return provider

    def create_parallel_safety_validator(
        self,
        *,
        simulation: object,
        robot: object,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> ParallelCommandSafetyValidator | None:
        """Create and strictly validate the registration-owned live safety gate."""
        self.assert_unchanged()
        factory = self.parallel_safety_factory
        if factory is None:
            return None
        if type(scene_registry) is not SceneRegistry:
            raise TypeError("scene_registry must be exactly SceneRegistry.")
        if not isinstance(engine, AtomicSkillEngine):
            raise TypeError("engine must be an AtomicSkillEngine.")
        if engine.robot is not robot:
            raise ValueError("engine and factory must reference the exact same robot.")
        with self._parallel_safety_validator_lock:
            validator = factory.create(
                simulation=simulation,
                robot=robot,
                scene_registry=scene_registry,
                engine=engine,
            )
            if not isinstance(validator, ParallelCommandSafetyValidator):
                raise TypeError(
                    "parallel_safety_factory.create() must return a "
                    "ParallelCommandSafetyValidator."
                )
            # Retaining retired validators also retains their simulation and
            # collision models. A factory can only reuse an instance still alive.
            history = self._parallel_safety_validator_history
            history[:] = [ref for ref in history if ref() is not None]
            if any(validator is ref() for ref in history):
                raise ValueError(
                    "ParallelCommandSafetyValidatorFactory.create() must return a "
                    "fresh validator for every runtime assembly owned by this "
                    "registration."
                )
            try:
                history.append(weakref.ref(validator))
            except TypeError:
                # Preserve the existing identity check for non-weakrefable slots.
                history.append(lambda: validator)
        return validator

    def validate_scene_registry(self, registry: SceneRegistry) -> None:
        """Validate a live registry against the registered scene declaration."""
        self.assert_unchanged()
        self.catalog.scene.validate_registry(registry)

    def _cooperative_skill_type(self) -> type[CoordinatedPickment] | None:
        """Select only the built-in transport specialization declared by this task."""
        from ._configured_services import _CoordinatedTransportLowererFactory

        for factory in self.registered_semantic_lowerer_factories:
            if (
                type(factory) is _CoordinatedTransportLowererFactory
                and factory.sharing is not None
            ):
                return factory.skill_type
        return None

    def validate_engine(self, engine: AtomicSkillEngine) -> None:
        """Validate live atomic skills against this registration."""
        self.assert_unchanged()
        self.catalog.validate_engine(engine)

    def validate_bound_profile(
        self,
        bound_profile: BoundRobotSkillProfile,
    ) -> None:
        """Validate resolved semantic endpoints against this registration."""
        self.assert_unchanged()
        self.catalog.validate_bound_endpoint_extensions(bound_profile)

    def validate_robot_profile(
        self,
        profile: RobotSkillProfile,
    ) -> None:
        """Validate a live profile against its registered declaration."""
        self.assert_unchanged()
        if type(profile) is not RobotSkillProfile:
            raise TypeError("profile must be exactly RobotSkillProfile.")
        if _canonical_json(profile) != _canonical_json(self.catalog.robot_profile):
            raise IntegrationFingerprintMismatch(
                "Live robot skill profile differs from the registered declaration."
            )


if TYPE_CHECKING:
    from .simulation.transport import HeldObjectTransportRoute
    from ._configured_measurements import _EpisodeMeasurementPlan

__all__ = [
    "TaskProgramIntegrationCatalog",
    "IntegrationFingerprintMismatch",
    "SimulationTaskProgramRegistration",
]
