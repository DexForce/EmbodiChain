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

"""Build composable Task Program integrations from executable-free config."""

from __future__ import annotations

from embodichain.lab.evaluation import (
    CompiledEvaluation,
    EvaluationSpec,
    PredicateRegistry,
    PredicateSpec,
    builtin_predicates,
)

from embodichain.lab.evaluation.observations import _raw_field_kind
from embodichain.lab.evaluation._recording import _is_segment_start_field

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from enum import Enum
import hashlib
import json
import math
from typing import TYPE_CHECKING, TypeVar

from ._kinematic_replay import _KinematicReplayFactory, _decode_kinematic_replay
from ._trajectory_phase import _TrajectoryPhaseFactory, _decode_trajectory_phase
from ._fabric_contact import (
    _ContactRegion,
    _FabricPickFactory,
    _FabricPlaceFactory,
    _PairedFoldFactory,
)
from ._material_slice import _MaterialSliceFactory
from ._configured_measurements import _EpisodeMeasurementPlan, _decode_measurement_plan
from ._configured_controls import (
    _PressLowererFactory,
    _LinkPressFactory,
    _TwistContactFactory,
    _HingeControlFactory,
    _TwistLowererFactory,
    _OpenDoorLowererFactory,
)
from ._configured_services import (
    _AntipodalGraspPoseGeneratorFactory,
    _ArticulationLinkJointTargetSlideLowererFactory,
    _ArticulationLinkSlideLowererFactory,
    _AxisAlignLowererFactory,
    _CoordinatedTransportLowererFactory,
    _CoordinatedTransportRoute,
    _JointPositionConstraintEvidenceProviderFactory,
    _MoveHeldObjectLowererFactory,
    _MoveEndEffectorLowererFactory,
    _ParkLowererFactory,
    _PourLowererFactory,
    _RoutedPourFactory,
    _PourTargetBinding,
    _PushObjectLowererFactory,
    _RelativePlaceLowererFactory,
    _RelativePlaceRoute,
)
from ._configured_hand_geometry import (
    _RobotHandGeometryCfgFactory,
    _decode_hand_geometry,
)
from .catalog import (
    SimulationTaskProgramRegistration,
)
from embodichain.lab.gym.envs.settling import DynamicSettleMonitorCfg
from .simulation.policies import SimulationSettleMonitorCfg
from .simulation.stability import (
    SimulationStabilityConditionCfg,
    SimulationJointStabilityConditionCfg,
    SupportSensorDeclarationCfg,
)
from .composition import (
    ConfiguredTaskProgramIntegration as _ConfiguredTaskProgramIntegration,
)
from .nominal import _ConfiguredPrototypeSource
from .simulation.targets import AbsolutePoseTarget, SceneEntityTarget
from .simulation.transport import (
    HeldObjectTransportRoute,
    RoutedMoveHeldObjectLowererFactory,
)
from .simulation import (
    AntipodalGraspAffordanceBinding,
    ContainerAffordanceBinding,
    ControlPartCommandPreset,
    ControlPartEndpointBinding,
    ControlPartResourceBinding,
    RigidizedArticulationAntipodalGraspBinding,
    SimulationArticulationBinding,
    SimulationArticulationLinkBinding,
    SimulationRigidizedArticulationObjectBinding,
    SimulationRigidObjectBinding,
    SimulationRobotSkillProfileBinding,
    SimulationSceneBinding,
    SupportSurfaceAffordanceBinding,
)
from .simulation.environment import (
    SimulationTaskProgramAdapterFactory,
)
from .simulation.handover import (
    ConfiguredHandOverPoseProvider,
)
from embodichain.lab.sim.atomic_skills import (
    SkillOptions,
    AxisAlignOptions,
    CoordinatedPickmentOptions,
    CoordinatedPlacementOptions,
    DynamicCollisionMode,
    ExecutionRunnerCfg,
    HandOverOptions,
    MotionPolicy,
    MoveEndEffectorOptions,
    MoveHeldObjectOptions,
    MoveJointsOptions,
    PickUpOptions,
    PlaceOptions,
    PourOptions,
    PressOptions,
    PressPlanningRecovery,
    PushObjectOptions,
    PushObjectToolCalibration,
    RecoveryPolicy,
    SlideOptions,
    TrackingPolicy,
)
from embodichain.lab.sim.motion.planners.trapezoidal_planner import (
    TrapezoidalPlanOptions,
)
from embodichain.lab.task_program.semantics import (
    EffectAssurance,
    EffectMonitorRef,
    RegisteredSemanticCall,
    SceneCollisionRole,
    SceneCollisionWorldMode,
    SceneDynamics,
    SemanticCallDescriptor,
    SkillPolicyPreset,
    WorkflowRecoveryPolicy,
    builtin_semantic_call_catalog,
)

if TYPE_CHECKING:
    from .environment import TaskProgramEnvironmentAdapter
    from .extensions import ParallelCommandSafetyValidatorFactory

__all__: list[str] = []

_CONFIGURED_ANTIPODAL_GRASP_REVISION = "1"
_EnumT = TypeVar("_EnumT", bound=Enum)


def _mapping(
    value: object,
    *,
    path: str,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, object]:
    """Return one strict string-keyed mapping with an exact field set."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping.")
    if not all(type(key) is str for key in value):
        raise TypeError(f"{path} keys must be exact strings.")
    missing = sorted(required.difference(value))
    if missing:
        raise ValueError(f"{path} is missing required fields: {missing}.")
    unexpected = sorted(set(value).difference(required | optional))
    if unexpected:
        raise ValueError(f"{path} contains unsupported fields: {unexpected}.")
    return value


def _sequence(value: object, *, path: str) -> tuple[object, ...]:
    """Return one independently owned non-string sequence."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{path} must be a sequence.")
    return tuple(value)


def _identifier(value: object, *, path: str) -> str:
    """Return one non-empty exact string without outer whitespace."""
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{path} must be a non-empty string without outer whitespace.")
    return value


def _optional_identifier(value: object, *, path: str) -> str | None:
    """Return one optional exact identifier."""
    if value is None:
        return None
    return _identifier(value, path=path)


def _identifier_tuple(value: object, *, path: str) -> tuple[str, ...]:
    """Return one duplicate-free tuple of identifiers."""
    values = tuple(
        _identifier(item, path=f"{path}[{index}]")
        for index, item in enumerate(_sequence(value, path=path))
    )
    if len(set(values)) != len(values):
        raise ValueError(f"{path} must not contain duplicates.")
    return values


def _integer(
    value: object,
    *,
    path: str,
    minimum: int,
    maximum: int | None = None,
) -> int:
    """Return one exact integer within configured bounds."""
    if type(value) is not int or value < minimum:
        raise ValueError(f"{path} must be an integer of at least {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{path} must be an integer of at most {maximum}.")
    return value


def _real(
    value: object,
    *,
    path: str,
    minimum: float = -math.inf,
    maximum: float = math.inf,
    strict_minimum: bool = False,
) -> float:
    """Return one finite real value within configured bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{path} must be a finite number.")
    normalized = float(value)
    below = normalized <= minimum if strict_minimum else normalized < minimum
    if not math.isfinite(normalized) or below or normalized > maximum:
        lower = "greater than" if strict_minimum else "at least"
        raise ValueError(
            f"{path} must be finite, {lower} {minimum}, and at most {maximum}."
        )
    return normalized


def _boolean(value: object, *, path: str) -> bool:
    """Return one exact boolean."""
    if type(value) is not bool:
        raise TypeError(f"{path} must be a bool.")
    return value


def _finite_tuple(
    value: object,
    *,
    path: str,
    expected_length: int | None = None,
) -> tuple[float, ...]:
    """Return one non-empty tuple of finite real values."""
    normalized = tuple(
        _real(item, path=f"{path}[{index}]")
        for index, item in enumerate(_sequence(value, path=path))
    )
    if not normalized:
        raise ValueError(f"{path} must not be empty.")
    if expected_length is not None and len(normalized) != expected_length:
        raise ValueError(f"{path} must contain exactly {expected_length} values.")
    return normalized


def _enum(value: object, enum_type: type[_EnumT], *, path: str) -> _EnumT:
    """Decode one exact string-backed enum value."""
    selected = _identifier(value, path=path)
    try:
        return enum_type(selected)
    except ValueError as exc:
        choices = [item.value for item in enum_type]
        raise ValueError(f"{path} must be one of {choices}, got {selected!r}.") from exc


def _pose_matrix(value: object, *, path: str) -> tuple[float, ...]:
    """Decode a legacy flat transform or an explicit position/orientation pair.

    Matrix rotations retain the authored numbers without orthogonalization.
    Compact quaternions use the same XYZW convention as program pose targets.
    Legacy tuples and explicit matrix coefficients retain the exact numerical
    values used by registration identity.
    """
    if not isinstance(value, Mapping):
        return _finite_tuple(value, path=path, expected_length=16)
    config = _mapping(
        value,
        path=path,
        required=frozenset({"position"}),
        optional=frozenset({"quaternion_xyzw", "rotation_matrix"}),
    )
    if ("quaternion_xyzw" in config) == ("rotation_matrix" in config):
        raise ValueError(
            f"{path} must select exactly one of quaternion_xyzw or rotation_matrix."
        )
    position = _finite_tuple(
        config["position"], path=f"{path}.position", expected_length=3
    )
    if "quaternion_xyzw" in config:
        import torch

        from embodichain.utils.math import xyz_quat_to_4x4_matrix

        quaternion = _finite_tuple(
            config["quaternion_xyzw"],
            path=f"{path}.quaternion_xyzw",
            expected_length=4,
        )
        norm = math.hypot(*quaternion)
        if not math.isfinite(norm) or norm == 0.0:
            raise ValueError(f"{path}.quaternion_xyzw must have a finite nonzero norm.")
        normalized = tuple(component / norm for component in quaternion)
        matrix = xyz_quat_to_4x4_matrix(
            torch.tensor([position + normalized], dtype=torch.float64, device="cpu")
        )[0].tolist()
        for row in range(3):
            for column in range(3):
                if matrix[row][column] == 0.0:
                    matrix[row][column] = 0.0
    else:
        rows = _sequence(config["rotation_matrix"], path=f"{path}.rotation_matrix")
        if len(rows) != 3:
            raise ValueError(f"{path}.rotation_matrix must have shape (3, 3).")
        rotation = [
            _finite_tuple(row, path=f"{path}.rotation_matrix[{i}]", expected_length=3)
            for i, row in enumerate(rows)
        ]
        matrix = [list(row) + [position[i]] for i, row in enumerate(rotation)]
        matrix.append([0.0, 0.0, 0.0, 1.0])
    return _geometry_pose(matrix, path=path)


def _nested_identifier_mapping(
    value: object,
    *,
    path: str,
) -> dict[str, dict[str, str]]:
    """Decode one two-level identifier mapping."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping.")
    result: dict[str, dict[str, str]] = {}
    for key, nested_value in value.items():
        outer_key = _identifier(key, path=f"{path} keys")
        if not isinstance(nested_value, Mapping):
            raise TypeError(f"{path}.{outer_key} must be a mapping.")
        nested: dict[str, str] = {}
        for nested_key, item in nested_value.items():
            slot_id = _identifier(nested_key, path=f"{path}.{outer_key} keys")
            nested[slot_id] = _identifier(
                item,
                path=f"{path}.{outer_key}.{slot_id}",
            )
        result[outer_key] = nested
    return result


def _identifier_mapping(value: object, *, path: str) -> dict[str, str]:
    """Decode one identifier-to-identifier mapping."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping.")
    return {
        _identifier(key, path=f"{path} keys"): _identifier(
            item,
            path=f"{path}.{key}",
        )
        for key, item in value.items()
    }


def _resolve_simulation_uid(config: Mapping[str, object], *, path: str) -> str:
    """Resolve an optional native UID without accepting explicit invalid values."""
    entity_id = _identifier(config["entity_id"], path=f"{path}.entity_id")
    return _identifier(
        config.get("simulation_uid", entity_id), path=f"{path}.simulation_uid"
    )


def _decode_scene_entity_common(
    config: Mapping[str, object],
    *,
    path: str,
) -> dict[str, object]:
    """Decode fields shared by simulation root entities."""
    entity_id = _identifier(config["entity_id"], path=f"{path}.entity_id")
    return {
        "entity_id": entity_id,
        "simulation_uid": _resolve_simulation_uid(config, path=path),
        "aliases": _identifier_tuple(config.get("aliases", ()), path=f"{path}.aliases"),
        "dynamics": _enum(
            config.get("dynamics", SceneDynamics.UNKNOWN.value),
            SceneDynamics,
            path=f"{path}.dynamics",
        ),
        "collision_role": _enum(
            config.get("collision_role", SceneCollisionRole.NONE.value),
            SceneCollisionRole,
            path=f"{path}.collision_role",
        ),
        "semantic_type": _optional_identifier(
            config.get("semantic_type"),
            path=f"{path}.semantic_type",
        ),
    }


def _decode_rigid_object(value: object, *, path: str) -> SimulationRigidObjectBinding:
    """Decode one configured rigid-object binding."""
    config = _mapping(
        value,
        path=path,
        required=frozenset({"entity_id"}),
        optional=frozenset(
            {
                "simulation_uid",
                "aliases",
                "dynamics",
                "collision_role",
                "semantic_type",
                "default_grasp_affordance",
                "affordances",
            }
        ),
    )
    return SimulationRigidObjectBinding(
        **_decode_scene_entity_common(config, path=path),
        default_grasp_affordance=_optional_identifier(
            config.get("default_grasp_affordance"),
            path=f"{path}.default_grasp_affordance",
        ),
    )


def _decode_articulation(
    value: object,
    *,
    path: str,
) -> SimulationArticulationBinding:
    """Decode one configured articulation binding."""
    config = _mapping(
        value,
        path=path,
        required=frozenset({"entity_id"}),
        optional=frozenset(
            {
                "simulation_uid",
                "aliases",
                "dynamics",
                "collision_role",
                "semantic_type",
                "affordances",
            }
        ),
    )
    return SimulationArticulationBinding(
        **_decode_scene_entity_common(config, path=path)
    )


def _decode_rigidized_articulation(
    value: object,
    *,
    path: str,
) -> SimulationRigidizedArticulationObjectBinding:
    """Decode one locked native articulation exposed as a semantic object."""
    config = _mapping(
        value,
        path=path,
        required=frozenset({"entity_id", "locked_qpos"}),
        optional=frozenset(
            {
                "simulation_uid",
                "aliases",
                "dynamics",
                "collision_role",
                "semantic_type",
                "default_grasp_affordance",
                "joint_position_tolerance",
                "link_transform_tolerance",
                "affordances",
            }
        ),
    )
    raw_locked_qpos = config["locked_qpos"]
    if not isinstance(raw_locked_qpos, Mapping):
        raise TypeError(f"{path}.locked_qpos must be a mapping.")
    locked_qpos = {
        _identifier(name, path=f"{path}.locked_qpos keys"): _real(
            position,
            path=f"{path}.locked_qpos.{name}",
        )
        for name, position in raw_locked_qpos.items()
    }
    if not locked_qpos:
        raise ValueError(f"{path}.locked_qpos must not be empty.")
    common = _decode_scene_entity_common(config, path=path)
    if common["collision_role"] is not SceneCollisionRole.NONE:
        raise ValueError(
            f"{path} rigidized articulation collision_role must be 'none' in "
            "configured integrations; no planner collision geometry is available."
        )
    return SimulationRigidizedArticulationObjectBinding(
        **common,
        locked_qpos=locked_qpos,
        default_grasp_affordance=_optional_identifier(
            config.get("default_grasp_affordance"),
            path=f"{path}.default_grasp_affordance",
        ),
        joint_position_tolerance=_real(
            config.get("joint_position_tolerance", 1.0e-3),
            path=f"{path}.joint_position_tolerance",
            minimum=0.0,
            strict_minimum=True,
        ),
        link_transform_tolerance=_real(
            config.get("link_transform_tolerance", 1.0e-5),
            path=f"{path}.link_transform_tolerance",
            minimum=0.0,
            strict_minimum=True,
        ),
    )


def _decode_link(
    value: object,
    *,
    path: str,
) -> SimulationArticulationLinkBinding:
    """Decode one configured articulation-link binding."""
    config = _mapping(
        value,
        path=path,
        required=frozenset({"entity_id", "articulation_id", "native_link_name"}),
        optional=frozenset({"aliases", "dynamics", "semantic_type", "affordances"}),
    )
    return SimulationArticulationLinkBinding(
        entity_id=_identifier(config["entity_id"], path=f"{path}.entity_id"),
        articulation_id=_identifier(
            config["articulation_id"],
            path=f"{path}.articulation_id",
        ),
        native_link_name=_identifier(
            config["native_link_name"],
            path=f"{path}.native_link_name",
        ),
        aliases=_identifier_tuple(config.get("aliases", ()), path=f"{path}.aliases"),
        dynamics=_enum(
            config.get("dynamics", SceneDynamics.UNKNOWN.value),
            SceneDynamics,
            path=f"{path}.dynamics",
        ),
        semantic_type=_optional_identifier(
            config.get("semantic_type"),
            path=f"{path}.semantic_type",
        ),
    )


def _decode_grasp_calibration(
    config: Mapping[str, object], *, path: str
) -> dict[str, tuple[float, ...] | float]:
    """Decode explicitly declared rigid object-to-end-effector transforms."""
    values: dict[str, tuple[float, ...] | float] = {
        name: _pose_matrix(config[name], path=f"{path}.{name}")
        for name in ("pick_object_to_eef", "receive_object_to_eef")
        if name in config
    }
    if "pick_open_fraction" in config:
        values["pick_open_fraction"] = _real(
            config["pick_open_fraction"],
            path=f"{path}.pick_open_fraction",
            minimum=0.0,
            strict_minimum=True,
            maximum=1.0,
        )
    return values


def _decode_antipodal_grasp(
    value: object,
    *,
    object_id: str,
    path: str,
) -> AntipodalGraspAffordanceBinding:
    """Decode one configured antipodal grasp affordance."""
    config = _mapping(
        value,
        path=path,
        required=frozenset({"kind", "entity_id"}),
        optional=frozenset(
            {
                "native_name",
                "revision",
                "aliases",
                "relative_pose",
                "mesh_env_id",
                "internal_axis",
                "pick_object_to_eef",
                "receive_object_to_eef",
                "pick_open_fraction",
            }
        ),
    )
    entity_id = _identifier(config["entity_id"], path=f"{path}.entity_id")
    identity_pose = (
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    return AntipodalGraspAffordanceBinding(
        entity_id=entity_id,
        object_id=object_id,
        native_name=_identifier(
            config.get("native_name", entity_id),
            path=f"{path}.native_name",
        ),
        revision=_identifier(
            config.get("revision", _CONFIGURED_ANTIPODAL_GRASP_REVISION),
            path=f"{path}.revision",
        ),
        aliases=_identifier_tuple(config.get("aliases", ()), path=f"{path}.aliases"),
        relative_pose=(
            _pose_matrix(
                config["relative_pose"],
                path=f"{path}.relative_pose",
            )
            if "relative_pose" in config
            else identity_pose
        ),
        mesh_env_id=_integer(
            config.get("mesh_env_id", 0),
            path=f"{path}.mesh_env_id",
            minimum=0,
        ),
        internal_axis=(
            _finite_tuple(
                config["internal_axis"],
                path=f"{path}.internal_axis",
                expected_length=3,
            )
            if "internal_axis" in config
            else None
        ),
        **_decode_grasp_calibration(config, path=path),
    )


def _decode_rigidized_articulation_antipodal_grasp(
    value: object,
    *,
    object_id: str,
    path: str,
) -> RigidizedArticulationAntipodalGraspBinding:
    """Decode one link-backed grasp for a rigidized articulation object."""
    config = _mapping(
        value,
        path=path,
        required=frozenset({"kind", "entity_id", "grasp_link"}),
        optional=frozenset(
            {
                "native_name",
                "revision",
                "aliases",
                "relative_pose",
                "pick_object_to_eef",
                "receive_object_to_eef",
                "pick_open_fraction",
            }
        ),
    )
    grasp_link = _identifier(config["grasp_link"], path=f"{path}.grasp_link")
    identity_pose = (
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    return RigidizedArticulationAntipodalGraspBinding(
        entity_id=_identifier(config["entity_id"], path=f"{path}.entity_id"),
        object_id=object_id,
        grasp_link=grasp_link,
        native_name=_identifier(
            config.get("native_name", grasp_link),
            path=f"{path}.native_name",
        ),
        revision=_identifier(
            config.get("revision", _CONFIGURED_ANTIPODAL_GRASP_REVISION),
            path=f"{path}.revision",
        ),
        aliases=_identifier_tuple(config.get("aliases", ()), path=f"{path}.aliases"),
        relative_pose=(
            _pose_matrix(
                config["relative_pose"],
                path=f"{path}.relative_pose",
            )
            if "relative_pose" in config
            else identity_pose
        ),
        **_decode_grasp_calibration(config, path=path),
    )


def _decode_placement_affordance(
    value: object,
    *,
    parent_id: str,
    expected_kind: str,
    path: str,
    binding_type: (
        type[SupportSurfaceAffordanceBinding] | type[ContainerAffordanceBinding]
    ),
) -> SupportSurfaceAffordanceBinding | ContainerAffordanceBinding:
    """Decode one configured placement affordance."""
    optional = {
        "aliases",
        "object_target_pose",
        "object_target_frame",
        "minimum_confidence",
        "is_default",
    }
    optional.add("approach_clearance")
    if binding_type is ContainerAffordanceBinding:
        optional.add("release_clearance")
    else:
        optional.add("approach_object_axis")
    config = _mapping(
        value,
        path=path,
        required=frozenset({"kind", "entity_id", "native_name"}),
        optional=frozenset(optional),
    )
    kind = _identifier(config["kind"], path=f"{path}.kind")
    if kind != expected_kind:
        raise ValueError(f"{path}.kind must be {expected_kind!r}, got {kind!r}.")
    kwargs = {
        "entity_id": _identifier(config["entity_id"], path=f"{path}.entity_id"),
        "parent_id": parent_id,
        "native_name": _identifier(
            config["native_name"],
            path=f"{path}.native_name",
        ),
        "aliases": _identifier_tuple(
            config.get("aliases", ()),
            path=f"{path}.aliases",
        ),
        "minimum_confidence": _real(
            config.get("minimum_confidence", 0.0),
            path=f"{path}.minimum_confidence",
            minimum=0.0,
            maximum=1.0,
        ),
        "is_default": _boolean(
            config.get("is_default", False),
            path=f"{path}.is_default",
        ),
        "object_target_frame": _identifier(
            config.get("object_target_frame", "parent"),
            path=f"{path}.object_target_frame",
        ),
    }
    if "object_target_pose" in config:
        kwargs["object_target_pose"] = _pose_matrix(
            config["object_target_pose"],
            path=f"{path}.object_target_pose",
        )
    if binding_type is ContainerAffordanceBinding:
        kwargs["release_clearance"] = _real(
            config.get("release_clearance", 0.0),
            path=f"{path}.release_clearance",
            minimum=0.0,
        )
    if "approach_clearance" in config:
        kwargs["approach_clearance"] = _real(
            config["approach_clearance"], path=f"{path}.approach_clearance", minimum=0.0
        )
    if "approach_object_axis" in config:
        kwargs["approach_object_axis"] = config["approach_object_axis"]
    return binding_type(**kwargs)


def _decode_entity_affordance(
    value: object,
    *,
    parent_id: str,
    parent_category: str,
    path: str,
) -> (
    AntipodalGraspAffordanceBinding
    | RigidizedArticulationAntipodalGraspBinding
    | SupportSurfaceAffordanceBinding
    | ContainerAffordanceBinding
):
    """Decode one affordance nested under its owning scene entity."""
    common = _mapping(
        value,
        path=path,
        required=frozenset({"kind", "entity_id"}),
        optional=frozenset(
            {
                "native_name",
                "revision",
                "aliases",
                "relative_pose",
                "mesh_env_id",
                "internal_axis",
                "pick_object_to_eef",
                "receive_object_to_eef",
                "pick_open_fraction",
                "grasp_link",
                "object_target_pose",
                "object_target_frame",
                "minimum_confidence",
                "release_clearance",
                "approach_clearance",
                "approach_object_axis",
                "is_default",
            }
        ),
    )
    kind = _identifier(common["kind"], path=f"{path}.kind")
    if kind == "antipodal_grasp":
        if parent_category == "rigid_objects":
            return _decode_antipodal_grasp(
                value,
                object_id=parent_id,
                path=path,
            )
        if parent_category == "rigidized_articulations":
            return _decode_rigidized_articulation_antipodal_grasp(
                value,
                object_id=parent_id,
                path=path,
            )
        raise ValueError(
            f"{path}.kind {kind!r} is supported only under a rigid object or "
            "rigidized articulation."
        )
    if kind == "support_surface":
        return _decode_placement_affordance(
            value,
            parent_id=parent_id,
            expected_kind="support_surface",
            path=path,
            binding_type=SupportSurfaceAffordanceBinding,
        )
    if kind == "container":
        return _decode_placement_affordance(
            value,
            parent_id=parent_id,
            expected_kind="container",
            path=path,
            binding_type=ContainerAffordanceBinding,
        )
    raise ValueError(
        f"{path}.kind must be one of "
        "['antipodal_grasp', 'support_surface', 'container'], "
        f"got {kind!r}."
    )


def _decode_entity_affordances(
    value: object,
    *,
    parent_id: str,
    parent_category: str,
    path: str,
) -> tuple[
    AntipodalGraspAffordanceBinding
    | RigidizedArticulationAntipodalGraspBinding
    | SupportSurfaceAffordanceBinding
    | ContainerAffordanceBinding,
    ...,
]:
    """Decode all affordances nested under one validated scene entity."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping.")
    return tuple(
        _decode_entity_affordance(
            affordance_value,
            parent_id=parent_id,
            parent_category=parent_category,
            path=f"{path}.affordances[{index}]",
        )
        for index, affordance_value in enumerate(
            _sequence(
                value.get("affordances", ()),
                path=f"{path}.affordances",
            )
        )
    )


def _decode_scene(value: object) -> SimulationSceneBinding:
    """Decode one complete provider-free simulation scene binding."""
    path = "integration.scene"
    config = _mapping(
        value,
        path=path,
        required=frozenset({"registry_id"}),
        optional=frozenset(
            {
                "rigid_objects",
                "cables",
                "rigidized_articulations",
                "articulations",
                "links",
                "collision_world_mode",
            }
        ),
    )

    from .simulation.bindings import _SimulationCableBinding

    cables = []
    for index, value in enumerate(
        _sequence(config.get("cables", ()), path=f"{path}.cables")
    ):
        item = _mapping(
            value,
            path=f"{path}.cables[{index}]",
            required=frozenset({"entity_id", "simulation_uid"}),
        )
        cables.append(
            _SimulationCableBinding(
                _identifier(item["entity_id"], path=path),
                _identifier(item["simulation_uid"], path=path),
            )
        )
    antipodal_grasps: list[AntipodalGraspAffordanceBinding] = []
    rigidized_articulation_grasps: list[RigidizedArticulationAntipodalGraspBinding] = []
    support_surfaces: list[SupportSurfaceAffordanceBinding] = []
    containers: list[ContainerAffordanceBinding] = []

    def decode_entities(field_name: str, decoder):
        bindings = []
        for index, item in enumerate(
            _sequence(config.get(field_name, ()), path=f"{path}.{field_name}")
        ):
            entity_path = f"{path}.{field_name}[{index}]"
            binding = decoder(item, path=entity_path)
            bindings.append(binding)
            for affordance in _decode_entity_affordances(
                item,
                parent_id=binding.entity_id,
                parent_category=field_name,
                path=entity_path,
            ):
                if isinstance(affordance, AntipodalGraspAffordanceBinding):
                    antipodal_grasps.append(affordance)
                elif isinstance(
                    affordance,
                    RigidizedArticulationAntipodalGraspBinding,
                ):
                    rigidized_articulation_grasps.append(affordance)
                elif isinstance(affordance, SupportSurfaceAffordanceBinding):
                    support_surfaces.append(affordance)
                elif isinstance(affordance, ContainerAffordanceBinding):
                    containers.append(affordance)
                else:
                    raise TypeError(
                        f"{entity_path}.affordances decoded an unsupported "
                        f"binding type {type(affordance).__name__}."
                    )
        return tuple(bindings)

    rigid_objects = decode_entities("rigid_objects", _decode_rigid_object)
    rigidized_articulations = decode_entities(
        "rigidized_articulations",
        _decode_rigidized_articulation,
    )
    articulations = decode_entities("articulations", _decode_articulation)
    links = decode_entities("links", _decode_link)

    return SimulationSceneBinding(
        registry_id=_identifier(config["registry_id"], path=f"{path}.registry_id"),
        rigid_objects=rigid_objects,
        cables=tuple(cables),
        rigidized_articulations=rigidized_articulations,
        articulations=articulations,
        links=links,
        antipodal_grasps=tuple(antipodal_grasps),
        rigidized_articulation_grasps=tuple(rigidized_articulation_grasps),
        support_surfaces=tuple(support_surfaces),
        containers=tuple(containers),
        collision_world_mode=(
            None
            if "collision_world_mode" not in config
            else _enum(
                config["collision_world_mode"],
                SceneCollisionWorldMode,
                path=f"{path}.collision_world_mode",
            )
        ),
    )


def _decode_endpoint(value: object, *, path: str) -> ControlPartEndpointBinding:
    """Decode one control-part endpoint binding."""
    config = _mapping(
        value,
        path=path,
        required=frozenset({"endpoint_id", "control_part", "capabilities"}),
        optional=frozenset({"command_preset"}),
    )
    return ControlPartEndpointBinding(
        endpoint_id=_identifier(config["endpoint_id"], path=f"{path}.endpoint_id"),
        control_part=_identifier(config["control_part"], path=f"{path}.control_part"),
        capabilities=frozenset(
            _identifier_tuple(config["capabilities"], path=f"{path}.capabilities")
        ),
        command_preset=_optional_identifier(
            config.get("command_preset"),
            path=f"{path}.command_preset",
        ),
    )


def _decode_resource(value: object, *, path: str) -> ControlPartResourceBinding:
    """Decode one control-part resource binding."""
    config = _mapping(
        value,
        path=path,
        required=frozenset({"resource_id", "endpoints"}),
        optional=frozenset({"members"}),
    )
    return ControlPartResourceBinding(
        resource_id=_identifier(config["resource_id"], path=f"{path}.resource_id"),
        endpoints=tuple(
            _decode_endpoint(item, path=f"{path}.endpoints[{index}]")
            for index, item in enumerate(
                _sequence(config["endpoints"], path=f"{path}.endpoints")
            )
        ),
        members=_identifier_tuple(config.get("members", ()), path=f"{path}.members"),
    )


def _decode_command_preset(
    value: object,
    *,
    path: str,
) -> ControlPartCommandPreset:
    """Decode one named control-part command preset."""
    config = _mapping(
        value,
        path=path,
        required=frozenset({"preset_id", "control_part", "commands"}),
    )
    commands_value = config["commands"]
    if not isinstance(commands_value, Mapping):
        raise TypeError(f"{path}.commands must be a mapping.")
    commands = {
        _identifier(command_id, path=f"{path}.commands keys"): _finite_tuple(
            positions,
            path=f"{path}.commands.{command_id}",
        )
        for command_id, positions in commands_value.items()
    }
    return ControlPartCommandPreset(
        preset_id=_identifier(config["preset_id"], path=f"{path}.preset_id"),
        control_part=_identifier(config["control_part"], path=f"{path}.control_part"),
        commands=commands,
    )


def _decode_skill_options(value: object, *, path: str) -> SkillOptions:
    """Decode one allowlisted atomic-skill option template."""
    if isinstance(value, Mapping) and value.get("kind") in {"twist", "open_door"}:
        from embodichain.lab.sim.atomic_skills import TwistOptions, OpenDoorOptions

        kind = value["kind"]
        fields = (
            {
                "hand_interp_steps",
                "twist_waypoint_count",
                "pre_grasp_distance",
                "twist_angle",
            }
            if kind == "twist"
            else {
                "hand_interp_steps",
                "door_waypoint_count",
                "approach_distance",
                "retract_distance",
                "joint_position_tolerance",
            }
        )
        config = _mapping(
            value, path=path, required=frozenset({"kind"}), optional=frozenset(fields)
        )
        kwargs = {}
        for name in fields & set(config):
            if name.endswith("steps") or name.endswith("count"):
                kwargs[name] = _integer(config[name], path=f"{path}.{name}", minimum=1)
            else:
                kwargs[name] = _real(
                    config[name],
                    path=f"{path}.{name}",
                    minimum=-math.inf if name == "twist_angle" else 0.0,
                )
        return (TwistOptions if kind == "twist" else OpenDoorOptions)(**kwargs)
    if isinstance(value, Mapping) and value.get("kind") == "execute_demo_skill":
        _mapping(value, path=path, required=frozenset({"kind"}))
        return SkillOptions()
    common = _mapping(
        value,
        path=path,
        required=frozenset({"kind"}),
        optional=frozenset(
            {
                "hand_interp_steps",
                "preserve_samples",
                "preserve_velocity_samples",
                "preserve_uncontrolled_joint_commands",
                "preserve_cartesian_samples",
                "hold_steps",
                "release",
                "release_at_target",
                "arm_selection",
                "maintain_source_grasp_command",
                "pickup_prefer_least_joint_motion_within_pair",
                "receive_prefer_least_joint_motion",
                "receive_prefer_least_joint_motion_within_pair",
                "use_target_as_exchange",
                "release_steps",
                "retreat_distance",
                "retreat_steps",
                "receive_pick_object_part",
                "pickup_approach_tolerance_deg",
                "receive_approach_tolerance_deg",
                "grasp_retract_distance",
                "paired_object_to_eef",
                "approach_fraction",
                "object_motion_keyframes",
                "grasp_settle_steps",
                "release_settle_steps",
                "release_settle_duration",
                "pick_object_part",
                "lift_height",
                "approach_lift_height",
                "pre_grasp_distance",
                "initial_lift_height",
                "lift_retract_fraction",
                "prefer_least_joint_motion",
                "prefer_least_joint_motion_within_pair",
                "least_motion_candidates",
                "grasp_variant",
                "joint_motion_weights",
                "grasp_commit_fraction",
                "approach_direction",
                "left_to_right_arm_direction",
                "middle_empty_ratio",
                "grasp_seed",
                "approach_alignment_max_angle",
                "obj_upright_direction",
                "rotate_upright",
                "grasp_frame_to_eef",
                "fixed_object_to_eef",
                "max_approach_retract_z",
                "cartesian_waypoint_count",
                "cartesian_approach",
                "retract_along_grasp_axis",
                "preserve_current_object_orientation",
                "direction",
                "approach_distance",
                "press_distance",
                "press_position",
                "tool_axis",
                "contact_roll_alternatives",
                "translation_distance",
                "preshape_fraction",
                "approach_along_grasp_axis",
                "cartesian_lift",
                "release_retreat_distance",
                "push_approach_offset",
                "rotate_angle",
                "dwell_duration",
                "rotation_duration",
                "mouth_height",
                "max_mouth_height",
                "stream_offset",
                "clearance",
                "max_rotation_step",
                "approach_height",
                "retract_height",
                "contact_distance",
                "push_overshoot",
                "completion_tolerance",
                "object_contact_offset",
                "support_frame_planar_contact_offset",
                "contact_frame_to_eef",
                "tool_calibrations",
                "target_axis",
            }
        ),
    )
    kind = _identifier(common["kind"], path=f"{path}.kind")
    if kind in {"axis_align", "pick_up"}:
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind"}),
            optional=frozenset(
                {
                    "hand_interp_steps",
                    "grasp_settle_steps",
                    "pick_object_part",
                    "lift_height",
                    "pre_grasp_distance",
                    "grasp_commit_fraction",
                    "approach_direction",
                    "approach_alignment_max_angle",
                    "obj_upright_direction",
                    "rotate_upright",
                    "grasp_frame_to_eef",
                    "fixed_object_to_eef",
                    *(
                        (
                            "approach_along_grasp_axis",
                            "initial_lift_height",
                            "lift_retract_fraction",
                            "cartesian_lift",
                            "prefer_least_joint_motion",
                            "prefer_least_joint_motion_within_pair",
                            "grasp_variant",
                            "least_motion_candidates",
                            "joint_motion_weights",
                        )
                        if kind == "pick_up"
                        else ()
                    ),
                    *(("target_axis",) if kind == "axis_align" else ()),
                }
            ),
        )
        kwargs: dict[str, object] = {}
        if "grasp_variant" in config:
            kwargs["grasp_variant"] = _identifier(
                config["grasp_variant"], path=f"{path}.grasp_variant"
            )
        if "cartesian_lift" in config:
            kwargs["cartesian_lift"] = _boolean(
                config["cartesian_lift"], path=f"{path}.cartesian_lift"
            )
        for name in (
            "prefer_least_joint_motion",
            "prefer_least_joint_motion_within_pair",
        ):
            if name in config:
                kwargs[name] = _boolean(config[name], path=f"{path}.{name}")
        if "least_motion_candidates" in config:
            kwargs["least_motion_candidates"] = _integer(
                config["least_motion_candidates"],
                path=f"{path}.least_motion_candidates",
                minimum=1,
            )
        if "joint_motion_weights" in config:
            kwargs["joint_motion_weights"] = tuple(
                _real(
                    weight,
                    path=f"{path}.joint_motion_weights[{index}]",
                    minimum=0.0,
                )
                for index, weight in enumerate(
                    # An empty list keeps every joint weight at 1, as in PickUpOptions.
                    _sequence(
                        config["joint_motion_weights"],
                        path=f"{path}.joint_motion_weights",
                    )
                )
            )
        if "approach_along_grasp_axis" in config:
            kwargs["approach_along_grasp_axis"] = _boolean(
                config["approach_along_grasp_axis"],
                path=f"{path}.approach_along_grasp_axis",
            )
        if "hand_interp_steps" in config:
            kwargs["hand_interp_steps"] = _integer(
                config["hand_interp_steps"],
                path=f"{path}.hand_interp_steps",
                minimum=1,
            )
        if "grasp_settle_steps" in config:
            kwargs["grasp_settle_steps"] = _integer(
                config["grasp_settle_steps"],
                path=f"{path}.grasp_settle_steps",
                minimum=0,
            )
        if "pick_object_part" in config:
            kwargs["pick_object_part"] = _identifier(
                config["pick_object_part"],
                path=f"{path}.pick_object_part",
            )
        for field_name in (
            "lift_height",
            "pre_grasp_distance",
            "initial_lift_height",
            "lift_retract_fraction",
        ):
            if field_name in config:
                kwargs[field_name] = _real(
                    config[field_name],
                    path=f"{path}.{field_name}",
                    minimum=0.0,
                )
        if "grasp_commit_fraction" in config:
            kwargs["grasp_commit_fraction"] = _real(
                config["grasp_commit_fraction"],
                path=f"{path}.grasp_commit_fraction",
                minimum=0.0,
                maximum=1.0,
            )
        if "approach_direction" in config:
            import torch

            kwargs["approach_direction"] = torch.tensor(
                _finite_tuple(
                    config["approach_direction"],
                    path=f"{path}.approach_direction",
                    expected_length=3,
                ),
                dtype=torch.float32,
            )
        if "approach_alignment_max_angle" in config:
            kwargs["approach_alignment_max_angle"] = _real(
                config["approach_alignment_max_angle"],
                path=f"{path}.approach_alignment_max_angle",
                minimum=0.0,
                maximum=math.pi / 2,
            )
        if "obj_upright_direction" in config:
            import torch

            kwargs["obj_upright_direction"] = torch.tensor(
                _finite_tuple(
                    config["obj_upright_direction"],
                    path=f"{path}.obj_upright_direction",
                    expected_length=3,
                ),
                dtype=torch.float32,
            )
        if "rotate_upright" in config:
            kwargs["rotate_upright"] = _real(
                config["rotate_upright"],
                path=f"{path}.rotate_upright",
            )
        if "grasp_frame_to_eef" in config:
            import torch

            kwargs["grasp_frame_to_eef"] = torch.tensor(
                _pose_matrix(
                    config["grasp_frame_to_eef"],
                    path=f"{path}.grasp_frame_to_eef",
                ),
                dtype=torch.float32,
            ).reshape(4, 4)
        if "fixed_object_to_eef" in config:
            import torch

            kwargs["fixed_object_to_eef"] = torch.tensor(
                _pose_matrix(
                    config["fixed_object_to_eef"],
                    path=f"{path}.fixed_object_to_eef",
                ),
                dtype=torch.float32,
            ).reshape(4, 4)
        if kind == "axis_align":
            if "target_axis" in config:
                import torch

                kwargs["target_axis"] = torch.tensor(
                    _finite_tuple(
                        config["target_axis"],
                        path=f"{path}.target_axis",
                        expected_length=3,
                    ),
                    dtype=torch.float32,
                )
            return AxisAlignOptions(**kwargs)
        return PickUpOptions(**kwargs)
    if kind == "place":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind"}),
            optional=frozenset(
                {
                    "hand_interp_steps",
                    "release_settle_steps",
                    "release_settle_duration",
                    "lift_height",
                    "approach_lift_height",
                    "max_approach_retract_z",
                    "cartesian_waypoint_count",
                    "cartesian_approach",
                    "retract_along_grasp_axis",
                    "preserve_current_object_orientation",
                }
            ),
        )
        kwargs = {}
        if "retract_along_grasp_axis" in config:
            kwargs["retract_along_grasp_axis"] = _boolean(
                config["retract_along_grasp_axis"],
                path=f"{path}.retract_along_grasp_axis",
            )
        if "cartesian_approach" in config:
            kwargs["cartesian_approach"] = _boolean(
                config["cartesian_approach"], path=f"{path}.cartesian_approach"
            )
        if "hand_interp_steps" in config:
            kwargs["hand_interp_steps"] = _integer(
                config["hand_interp_steps"],
                path=f"{path}.hand_interp_steps",
                minimum=1,
            )
        if "release_settle_steps" in config:
            kwargs["release_settle_steps"] = _integer(
                config["release_settle_steps"],
                path=f"{path}.release_settle_steps",
                minimum=0,
            )
        if "release_settle_duration" in config:
            kwargs["release_settle_duration"] = _real(
                config["release_settle_duration"],
                path=f"{path}.release_settle_duration",
                minimum=0.0,
            )
        if "lift_height" in config:
            kwargs["lift_height"] = _real(
                config["lift_height"],
                path=f"{path}.lift_height",
                minimum=0.0,
            )
        if "approach_lift_height" in config:
            kwargs["approach_lift_height"] = _real(
                config["approach_lift_height"],
                path=f"{path}.approach_lift_height",
                minimum=0.0,
            )
        if "max_approach_retract_z" in config:
            kwargs["max_approach_retract_z"] = _real(
                config["max_approach_retract_z"],
                path=f"{path}.max_approach_retract_z",
            )
        if "cartesian_waypoint_count" in config:
            kwargs["cartesian_waypoint_count"] = _integer(
                config["cartesian_waypoint_count"],
                path=f"{path}.cartesian_waypoint_count",
                minimum=1,
            )
        if "preserve_current_object_orientation" in config:
            kwargs["preserve_current_object_orientation"] = _boolean(
                config["preserve_current_object_orientation"],
                path=f"{path}.preserve_current_object_orientation",
            )
        return PlaceOptions(**kwargs)
    if kind == "move_held_object":
        _mapping(value, path=path, required=frozenset({"kind"}))
        return MoveHeldObjectOptions()
    if kind == "observed_cartesian_control":
        _mapping(value, path=path, required=frozenset({"kind"}))
        return SkillOptions()
    if kind == "move_joints":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind"}),
            optional=frozenset(
                {
                    "preserve_samples",
                    "preserve_velocity_samples",
                    "preserve_uncontrolled_joint_commands",
                }
            ),
        )
        return MoveJointsOptions(
            preserve_samples=_boolean(config.get("preserve_samples", False), path=path),
            preserve_velocity_samples=_boolean(
                config.get("preserve_velocity_samples", False), path=path
            ),
            preserve_uncontrolled_joint_commands=_boolean(
                config.get("preserve_uncontrolled_joint_commands", False),
                path=f"{path}.preserve_uncontrolled_joint_commands",
            ),
        )
    if kind == "move_end_effector":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind"}),
            optional=frozenset({"preserve_cartesian_samples"}),
        )
        return MoveEndEffectorOptions(
            preserve_cartesian_samples=_boolean(
                config.get("preserve_cartesian_samples", False), path=path
            )
        )
    if kind == "coordinated_placement":
        _mapping(value, path=path, required=frozenset({"kind"}), optional=frozenset())
        return CoordinatedPlacementOptions(release=False)
    if kind == "coordinated_pickment":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind"}),
            optional=frozenset(
                {
                    "approach_fraction",
                    "paired_object_to_eef",
                    "object_motion_keyframes",
                    "pre_grasp_distance",
                    "lift_height",
                    "hand_interp_steps",
                    "hold_steps",
                    "release",
                    "release_steps",
                    "retreat_distance",
                    "retreat_steps",
                    "approach_direction",
                    "left_to_right_arm_direction",
                    "middle_empty_ratio",
                    "grasp_seed",
                }
            ),
        )
        kwargs: dict[str, object] = {}
        for field_name in (
            "object_motion_keyframes",
            "hand_interp_steps",
            "hold_steps",
            "release_steps",
            "retreat_steps",
            "grasp_seed",
        ):
            if field_name in config:
                kwargs[field_name] = _integer(
                    config[field_name],
                    path=f"{path}.{field_name}",
                    minimum=(2 if field_name == "object_motion_keyframes" else 0),
                )
        for field_name in (
            "pre_grasp_distance",
            "lift_height",
            "retreat_distance",
            "approach_fraction",
            "middle_empty_ratio",
        ):
            if field_name in config:
                kwargs[field_name] = _real(
                    config[field_name],
                    path=f"{path}.{field_name}",
                    minimum=0.0,
                    maximum=(1.0 if field_name == "middle_empty_ratio" else math.inf),
                )
        if "release" in config:
            kwargs["release"] = _boolean(
                config["release"],
                path=f"{path}.release",
            )
        import torch

        for field_name in ("approach_direction", "left_to_right_arm_direction"):
            if field_name in config:
                kwargs[field_name] = torch.tensor(
                    _finite_tuple(
                        config[field_name],
                        path=f"{path}.{field_name}",
                        expected_length=3,
                    ),
                    dtype=torch.float32,
                )
        if "paired_object_to_eef" in config:
            kwargs["paired_object_to_eef"] = torch.tensor(
                [
                    _finite_tuple(
                        v, path=f"{path}.paired_object_to_eef", expected_length=16
                    )
                    for v in _sequence(config["paired_object_to_eef"], path=path)
                ],
                dtype=torch.float32,
            ).reshape(-1, 4, 4)
        return CoordinatedPickmentOptions(**kwargs)
    if kind == "pour":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind"}),
            optional=frozenset(
                {
                    "rotate_angle",
                    "dwell_duration",
                    "rotation_duration",
                    "mouth_height",
                    "max_mouth_height",
                    "stream_offset",
                    "clearance",
                    "approach_distance",
                    "max_rotation_step",
                }
            ),
        )
        kwargs = {}
        if "rotate_angle" in config:
            kwargs["rotate_angle"] = _real(
                config["rotate_angle"],
                path=f"{path}.rotate_angle",
            )
        if "dwell_duration" in config:
            kwargs["dwell_duration"] = _real(
                config["dwell_duration"],
                path=f"{path}.dwell_duration",
                minimum=0.0,
            )
        if "rotation_duration" in config:
            kwargs["rotation_duration"] = _real(
                config["rotation_duration"],
                path=f"{path}.rotation_duration",
                minimum=0.0,
                strict_minimum=True,
            )
        for field_name in (
            "mouth_height",
            "max_mouth_height",
            "stream_offset",
            "clearance",
            "approach_distance",
            "max_rotation_step",
        ):
            if field_name in config:
                kwargs[field_name] = _real(
                    config[field_name], path=f"{path}.{field_name}"
                )
        return PourOptions(**kwargs)
    if kind == "push_object":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind"}),
            optional=frozenset(
                {
                    "hand_interp_steps",
                    "approach_height",
                    "retract_height",
                    "contact_distance",
                    "push_overshoot",
                    "completion_tolerance",
                    "object_contact_offset",
                    "support_frame_planar_contact_offset",
                    "contact_frame_to_eef",
                    "tool_calibrations",
                }
            ),
        )
        kwargs: dict[str, object] = {}
        if "hand_interp_steps" in config:
            kwargs["hand_interp_steps"] = _integer(
                config["hand_interp_steps"],
                path=f"{path}.hand_interp_steps",
                minimum=1,
            )
        for field_name in (
            "approach_height",
            "retract_height",
            "contact_distance",
            "push_overshoot",
            "completion_tolerance",
        ):
            if field_name in config:
                kwargs[field_name] = _real(
                    config[field_name],
                    path=f"{path}.{field_name}",
                    minimum=0.0,
                )
        if "object_contact_offset" in config:
            import torch

            kwargs["object_contact_offset"] = torch.tensor(
                _finite_tuple(
                    config["object_contact_offset"],
                    path=f"{path}.object_contact_offset",
                    expected_length=3,
                ),
                dtype=torch.float32,
            )
        if "support_frame_planar_contact_offset" in config:
            import torch

            kwargs["support_frame_planar_contact_offset"] = torch.tensor(
                _finite_tuple(
                    config["support_frame_planar_contact_offset"],
                    path=f"{path}.support_frame_planar_contact_offset",
                    expected_length=3,
                ),
                dtype=torch.float32,
            )
        if "contact_frame_to_eef" in config:
            import torch

            kwargs["contact_frame_to_eef"] = torch.tensor(
                _pose_matrix(
                    config["contact_frame_to_eef"],
                    path=f"{path}.contact_frame_to_eef",
                ),
                dtype=torch.float32,
            ).reshape(4, 4)
        if "tool_calibrations" in config:
            import torch

            calibrations: list[PushObjectToolCalibration] = []
            for index, item in enumerate(
                _sequence(
                    config["tool_calibrations"],
                    path=f"{path}.tool_calibrations",
                )
            ):
                calibration_path = f"{path}.tool_calibrations[{index}]"
                calibration = _mapping(
                    item,
                    path=calibration_path,
                    required=frozenset({"control_part", "contact_frame_to_eef"}),
                    optional=frozenset({"contact_distance"}),
                )
                calibrations.append(
                    PushObjectToolCalibration(
                        control_part=_identifier(
                            calibration["control_part"],
                            path=f"{calibration_path}.control_part",
                        ),
                        contact_frame_to_eef=torch.tensor(
                            _pose_matrix(
                                calibration["contact_frame_to_eef"],
                                path=f"{calibration_path}.contact_frame_to_eef",
                            ),
                            dtype=torch.float32,
                        ).reshape(4, 4),
                        contact_distance=(
                            None
                            if "contact_distance" not in calibration
                            else _real(
                                calibration["contact_distance"],
                                path=f"{calibration_path}.contact_distance",
                                minimum=0.0,
                            )
                        ),
                    )
                )
            kwargs["tool_calibrations"] = tuple(calibrations)
        return PushObjectOptions(**kwargs)
    if kind == "press":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind"}),
            optional=frozenset(
                {
                    "hand_interp_steps",
                    "approach_distance",
                    "press_distance",
                    "press_position",
                    "tool_axis",
                    "contact_roll_alternatives",
                }
            ),
        )
        kwargs = {}
        if "hand_interp_steps" in config:
            kwargs["hand_interp_steps"] = _integer(
                config["hand_interp_steps"], path=f"{path}.hand_interp_steps", minimum=1
            )
        for name in ("approach_distance", "press_distance"):
            if name in config:
                kwargs[name] = _real(
                    config[name],
                    path=f"{path}.{name}",
                    minimum=0.0,
                    strict_minimum=name == "press_distance",
                )
        if "tool_axis" in config:
            kwargs["tool_axis"] = (
                None
                if config["tool_axis"] is None
                else _finite_tuple(
                    config["tool_axis"],
                    path=f"{path}.tool_axis",
                    expected_length=3,
                )
            )
        if "press_position" in config:
            kwargs["press_position"] = (
                None
                if config["press_position"] is None
                else _finite_tuple(
                    config["press_position"],
                    path=f"{path}.press_position",
                    expected_length=3,
                )
            )
        if "contact_roll_alternatives" in config:
            kwargs["contact_roll_alternatives"] = tuple(
                _real(
                    item,
                    path=f"{path}.contact_roll_alternatives[{index}]",
                    minimum=-math.pi,
                    maximum=math.pi,
                )
                for index, item in enumerate(
                    _sequence(
                        config["contact_roll_alternatives"],
                        path=f"{path}.contact_roll_alternatives",
                    )
                )
            )
        return PressOptions(**kwargs)

    if kind == "slide":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind"}),
            optional=frozenset(
                {
                    "direction",
                    "hand_interp_steps",
                    "approach_distance",
                    "translation_distance",
                    "preshape_fraction",
                    "approach_along_grasp_axis",
                    "release_retreat_distance",
                    "push_approach_offset",
                }
            ),
        )
        kwargs = {}
        if "direction" in config:
            kwargs["direction"] = _identifier(
                config["direction"],
                path=f"{path}.direction",
            )
        if "hand_interp_steps" in config:
            kwargs["hand_interp_steps"] = _integer(
                config["hand_interp_steps"],
                path=f"{path}.hand_interp_steps",
                minimum=1,
            )
        if "approach_distance" in config:
            kwargs["approach_distance"] = _real(
                config["approach_distance"],
                path=f"{path}.approach_distance",
                minimum=0.0,
            )
        if "translation_distance" in config:
            kwargs["translation_distance"] = _real(
                config["translation_distance"],
                path=f"{path}.translation_distance",
                minimum=0.0,
                strict_minimum=True,
            )
        for name in ("preshape_fraction", "release_retreat_distance"):
            if name in config:
                kwargs[name] = _real(config[name], path=f"{path}.{name}", minimum=0.0)
        if "approach_along_grasp_axis" in config:
            kwargs["approach_along_grasp_axis"] = _boolean(
                config["approach_along_grasp_axis"],
                path=f"{path}.approach_along_grasp_axis",
            )
        if "push_approach_offset" in config:
            kwargs["push_approach_offset"] = _finite_tuple(
                config["push_approach_offset"],
                path=f"{path}.push_approach_offset",
                expected_length=3,
            )
        return SlideOptions(**kwargs)
    if kind == "hand_over":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind"}),
            optional=frozenset(
                {
                    "pre_grasp_distance",
                    "grasp_retract_distance",
                    "lift_height",
                    "hand_interp_steps",
                    "hold_steps",
                    "retreat_distance",
                    "retreat_steps",
                    "receive_pick_object_part",
                    "pickup_approach_tolerance_deg",
                    "receive_approach_tolerance_deg",
                    "release_at_target",
                    "arm_selection",
                    "maintain_source_grasp_command",
                    "pickup_prefer_least_joint_motion_within_pair",
                    "receive_prefer_least_joint_motion",
                    "receive_prefer_least_joint_motion_within_pair",
                    "use_target_as_exchange",
                }
            ),
        )
        kwargs = {}
        for field_name in (
            "grasp_retract_distance",
            "pre_grasp_distance",
            "lift_height",
            "retreat_distance",
        ):
            if field_name in config:
                kwargs[field_name] = _real(
                    config[field_name],
                    path=f"{path}.{field_name}",
                    minimum=0.0,
                )
        if "hand_interp_steps" in config:
            kwargs["hand_interp_steps"] = _integer(
                config["hand_interp_steps"],
                path=f"{path}.hand_interp_steps",
                minimum=1,
            )
        for field_name in ("hold_steps", "retreat_steps"):
            if field_name in config:
                kwargs[field_name] = _integer(
                    config[field_name],
                    path=f"{path}.{field_name}",
                    minimum=0 if field_name == "hold_steps" else 2,
                )
        for name in ("pickup_approach_tolerance_deg", "receive_approach_tolerance_deg"):
            if name in config:
                kwargs[name] = _real(
                    config[name], path=f"{path}.{name}", minimum=0.0, maximum=180.0
                )
        if "receive_pick_object_part" in config:
            kwargs["receive_pick_object_part"] = _identifier(
                config["receive_pick_object_part"],
                path=f"{path}.receive_pick_object_part",
            )
        if "release_at_target" in config:
            kwargs["release_at_target"] = _boolean(
                config["release_at_target"],
                path=f"{path}.release_at_target",
            )
        if "arm_selection" in config:
            kwargs["arm_selection"] = _identifier(
                config["arm_selection"],
                path=f"{path}.arm_selection",
            )
        for name in (
            "maintain_source_grasp_command",
            "pickup_prefer_least_joint_motion_within_pair",
            "receive_prefer_least_joint_motion",
            "receive_prefer_least_joint_motion_within_pair",
            "use_target_as_exchange",
        ):
            if name in config:
                kwargs[name] = _boolean(config[name], path=f"{path}.{name}")
        return HandOverOptions(**kwargs)
    raise ValueError(
        f"Unsupported {path}.kind {kind!r}; supported kinds are "
        "['twist', 'open_door', 'coordinated_placement', 'coordinated_pickment', 'hand_over', 'move_end_effector', 'move_held_object', "
        "'move_joints', "
        "'pick_up', 'place', 'pour', 'push_object', 'slide']."
    )


def _decode_motion_policy(value: object, *, path: str) -> MotionPolicy:
    """Decode one motion-generation policy."""
    config = _mapping(
        value,
        path=path,
        required=frozenset({"sample_count"}),
        optional=frozenset(
            {
                "strategy",
                "velocity_limit",
                "acceleration_limit",
                "dynamic_collision_mode",
                "velocity_targets",
                "plan_opts",
                "interpolation_mode",
                "interpolate_position_step",
                "ik_seed_mode",
                "phase_paths",
                "sample_count_retries",
                "segment_sample_count_retries",
                "segment_continuous_ik_recovery",
                "require_final_velocity",
                "final_velocity_rejection",
            }
        ),
    )
    sample_count = _integer(
        config["sample_count"], path=f"{path}.sample_count", minimum=2
    )
    kwargs: dict[str, object] = {
        "phase_paths": dict(config.get("phase_paths", {})),
        "strategy": _identifier(
            config.get("strategy", "ik_interp"),
            path=f"{path}.strategy",
        ),
        "velocity_targets": _identifier(
            config.get("velocity_targets", "auto"),
            path=f"{path}.velocity_targets",
        ),
        "sample_count": sample_count,
        "final_velocity_rejection": _identifier(
            config.get("final_velocity_rejection", "hold"),
            path=f"{path}.final_velocity_rejection",
        ),
        "require_final_velocity": _boolean(
            config.get("require_final_velocity", False),
            path=f"{path}.require_final_velocity",
        ),
        "sample_count_retries": tuple(
            _integer(item, path=f"{path}.sample_count_retries[{index}]", minimum=2)
            for index, item in enumerate(
                _sequence(
                    config.get("sample_count_retries", ()),
                    path=f"{path}.sample_count_retries",
                )
            )
        ),
        "segment_sample_count_retries": tuple(
            _integer(
                item, path=f"{path}.segment_sample_count_retries[{index}]", minimum=2
            )
            for index, item in enumerate(
                _sequence(
                    config.get("segment_sample_count_retries", ()),
                    path=f"{path}.segment_sample_count_retries",
                )
            )
        ),
        "segment_continuous_ik_recovery": _boolean(
            config.get("segment_continuous_ik_recovery", False),
            path=f"{path}.segment_continuous_ik_recovery",
        ),
        "interpolation_mode": _identifier(
            config.get("interpolation_mode", "adaptive"),
            path=f"{path}.interpolation_mode",
        ),
        "ik_seed_mode": _identifier(
            config.get("ik_seed_mode", "batched"), path=f"{path}.ik_seed_mode"
        ),
        "dynamic_collision_mode": _enum(
            config.get("dynamic_collision_mode", DynamicCollisionMode.AUTO.value),
            DynamicCollisionMode,
            path=f"{path}.dynamic_collision_mode",
        ),
    }
    for field_name in (
        "velocity_limit",
        "acceleration_limit",
        "interpolate_position_step",
    ):
        if field_name in config:
            kwargs[field_name] = (
                None
                if config[field_name] is None
                else _real(
                    config[field_name],
                    path=f"{path}.{field_name}",
                    minimum=0.0,
                    strict_minimum=True,
                )
            )
    if "plan_opts" in config:
        option_path = f"{path}.plan_opts"
        options = _mapping(
            config["plan_opts"],
            path=option_path,
            required=frozenset({"kind"}),
            optional=frozenset(
                {"stop_at_waypoints", "blend_tolerance", "collinearity_tolerance"}
            ),
        )
        if _identifier(options["kind"], path=f"{option_path}.kind") != "trapezoidal":
            raise ValueError(f"{option_path}.kind must be 'trapezoidal'.")
        plan_opts = TrapezoidalPlanOptions(
            sample_interval=sample_count,
            stop_at_waypoints=_boolean(
                options.get("stop_at_waypoints", True),
                path=f"{option_path}.stop_at_waypoints",
            ),
            blend_tolerance=_real(
                options.get("blend_tolerance", 0.0),
                path=f"{option_path}.blend_tolerance",
                minimum=0.0,
            ),
            collinearity_tolerance=_real(
                options.get("collinearity_tolerance", 1e-5),
                path=f"{option_path}.collinearity_tolerance",
                minimum=0.0,
                maximum=1.0,
            ),
        )
        # Explicit backend options own their constraints in MotionGenerator.
        # Carry YAML policy limits into those options rather than losing them.
        for field_name, constraint in (
            ("velocity_limit", "velocity"),
            ("acceleration_limit", "acceleration"),
        ):
            if field_name in kwargs:
                plan_opts.constraints[constraint] = kwargs[field_name]
        kwargs["plan_opts"] = plan_opts
    return MotionPolicy(**kwargs)


def _decode_tracking_policy(value: object, *, path: str) -> TrackingPolicy:
    from dataclasses import replace

    if not isinstance(value, Mapping):
        return _decode_tracking_policy_base(value, path=path)
    config = dict(value)
    boundary = {
        name: config.pop(name)
        for name in tuple(config)
        if name
        in {
            "boundary_reference_bridge",
            "boundary_stop",
            "boundary_position_tolerance",
            "boundary_velocity_tolerance",
            "boundary_timeout",
        }
    }
    return replace(_decode_tracking_policy_base(config, path=path), **boundary)


def _decode_tracking_policy_base(value: object, *, path: str) -> TrackingPolicy:
    """Decode one allowlisted tracking policy."""
    common = _mapping(
        value,
        path=path,
        required=frozenset({"kind"}),
        optional=frozenset(
            {
                "settle_duration",
                "in_flight_max_abs_error",
                "terminal_max_abs_error",
                "terminal_settle_timeout",
                "consecutive_violations",
                "consecutive_acceptances",
                "grace_period",
            }
        ),
    )
    kind = _identifier(common["kind"], path=f"{path}.kind")
    if kind == "timed":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind"}),
            optional=frozenset({"settle_duration"}),
        )
        return TrackingPolicy.timed(
            settle_duration=_real(
                config.get("settle_duration", 0.0),
                path=f"{path}.settle_duration",
                minimum=0.0,
            )
        )
    if kind == "joint_position":
        config = _mapping(
            value,
            path=path,
            required=frozenset(
                {"kind", "in_flight_max_abs_error", "terminal_max_abs_error"}
            ),
            optional=frozenset(
                {
                    "terminal_settle_timeout",
                    "consecutive_violations",
                    "consecutive_acceptances",
                    "grace_period",
                }
            ),
        )
        return TrackingPolicy.joint_position(
            in_flight_max_abs_error=_real(
                config["in_flight_max_abs_error"],
                path=f"{path}.in_flight_max_abs_error",
                minimum=0.0,
                strict_minimum=True,
            ),
            terminal_max_abs_error=_real(
                config["terminal_max_abs_error"],
                path=f"{path}.terminal_max_abs_error",
                minimum=0.0,
                strict_minimum=True,
            ),
            terminal_settle_timeout=_real(
                config.get("terminal_settle_timeout", 0.5),
                path=f"{path}.terminal_settle_timeout",
                minimum=0.0,
            ),
            consecutive_violations=_integer(
                config.get("consecutive_violations", 1),
                path=f"{path}.consecutive_violations",
                minimum=1,
            ),
            consecutive_acceptances=_integer(
                config.get("consecutive_acceptances", 1),
                path=f"{path}.consecutive_acceptances",
                minimum=1,
            ),
            grace_period=_real(
                config.get("grace_period", 0.0),
                path=f"{path}.grace_period",
                minimum=0.0,
            ),
        )
    raise ValueError(
        f"Unsupported {path}.kind {kind!r}; supported kinds are "
        "['joint_position', 'timed']."
    )


_RECOVERY_POLICY_KEY_ALIASES = {
    "max_action_retries": "max_skill_retries",
    "action_timeout": "skill_timeout",
}


def _normalize_recovery_policy_keys(value: object, *, path: str) -> object:
    """Normalize legacy recovery keys before strict validation and overrides."""
    if isinstance(value, Mapping):
        value = dict(value)
        for old, new in _RECOVERY_POLICY_KEY_ALIASES.items():
            if old in value:
                if new in value:
                    raise ValueError(f"{path} cannot specify both {old!r} and {new!r}.")
                value[new] = value.pop(old)
    return value


def _normalize_skill_options_key(value: object, *, path: str) -> object:
    """Normalize the former policy key before either strict loading boundary."""
    if isinstance(value, Mapping) and "action_options" in value:
        value = dict(value)
        if "skill_options" in value:
            raise ValueError(
                f"{path} cannot specify both 'action_options' and 'skill_options'."
            )
        value["skill_options"] = value.pop("action_options")
    return value


def _decode_recovery_policy(value: object, *, path: str) -> RecoveryPolicy:
    """Decode one bounded local recovery policy."""
    value = _normalize_recovery_policy_keys(value, path=path)
    config = _mapping(
        value,
        path=path,
        required=frozenset({"max_replans", "max_skill_retries"}),
        optional=frozenset(
            {
                "goal_translation_threshold",
                "goal_rotation_threshold",
                "skill_timeout",
                "planning_budget",
                "retry_all_failed_plans",
                "planning_recovery",
            }
        ),
    )
    kwargs: dict[str, object] = {
        "max_replans": _integer(
            config["max_replans"],
            path=f"{path}.max_replans",
            minimum=0,
        ),
        "max_skill_retries": _integer(
            config["max_skill_retries"],
            path=f"{path}.max_skill_retries",
            minimum=0,
        ),
    }
    if "retry_all_failed_plans" in config:
        kwargs["retry_all_failed_plans"] = _boolean(
            config["retry_all_failed_plans"], path=f"{path}.retry_all_failed_plans"
        )
    for field_name in (
        "goal_translation_threshold",
        "goal_rotation_threshold",
        "skill_timeout",
    ):
        if field_name in config:
            kwargs[field_name] = _real(
                config[field_name],
                path=f"{path}.{field_name}",
                minimum=0.0,
                strict_minimum=True,
            )
    if config.get("planning_budget") is not None:
        from embodichain.lab.sim.atomic_skills.policies import PlanningBudget

        budget_path = f"{path}.planning_budget"
        budget = _mapping(
            config["planning_budget"],
            path=budget_path,
            required=frozenset(),
            optional=frozenset({"wall_seconds"}),
        )
        wall_seconds = budget.get("wall_seconds")
        kwargs["planning_budget"] = PlanningBudget(
            wall_seconds=(
                None
                if wall_seconds is None
                else _real(
                    wall_seconds,
                    path=f"{budget_path}.wall_seconds",
                    minimum=0.0,
                    strict_minimum=True,
                )
            )
        )
    if config.get("planning_recovery") is not None:
        declaration_path = f"{path}.planning_recovery"
        declaration = _mapping(
            config["planning_recovery"],
            path=declaration_path,
            required=frozenset({"kind", "revision"}),
            optional=frozenset(),
        )
        kind = _identifier(declaration["kind"], path=f"{declaration_path}.kind")
        if kind != "press_bounded":
            raise ValueError(f"Unsupported {declaration_path}.kind {kind!r}.")
        if (
            _integer(
                declaration["revision"], path=f"{declaration_path}.revision", minimum=1
            )
            != 1
        ):
            raise ValueError(f"Unsupported {declaration_path}.revision.")
        kwargs["planning_recovery"] = PressPlanningRecovery()
    return RecoveryPolicy(**kwargs)


def _decode_runner_cfg(value: object, *, path: str) -> ExecutionRunnerCfg:
    """Decode one execution-runner policy."""
    config = _mapping(
        value,
        path=path,
        required=frozenset({"hold_on_completion", "hold_during_effect_verification"}),
        optional=frozenset(
            {"command_timeout", "safe_stop_timeout", "minimum_cycle_time"}
        ),
    )
    kwargs: dict[str, object] = {
        "hold_on_completion": _boolean(
            config["hold_on_completion"],
            path=f"{path}.hold_on_completion",
        ),
        "hold_during_effect_verification": _boolean(
            config["hold_during_effect_verification"],
            path=f"{path}.hold_during_effect_verification",
        ),
    }
    for field_name in ("command_timeout", "safe_stop_timeout"):
        if field_name in config:
            kwargs[field_name] = _real(
                config[field_name],
                path=f"{path}.{field_name}",
                minimum=0.0,
                strict_minimum=True,
            )
    if "minimum_cycle_time" in config:
        kwargs["minimum_cycle_time"] = _real(
            config["minimum_cycle_time"],
            path=f"{path}.minimum_cycle_time",
            minimum=0.0,
        )
    return ExecutionRunnerCfg(**kwargs)


def _decode_effect_monitors(
    value: object,
    *,
    path: str,
) -> dict[str, EffectMonitorRef]:
    """Decode an explicit semantic-effect monitor selection."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a mapping.")
    monitors: dict[str, EffectMonitorRef] = {}
    for semantic_id, item in value.items():
        selected_id = _identifier(semantic_id, path=f"{path} keys")
        monitor_path = f"{path}.{selected_id}"
        config = _mapping(
            item,
            path=monitor_path,
            required=frozenset({"monitor_id", "revision"}),
            optional=frozenset({"params"}),
        )
        params = config.get("params", {})
        if not isinstance(params, Mapping):
            raise TypeError(f"{monitor_path}.params must be a mapping.")
        monitors[selected_id] = EffectMonitorRef(
            _identifier(config["monitor_id"], path=f"{monitor_path}.monitor_id"),
            _identifier(config["revision"], path=f"{monitor_path}.revision"),
            params,
        )
    return monitors


def _decode_policy_preset(value: object, *, path: str) -> SkillPolicyPreset:
    """Decode one complete skill policy preset."""
    value = _normalize_skill_options_key(value, path=path)
    config = _mapping(
        value,
        path=path,
        required=frozenset(
            {
                "preset_id",
                "skill_options",
                "motion",
                "tracking",
                "recovery",
                "workflow_recovery",
                "runner",
                "effect_assurance",
                "effect_monitors",
            }
        ),
        optional=frozenset({"required_planner", "timing"}),
    )
    action_options_value = config["skill_options"]
    if not isinstance(action_options_value, Mapping):
        raise TypeError(f"{path}.skill_options must be a mapping.")
    skill_options = {
        _identifier(semantic_id, path=f"{path}.skill_options keys"): (
            _decode_skill_options(
                item,
                path=f"{path}.skill_options.{semantic_id}",
            )
        )
        for semantic_id, item in action_options_value.items()
    }
    workflow = _mapping(
        config["workflow_recovery"],
        path=f"{path}.workflow_recovery",
        required=frozenset({"max_recovery_attempts"}),
    )
    motion_policy = _decode_motion_policy(config["motion"], path=f"{path}.motion")
    required_planner = _optional_identifier(
        config.get("required_planner"), path=f"{path}.required_planner"
    )
    if isinstance(motion_policy.plan_opts, TrapezoidalPlanOptions):
        if required_planner not in (None, "trapezoidal"):
            raise ValueError(
                f"{path}.motion.plan_opts requires the trapezoidal planner."
            )
        required_planner = "trapezoidal"
    return SkillPolicyPreset(
        _identifier(config["preset_id"], path=f"{path}.preset_id"),
        skill_option_templates=skill_options,
        effect_assurance=_enum(
            config["effect_assurance"],
            EffectAssurance,
            path=f"{path}.effect_assurance",
        ),
        motion_policy=motion_policy,
        timing=config.get("timing", {}),
        tracking_policy=_decode_tracking_policy(
            config["tracking"],
            path=f"{path}.tracking",
        ),
        recovery_policy=_decode_recovery_policy(
            config["recovery"],
            path=f"{path}.recovery",
        ),
        workflow_recovery_policy=WorkflowRecoveryPolicy(
            max_recovery_attempts=_integer(
                workflow["max_recovery_attempts"],
                path=f"{path}.workflow_recovery.max_recovery_attempts",
                minimum=0,
                maximum=100,
            )
        ),
        runner_cfg=_decode_runner_cfg(config["runner"], path=f"{path}.runner"),
        effect_monitors=_decode_effect_monitors(
            config["effect_monitors"],
            path=f"{path}.effect_monitors",
        ),
        required_planner=required_planner,
    )


def _decode_robot_profile(value: object) -> SimulationRobotSkillProfileBinding:
    """Decode one complete provider-free robot skill profile binding."""
    path = "integration.robot_profile"
    config = _mapping(
        value,
        path=path,
        required=frozenset(
            {
                "profile_id",
                "resources",
                "command_presets",
                "defaults",
                "presets",
                "default_preset",
            }
        ),
        optional=frozenset({"skill_presets", "grounding_providers"}),
    )
    return SimulationRobotSkillProfileBinding(
        profile_id=_identifier(config["profile_id"], path=f"{path}.profile_id"),
        resources=tuple(
            _decode_resource(item, path=f"{path}.resources[{index}]")
            for index, item in enumerate(
                _sequence(config["resources"], path=f"{path}.resources")
            )
        ),
        command_presets=tuple(
            _decode_command_preset(item, path=f"{path}.command_presets[{index}]")
            for index, item in enumerate(
                _sequence(
                    config["command_presets"],
                    path=f"{path}.command_presets",
                )
            )
        ),
        defaults=_nested_identifier_mapping(
            config["defaults"], path=f"{path}.defaults"
        ),
        presets=tuple(
            _decode_policy_preset(item, path=f"{path}.presets[{index}]")
            for index, item in enumerate(
                _sequence(config["presets"], path=f"{path}.presets")
            )
        ),
        default_preset=_optional_identifier(
            config["default_preset"],
            path=f"{path}.default_preset",
        ),
        skill_presets=_identifier_mapping(
            config.get("skill_presets", {}),
            path=f"{path}.skill_presets",
        ),
        grounding_providers=_identifier_mapping(
            config.get("grounding_providers", {}),
            path=f"{path}.grounding_providers",
        ),
    )


def _geometry_pose(value: object, *, path: str) -> tuple[float, ...]:
    """Freeze and validate one explicit rigid geometry/TCP transform."""
    if isinstance(value, Mapping):
        return _pose_matrix(value, path=path)
    import numpy as np

    rows = _sequence(value, path=path)
    if len(rows) != 4:
        raise ValueError(f"{path} must have shape (4, 4).")
    values = []
    for index, row in enumerate(rows):
        row_values = _sequence(row, path=f"{path}[{index}]")
        if len(row_values) != 4:
            raise ValueError(f"{path} must have shape (4, 4).")
        values.extend(_real(item, path=f"{path}[{index}]") for item in row_values)
    matrix = np.asarray(values).reshape(4, 4)
    rotation = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError(f"{path} must be a proper rigid transform.")
    return tuple(values)


def _decode_grasp_generator(
    value: object, *, path: str
) -> _AntipodalGraspPoseGeneratorFactory:
    """Decode explicit physical geometry; removed box fields are rejected."""
    if isinstance(value, Mapping) and "model" in value:
        raise ValueError(
            f"{path}.model was removed; select embodiment.grippers and endpoint.gripper, or supply an explicit gripper description."
        )
    config = _mapping(
        value,
        path=path,
        required=frozenset({"kind", "gripper"}),
        optional=frozenset(
            {
                "sample_count",
                "min_opening_width",
                "max_opening_width",
                "approach_direction_samples",
                "approach_deviation_angle",
                "validation_approach_directions",
                "validation_support_up_axis",
                "validation_physics_config",
                "closing_mode",
                "preload_ratio",
                "max_candidates",
                "center_mode",
                "angle_weight",
                "center_weight",
                "tcp_symmetry",
                "filter_ground_collision",
                "force_refresh",
                "point_spacing",
                "root_from_tcp",
                "root_from_contact_frame",
            }
        ),
    )
    kind = _identifier(config["kind"], path=f"{path}.kind")
    if kind != "antipodal_parallel_jaw":
        raise ValueError(
            f"Unsupported {path}.kind {kind!r}; supported kinds are ['antipodal_parallel_jaw']."
        )
    import json
    from copy import deepcopy
    from embodichain.robot_registry import resolve_gripper_defaults
    from embodichain.robot_registry import _validate_gripper_transform

    selected = config["gripper"]
    if isinstance(selected, Mapping) and "class_type" in selected:
        selection = _mapping(
            selected,
            path=f"{path}.gripper",
            required=frozenset({"class_type"}),
            optional=frozenset({"variant"}),
        )
        defaults = resolve_gripper_defaults(
            selection["class_type"], variant=selection.get("variant")
        )
    elif isinstance(selected, Mapping):
        defaults = deepcopy(dict(selected))
    else:
        raise ValueError(
            f"{path}.gripper must select a catalog class or complete physical description; model strings are removed."
        )
    for field in ("min_opening_width", "max_opening_width"):
        if field in config:
            defaults[field] = _real(
                config[field], path=f"{path}.{field}", minimum=0, strict_minimum=True
            )
    from embodichain.robot_registry import _validate_gripper_description

    defaults = _validate_gripper_description(defaults)
    if kind not in defaults["grasp_generators"]:
        raise ValueError(
            f"{path}: selected gripper does not declare generator {kind!r}."
        )
    if not defaults.get("pad_links"):
        raise ValueError(
            f"{path}.gripper.pad_links must name two contact pads for GraspValidator."
        )
    root_from_tcp = None
    if "root_from_tcp" in config:
        root_from_tcp = _geometry_pose(
            config["root_from_tcp"], path=f"{path}.root_from_tcp"
        )
        defaults["default_root_from_tcp"] = [
            list(root_from_tcp[i : i + 4]) for i in range(0, 16, 4)
        ]
    if "root_from_contact_frame" in config:
        contact = _geometry_pose(
            config["root_from_contact_frame"], path=f"{path}.root_from_contact_frame"
        )
        defaults["root_from_contact_frame"] = [
            list(contact[i : i + 4]) for i in range(0, 16, 4)
        ]
    _validate_gripper_transform(defaults["default_root_from_tcp"])
    center_mode = config.get("center_mode")
    tcp_symmetry = config.get("tcp_symmetry", "z_roll_180")
    if tcp_symmetry not in ("none", "z_roll_180"):
        raise ValueError(f"{path}.tcp_symmetry must be 'none' or 'z_roll_180'.")
    if "center_mode" in config and center_mode not in ("bounds", "centroid"):
        raise ValueError(f"{path}.center_mode must be 'bounds' or 'centroid'.")
    from embodichain.toolkits.graspkit.pg_grasp._ranking import (
        _DEFAULT_RANKING_WEIGHTS,
        _normalized_ranking_weights,
    )

    weight_names = ("angle_weight", "center_weight")
    ranking_weights = {
        name: _real(config[name], path=f"{path}.{name}", minimum=0)
        for name in weight_names
        if name in config
    }
    try:
        _normalized_ranking_weights(
            *(
                ranking_weights.get(name, default)
                for name, default in zip(weight_names, _DEFAULT_RANKING_WEIGHTS)
            )
        )
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    validation_directions = None
    if "validation_approach_directions" in config:
        direction_path = f"{path}.validation_approach_directions"
        validation_directions = tuple(
            _finite_tuple(value, path=f"{direction_path}[{index}]", expected_length=3)
            for index, value in enumerate(
                _sequence(config["validation_approach_directions"], path=direction_path)
            )
        )
        if not validation_directions or any(
            not any(row) for row in validation_directions
        ):
            raise ValueError(f"{direction_path} must contain nonzero directions.")
    support_axis = None
    if "validation_support_up_axis" in config:
        axis_path = f"{path}.validation_support_up_axis"
        support_axis = _finite_tuple(
            config["validation_support_up_axis"], path=axis_path, expected_length=3
        )
        if not any(support_axis):
            raise ValueError(f"{axis_path} must be nonzero.")
    physics_path = f"{path}.validation_physics_config"
    validation_physics = dict(
        _mapping(
            config.get("validation_physics_config", {}),
            path=physics_path,
            required=frozenset(),
            optional=frozenset({"num_substeps", "solver_cfg"}),
        )
    )
    if "num_substeps" in validation_physics:
        validation_physics["num_substeps"] = _integer(
            validation_physics["num_substeps"],
            path=f"{physics_path}.num_substeps",
            minimum=1,
        )
    if "solver_cfg" in validation_physics and not isinstance(
        validation_physics["solver_cfg"], Mapping
    ):
        raise TypeError(f"{physics_path}.solver_cfg must be a mapping.")
    from embodichain.lab.sim.affordance.grasp.config import (
        DEFAULT_PRELOAD_RATIO,
        _closing_policy,
    )

    try:
        closing = _closing_policy(
            config.get("closing_mode", "open_length"),
            config.get("preload_ratio", DEFAULT_PRELOAD_RATIO),
        )
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    return _AntipodalGraspPoseGeneratorFactory(
        model_id=defaults["model_id"],
        gripper_json=json.dumps(defaults, sort_keys=True, allow_nan=False),
        min_opening_width=defaults["min_opening_width"],
        max_opening_width=defaults["max_opening_width"],
        point_spacing=_real(
            config.get("point_spacing", 0.012),
            path=f"{path}.point_spacing",
            minimum=0,
            strict_minimum=True,
        ),
        root_from_tcp=root_from_tcp,
        root_from_contact_frame=(
            _geometry_pose(
                config["root_from_contact_frame"],
                path=f"{path}.root_from_contact_frame",
            )
            if "root_from_contact_frame" in config
            else None
        ),
        sample_count=(
            _integer(config["sample_count"], path=f"{path}.sample_count", minimum=1)
            if "sample_count" in config
            else None
        ),
        approach_direction_samples=(
            _integer(
                config["approach_direction_samples"],
                path=f"{path}.approach_direction_samples",
                minimum=1,
            )
            if "approach_direction_samples" in config
            else None
        ),
        approach_deviation_angle=(
            _real(
                config["approach_deviation_angle"],
                path=f"{path}.approach_deviation_angle",
                minimum=0,
            )
            if "approach_deviation_angle" in config
            else None
        ),
        max_candidates=(
            _integer(config["max_candidates"], path=f"{path}.max_candidates", minimum=1)
            if "max_candidates" in config
            else None
        ),
        center_mode=center_mode,
        tcp_symmetry=tcp_symmetry,
        validation_approach_directions=validation_directions,
        validation_support_up_axis=support_axis,
        validation_physics_config=deepcopy(validation_physics) or None,
        **closing,
        **ranking_weights,
        filter_ground_collision=(
            _boolean(
                config["filter_ground_collision"],
                path=f"{path}.filter_ground_collision",
            )
            if "filter_ground_collision" in config
            else None
        ),
        force_refresh=(
            _boolean(config["force_refresh"], path=f"{path}.force_refresh")
            if "force_refresh" in config
            else None
        ),
    )


def _decode_handover_pose_provider(
    value: object,
    *,
    path: str,
) -> ConfiguredHandOverPoseProvider:
    """Decode one configured object-space hand-over pose provider."""
    config = _mapping(
        value,
        path=path,
        required=frozenset(
            {
                "kind",
                "final_position",
                "final_quaternion_xyzw",
            }
        ),
    )
    kind = _identifier(config["kind"], path=f"{path}.kind")
    if kind != "configured_pose":
        raise ValueError(
            f"Unsupported {path}.kind {kind!r}; supported kinds are "
            "['configured_pose']."
        )
    return ConfiguredHandOverPoseProvider(
        final_position=_finite_tuple(
            config["final_position"],
            path=f"{path}.final_position",
            expected_length=3,
        ),
        final_quaternion_xyzw=_finite_tuple(
            config["final_quaternion_xyzw"],
            path=f"{path}.final_quaternion_xyzw",
            expected_length=4,
        ),
    )


def _decode_goal_pose(
    value: object, *, path: str
) -> AbsolutePoseTarget | SceneEntityTarget:
    """Decode one closed absolute or scene-relative target declaration."""
    common = _mapping(
        value,
        path=path,
        required=frozenset({"kind"}),
        optional=frozenset(
            {
                "position",
                "quaternion_xyzw",
                "entity_id",
                "relative_pose",
                "world_orientation",
            }
        ),
    )
    kind = _identifier(common["kind"], path=f"{path}.kind")
    if kind == "pose":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind", "position", "quaternion_xyzw"}),
        )
        return AbsolutePoseTarget(
            _finite_tuple(
                config["position"], path=f"{path}.position", expected_length=3
            ),
            _finite_tuple(
                config["quaternion_xyzw"],
                path=f"{path}.quaternion_xyzw",
                expected_length=4,
            ),
        )
    if kind == "scene_entity":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind", "entity_id"}),
            optional=frozenset({"relative_pose", "world_orientation"}),
        )
        return SceneEntityTarget(
            _identifier(config["entity_id"], path=f"{path}.entity_id"),
            world_orientation=(
                None
                if "world_orientation" not in config
                else _finite_tuple(
                    config["world_orientation"],
                    path=f"{path}.world_orientation",
                    expected_length=9,
                )
            ),
            relative_pose=(
                None
                if "relative_pose" not in config
                else _pose_matrix(
                    config["relative_pose"],
                    path=f"{path}.relative_pose",
                )
            ),
        )
    raise ValueError(
        f"Unsupported {path}.kind {kind!r}; expected pose or scene_entity."
    )


def _decode_pour_route(
    config: Mapping[str, object], *, path: str
) -> _PourLowererFactory:
    """Decode one source and its optional receiver-relative mouth geometry."""
    target = None
    if "target" in config:
        target_config = _mapping(
            config["target"],
            path=f"{path}.target",
            required=frozenset(
                {
                    "receiver_id",
                    "source_mouth_pose",
                    "receiver_mouth_pose",
                    "receiver_radius",
                    "mouth_radius",
                }
            ),
            optional=frozenset({"stream_offset"}),
        )
        target = _PourTargetBinding(
            stream_offset=(
                _real(
                    target_config["stream_offset"],
                    path=f"{path}.target.stream_offset",
                    minimum=0.0,
                )
                if "stream_offset" in target_config
                else None
            ),
            receiver_id=_identifier(
                target_config["receiver_id"], path=f"{path}.target.receiver_id"
            ),
            source_mouth_pose=_pose_matrix(
                target_config["source_mouth_pose"],
                path=f"{path}.target.source_mouth_pose",
            ),
            receiver_mouth_pose=_pose_matrix(
                target_config["receiver_mouth_pose"],
                path=f"{path}.target.receiver_mouth_pose",
            ),
            receiver_radius=_real(
                target_config["receiver_radius"],
                path=f"{path}.target.receiver_radius",
            ),
            mouth_radius=_real(
                target_config["mouth_radius"], path=f"{path}.target.mouth_radius"
            ),
        )
    return _PourLowererFactory(
        object_id=_identifier(config["object_id"], path=f"{path}.object_id"),
        target=target,
    )


def _decode_registered_lowerer(
    value: object,
    *,
    path: str,
) -> (
    _PressLowererFactory
    | _TwistLowererFactory
    | _OpenDoorLowererFactory
    | _ArticulationLinkSlideLowererFactory
    | _AxisAlignLowererFactory
    | _CoordinatedTransportLowererFactory
    | _MoveHeldObjectLowererFactory
    | _MoveEndEffectorLowererFactory
    | _FabricPickFactory
    | _FabricPlaceFactory
    | _PairedFoldFactory
    | _MaterialSliceFactory
    | _ParkLowererFactory
    | RoutedMoveHeldObjectLowererFactory
    | _PourLowererFactory
    | _RoutedPourFactory
    | _LinkPressFactory
    | _TwistContactFactory
    | _PushObjectLowererFactory
    | _RelativePlaceLowererFactory
    | _KinematicReplayFactory
    | _TrajectoryPhaseFactory
):
    """Decode one allowlisted registered semantic lowerer factory."""
    if isinstance(value, Mapping) and value.get("kind") == "joint_trajectory_phase":
        return _decode_trajectory_phase(value, path=path)
    if isinstance(value, Mapping) and value.get("kind") in {
        "stack_cube_feedback",
        "push_cube_feedback",
    }:
        from .simulation.observed_cartesian import (
            _StackCubeFeedbackFactory,
            _PushCubeFeedbackFactory,
        )

        config = _mapping(value, path=path, required=frozenset({"kind"}))
        return {
            "stack_cube_feedback": _StackCubeFeedbackFactory,
            "push_cube_feedback": _PushCubeFeedbackFactory,
        }[config["kind"]]()
    if isinstance(value, Mapping) and value.get("kind") == "kinematic_joint_replay":
        return _decode_kinematic_replay(value, path=path)
    if isinstance(value, Mapping) and value.get("kind") in (
        "pick_fabric",
        "place_fabric",
        "fold_fabric",
    ):
        cfg = _mapping(
            value,
            path=path,
            required=frozenset({"kind", "material_uid", "regions"}),
            optional=frozenset({"release_steps"}),
        )
        factory = {
            "pick_fabric": _FabricPickFactory,
            "place_fabric": _FabricPlaceFactory,
            "fold_fabric": _PairedFoldFactory,
        }[cfg["kind"]]
        regions = []
        for n, x in enumerate(_sequence(cfg["regions"], path=f"{path}.regions")):
            owner = f"{path}.regions[{n}]"
            region = _mapping(
                x,
                path=owner,
                required=frozenset({"name", "operation"}),
                optional=frozenset({"nodes", "yaw", "clearance", "edge_clearance"}),
            )
            regions.append(
                _ContactRegion(
                    _identifier(region["name"], path=f"{owner}.name"),
                    tuple(
                        _integer(v, path=f"{owner}.nodes", minimum=0)
                        for v in _sequence(
                            region.get("nodes", ()), path=f"{owner}.nodes"
                        )
                    ),
                    _real(region.get("yaw", 0.0), path=f"{owner}.yaw"),
                    _real(
                        region.get("clearance", 0.0),
                        path=f"{owner}.clearance",
                        minimum=-0.02,
                        maximum=0.25,
                    ),
                    _identifier(region["operation"], path=f"{owner}.operation"),
                    _real(
                        region.get("edge_clearance", 0.0),
                        path=f"{owner}.edge_clearance",
                        minimum=0.0,
                        maximum=0.12,
                    ),
                )
            )
        return factory(
            _identifier(cfg["material_uid"], path=f"{path}.material_uid"),
            tuple(regions),
            _integer(
                cfg.get("release_steps", 10),
                path=f"{path}.release_steps",
                minimum=2,
                maximum=100,
            ),
        )
    if isinstance(value, Mapping) and value.get("kind") == "material_slice":
        motion_parameters = (
            "approach_clearance",
            "retract_clearance",
            "support_clearance",
            "draw_distance",
            "separation_distance",
            "contact_speed",
            "transit_speed",
        )
        cfg = _mapping(
            value,
            path=path,
            required=frozenset(
                {
                    "kind",
                    "support_id",
                    "material_uid",
                    "slice_fractions",
                    *motion_parameters,
                }
            ),
        )
        fractions = tuple(
            _real(item, path=f"{path}.slice_fractions", minimum=0.0, maximum=1.0)
            for item in _sequence(
                cfg["slice_fractions"], path=f"{path}.slice_fractions"
            )
        )
        if (
            not fractions
            or any(not 0 < item < 1 for item in fractions)
            or any(b <= a for a, b in zip(fractions, fractions[1:]))
        ):
            raise ValueError(
                f"{path}.slice_fractions must increase strictly between 0 and 1."
            )
        motion = {
            name: _real(
                cfg[name], path=f"{path}.{name}", minimum=0.0, strict_minimum=True
            )
            for name in motion_parameters
        }
        if motion["retract_clearance"] < motion["approach_clearance"]:
            raise ValueError(
                f"{path}.retract_clearance must cover the approach height."
            )
        return _MaterialSliceFactory(
            support_id=_identifier(cfg["support_id"], path=f"{path}.support_id"),
            material_uid=_identifier(cfg["material_uid"], path=f"{path}.material_uid"),
            slice_fractions=fractions,
            **motion,
        )
    if (
        isinstance(value, Mapping)
        and value.get("kind") == "open_door"
        and "link" in value
    ):
        fields = ("link", "articulation_id", "articulation_simulation_uid")
        config = _mapping(
            value, path=path, required=frozenset({"kind", *fields, "opening_direction"})
        )
        return _HingeControlFactory(
            **{
                name: _identifier(config[name], path=f"{path}.{name}")
                for name in fields
            },
            opening_direction=_integer(
                config["opening_direction"],
                path=f"{path}.opening_direction",
                minimum=-1,
                maximum=1,
            ),
        )
    if (
        isinstance(value, Mapping)
        and value.get("kind") == "press"
        and "contacts" in value
    ):
        cfg = _mapping(value, path=path, required=frozenset({"kind", "contacts"}))
        contacts = []
        for index, item in enumerate(
            _sequence(cfg["contacts"], path=f"{path}.contacts")
        ):
            owner = f"{path}.contacts[{index}]"
            row = _mapping(
                item, path=owner, required=frozenset({"link", "axis", "point"})
            )
            contacts.append(
                (
                    _identifier(row["link"], path=f"{owner}.link"),
                    _finite_tuple(row["axis"], path=f"{owner}.axis", expected_length=3),
                    _finite_tuple(
                        row["point"], path=f"{owner}.point", expected_length=3
                    ),
                )
            )
        return _LinkPressFactory(tuple(contacts))
    if (
        isinstance(value, Mapping)
        and value.get("kind") == "twist"
        and "contacts" in value
    ):
        cfg = _mapping(value, path=path, required=frozenset({"kind", "contacts"}))
        twist_contacts = []
        for index, item in enumerate(
            _sequence(cfg["contacts"], path=f"{path}.contacts")
        ):
            owner = f"{path}.contacts[{index}]"
            row = _mapping(
                item,
                path=owner,
                required=frozenset({"object", "axis", "point", "origin"}),
                optional=frozenset({"roll"}),
            )
            twist_contacts.append(
                (
                    _identifier(row["object"], path=f"{owner}.object"),
                    _finite_tuple(row["axis"], path=f"{owner}.axis", expected_length=3),
                    _finite_tuple(
                        row["origin"], path=f"{owner}.origin", expected_length=3
                    ),
                    _finite_tuple(
                        row["point"], path=f"{owner}.point", expected_length=3
                    ),
                    _real(row.get("roll", 0.0), path=f"{owner}.roll"),
                )
            )
        return _TwistContactFactory(tuple(twist_contacts))
    if isinstance(value, Mapping) and value.get("kind") in {
        "press",
        "twist",
        "open_door",
    }:
        config = _mapping(
            value, path=path, required=frozenset({"kind", "object_affordances"})
        )
        factory = {
            "press": _PressLowererFactory,
            "twist": _TwistLowererFactory,
            "open_door": _OpenDoorLowererFactory,
        }[config["kind"]]
        rows = _sequence(
            config["object_affordances"], path=f"{path}.object_affordances"
        )
        bindings = []
        for index, row in enumerate(rows):
            pair = _mapping(
                row,
                path=f"{path}.object_affordances[{index}]",
                required=frozenset({"object", "affordance"}),
            )
            bindings.append(
                (
                    _identifier(pair["object"], path=f"{path}.object"),
                    _identifier(pair["affordance"], path=f"{path}.affordance"),
                )
            )
        return factory(object_affordances=tuple(bindings))
    if isinstance(value, Mapping) and value.get("kind") == "demo_skill":
        from .demo_skill import _decode_demo_skill_lowerer

        return _decode_demo_skill_lowerer(value)
    common = _mapping(
        value,
        path=path,
        required=frozenset({"kind"}),
        optional=frozenset(
            {
                "articulation_id",
                "articulation_simulation_uid",
                "link_entity_id",
                "translation_axis",
                "joint_target",
                "target_pose_mode",
                "target_id",
                "reference_entity_id",
                "relative_pose",
                "object_id",
                "object_ids",
                "routes",
                "stage_id",
                "target",
            }
        ),
    )
    kind = _identifier(common["kind"], path=f"{path}.kind")
    if kind == "axis_align":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind", "object_ids"}),
        )
        return _AxisAlignLowererFactory(
            object_ids=_identifier_tuple(
                config["object_ids"],
                path=f"{path}.object_ids",
            )
        )
    if kind == "move_end_effector":
        config = _mapping(value, path=path, required=frozenset({"kind", "routes"}))
        routes = []
        for index, value in enumerate(
            _sequence(config["routes"], path=f"{path}.routes")
        ):
            route_path = f"{path}.routes[{index}]"
            route = _mapping(
                value, path=route_path, required=frozenset({"target_id", "poses"})
            )
            poses = tuple(
                _finite_tuple(
                    pose, path=f"{route_path}.poses[{pose_index}]", expected_length=16
                )
                for pose_index, pose in enumerate(
                    _sequence(route["poses"], path=f"{route_path}.poses")
                )
            )
            routes.append(
                (_identifier(route["target_id"], path=f"{route_path}.target_id"), poses)
            )
        return _MoveEndEffectorLowererFactory(pose_routes=tuple(routes))
    if kind == "articulation_link_slide":
        config = _mapping(
            value,
            path=path,
            required=frozenset(
                {
                    "kind",
                    "articulation_id",
                    "articulation_simulation_uid",
                    "link_entity_id",
                }
            ),
            optional=frozenset(
                {"target_pose_mode", "translation_axis", "joint_target"}
            ),
        )
        target_pose_mode = _identifier(
            config.get("target_pose_mode", "live"),
            path=f"{path}.target_pose_mode",
        )
        if target_pose_mode not in {"live", "snapshot"}:
            raise ValueError(
                f"{path}.target_pose_mode must be one of ['live', 'snapshot']."
            )
        joint_target = None
        if "joint_target" in config:
            target = _mapping(
                config["joint_target"],
                path=f"{path}.joint_target",
                required=frozenset({"joint_name", "axis_sign"}),
            )
            joint_target = (
                _identifier(
                    target["joint_name"], path=f"{path}.joint_target.joint_name"
                ),
                _integer(
                    target["axis_sign"],
                    path=f"{path}.joint_target.axis_sign",
                    minimum=-1,
                    maximum=1,
                ),
            )
        factory_kwargs = dict(
            articulation_id=_identifier(
                config["articulation_id"],
                path=f"{path}.articulation_id",
            ),
            articulation_simulation_uid=_identifier(
                config["articulation_simulation_uid"],
                path=f"{path}.articulation_simulation_uid",
            ),
            link_entity_id=_identifier(
                config["link_entity_id"],
                path=f"{path}.link_entity_id",
            ),
            translation_axis=(
                _finite_tuple(
                    config["translation_axis"],
                    path=f"{path}.translation_axis",
                    expected_length=3,
                )
                if "translation_axis" in config
                else None
            ),
            target_pose_mode=target_pose_mode,
        )
        if joint_target is not None:
            return _ArticulationLinkJointTargetSlideLowererFactory(
                **factory_kwargs, joint_target=joint_target
            )
        return _ArticulationLinkSlideLowererFactory(**factory_kwargs)
    if kind == "move_held_object" and "routes" in value:
        config = _mapping(value, path=path, required=frozenset({"kind", "routes"}))
        routes = []
        for index, item in enumerate(
            _sequence(config["routes"], path=f"{path}.routes")
        ):
            route_path = f"{path}.routes[{index}]"
            route = _mapping(
                item,
                path=route_path,
                required=frozenset({"object_id", "target_id", "pose"}),
                optional=frozenset(
                    {
                        "preserve_current_object_orientation",
                        "waypoints",
                        "cartesian_linear",
                        "approach_clearance",
                        "retract_clearance",
                    }
                ),
            )
            routes.append(
                HeldObjectTransportRoute(
                    object_id=_identifier(
                        route["object_id"], path=f"{route_path}.object_id"
                    ),
                    target_id=_identifier(
                        route["target_id"], path=f"{route_path}.target_id"
                    ),
                    pose=_decode_goal_pose(route["pose"], path=f"{route_path}.pose"),
                    cartesian_linear=_boolean(
                        route.get("cartesian_linear", False),
                        path=f"{route_path}.cartesian_linear",
                    ),
                    approach_clearance=_real(
                        route.get("approach_clearance", 0.0),
                        path=f"{route_path}.approach_clearance",
                        minimum=0.0,
                    ),
                    retract_clearance=_real(
                        route.get("retract_clearance", 0.0),
                        path=f"{route_path}.retract_clearance",
                        minimum=0.0,
                    ),
                    waypoints=tuple(
                        _decode_goal_pose(value, path=f"{route_path}.waypoints[{i}]")
                        for i, value in enumerate(
                            _sequence(
                                route.get("waypoints", []),
                                path=f"{route_path}.waypoints",
                            )
                        )
                    ),
                    preserve_current_object_orientation=_boolean(
                        route.get("preserve_current_object_orientation", False),
                        path=f"{route_path}.preserve_current_object_orientation",
                    ),
                )
            )
        return RoutedMoveHeldObjectLowererFactory(routes=tuple(routes))
    if kind == "move_held_object":
        config = _mapping(
            value,
            path=path,
            required=frozenset(
                {
                    "kind",
                    "target_id",
                    "reference_entity_id",
                    "relative_pose",
                }
            ),
        )
        return _MoveHeldObjectLowererFactory(
            target_id=_identifier(config["target_id"], path=f"{path}.target_id"),
            reference_entity_id=_identifier(
                config["reference_entity_id"],
                path=f"{path}.reference_entity_id",
            ),
            relative_pose=_pose_matrix(
                config["relative_pose"],
                path=f"{path}.relative_pose",
            ),
        )
    if kind == "coordinated_transport":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind", "routes"}),
        )
        routes: list[_CoordinatedTransportRoute] = []
        for index, route_value in enumerate(
            _sequence(config["routes"], path=f"{path}.routes")
        ):
            route_path = f"{path}.routes[{index}]"
            route = _mapping(
                route_value,
                path=route_path,
                required=frozenset({"object_id", "target_id"}),
                optional=frozenset(
                    {
                        "reference_entity_id",
                        "relative_pose",
                        "world_displacement",
                    }
                ),
            )
            has_reference = "reference_entity_id" in route
            has_pose = "relative_pose" in route
            has_displacement = "world_displacement" in route
            if has_reference != has_pose or has_reference == has_displacement:
                raise ValueError(
                    f"{route_path} must declare exactly one of "
                    "reference_entity_id with relative_pose or "
                    "world_displacement."
                )
            routes.append(
                _CoordinatedTransportRoute(
                    object_id=_identifier(
                        route["object_id"], path=f"{route_path}.object_id"
                    ),
                    target_id=_identifier(
                        route["target_id"], path=f"{route_path}.target_id"
                    ),
                    reference_entity_id=(
                        _identifier(
                            route["reference_entity_id"],
                            path=f"{route_path}.reference_entity_id",
                        )
                        if has_reference
                        else None
                    ),
                    relative_pose=(
                        _pose_matrix(
                            route["relative_pose"],
                            path=f"{route_path}.relative_pose",
                        )
                        if has_pose
                        else None
                    ),
                    world_displacement=(
                        _finite_tuple(
                            route["world_displacement"],
                            path=f"{route_path}.world_displacement",
                            expected_length=3,
                        )
                        if has_displacement
                        else None
                    ),
                )
            )
        return _CoordinatedTransportLowererFactory(routes=tuple(routes))
    if kind == "place_relative":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind", "routes"}),
        )
        routes: list[_RelativePlaceRoute] = []
        for index, route_value in enumerate(
            _sequence(config["routes"], path=f"{path}.routes")
        ):
            route_path = f"{path}.routes[{index}]"
            route = _mapping(
                route_value,
                path=route_path,
                required=frozenset(
                    {
                        "object_id",
                        "reference_entity_id",
                        "relation",
                        "world_displacement",
                    }
                ),
                optional=frozenset({"stage_id"}),
            )
            routes.append(
                _RelativePlaceRoute(
                    object_id=_identifier(
                        route["object_id"],
                        path=f"{route_path}.object_id",
                    ),
                    reference_entity_id=_identifier(
                        route["reference_entity_id"],
                        path=f"{route_path}.reference_entity_id",
                    ),
                    relation=_identifier(
                        route["relation"],
                        path=f"{route_path}.relation",
                    ),
                    world_displacement=_finite_tuple(
                        route["world_displacement"],
                        path=f"{route_path}.world_displacement",
                        expected_length=3,
                    ),
                    stage_id=(
                        _identifier(route["stage_id"], path=f"{route_path}.stage_id")
                        if str(route.get("stage_id", "")).strip()
                        else ""
                    ),
                )
            )
        return _RelativePlaceLowererFactory(routes=tuple(routes))
    if kind == "park":
        _mapping(
            value,
            path=path,
            required=frozenset({"kind"}),
        )
        return _ParkLowererFactory()
    if kind == "pour" and "routes" in common:
        config = _mapping(value, path=path, required=frozenset({"kind", "routes"}))
        routes = []
        for index, item in enumerate(
            _sequence(config["routes"], path=f"{path}.routes")
        ):
            owner = f"{path}.routes[{index}]"
            row = _mapping(
                item, path=owner, required=frozenset({"object_id", "target"})
            )
            routes.append(_decode_pour_route(row, path=owner))
        return _RoutedPourFactory(tuple(routes))
    if kind == "pour":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind", "object_id"}),
            optional=frozenset({"target"}),
        )
        return _decode_pour_route(config, path=path)
    if kind == "push_object":
        config = _mapping(
            value,
            path=path,
            required=frozenset({"kind", "routes"}),
        )
        routes: list[tuple[str, str]] = []
        for index, route_value in enumerate(
            _sequence(config["routes"], path=f"{path}.routes")
        ):
            route_path = f"{path}.routes[{index}]"
            route = _mapping(
                route_value,
                path=route_path,
                required=frozenset({"object_id", "target_entity_id"}),
            )
            routes.append(
                (
                    _identifier(
                        route["object_id"],
                        path=f"{route_path}.object_id",
                    ),
                    _identifier(
                        route["target_entity_id"],
                        path=f"{route_path}.target_entity_id",
                    ),
                )
            )
        return _PushObjectLowererFactory(routes=tuple(routes))
    raise ValueError(
        f"Unsupported {path}.kind {kind!r}; supported kinds are "
        "['press', 'twist', 'open_door', 'articulation_link_slide', 'axis_align', 'coordinated_transport', "
        "'move_end_effector', 'move_held_object', 'park', 'place_relative', 'pour', 'push_object']."
    )


def _decode_control_part_evidence(
    value: object,
    *,
    path: str,
) -> _JointPositionConstraintEvidenceProviderFactory:
    """Decode one allowlisted control-part evidence provider factory."""
    config = _mapping(
        value,
        path=path,
        required=frozenset(
            {
                "kind",
                "control_parts",
                "open_qpos",
                "minimum_displacement",
            }
        ),
        optional=frozenset({"object_ids"}),
    )
    kind = _identifier(config["kind"], path=f"{path}.kind")
    if kind != "joint_position_constraint":
        raise ValueError(
            f"Unsupported {path}.kind {kind!r}; supported kinds are "
            "['joint_position_constraint']."
        )
    return _JointPositionConstraintEvidenceProviderFactory(
        control_parts=_identifier_tuple(
            config["control_parts"],
            path=f"{path}.control_parts",
        ),
        object_ids=(
            None
            if "object_ids" not in config
            else _identifier_tuple(
                config["object_ids"],
                path=f"{path}.object_ids",
            )
        ),
        open_qpos=_finite_tuple(config["open_qpos"], path=f"{path}.open_qpos"),
        minimum_displacement=_real(
            config["minimum_displacement"],
            path=f"{path}.minimum_displacement",
            minimum=0.0,
            strict_minimum=True,
        ),
    )


@dataclass(frozen=True, slots=True)
class _DecodedRuntimeServices:
    """Typed configured services separated by registration ownership."""

    grasp_pose_generators: tuple[
        tuple[str, _AntipodalGraspPoseGeneratorFactory], ...
    ] = ()
    hand_geometries: tuple[tuple[str, _RobotHandGeometryCfgFactory], ...] = ()
    handover_pose_providers: tuple[ConfiguredHandOverPoseProvider, ...] = ()
    registered_semantic_lowerers: tuple[
        _ArticulationLinkSlideLowererFactory
        | _AxisAlignLowererFactory
        | _CoordinatedTransportLowererFactory
        | _MoveHeldObjectLowererFactory
        | _MoveEndEffectorLowererFactory
        | _FabricPickFactory
        | _FabricPlaceFactory
        | _PairedFoldFactory
        | _MaterialSliceFactory
        | _ParkLowererFactory
        | RoutedMoveHeldObjectLowererFactory
        | _PourLowererFactory
        | _RoutedPourFactory
        | _HingeControlFactory
        | _LinkPressFactory
        | _TwistContactFactory
        | _PushObjectLowererFactory
        | _RelativePlaceLowererFactory
        | _KinematicReplayFactory
        | _TrajectoryPhaseFactory,
        ...,
    ] = ()
    parallel_safety: ParallelCommandSafetyValidatorFactory | None = None
    control_part_evidence: _JointPositionConstraintEvidenceProviderFactory | None = None
    nominal_motion_sources: tuple[_ConfiguredPrototypeSource, ...] = ()
    cable_material: object | None = None
    settle_presets: (
        tuple[
            tuple[
                str,
                DynamicSettleMonitorCfg
                | SimulationStabilityConditionCfg
                | SimulationJointStabilityConditionCfg,
            ],
            ...,
        ]
        | None
    ) = None


def _decode_settle_presets(value: object, *, path: str) -> tuple[
    tuple[
        str,
        DynamicSettleMonitorCfg
        | SimulationStabilityConditionCfg
        | SimulationJointStabilityConditionCfg,
    ],
    ...,
]:
    """Decode a complete closed named table for the existing registration owner."""
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{path} must be a nonempty mapping.")
    result = []
    for name, item in value.items():
        name = _identifier(name, path=f"{path} keys")
        item_path = f"{path}.{name}"
        if not isinstance(item, Mapping):
            raise TypeError(f"{item_path} must be a mapping.")
        if item.get("kind") == "joint_position_and_stability":
            config = _mapping(
                item,
                path=item_path,
                required=frozenset({"kind", "entity", "joint", "target", "tolerance"}),
                optional=frozenset(
                    {
                        "duration",
                        "timeout",
                        "position_drift",
                        "invalid_observation_policy",
                        "max_observation_samples",
                    }
                ),
            )
            preset = SimulationJointStabilityConditionCfg(
                **{
                    name: deepcopy(value)
                    for name, value in config.items()
                    if name != "kind"
                }
            ).snapshot()
        elif "kind" in item:
            config = _mapping(
                item,
                path=item_path,
                required=frozenset({"kind", "entity"}),
                optional=frozenset(
                    field.name for field in fields(SimulationStabilityConditionCfg)
                )
                - {"kind", "entity"},
            )
            kwargs = deepcopy(dict(config))
            sensor = kwargs.get("support_sensor")
            if sensor is not None:
                sensor = _mapping(
                    sensor,
                    path=f"{item_path}.support_sensor",
                    required=frozenset({"uid"}),
                    optional=frozenset({"max_contacts_per_env"}),
                )
                kwargs["support_sensor"] = SupportSensorDeclarationCfg(
                    **sensor
                ).snapshot()
            preset = SimulationStabilityConditionCfg(**kwargs).snapshot()
        else:
            config = _mapping(
                item,
                path=item_path,
                required=frozenset(),
                optional=frozenset(
                    field.name for field in fields(DynamicSettleMonitorCfg)
                )
                | {"measurement"},
            )
            cfg_type = (
                SimulationSettleMonitorCfg
                if "measurement" in config
                else DynamicSettleMonitorCfg
            )
            preset = cfg_type(**deepcopy(dict(config))).snapshot()
        result.append((name, preset))
    return tuple(result)


def _decode_runtime_services(
    value: object,
    *,
    robot_profile_binding: SimulationRobotSkillProfileBinding | None = None,
) -> _DecodedRuntimeServices:
    """Decode the allowlisted live-service portion of an integration."""
    path = "integration.runtime_services"
    config = _mapping(
        value,
        path=path,
        required=frozenset(),
        optional=frozenset(
            {
                "grasp_pose_generators",
                "hand_geometries",
                "handover_pose_providers",
                "registered_semantic_lowerers",
                "parallel_safety",
                "control_part_evidence",
                "nominal_motion_sources",
                "cable_material",
                "settle_presets",
            }
        ),
    )
    safety: ParallelCommandSafetyValidatorFactory | None = None
    generators_value = config.get("grasp_pose_generators", {})
    if not isinstance(generators_value, Mapping):
        raise TypeError(f"{path}.grasp_pose_generators must be a mapping.")
    generators = tuple(
        sorted(
            (
                _identifier(target_id, path=f"{path}.grasp_pose_generators keys"),
                _decode_grasp_generator(
                    item,
                    path=f"{path}.grasp_pose_generators.{target_id}",
                ),
            )
            for target_id, item in generators_value.items()
        )
    )
    hand_values = config.get("hand_geometries", {})
    if not isinstance(hand_values, Mapping):
        raise TypeError(f"{path}.hand_geometries must be a mapping.")
    if hand_values and robot_profile_binding is None:
        raise ValueError("Hand geometry declarations require a decoded robot profile.")
    hand_geometries = tuple(
        sorted(
            (
                _identifier(target_id, path=f"{path}.hand_geometries keys"),
                _decode_hand_geometry(
                    item,
                    path=f"{path}.hand_geometries.{target_id}",
                    target_id=target_id,
                    profile=robot_profile_binding,
                ),
            )
            for target_id, item in hand_values.items()
        )
    )
    handover = tuple(
        _decode_handover_pose_provider(
            item,
            path=f"{path}.handover_pose_providers[{index}]",
        )
        for index, item in enumerate(
            _sequence(
                config.get("handover_pose_providers", ()),
                path=f"{path}.handover_pose_providers",
            )
        )
    )
    from .simulation.cable import (
        _decode_cable_service,
        _CablePickFactory,
        _CableMoveFactory,
        _CableJointFactory,
        _CableCheckFactory,
    )

    cable = (
        None
        if "cable_material" not in config
        else _decode_cable_service(config["cable_material"])
    )
    lowerers = tuple(
        _decode_registered_lowerer(
            item,
            path=f"{path}.registered_semantic_lowerers[{index}]",
        )
        for index, item in enumerate(
            _sequence(
                config.get("registered_semantic_lowerers", ()),
                path=f"{path}.registered_semantic_lowerers",
            )
        )
    )
    if cable is not None:
        lowerers += tuple(
            factory(cable)
            for factory in (
                _CablePickFactory,
                _CableMoveFactory,
                _CableJointFactory,
                _CableCheckFactory,
            )
        )
    if cable is not None and cable.operations:
        from .simulation._cable_contact import (
            CableCompactPickFactory,
            CableCompactPlaceFactory,
        )

        lowerers += tuple(
            factory(cable)
            for kind, factory in (
                ("pick_up", CableCompactPickFactory),
                ("place", CableCompactPlaceFactory),
            )
            if any(operation.kind == kind for operation in cable.operations)
        )
    lowerer_call_ids = tuple(factory.call_id for factory in lowerers)
    if len(set(lowerer_call_ids)) != len(lowerer_call_ids):
        raise ValueError(
            f"{path}.registered_semantic_lowerers contains duplicate call IDs."
        )
    if "parallel_safety" in config:
        from .simulation._calibrated_safety import (
            _EmptyArenaSafetyFactory,
            _WorkcellSafetyFactory,
        )

        spec = config["parallel_safety"]
        if spec == "calibrated_empty_arena":
            safety = _EmptyArenaSafetyFactory()
        else:
            scope = f"{path}.parallel_safety"
            service = _mapping(
                spec,
                path=scope,
                required=frozenset({"kind"}),
                optional=frozenset({"pad_contacts"}),
            )
            if service["kind"] != "calibrated_workcell":
                raise ValueError(f"{scope}: unknown calibrated collision service")
            contacts = []
            for item in _sequence(
                service.get("pad_contacts", ()), path=f"{scope}.pad_contacts"
            ):
                row = _mapping(item, path=scope, required=frozenset({"eef", "object"}))
                contacts.append(
                    (
                        _identifier(row["eef"], path=scope),
                        _identifier(row["object"], path=scope),
                    )
                )
            if len(set(contacts)) != len(contacts):
                raise ValueError(f"{scope}: duplicate pad contact")
            safety = _WorkcellSafetyFactory(pad_contacts=tuple(contacts))
    evidence = (
        None
        if "control_part_evidence" not in config
        else _decode_control_part_evidence(
            config["control_part_evidence"],
            path=f"{path}.control_part_evidence",
        )
    )
    nominal = []
    for index, value in enumerate(
        _sequence(
            config.get("nominal_motion_sources", ()),
            path=f"{path}.nominal_motion_sources",
        )
    ):
        item_path = f"{path}.nominal_motion_sources[{index}]"
        if isinstance(value, Mapping) and value.get("provider_id") == "demo_skill":
            from .demo_skill import _ConfiguredDemoSkillSource

            item = _mapping(
                value,
                path=item_path,
                required=frozenset(
                    {
                        "call_index",
                        "program_fingerprint",
                        "provider_id",
                        "revision",
                        "asset_manifest",
                        "asset_sha256",
                        "call_id",
                    }
                ),
                optional=frozenset({"contact_sensor_uid", "tcp_contact_links"}),
            )
            if item["revision"] != "1":
                raise ValueError("unsupported DemoSkill provider revision")
            declaration = _ConfiguredDemoSkillSource(
                call_index=item["call_index"],
                program_fingerprint=item["program_fingerprint"],
                asset_manifest=item["asset_manifest"],
                asset_sha256=item["asset_sha256"],
                call_id=item["call_id"],
                contact_sensor_uid=item.get("contact_sensor_uid"),
                tcp_contact_links=tuple(item.get("tcp_contact_links", ())),
            )
            declaration.validate_source()
            nominal.append(declaration)
            continue
        item = _mapping(
            value,
            path=item_path,
            required=frozenset(
                {
                    "call_index",
                    "program_fingerprint",
                    "provider_id",
                    "revision",
                    "prototype_manifest",
                    "prototype_sha256",
                    "object_entity_id",
                }
            ),
            optional=frozenset(
                {
                    "target_entity_id",
                    "target_entity_to_reference",
                    "authority",
                    "gripper_mode",
                    "require_collision_validation",
                    "refinement",
                }
            ),
        )
        if item["provider_id"] != "real2sim.prototype" or item["revision"] != "1":
            raise ValueError(f"{item_path} names an unknown provider or revision")
        refinement = None
        if item.get("refinement") is not None:
            from embodichain.lab.sim.motion.refinement import MotionRefinementCfg

            options = _mapping(
                item["refinement"],
                path=f"{item_path}.refinement",
                required=frozenset(),
                optional=frozenset(
                    {
                        "max_translation_m",
                        "max_rotation_rad",
                        "smoothing_weight",
                        "project_pick_lift",
                        "project_pick_approach",
                        "project_free_boundaries",
                        "pick_entry_projection_samples",
                        "max_candidates",
                        "seed",
                        "support_margin_m",
                        "max_release_gap_m",
                        "max_iterations",
                    }
                ),
            )
            refinement = MotionRefinementCfg(**options)
        declaration = _ConfiguredPrototypeSource(
            call_index=_integer(
                item["call_index"], path=f"{item_path}.call_index", minimum=0
            ),
            program_fingerprint=_identifier(
                item["program_fingerprint"], path=f"{item_path}.program_fingerprint"
            ),
            prototype_manifest=_identifier(
                item["prototype_manifest"], path=f"{item_path}.prototype_manifest"
            ),
            prototype_sha256=_identifier(
                item["prototype_sha256"], path=f"{item_path}.prototype_sha256"
            ),
            object_entity_id=_identifier(
                item["object_entity_id"], path=f"{item_path}.object_entity_id"
            ),
            target_entity_id=_optional_identifier(
                item.get("target_entity_id"), path=f"{item_path}.target_entity_id"
            ),
            target_entity_to_reference=(
                None
                if item.get("target_entity_to_reference") is None
                else _pose_matrix(
                    item["target_entity_to_reference"],
                    path=f"{item_path}.target_entity_to_reference",
                )
            ),
            authority=_identifier(
                item.get("authority", "qpos"), path=f"{item_path}.authority"
            ),
            gripper_mode=_identifier(
                item.get("gripper_mode", "recorded"), path=f"{item_path}.gripper_mode"
            ),
            require_collision_validation=_boolean(
                item.get("require_collision_validation", True),
                path=f"{item_path}.require_collision_validation",
            ),
            refinement=refinement,
        )
        declaration.validate_source()
        nominal.append(declaration)
    if len({item.call_index for item in nominal}) != len(nominal):
        raise ValueError(f"{path}.nominal_motion_sources has duplicate call indices")
    return _DecodedRuntimeServices(
        grasp_pose_generators=generators,
        hand_geometries=hand_geometries,
        handover_pose_providers=handover,
        registered_semantic_lowerers=lowerers,
        cable_material=cable,
        control_part_evidence=evidence,
        parallel_safety=safety,
        nominal_motion_sources=tuple(nominal),
        settle_presets=(
            None
            if "settle_presets" not in config
            else _decode_settle_presets(
                config["settle_presets"], path=f"{path}.settle_presets"
            )
        ),
    )


@dataclass(frozen=True, slots=True)
class _ConfiguredTaskProgramAdapterFactory:
    """Expose one config identity while delegating live adapter construction."""

    delegate: SimulationTaskProgramAdapterFactory
    integration_fingerprint: str
    nominal_motion_sources: tuple[_ConfiguredPrototypeSource, ...] = ()

    @property
    def registration(self) -> SimulationTaskProgramRegistration:
        """Return the immutable registration owned by the delegate."""
        return self.delegate.registration

    def create_adapter(
        self,
        environment: object,
        *,
        grasp_contact_frames: Mapping[str, object] | None = None,
    ) -> TaskProgramEnvironmentAdapter:
        """Create a live adapter for an initialized environment."""
        from .demo_skill import _ConfiguredDemoSkillSource

        if any(
            isinstance(item, _ConfiguredDemoSkillSource)
            for item in self.nominal_motion_sources
        ):
            if getattr(environment, "num_envs", None) != 1:
                raise ValueError("configured Demo Skills require num_envs == 1")
        adapter = self.delegate.create_adapter(
            environment, grasp_contact_frames=grasp_contact_frames
        )
        adapter._set_configured_nominal_sources(self.nominal_motion_sources)
        return adapter


def _decode_evaluation(
    value: Mapping[str, object] | None,
    scene: SimulationSceneBinding,
    *,
    robot_profile: SimulationRobotSkillProfileBinding | None = None,
    robot_links: Mapping[str, str] | None = None,
    registry: PredicateRegistry | None = None,
    cable_material: object | None = None,
    measurement_plan: _EpisodeMeasurementPlan | None = None,
    transport_targets: Mapping[str, _MoveHeldObjectLowererFactory] | None = None,
) -> tuple[dict[str, CompiledEvaluation], tuple[str, ...], tuple[str, ...]]:
    if value is None:
        return {}, (), ()
    component = _mapping(
        value,
        path="evaluation",
        required=frozenset({"graph"}),
        optional=frozenset({"final_acceptance", "process_constraints", "measurements"}),
    )
    graph = EvaluationSpec.from_dict(component["graph"])
    channels = {
        f"rigid_objects/{binding.entity_id}/{quantity}": f"rigid_objects/{binding.simulation_uid}/{quantity}"
        for binding in scene.rigid_objects
        for quantity in ("pose", "frame", "segment_start_frame", "lin_vel", "ang_vel")
    }
    if cable_material is not None:
        for quantity in cable_material.metrics:
            channels[f"cables/{cable_material.entity_id}/{quantity}"] = (
                f"cables/{cable_material.simulation_uid}/{quantity}"
            )
    if measurement_plan is not None:
        channels.update(measurement_plan.channels())
    articulations = {
        binding.entity_id: binding.simulation_uid for binding in scene.articulations
    }
    for link in scene.links:
        for quantity in ("position", "frame"):
            channels[f"links/{link.entity_id}/{quantity}"] = (
                f"links/{articulations[link.articulation_id]}/{link.native_link_name}/{quantity}"
            )
    for alias, link in (robot_links or {}).items():
        channels[f"robot_links/{alias}/position"] = f"robot_links/{link}/position"
    endpoint_presets = {}
    if robot_profile is not None:
        presets = {preset.preset_id: preset for preset in robot_profile.command_presets}
        for resource in robot_profile.resources:
            if not isinstance(resource, ControlPartResourceBinding):
                continue
            for endpoint in resource.endpoints:
                for quantity in ("qpos", "command"):
                    channels[
                        f"robot/{resource.resource_id}/{endpoint.endpoint_id}/{quantity}"
                    ] = f"robot/{endpoint.control_part}/{quantity}"
                preset = presets.get(endpoint.command_preset)
                if preset is not None and preset.control_part == endpoint.control_part:
                    endpoint_presets[
                        f"robot/{resource.resource_id}/{endpoint.endpoint_id}/qpos"
                    ] = preset
    rules = {}
    field_kinds = {}
    for name, rule in graph.rules.items():
        if isinstance(rule, PredicateSpec):
            inputs = {}
            for role, field in rule.bindings.items():
                field = _identifier(
                    field, path=f"evaluation.graph.rules.{name}.bindings.{role}"
                )
                if field in channels:
                    native = channels[field]
                    if _is_segment_start_field(native) and (
                        rule.kind != "lift" or role != "baseline"
                    ):
                        raise ValueError(
                            "A segment-start pose can only bind a lift baseline."
                        )
                elif field.startswith("fluids/"):
                    parts = field.split("/")
                    if (
                        len(parts) != 4
                        or not all(parts)
                        or parts[-1] != "received_volume"
                    ):
                        raise ValueError(f"Invalid fluid evaluation field {field!r}.")
                    native = field
                elif field.startswith("material_points/"):
                    if len(field.split("/")) != 3 or not all(field.split("/")):
                        raise ValueError(
                            f"Invalid material-point evaluation field {field!r}."
                        )
                    native = field
                elif field.startswith("deformables/"):
                    from embodichain.lab.evaluation._deformable import (
                        _centroid_selection,
                    )

                    _centroid_selection(field)
                    native = field
                else:
                    parts = field.split("/")
                    if (
                        len(parts) != 4
                        or parts[0] != "articulations"
                        or parts[1] not in articulations
                        or parts[2] != "qpos"
                        or not parts[3]
                    ):
                        raise ValueError(f"Unresolved evaluation field {field!r}.")
                    native = f"articulations/{articulations[parts[1]]}/qpos/{parts[3]}"
                inputs[role] = native
                field_kinds[native] = _raw_field_kind(native)
            params = rule.params
            if rule.kind == "near_frame_target" and "transport_target" in params:
                raw = _mapping(
                    params,
                    path=f"evaluation.graph.rules.{name}.params",
                    required=frozenset({"transport_target", "tolerance"}),
                    optional=frozenset({"axes", "inclusive"}),
                )
                target_id = _identifier(
                    raw["transport_target"],
                    path=f"evaluation.graph.rules.{name}.params.transport_target",
                )
                target = (transport_targets or {}).get(target_id)
                if target is None or rule.bindings.get("reference") != (
                    f"rigid_objects/{target.reference_entity_id}/frame"
                ):
                    raise ValueError(
                        f"evaluation.graph.rules.{name}.params.transport_target must name a configured "
                        "transport target with the same reference entity."
                    )
                params = {
                    key: value
                    for key, value in raw.items()
                    if key != "transport_target"
                }
                params["displacement"] = tuple(
                    target.relative_pose[i] for i in (3, 7, 11)
                )
            if rule.kind == "command_preset_match":
                raw = _mapping(
                    params,
                    path=f"evaluation.graph.rules.{name}.params",
                    required=frozenset({"preset", "tolerance"}),
                )
                command = _identifier(raw["preset"], path="evaluation command preset")
                preset = endpoint_presets.get(rule.bindings.get("position"))
                if preset is None or command not in preset.commands:
                    raise ValueError(
                        f"Unknown embodiment command {command!r} for rule {name!r}."
                    )
                params = {
                    "tolerance": raw["tolerance"],
                    "preset": f"{preset.preset_id}/{command}",
                    "positions": preset.commands[command],
                }
            rule = PredicateSpec(rule.kind, inputs, params)
        rules[name] = rule
    registry = builtin_predicates() if registry is None else registry
    if not isinstance(registry, PredicateRegistry):
        raise TypeError("evaluation_registry must be a trusted PredicateRegistry.")
    compiled = registry.compile(
        EvaluationSpec(rules, graph.roots),
        field_kinds=field_kinds,
        field_layouts={
            field: field.rsplit("/", 1)[0]
            for field in field_kinds
            if field.startswith("robot/")
        },
    )
    result = {root: compiled.select(root) for root in compiled.roots}

    def refs_for(key: str) -> tuple[str, ...]:
        if key not in component:
            return ()
        raw = component[key]
        if type(raw) is not list or not raw:
            raise ValueError(f"evaluation.{key} must be a nonempty list of rule refs.")
        return tuple(
            _identifier(ref, path=f"evaluation.{key}[{index}]")
            for index, ref in enumerate(raw)
        )

    return result, refs_for("final_acceptance"), refs_for("process_constraints")


def _decode_configured_task_program_integration(
    value: object,
    *,
    planner_config: Mapping[str, object] | None = None,
    evaluation: Mapping[str, object] | None = None,
    evaluation_registry: PredicateRegistry | None = None,
    evaluation_robot_links: Mapping[str, str] | None = None,
) -> _ConfiguredTaskProgramIntegration:
    """Decode one composable, callable-free Task Program integration.

    Args:
        value: Provider-free scene, robot-profile, and runtime-service payload.
        planner_config: Optional execution-policy planner declaration retained
            for the live simulation adapter. It is deliberately kept outside
            the semantic integration payload.
    """
    path = "integration"
    config = _mapping(
        value,
        path=path,
        required=frozenset({"scene", "robot_profile"}),
        optional=frozenset({"runtime_services"}),
    )
    scene_binding = _decode_scene(config["scene"])
    robot_profile_binding = _decode_robot_profile(config["robot_profile"])
    services = _decode_runtime_services(
        config.get("runtime_services", {}), robot_profile_binding=robot_profile_binding
    )

    if services.cable_material is not None:
        cable = services.cable_material
        if not any(
            binding.entity_id == cable.entity_id
            and binding.simulation_uid == cable.simulation_uid
            for binding in scene_binding.cables
        ):
            raise ValueError(
                "The cable material service must match one declared scene cable binding."
            )
    call_catalog = builtin_semantic_call_catalog(
        include_transport=any(
            "move_held_object" in preset.skill_option_templates
            for preset in robot_profile_binding.presets
        )
    )
    for lowerer_factory in services.registered_semantic_lowerers:
        if isinstance(lowerer_factory, _TrajectoryPhaseFactory) and (
            lowerer_factory.feedback is not None
            and lowerer_factory.feedback.articulation_uid
            not in {binding.simulation_uid for binding in scene_binding.articulations}
        ):
            raise ValueError(
                "Trajectory feedback requires a declared scene articulation."
            )
        call_catalog = call_catalog.with_descriptor(
            SemanticCallDescriptor(
                call_id=lowerer_factory.call_id,
                spec_type=RegisteredSemanticCall,
                target_descriptor=lowerer_factory.target_descriptor,
            )
        )
    measurement_plan = (
        _decode_measurement_plan(evaluation["measurements"], scene_binding)
        if isinstance(evaluation, Mapping) and "measurements" in evaluation
        else None
    )
    conditions, final_refs, process_refs = _decode_evaluation(
        evaluation,
        scene_binding,
        robot_profile=robot_profile_binding,
        robot_links=evaluation_robot_links,
        registry=evaluation_registry,
        cable_material=services.cable_material,
        measurement_plan=measurement_plan,
        transport_targets={
            factory.target_id: factory
            for factory in services.registered_semantic_lowerers
            if type(factory) is _MoveHeldObjectLowererFactory
        },
    )
    registration = SimulationTaskProgramRegistration(
        scene_binding=scene_binding,
        evaluation_conditions=conditions,
        evaluation_final_refs=final_refs,
        evaluation_process_refs=process_refs,
        episode_measurement=measurement_plan,
        robot_profile_binding=robot_profile_binding,
        call_catalog=call_catalog,
        parallel_safety_factory=services.parallel_safety,
        handover_pose_providers=services.handover_pose_providers,
        control_part_evidence_factory=services.control_part_evidence,
        registered_semantic_lowerer_factories=(services.registered_semantic_lowerers),
        **(
            {}
            if services.settle_presets is None
            else {"settle_presets": dict(services.settle_presets)}
        ),
    )
    grasp_fingerprint = tuple(
        {
            "target_id": target_id,
            "factory": {
                key: value
                for key, value in asdict(factory).items()
                if not (
                    key
                    in {
                        "approach_deviation_angle",
                        "max_candidates",
                        "center_mode",
                        "angle_weight",
                        "center_weight",
                        "validation_approach_directions",
                        "validation_support_up_axis",
                        "validation_physics_config",
                    }
                    and value is None
                )
                and not (key == "tcp_symmetry" and value == "none")
                # An explicitly fixed hand still executes its historic command.
                # Width-aware policies change deployment identity, including
                # the default 10% preload.
                and not (
                    key in {"closing_mode", "preload_ratio"}
                    and factory.closing_mode == "fixed"
                )
            },
        }
        for target_id, factory in services.grasp_pose_generators
    )
    fingerprint_payload = {
        "registration": registration.fingerprint,
        "grasp_pose_generators": grasp_fingerprint,
        "planner_config": deepcopy(planner_config),
    }
    if services.hand_geometries:
        fingerprint_payload["hand_geometries"] = tuple(
            {"target_id": target_id, "factory": asdict(factory)}
            for target_id, factory in services.hand_geometries
        )
    if services.nominal_motion_sources:
        fingerprint_payload["nominal_motion_sources"] = [
            {
                key: value
                for key, value in asdict(item).items()
                if key not in {"prototype_manifest", "asset_manifest"}
            }
            for item in services.nominal_motion_sources
        ]
    integration_fingerprint = hashlib.sha256(
        json.dumps(
            fingerprint_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    delegate = SimulationTaskProgramAdapterFactory(
        registration,
        grasp_pose_generator_factories=dict(services.grasp_pose_generators),
        hand_geometry_cfg_factories=dict(services.hand_geometries),
        planner_config=planner_config,
    )
    adapter_factory = _ConfiguredTaskProgramAdapterFactory(
        delegate=delegate,
        integration_fingerprint=integration_fingerprint,
        nominal_motion_sources=services.nominal_motion_sources,
    )
    return _ConfiguredTaskProgramIntegration(
        registration=registration,
        adapter_factory=adapter_factory,
        integration_fingerprint=integration_fingerprint,
    )
