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

"""Strict JSON/YAML-value decoder for declarative Task Programs."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, runtime_checkable

from .schema import (
    ArticulationJointPositionValidatorCfg,
    BarrierCfg,
    ConditionValidatorCfg,
    MAX_PROGRAM_DEPTH,
    MAX_REPEAT_COUNT,
    CyclicPoseTargetCfg,
    PoseTargetCfg,
    SceneRelativePoseTargetCfg,
    MoveHeldObjectCfg,
    HoldPostCfg,
    TaskProgramCfg,
    TaskProgramIntegrationCfg,
    HandOverCfg,
    InvokeCfg,
    ObjectNearRelativeTargetValidatorCfg,
    ObjectNearTargetValidatorCfg,
    ObjectLiftedValidatorCfg,
    ObjectRelativePositionValidatorCfg,
    ObjectUprightValidatorCfg,
    ParallelCfg,
    PickCfg,
    PlaceCfg,
    PoseCfg,
    PostPolicyCfg,
    ProgramNodeCfg,
    RegisteredSemanticCallCfg,
    RepeatCfg,
    SegmentCfg,
    SegmentContractCfg,
    SegmentEvidenceCfg,
    SemanticCallCfg,
    SequenceCfg,
    TargetCfg,
    TargetRefCfg,
    ValidatorCfg,
    WaitStablePostCfg,
)

if TYPE_CHECKING:
    from .authoring import NormalizedTaskProgram

ConfigPathPart: TypeAlias = str | int
ConfigPath: TypeAlias = tuple[ConfigPathPart, ...]
SceneReferenceRole: TypeAlias = Literal[
    "entity",
    "object",
    "articulation",
    "affordance",
    "object_or_affordance",
    "object_or_link",
]

_MAX_INPUT_DEPTH = 128
_MAX_INPUT_NODES = 100_000
_ENV_TRAVERSAL_PATTERN = re.compile(
    r"(?:\$?(?:env|environment)(?:\.[A-Za-z_][A-Za-z0-9_]*)+|"
    r"\$\{(?:env|environment)(?:\.[A-Za-z_][A-Za-z0-9_]*)+\})"
)
_FORBIDDEN_KEYS = frozenset(
    {
        "__import__",
        "attribute_path",
        "callable",
        "environment_path",
        "env_path",
        "eval",
        "exec",
        "expression",
        "getattr",
        "import",
        "module",
        "python",
    }
)


def render_config_path(path: ConfigPath) -> str:
    """Render one configuration path using JSONPath-like notation.

    Args:
        path: Tuple of mapping keys and sequence indices.

    Returns:
        Stable human-readable path beginning at ``$``.
    """
    rendered = "$"
    for part in path:
        if type(part) is int:
            rendered += f"[{part}]"
        elif re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", part) is not None:
            rendered += f".{part}"
        else:
            rendered += f"[{part!r}]"
    return rendered


class TaskProgramConfigError(ValueError):
    """Base pathful diagnostic for Task Program configuration failures."""

    def __init__(self, code: str, path: ConfigPath, message: str) -> None:
        """Create one stable pathful diagnostic.

        Args:
            code: Machine-readable failure code.
            path: Exact configuration location.
            message: Human-readable explanation.
        """
        self.code = code
        self.path = tuple(path)
        self.message = message
        super().__init__(f"{render_config_path(self.path)}: {message} [{code}]")


class TaskProgramDecodeError(TaskProgramConfigError):
    """Raised when untrusted data does not match a supported strict schema."""


class TaskProgramValidationError(TaskProgramConfigError):
    """Raised when an explicit static integration context rejects a reference."""


@runtime_checkable
class TaskProgramValidationContext(Protocol):
    """Provider-free static validation boundary for external references.

    Implementations may resolve profile, scene, preset, catalog, affordance, and
    resource IDs, but must not observe simulation state, construct planners, or
    execute calls.

    ``object_relative_position`` references are validated with role
    ``"object"``. A context that also accepts articulation links there opts in
    with the class attribute ``supports_link_references = True``; it then
    receives role ``"object_or_link"`` for those references instead.
    """

    def validate_integration(
        self,
        integration: TaskProgramIntegrationCfg,
        *,
        path: ConfigPath,
    ) -> None:
        """Validate integration references at ``path``."""

    def validate_semantic_call(
        self,
        call: SemanticCallCfg,
        *,
        path: ConfigPath,
    ) -> None:
        """Validate catalog identity, schema revision, and resource overrides."""

    def validate_scene_reference(
        self,
        reference: str,
        *,
        role: SceneReferenceRole,
        path: ConfigPath,
    ) -> None:
        """Validate one canonical scene reference with its semantic role."""

    def validate_post_policy(
        self,
        policy: PostPolicyCfg,
        *,
        path: ConfigPath,
    ) -> None:
        """Validate a post-policy kind and its named preset."""

    def validate_validator(
        self,
        validator: ValidatorCfg,
        *,
        path: ConfigPath,
    ) -> None:
        """Validate one registered segment-validator contract."""


def _error(code: str, path: ConfigPath, message: str) -> TaskProgramDecodeError:
    """Build one decoder diagnostic."""
    return TaskProgramDecodeError(code, path, message)


def _clone_untrusted_value(
    value: object,
    *,
    path: ConfigPath,
    active: set[int],
    budget: list[int],
    depth: int,
) -> object:
    """Own and validate one bounded JSON-compatible value tree."""
    if depth > _MAX_INPUT_DEPTH:
        raise _error(
            "input_too_deep",
            path,
            f"Input exceeds nesting depth limit {_MAX_INPUT_DEPTH}.",
        )
    budget[0] -= 1
    if budget[0] < 0:
        raise _error(
            "input_too_large",
            path,
            f"Input exceeds node limit {_MAX_INPUT_NODES}.",
        )
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise _error("non_finite_number", path, "Floats must be finite.")
        return value
    if type(value) is str:
        # Instructions are inert text. A registered call's arguments remain
        # subject to the executable-payload checks even if a key has this name.
        if path == ("instruction",) or (
            path
            and path[0] == "program"
            and path[-1] == "instruction"
            and "call" not in path
        ):
            return value
        stripped = value.strip()
        lowered = stripped.lower()
        if lowered.startswith(("__import__(", "eval(", "exec(", "import ", "from ")):
            raise _error(
                "executable_expression",
                path,
                "Imports, eval, exec, and executable expressions are forbidden.",
            )
        if _ENV_TRAVERSAL_PATTERN.fullmatch(stripped) is not None:
            raise _error(
                "environment_traversal",
                path,
                "Dotted environment attribute traversal is forbidden.",
            )
        return value
    if type(value) is list:
        identity = id(value)
        if identity in active:
            raise _error("cyclic_input", path, "Input contains a cyclic list.")
        active.add(identity)
        try:
            return [
                _clone_untrusted_value(
                    item,
                    path=(*path, index),
                    active=active,
                    budget=budget,
                    depth=depth + 1,
                )
                for index, item in enumerate(value)
            ]
        finally:
            active.remove(identity)
    if type(value) is dict:
        identity = id(value)
        if identity in active:
            raise _error("cyclic_input", path, "Input contains a cyclic mapping.")
        active.add(identity)
        try:
            result: dict[str, object] = {}
            for key, item in value.items():
                if type(key) is not str:
                    raise _error(
                        "invalid_mapping_key",
                        path,
                        "Mapping keys must be exact strings.",
                    )
                if key.lower() in _FORBIDDEN_KEYS:
                    raise _error(
                        "forbidden_construct",
                        (*path, key),
                        f"Field {key!r} requests executable or traversal behavior.",
                    )
                result[key] = _clone_untrusted_value(
                    item,
                    path=(*path, key),
                    active=active,
                    budget=budget,
                    depth=depth + 1,
                )
            return result
        finally:
            active.remove(identity)
    raise _error(
        "non_declarative_value",
        path,
        f"{type(value).__name__} is not JSON-compatible declarative data; "
        "callables, classes, modules, tensors, and live objects are forbidden.",
    )


def _expect_mapping(value: object, *, path: ConfigPath) -> dict[str, object]:
    """Require one exact mapping."""
    if type(value) is not dict:
        raise _error("expected_mapping", path, "Expected an object mapping.")
    return value


def _expect_list(value: object, *, path: ConfigPath) -> list[object]:
    """Require one exact JSON list."""
    if type(value) is not list:
        raise _error("expected_list", path, "Expected a list.")
    return value


_MISPLACED_FIELD_HINTS: dict[str, str] = {
    "speed": (
        " Motion timing and speed belong in execution_policy "
        "(e.g. execution_policy.overrides.motion.velocity_limit or sample_count)."
    ),
    "velocity": (
        " Motion speed belongs in execution_policy "
        "(e.g. execution_policy.overrides.motion.velocity_limit)."
    ),
    "velocity_limit": (" Motion limits belong in execution_policy.overrides.motion."),
    "acceleration_limit": (
        " Motion limits belong in execution_policy.overrides.motion."
    ),
    "sample_count": (
        " Trajectory sampling count belongs in execution_policy.overrides.motion."
    ),
    "planner": " Planner selection belongs in execution_policy.planner.",
    "timeout": (
        " Skill timeouts belong in execution_policy.overrides.recovery.skill_timeout."
    ),
    "skill_timeout": (
        " Skill timeouts belong in execution_policy.overrides.recovery.skill_timeout."
    ),
    "robot": (" Robot and sensor definitions belong in embodiment, not program.yaml."),
    "embodiment": (
        " Embodiment selection belongs in the runnable deployment YAML, not program.yaml."
    ),
    "physics": (
        " Physics backend selection belongs in the physical environment component, "
        "not program.yaml."
    ),
    "pre_grasp_distance": (
        " Grasp/placement tuning belongs in integration.yaml under profile.skill_options."
    ),
    "lift_height": (
        " Grasp/placement tuning belongs in integration.yaml under profile.skill_options."
    ),
    "hand_interp_steps": (
        " Gripper interpolation tuning belongs in integration.yaml under profile.skill_options."
    ),
}


def _validate_fields(
    value: dict[str, object],
    *,
    allowed: frozenset[str],
    required: frozenset[str],
    path: ConfigPath,
) -> None:
    """Reject unknown fields and report the first missing required field."""
    unknown = sorted(set(value).difference(allowed))
    if unknown:
        field_name = unknown[0]
        hint = _MISPLACED_FIELD_HINTS.get(field_name, "")
        raise _error(
            "unknown_field",
            (*path, field_name),
            f"Unknown field {field_name!r}; allowed fields are {sorted(allowed)}.{hint}",
        )
    missing = sorted(required.difference(value))
    if missing:
        field_name = missing[0]
        raise _error(
            "missing_field",
            (*path, field_name),
            f"Missing required field {field_name!r}.",
        )


def _expect_identifier(value: object, *, path: ConfigPath) -> str:
    """Require one exact non-empty identifier."""
    if type(value) is not str or not value or value != value.strip():
        raise _error(
            "invalid_identifier",
            path,
            "Expected a non-empty string without outer whitespace.",
        )
    return value


def _expect_discriminator(
    value: dict[str, object],
    *,
    path: ConfigPath,
    supported: tuple[str, ...],
) -> str:
    """Read one required exact string discriminator."""
    if "kind" not in value:
        raise _error(
            "missing_discriminator",
            (*path, "kind"),
            "Missing required discriminator 'kind'.",
        )
    kind = value["kind"]
    if type(kind) is not str or kind not in supported:
        raise _error(
            "unknown_discriminator",
            (*path, "kind"),
            f"Unsupported discriminator {kind!r}; expected one of {supported}.",
        )
    return kind


def _decode_resources(value: object, *, path: ConfigPath) -> dict[str, str]:
    """Decode one strict slot-to-resource mapping."""
    mapping = _expect_mapping(value, path=path)
    return {
        _expect_identifier(slot_id, path=(*path, slot_id)): _expect_identifier(
            resource_id,
            path=(*path, slot_id),
        )
        for slot_id, resource_id in mapping.items()
    }


def _construct(
    constructor: Callable[..., object],
    *,
    path: ConfigPath,
    **kwargs: object,
) -> object:
    """Construct one config value and wrap invariant failures pathfully."""
    try:
        return constructor(**kwargs)
    except TaskProgramConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise _error("invalid_value", path, str(exc)) from exc


def _decode_segment_contract(value: object, *, path: ConfigPath) -> SegmentContractCfg:
    raw = _expect_mapping(value, path=path)
    _validate_fields(
        raw,
        allowed=frozenset({"prerequisites", "outcomes"}),
        required=frozenset({"outcomes"}),
        path=path,
    )
    groups = {}
    for group in ("prerequisites", "outcomes"):
        groups[group] = []
        for index, item in enumerate(
            _expect_list(raw.get(group, []), path=(*path, group))
        ):
            item_path = (*path, group, index)
            entry = _expect_mapping(item, path=item_path)
            _validate_fields(
                entry,
                allowed=frozenset({"kind", "ref", "assurance", "required"}),
                required=frozenset({"kind", "ref"}),
                path=item_path,
            )
            groups[group].append(
                _construct(SegmentEvidenceCfg, path=item_path, **entry)
            )
    return _construct(SegmentContractCfg, path=path, **groups)


def _decode_pose(value: object, *, path: ConfigPath) -> PoseCfg:
    """Decode one finite pose value."""
    mapping = _expect_mapping(value, path=path)
    _validate_fields(
        mapping,
        allowed=frozenset({"position", "quaternion_xyzw"}),
        required=frozenset({"position", "quaternion_xyzw"}),
        path=path,
    )
    position_values = _expect_list(mapping["position"], path=(*path, "position"))
    quaternion_values = _expect_list(
        mapping["quaternion_xyzw"],
        path=(*path, "quaternion_xyzw"),
    )
    if len(position_values) != 3:
        raise _error(
            "invalid_pose_shape",
            (*path, "position"),
            "position must contain exactly three numbers.",
        )
    if len(quaternion_values) != 4:
        raise _error(
            "invalid_pose_shape",
            (*path, "quaternion_xyzw"),
            "quaternion_xyzw must contain exactly four numbers.",
        )
    for name, values in (
        ("position", position_values),
        ("quaternion_xyzw", quaternion_values),
    ):
        for index, number in enumerate(values):
            if type(number) not in (int, float):
                raise _error(
                    "invalid_number",
                    (*path, name, index),
                    "Pose components must be finite numbers, not bool values.",
                )
    return _construct(
        PoseCfg,
        path=path,
        position=tuple(position_values),
        quaternion_xyzw=tuple(quaternion_values),
    )  # type: ignore[return-value]


def _decode_target(value: object, *, path: ConfigPath) -> TargetCfg:
    """Decode one supported target provider."""
    mapping = _expect_mapping(value, path=path)
    kind = _expect_discriminator(
        mapping,
        path=path,
        supported=("cyclic_pose", "pose", "scene_relative"),
    )
    if kind in ("pose", "scene_relative"):
        fields = {"kind", "frame", "position", "quaternion_xyzw"}
        required = {"kind", "position", "quaternion_xyzw"}
        if kind == "scene_relative":
            fields.add("entity")
            required.add("entity")
        _validate_fields(
            mapping, allowed=frozenset(fields), required=frozenset(required), path=path
        )
        pose = _decode_pose(
            {key: mapping[key] for key in ("position", "quaternion_xyzw")}, path=path
        )
        kwargs = dict(
            position=pose.position,
            quaternion_xyzw=pose.quaternion_xyzw,
            frame=mapping.get("frame", "world" if kind == "pose" else "parent"),
        )
        if kind == "scene_relative":
            kwargs["entity"] = _expect_identifier(
                mapping["entity"], path=(*path, "entity")
            )
        return _construct(
            PoseTargetCfg if kind == "pose" else SceneRelativePoseTargetCfg,
            path=path,
            **kwargs,
        )
    _validate_fields(
        mapping,
        allowed=frozenset({"kind", "values"}),
        required=frozenset({"kind", "values"}),
        path=path,
    )
    values = tuple(
        _decode_pose(item, path=(*path, "values", index))
        for index, item in enumerate(
            _expect_list(mapping["values"], path=(*path, "values"))
        )
    )
    return _construct(
        CyclicPoseTargetCfg,
        path=path,
        kind=kind,
        values=values,
    )  # type: ignore[return-value]


def _decode_target_ref(
    value: object,
    *,
    path: ConfigPath,
    target_ids: frozenset[str],
) -> TargetRefCfg:
    """Decode and statically resolve one target reference."""
    mapping = _expect_mapping(value, path=path)
    kind = _expect_discriminator(mapping, path=path, supported=("target_ref",))
    _validate_fields(
        mapping,
        allowed=frozenset({"kind", "target"}),
        required=frozenset({"kind", "target"}),
        path=path,
    )
    target = _expect_identifier(mapping["target"], path=(*path, "target"))
    if target not in target_ids:
        raise _error(
            "unknown_target",
            (*path, "target"),
            f"Unknown target {target!r}; available targets are {sorted(target_ids)}.",
        )
    return _construct(
        TargetRefCfg,
        path=path,
        kind=kind,
        target=target,
    )  # type: ignore[return-value]


def _decode_call(
    value: object,
    *,
    path: ConfigPath,
    target_ids: frozenset[str],
) -> SemanticCallCfg:
    """Decode one discriminated semantic call."""
    mapping = _expect_mapping(value, path=path)
    kind = _expect_discriminator(
        mapping,
        path=path,
        supported=(
            "pick",
            "place",
            "hand_over",
            "move_held_object",
            "registered",
        ),
    )
    resources = _decode_resources(
        mapping.get("resources", {}),
        path=(*path, "resources"),
    )
    if kind == "pick":
        _validate_fields(
            mapping,
            allowed=frozenset({"kind", "object", "grasp", "resources"}),
            required=frozenset({"kind", "object"}),
            path=path,
        )
        grasp = mapping.get("grasp")
        if grasp is not None:
            grasp = _expect_identifier(grasp, path=(*path, "grasp"))
        return _construct(
            PickCfg,
            path=path,
            kind=kind,
            object=_expect_identifier(mapping["object"], path=(*path, "object")),
            grasp=grasp,
            resources=resources,
        )  # type: ignore[return-value]
    if kind == "move_held_object":
        _validate_fields(
            mapping,
            allowed=frozenset({"kind", "object", "at", "resources"}),
            required=frozenset({"kind", "object", "at"}),
            path=path,
        )
        return _construct(
            MoveHeldObjectCfg,
            path=path,
            object=_expect_identifier(mapping["object"], path=(*path, "object")),
            at=_decode_target_ref(
                mapping["at"], path=(*path, "at"), target_ids=target_ids
            ),
            resources=resources,
        )
    if kind == "place":
        _validate_fields(
            mapping,
            allowed=frozenset({"kind", "object", "at", "on", "inside", "resources"}),
            required=frozenset({"kind", "object"}),
            path=path,
        )
        at = (
            None
            if mapping.get("at") is None
            else _decode_target_ref(
                mapping["at"],
                path=(*path, "at"),
                target_ids=target_ids,
            )
        )
        on = mapping.get("on")
        inside = mapping.get("inside")
        if on is not None:
            on = _expect_identifier(on, path=(*path, "on"))
        if inside is not None:
            inside = _expect_identifier(inside, path=(*path, "inside"))
        return _construct(
            PlaceCfg,
            path=path,
            kind=kind,
            object=_expect_identifier(mapping["object"], path=(*path, "object")),
            at=at,
            on=on,
            inside=inside,
            resources=resources,
        )  # type: ignore[return-value]
    if kind == "hand_over":
        _validate_fields(
            mapping,
            allowed=frozenset({"kind", "object", "final_target", "resources"}),
            required=frozenset({"kind", "object"}),
            path=path,
        )
        final_target = (
            None
            if mapping.get("final_target") is None
            else _decode_target_ref(
                mapping["final_target"],
                path=(*path, "final_target"),
                target_ids=target_ids,
            )
        )
        return _construct(
            HandOverCfg,
            path=path,
            kind=kind,
            object=_expect_identifier(mapping["object"], path=(*path, "object")),
            final_target=final_target,
            resources=resources,
        )  # type: ignore[return-value]
    _validate_fields(
        mapping,
        allowed=frozenset({"kind", "call_id", "arguments", "resources"}),
        required=frozenset({"kind", "call_id"}),
        path=path,
    )
    arguments = _expect_mapping(
        mapping.get("arguments", {}),
        path=(*path, "arguments"),
    )
    return _construct(
        RegisteredSemanticCallCfg,
        path=path,
        kind=kind,
        call_id=_expect_identifier(mapping["call_id"], path=(*path, "call_id")),
        arguments=arguments,
        resources=resources,
    )  # type: ignore[return-value]


def _decode_post_policy(
    value: object, *, path: ConfigPath, target_ids: frozenset[str]
) -> PostPolicyCfg:
    """Decode one segment post-policy shared by the supported schemas."""
    mapping = _expect_mapping(value, path=path)
    kind = _expect_discriminator(mapping, path=path, supported=("wait_stable", "hold"))
    if kind == "hold":
        _validate_fields(
            mapping,
            allowed=frozenset(
                {
                    "kind",
                    "object",
                    "at",
                    "duration_s",
                    "position_tolerance",
                    "orientation_tolerance",
                }
            ),
            required=frozenset({"kind", "object", "at", "duration_s"}),
            path=path,
        )
        return _construct(
            HoldPostCfg,
            path=path,
            object=_expect_identifier(mapping["object"], path=(*path, "object")),
            at=_decode_target_ref(
                mapping["at"], path=(*path, "at"), target_ids=target_ids
            ),
            **{
                key: mapping[key]
                for key in ("duration_s", "position_tolerance", "orientation_tolerance")
                if key in mapping
            },
        )
    _validate_fields(
        mapping,
        allowed=frozenset({"kind", "entity", "preset"}),
        required=frozenset({"kind", "entity"}),
        path=path,
    )
    return _construct(
        WaitStablePostCfg,
        path=path,
        kind=kind,
        entity=_expect_identifier(mapping["entity"], path=(*path, "entity")),
        preset=_expect_identifier(
            mapping.get("preset", "rigid_object"),
            path=(*path, "preset"),
        ),
    )  # type: ignore[return-value]


def _decode_validator(
    value: object,
    *,
    path: ConfigPath,
    target_ids: frozenset[str],
) -> ValidatorCfg:
    """Decode one segment validator shared by the supported schemas."""
    mapping = _expect_mapping(value, path=path)
    kind = _expect_discriminator(
        mapping,
        path=path,
        supported=(
            "object_near_target",
            "object_near_relative_target",
            "articulation_joint_position",
            "object_lifted",
            "object_relative_position",
            "object_upright",
            "condition",
        ),
    )
    if kind == "condition":
        fields = frozenset({"kind", "ref"})
        _validate_fields(mapping, allowed=fields, required=fields, path=path)
        return _construct(
            ConditionValidatorCfg,
            path=path,
            ref=_expect_identifier(mapping["ref"], path=(*path, "ref")),
        )  # type: ignore[return-value]
    state_validator_types = {
        "object_lifted": (ObjectLiftedValidatorCfg, {"minimum_lift"}),
        "object_relative_position": (
            ObjectRelativePositionValidatorCfg,
            {"reference", "position_offset", "position_tolerance", "reference_frame"},
        ),
        "object_upright": (ObjectUprightValidatorCfg, {"maximum_tilt_degrees"}),
    }
    if kind in state_validator_types:
        config_type, fields = state_validator_types[kind]
        _validate_fields(
            mapping,
            allowed=frozenset({"kind", "object"} | fields),
            required=frozenset(
                {"kind", "object"}
                | ({"reference"} if kind == "object_relative_position" else set())
            ),
            path=path,
        )
        return _construct(config_type, path=path, **mapping)  # type: ignore[return-value]

    if kind == "articulation_joint_position":
        _validate_fields(
            mapping,
            allowed=frozenset(
                {
                    "kind",
                    "articulation",
                    "joint",
                    "minimum_position",
                    "maximum_position",
                }
            ),
            required=frozenset({"kind", "articulation", "joint"}),
            path=path,
        )
        minimum = mapping.get("minimum_position")
        maximum = mapping.get("maximum_position")
        for field_name, bound in (
            ("minimum_position", minimum),
            ("maximum_position", maximum),
        ):
            if bound is not None and type(bound) not in (int, float):
                raise _error(
                    "invalid_number",
                    (*path, field_name),
                    f"{field_name} must be a finite number, not bool.",
                )
        return _construct(
            ArticulationJointPositionValidatorCfg,
            path=path,
            kind=kind,
            articulation=_expect_identifier(
                mapping["articulation"],
                path=(*path, "articulation"),
            ),
            joint=_expect_identifier(mapping["joint"], path=(*path, "joint")),
            minimum_position=minimum,
            maximum_position=maximum,
        )  # type: ignore[return-value]

    if kind == "object_near_relative_target":
        _validate_fields(
            mapping,
            allowed=frozenset(
                {
                    "kind",
                    "object",
                    "reference",
                    "displacement",
                    "position_tolerance",
                }
            ),
            required=frozenset({"kind", "object", "reference", "displacement"}),
            path=path,
        )
        displacement = _expect_list(
            mapping["displacement"],
            path=(*path, "displacement"),
        )
        if len(displacement) != 3:
            raise _error(
                "invalid_vector_shape",
                (*path, "displacement"),
                "displacement must contain exactly three numbers.",
            )
        for index, number in enumerate(displacement):
            if type(number) not in (int, float):
                raise _error(
                    "invalid_number",
                    (*path, "displacement", index),
                    "Displacement components must be finite numbers, not bool values.",
                )
        tolerance = mapping.get("position_tolerance", 0.03)
        if type(tolerance) not in (int, float):
            raise _error(
                "invalid_number",
                (*path, "position_tolerance"),
                "position_tolerance must be a finite number, not bool.",
            )
        return _construct(
            ObjectNearRelativeTargetValidatorCfg,
            path=path,
            kind=kind,
            object=_expect_identifier(mapping["object"], path=(*path, "object")),
            reference=_expect_identifier(
                mapping["reference"],
                path=(*path, "reference"),
            ),
            displacement=tuple(displacement),
            position_tolerance=tolerance,
        )  # type: ignore[return-value]

    _validate_fields(
        mapping,
        allowed=frozenset({"kind", "object", "target", "position_tolerance"}),
        required=frozenset({"kind", "object", "target"}),
        path=path,
    )
    target = _expect_identifier(mapping["target"], path=(*path, "target"))
    if target not in target_ids:
        raise _error(
            "unknown_target",
            (*path, "target"),
            f"Unknown target {target!r}; available targets are {sorted(target_ids)}.",
        )
    tolerance = mapping.get("position_tolerance", 0.03)
    if type(tolerance) not in (int, float):
        raise _error(
            "invalid_number",
            (*path, "position_tolerance"),
            "position_tolerance must be a finite number, not bool.",
        )
    return _construct(
        ObjectNearTargetValidatorCfg,
        path=path,
        kind=kind,
        object=_expect_identifier(mapping["object"], path=(*path, "object")),
        target=target,
        position_tolerance=tolerance,
    )  # type: ignore[return-value]


def _decode_barrier(value: object, *, path: ConfigPath) -> BarrierCfg:
    """Decode the synchronization metadata owned by one parallel node."""
    mapping = _expect_mapping(value, path=path)
    kind = _expect_discriminator(mapping, path=path, supported=("barrier",))
    _validate_fields(
        mapping,
        allowed=frozenset({"kind", "name", "timeout_steps", "failure_policy"}),
        required=frozenset({"kind", "name"}),
        path=path,
    )
    timeout_steps = mapping.get("timeout_steps", 1_000)
    if type(timeout_steps) is not int or timeout_steps <= 0:
        raise _error(
            "invalid_barrier_timeout",
            (*path, "timeout_steps"),
            "Barrier timeout_steps must be a positive integer.",
        )
    failure_policy = mapping.get("failure_policy", "fail_fast")
    if failure_policy != "fail_fast":
        raise _error(
            "unsupported_failure_policy",
            (*path, "failure_policy"),
            "Barrier failure_policy must be exactly 'fail_fast'.",
        )
    return _construct(
        BarrierCfg,
        path=path,
        kind=kind,
        name=_expect_identifier(mapping["name"], path=(*path, "name")),
        timeout_steps=timeout_steps,
        failure_policy=failure_policy,
    )  # type: ignore[return-value]


def _decode_program_node(
    value: object,
    *,
    path: ConfigPath,
    target_ids: frozenset[str],
    depth: int,
) -> ProgramNodeCfg:
    """Recursively decode one bounded schema-version-2 program node."""
    if depth > MAX_PROGRAM_DEPTH:
        raise _error(
            "program_too_deep",
            path,
            "Program AST exceeds the configured nesting depth.",
        )
    mapping = _expect_mapping(value, path=path)
    kind = _expect_discriminator(
        mapping,
        path=path,
        supported=("sequence", "repeat", "segment", "invoke", "parallel"),
    )
    if kind == "sequence":
        _validate_fields(
            mapping,
            allowed=frozenset({"kind", "items"}),
            required=frozenset({"kind", "items"}),
            path=path,
        )
        items = tuple(
            _decode_program_node(
                item,
                path=(*path, "items", index),
                target_ids=target_ids,
                depth=depth + 1,
            )
            for index, item in enumerate(
                _expect_list(mapping["items"], path=(*path, "items"))
            )
        )
        return _construct(
            SequenceCfg,
            path=path,
            kind=kind,
            items=items,
        )  # type: ignore[return-value]
    if kind == "repeat":
        _validate_fields(
            mapping,
            allowed=frozenset({"kind", "count", "body"}),
            required=frozenset({"kind", "count", "body"}),
            path=path,
        )
        count = mapping["count"]
        if type(count) is not int or not 1 <= count <= MAX_REPEAT_COUNT:
            raise _error(
                "invalid_repeat_count",
                (*path, "count"),
                f"Repeat count must be an integer in [1, {MAX_REPEAT_COUNT}].",
            )
        return _construct(
            RepeatCfg,
            path=path,
            kind=kind,
            count=count,
            body=_decode_program_node(
                mapping["body"],
                path=(*path, "body"),
                target_ids=target_ids,
                depth=depth + 1,
            ),
        )  # type: ignore[return-value]
    if kind == "segment":
        _validate_fields(
            mapping,
            allowed=frozenset(
                {
                    "kind",
                    "name",
                    "steps",
                    "post",
                    "validators",
                    "instruction",
                    "contract",
                }
            ),
            required=frozenset({"kind", "name", "steps"}),
            path=path,
        )
        post = tuple(
            _decode_post_policy(
                item, path=(*path, "post", index), target_ids=target_ids
            )
            for index, item in enumerate(
                _expect_list(mapping.get("post", []), path=(*path, "post"))
            )
        )
        validators = tuple(
            _decode_validator(
                item,
                path=(*path, "validators", index),
                target_ids=target_ids,
            )
            for index, item in enumerate(
                _expect_list(
                    mapping.get("validators", []),
                    path=(*path, "validators"),
                )
            )
        )
        return _construct(
            SegmentCfg,
            path=path,
            kind=kind,
            name=_expect_identifier(mapping["name"], path=(*path, "name")),
            instruction=(
                None
                if mapping.get("instruction") is None
                else _expect_identifier(
                    mapping["instruction"], path=(*path, "instruction")
                )
            ),
            steps=_decode_program_node(
                mapping["steps"],
                path=(*path, "steps"),
                target_ids=target_ids,
                depth=depth + 1,
            ),
            post=post,
            validators=validators,
            contract=(
                _decode_segment_contract(mapping["contract"], path=(*path, "contract"))
                if mapping.get("contract") is not None
                else None
            ),
        )  # type: ignore[return-value]

    if kind == "parallel":
        _validate_fields(
            mapping,
            allowed=frozenset({"kind", "branches", "barrier"}),
            required=frozenset({"kind", "branches", "barrier"}),
            path=path,
        )
        branches_values = _expect_list(
            mapping["branches"],
            path=(*path, "branches"),
        )
        if len(branches_values) < 2:
            raise _error(
                "parallel_branch_count",
                (*path, "branches"),
                "Parallel requires at least two branches.",
            )
        barrier = _decode_barrier(
            mapping["barrier"],
            path=(*path, "barrier"),
        )
        return _construct(
            ParallelCfg,
            path=path,
            kind=kind,
            branches=tuple(
                _decode_program_node(
                    branch,
                    path=(*path, "branches", index),
                    target_ids=target_ids,
                    depth=depth + 1,
                )
                for index, branch in enumerate(branches_values)
            ),
            barrier=barrier,
        )  # type: ignore[return-value]
    _validate_fields(
        mapping,
        allowed=frozenset({"kind", "call"}),
        required=frozenset({"kind", "call"}),
        path=path,
    )
    return _construct(
        InvokeCfg,
        path=path,
        kind=kind,
        call=_decode_call(
            mapping["call"],
            path=(*path, "call"),
            target_ids=target_ids,
        ),
    )  # type: ignore[return-value]


def _walk_program(
    node: ProgramNodeCfg,
    *,
    path: ConfigPath,
) -> list[tuple[ProgramNodeCfg, ConfigPath]]:
    """Return deterministic node/path pairs for static context validation."""
    values = [(node, path)]
    if type(node) is SequenceCfg:
        for index, child in enumerate(node.items):
            values.extend(_walk_program(child, path=(*path, "items", index)))
    elif type(node) is RepeatCfg:
        values.extend(_walk_program(node.body, path=(*path, "body")))
    elif type(node) is SegmentCfg:
        values.extend(_walk_program(node.steps, path=(*path, "steps")))
    elif type(node) is ParallelCfg:
        for index, branch in enumerate(node.branches):
            values.extend(_walk_program(branch, path=(*path, "branches", index)))
    return values


def _call_context(
    callback: Callable[..., None],
    *args: object,
    path: ConfigPath,
    **kwargs: object,
) -> None:
    """Call one static validation hook and preserve pathful failures."""
    try:
        callback(*args, path=path, **kwargs)
    except TaskProgramConfigError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise TaskProgramValidationError(
            "reference_validation_failed",
            path,
            str(exc),
        ) from exc


def _relative_reference_role(
    context: TaskProgramValidationContext,
) -> SceneReferenceRole:
    """Return the relative-position reference role this context accepts."""
    supports_links = getattr(type(context), "supports_link_references", False)
    if type(supports_links) is not bool:
        raise TypeError("supports_link_references must be a bool.")
    return "object_or_link" if supports_links else "object"


def validate_task_program(
    config: TaskProgramCfg,
    context: TaskProgramValidationContext,
) -> None:
    """Resolve external references without observing or executing an environment.

    Args:
        config: Fully decoded and internally validated Task Program.
        context: Provider-free static integration/catalog/scene validator.

    Raises:
        TypeError: If either argument has the wrong contract.
        TaskProgramValidationError: If an external reference is unavailable.
    """
    if type(config) is not TaskProgramCfg:
        raise TypeError("config must be exactly TaskProgramCfg.")
    if not isinstance(context, TaskProgramValidationContext):
        raise TypeError("context must implement TaskProgramValidationContext exactly.")
    _call_context(
        context.validate_integration,
        config.integration,
        path=("integration",),
    )
    for target_id, target in config.targets.items():
        if type(target) is SceneRelativePoseTargetCfg:
            _call_context(
                context.validate_scene_reference,
                target.entity,
                role="entity",
                path=("targets", target_id, "entity"),
            )
    for node, path in _walk_program(config.program, path=("program",)):
        if type(node) is InvokeCfg:
            call = node.call
            call_path = (*path, "call")
            _call_context(
                context.validate_semantic_call,
                call,
                path=call_path,
            )
            if type(call) in (PickCfg, PlaceCfg, HandOverCfg, MoveHeldObjectCfg):
                _call_context(
                    context.validate_scene_reference,
                    call.object,
                    role="object",
                    path=(*call_path, "object"),
                )
            if type(call) is PickCfg and call.grasp is not None:
                _call_context(
                    context.validate_scene_reference,
                    call.grasp,
                    role="affordance",
                    path=(*call_path, "grasp"),
                )
            if type(call) is PlaceCfg:
                if call.on is not None:
                    _call_context(
                        context.validate_scene_reference,
                        call.on,
                        role="object_or_affordance",
                        path=(*call_path, "on"),
                    )
                if call.inside is not None:
                    _call_context(
                        context.validate_scene_reference,
                        call.inside,
                        role="object_or_affordance",
                        path=(*call_path, "inside"),
                    )
        elif type(node) is SegmentCfg:
            for index, post in enumerate(node.post):
                post_path = (*path, "post", index)
                _call_context(
                    context.validate_post_policy,
                    post,
                    path=post_path,
                )
                _call_context(
                    context.validate_scene_reference,
                    post.object if type(post) is HoldPostCfg else post.entity,
                    role="entity",
                    path=(*post_path, "entity"),
                )
            for index, validator in enumerate(node.validators):
                validator_path = (*path, "validators", index)
                _call_context(
                    context.validate_validator,
                    validator,
                    path=validator_path,
                )
                if type(validator) in (
                    ObjectNearTargetValidatorCfg,
                    ObjectLiftedValidatorCfg,
                    ObjectRelativePositionValidatorCfg,
                    ObjectUprightValidatorCfg,
                ):
                    _call_context(
                        context.validate_scene_reference,
                        validator.object,
                        role="object",
                        path=(*validator_path, "object"),
                    )
                    if type(validator) is ObjectRelativePositionValidatorCfg:
                        _call_context(
                            context.validate_scene_reference,
                            validator.reference,
                            role=_relative_reference_role(context),
                            path=(*validator_path, "reference"),
                        )
                elif type(validator) is ObjectNearRelativeTargetValidatorCfg:
                    _call_context(
                        context.validate_scene_reference,
                        validator.object,
                        role="object",
                        path=(*validator_path, "object"),
                    )
                    _call_context(
                        context.validate_scene_reference,
                        validator.reference,
                        role="object",
                        path=(*validator_path, "reference"),
                    )
                elif type(validator) is ArticulationJointPositionValidatorCfg:
                    _call_context(
                        context.validate_scene_reference,
                        validator.articulation,
                        role="articulation",
                        path=(*validator_path, "articulation"),
                    )


def _decode_task_program(
    data: object,
    *,
    validation_context: TaskProgramValidationContext | None = None,
) -> TaskProgramCfg:
    """Decode untrusted JSON/YAML-shaped values into strict program config.

    The schema contains sequential nodes plus deterministic parallel blocks
    with explicit barriers.

    Args:
        data: Exact JSON-compatible mapping produced by a trusted parser.
        validation_context: Optional provider-free static reference validator.

    Returns:
        Fully owned and internally validated Task Program configuration.

    Raises:
        TaskProgramDecodeError: If data is unsafe or violates the schema.
        TaskProgramValidationError: If an explicit context rejects a reference.
    """
    owned = _clone_untrusted_value(
        data,
        path=(),
        active=set(),
        budget=[_MAX_INPUT_NODES],
        depth=0,
    )
    mapping = _expect_mapping(owned, path=())
    _validate_fields(
        mapping,
        allowed=frozenset(
            {
                "program_id",
                "integration",
                "targets",
                "program",
                "instruction",
                "rewards",
            }
        ),
        required=frozenset({"program_id", "integration", "targets", "program"}),
        path=(),
    )

    integration_mapping = _expect_mapping(
        mapping["integration"],
        path=("integration",),
    )
    _validate_fields(
        integration_mapping,
        allowed=frozenset({"robot_profile", "scene_registry", "runtime_preset"}),
        required=frozenset({"robot_profile", "scene_registry", "runtime_preset"}),
        path=("integration",),
    )
    integration = _construct(
        TaskProgramIntegrationCfg,
        path=("integration",),
        robot_profile=_expect_identifier(
            integration_mapping["robot_profile"],
            path=("integration", "robot_profile"),
        ),
        scene_registry=_expect_identifier(
            integration_mapping["scene_registry"],
            path=("integration", "scene_registry"),
        ),
        runtime_preset=_expect_identifier(
            integration_mapping["runtime_preset"],
            path=("integration", "runtime_preset"),
        ),
    )

    target_mapping = _expect_mapping(mapping["targets"], path=("targets",))
    targets: dict[str, TargetCfg] = {}
    for target_id, target_value in target_mapping.items():
        normalized_id = _expect_identifier(target_id, path=("targets", target_id))
        targets[normalized_id] = _decode_target(
            target_value,
            path=("targets", normalized_id),
        )
    target_ids = frozenset(targets)
    program = _decode_program_node(
        mapping["program"],
        path=("program",),
        target_ids=target_ids,
        depth=0,
    )
    config = _construct(
        TaskProgramCfg,
        path=(),
        program_id=_expect_identifier(mapping["program_id"], path=("program_id",)),
        instruction=(
            None
            if mapping.get("instruction") is None
            else _expect_identifier(mapping["instruction"], path=("instruction",))
        ),
        rewards=mapping.get("rewards"),
        integration=integration,
        targets=targets,
        program=program,
    )
    assert type(config) is TaskProgramCfg
    if validation_context is not None:
        validate_task_program(config, validation_context)
    return config


def decode_task_program(
    data: object,
    *,
    validation_context: TaskProgramValidationContext | None = None,
) -> TaskProgramCfg:
    """Normalize shorthand and strictly decode a bounded declarative program.

    Args:
        data: Untrusted JSON/YAML values.
        validation_context: Optional trusted catalog, including Demo Skill aliases.

    Returns:
        Owned typed configuration with an authored diagnostic source map.
    """
    from .authoring import normalize_task_program

    normalized = normalize_task_program(
        data, demo_skills=getattr(validation_context, "demo_skill_calls", None)
    )
    return _decode_normalized_task_program(
        normalized, validation_context=validation_context
    )


def _decode_normalized_task_program(
    normalized: NormalizedTaskProgram,
    *,
    validation_context: TaskProgramValidationContext | None,
) -> TaskProgramCfg:
    """Decode owned canonical data with its original diagnostic locations."""
    try:
        config = _decode_task_program(
            normalized.declaration, validation_context=validation_context
        )
    except TaskProgramConfigError as error:
        raise type(error)(
            error.code, normalized.original_path(error.path), error.message
        ) from error
    config.__authoring_source_map__ = normalized
    return config


__all__: list[str] = []
