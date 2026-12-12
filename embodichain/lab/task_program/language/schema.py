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

"""Typed configuration values for declarative Task Programs."""

from __future__ import annotations

import math
import re
from dataclasses import MISSING, field
from typing import Literal, TypeAlias

from embodichain.utils import configclass

MAX_REPEAT_COUNT = 1_000
"""Maximum repeat count accepted by one Task Program repeat node."""

MAX_EXPANDED_CALLS = 10_000
"""Maximum statically expanded semantic calls in one Task Program."""

MAX_PROGRAM_DEPTH = 64
"""Maximum nesting depth of a supported Task Program AST."""

MAX_PROGRAM_NODES = 10_000
"""Maximum number of stored nodes in a supported Task Program AST."""

MAX_DECLARATIVE_DEPTH = 32
"""Maximum nesting depth of a registered-call declarative payload."""

MAX_DECLARATIVE_NODES = 10_000
"""Maximum number of values in a registered-call declarative payload."""

_REGISTERED_CALL_ID_PATTERN = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+")
_ENV_TRAVERSAL_PATTERN = re.compile(
    r"(?:\$?(?:env|environment)(?:\.[A-Za-z_][A-Za-z0-9_]*)+|"
    r"\$\{(?:env|environment)(?:\.[A-Za-z_][A-Za-z0-9_]*)+\})"
)
_FORBIDDEN_DECLARATIVE_KEYS = frozenset(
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

DeclarativeCfgValue: TypeAlias = (
    None
    | bool
    | int
    | float
    | str
    | tuple["DeclarativeCfgValue", ...]
    | dict[str, "DeclarativeCfgValue"]
)
"""Executable-free value accepted by a registered semantic call config."""


def _validate_identifier(value: object, *, field_name: str) -> str:
    """Return one exact non-empty identifier."""
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(
            f"{field_name} must be a non-empty string without outer whitespace."
        )
    return value


def _validate_kind(value: object, *, expected: str, field_name: str) -> None:
    """Require one exact discriminator value."""
    if type(value) is not str or value != expected:
        raise ValueError(f"{field_name} must be exactly {expected!r}.")


def _validate_number(value: object, *, field_name: str) -> float:
    """Return one finite number while rejecting bool values."""
    if type(value) not in (int, float):
        raise TypeError(f"{field_name} must be an int or float.")
    try:
        normalized = float(value)
    except OverflowError as error:
        raise ValueError(f"{field_name} must be finite.") from error
    if not math.isfinite(normalized):
        raise ValueError(f"{field_name} must be finite.")
    return normalized


def _validate_resources(value: object, *, field_name: str) -> dict[str, str]:
    """Own one strict slot-to-resource mapping."""
    if type(value) is not dict:
        raise TypeError(f"{field_name} must be an exact dict.")
    resources: dict[str, str] = {}
    for slot_id, resource_id in value.items():
        resources[
            _validate_identifier(slot_id, field_name=f"{field_name} slot IDs")
        ] = _validate_identifier(
            resource_id,
            field_name=f"{field_name} resource IDs",
        )
    return resources


def _validate_declarative_string(value: str, *, path: str) -> str:
    """Reject strings that request executable or environment traversal behavior."""
    stripped = value.strip()
    lowered = stripped.lower()
    forbidden_prefixes = (
        "__import__(",
        "eval(",
        "exec(",
        "import ",
        "from ",
    )
    if lowered.startswith(forbidden_prefixes):
        raise ValueError(f"{path} contains an executable import/eval expression.")
    if _ENV_TRAVERSAL_PATTERN.fullmatch(stripped) is not None:
        raise ValueError(f"{path} contains dotted environment attribute traversal.")
    return value


def _snapshot_declarative_value(
    value: object,
    *,
    path: str,
    _active: set[int] | None = None,
    _budget: list[int] | None = None,
    _depth: int = 0,
) -> DeclarativeCfgValue:
    """Validate and own one bounded executable-free declarative value."""
    active = set() if _active is None else _active
    budget = [MAX_DECLARATIVE_NODES] if _budget is None else _budget
    if _depth > MAX_DECLARATIVE_DEPTH:
        raise ValueError(
            f"{path} exceeds declarative depth limit {MAX_DECLARATIVE_DEPTH}."
        )
    budget[0] -= 1
    if budget[0] < 0:
        raise ValueError(
            f"{path} exceeds declarative node limit {MAX_DECLARATIVE_NODES}."
        )
    if value is None or type(value) in (bool, int):
        return value  # type: ignore[return-value]
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite float.")
        return value
    if type(value) is str:
        return _validate_declarative_string(value, path=path)
    if type(value) in (list, tuple):
        identity = id(value)
        if identity in active:
            raise ValueError(f"{path} contains a cyclic sequence.")
        active.add(identity)
        try:
            return tuple(
                _snapshot_declarative_value(
                    item,
                    path=f"{path}[{index}]",
                    _active=active,
                    _budget=budget,
                    _depth=_depth + 1,
                )
                for index, item in enumerate(value)
            )
        finally:
            active.remove(identity)
    if type(value) is dict:
        identity = id(value)
        if identity in active:
            raise ValueError(f"{path} contains a cyclic mapping.")
        active.add(identity)
        try:
            result: dict[str, DeclarativeCfgValue] = {}
            for key, item in value.items():
                if type(key) is not str:
                    raise TypeError(f"{path} keys must be exact strings.")
                if key.lower() in _FORBIDDEN_DECLARATIVE_KEYS:
                    raise ValueError(
                        f"{path}.{key} requests forbidden executable behavior."
                    )
                result[key] = _snapshot_declarative_value(
                    item,
                    path=f"{path}.{key}",
                    _active=active,
                    _budget=budget,
                    _depth=_depth + 1,
                )
            return result
        finally:
            active.remove(identity)
    raise TypeError(
        f"{path} contains non-declarative {type(value).__name__}; callables, "
        "classes, modules, tensors, and live objects are not allowed."
    )


@configclass
class TaskProgramIntegrationCfg:
    """Static integration references selected by one Task Program."""

    robot_profile: str = MISSING
    scene_registry: str = MISSING
    runtime_preset: str = MISSING

    def __post_init__(self) -> None:
        """Validate stable integration identifiers."""
        _validate_identifier(self.robot_profile, field_name="robot_profile")
        _validate_identifier(self.scene_registry, field_name="scene_registry")
        _validate_identifier(self.runtime_preset, field_name="runtime_preset")


@configclass
class PoseCfg:
    """One declarative Cartesian pose using an XYZW quaternion."""

    position: tuple[float, float, float] = MISSING
    quaternion_xyzw: tuple[float, float, float, float] = MISSING

    def __post_init__(self) -> None:
        """Validate pose shape, finiteness, and quaternion magnitude."""
        if type(self.position) not in (list, tuple) or len(self.position) != 3:
            raise ValueError("position must contain exactly three numbers.")
        if (
            type(self.quaternion_xyzw) not in (list, tuple)
            or len(self.quaternion_xyzw) != 4
        ):
            raise ValueError("quaternion_xyzw must contain exactly four numbers.")
        position = tuple(
            _validate_number(value, field_name=f"position[{index}]")
            for index, value in enumerate(self.position)
        )
        quaternion = tuple(
            _validate_number(value, field_name=f"quaternion_xyzw[{index}]")
            for index, value in enumerate(self.quaternion_xyzw)
        )
        norm = math.sqrt(sum(value * value for value in quaternion))
        if norm <= 1.0e-12:
            raise ValueError("quaternion_xyzw must have non-zero magnitude.")
        self.position = position  # type: ignore[assignment]
        self.quaternion_xyzw = quaternion  # type: ignore[assignment]


@configclass
class TargetRefCfg:
    """Reference to one top-level typed target provider."""

    target: str = MISSING
    kind: str = "target_ref"

    def __post_init__(self) -> None:
        """Validate the target identifier and discriminator."""
        _validate_identifier(self.target, field_name="target")
        _validate_kind(self.kind, expected="target_ref", field_name="kind")


@configclass
class CyclicPoseTargetCfg:
    """Finite pose values selected cyclically by the enclosing repeat index."""

    values: tuple[PoseCfg, ...] = MISSING
    kind: str = "cyclic_pose"

    def __post_init__(self) -> None:
        """Validate a non-empty owned pose sequence."""
        _validate_kind(self.kind, expected="cyclic_pose", field_name="kind")
        if type(self.values) not in (list, tuple) or not self.values:
            raise ValueError("values must contain at least one PoseCfg.")
        values = tuple(self.values)
        if not all(type(value) is PoseCfg for value in values):
            raise TypeError("values must contain exact PoseCfg values.")
        self.values = values  # type: ignore[assignment]


@configclass
class PoseTargetCfg(PoseCfg):
    """A single world-frame object pose, in metres and XYZW order."""

    kind: str = "pose"
    frame: str = "world"

    def __post_init__(self) -> None:
        PoseCfg.__post_init__(self)
        _validate_kind(self.kind, expected="pose", field_name="kind")
        _validate_kind(self.frame, expected="world", field_name="frame")


@configclass
class SceneRelativePoseTargetCfg(PoseCfg):
    """A scene-relative pose resolved when its call starts.

    ``parent`` composes the reference transform. ``world_axes`` follows only
    the reference position and keeps offset and orientation in world axes.
    """

    entity: str = MISSING
    frame: str = "parent"
    kind: str = "scene_relative"

    def __post_init__(self) -> None:
        PoseCfg.__post_init__(self)
        _validate_identifier(self.entity, field_name="entity")
        if self.frame not in ("parent", "world_axes"):
            raise ValueError("frame must be parent or world_axes.")
        _validate_kind(self.kind, expected="scene_relative", field_name="kind")


TargetCfg: TypeAlias = CyclicPoseTargetCfg | PoseTargetCfg | SceneRelativePoseTargetCfg


@configclass
class PickCfg:
    """Declarative request to acquire one registered object."""

    object: str = MISSING
    grasp: str | None = None
    resources: dict[str, str] = field(default_factory=dict)
    kind: str = "pick"

    def __post_init__(self) -> None:
        """Validate object, optional affordance, resources, and kind."""
        _validate_identifier(self.object, field_name="object")
        if self.grasp is not None:
            _validate_identifier(self.grasp, field_name="grasp")
        self.resources = _validate_resources(self.resources, field_name="resources")
        _validate_kind(self.kind, expected="pick", field_name="kind")


@configclass
class PlaceCfg:
    """Declarative request to place one held object at one destination."""

    object: str = MISSING
    at: TargetRefCfg | None = None
    on: str | None = None
    inside: str | None = None
    resources: dict[str, str] = field(default_factory=dict)
    kind: str = "place"

    def __post_init__(self) -> None:
        """Require exactly one typed destination."""
        _validate_identifier(self.object, field_name="object")
        selected = sum(value is not None for value in (self.at, self.on, self.inside))
        if selected != 1:
            raise ValueError("Place requires exactly one of at, on, or inside.")
        if self.at is not None and type(self.at) is not TargetRefCfg:
            raise TypeError("at must be exactly TargetRefCfg or None.")
        if self.on is not None:
            _validate_identifier(self.on, field_name="on")
        if self.inside is not None:
            _validate_identifier(self.inside, field_name="inside")
        self.resources = _validate_resources(self.resources, field_name="resources")
        _validate_kind(self.kind, expected="place", field_name="kind")


@configclass
class HandOverCfg:
    """Declarative request to transfer one held object between resources."""

    object: str = MISSING
    final_target: TargetRefCfg | None = None
    resources: dict[str, str] = field(default_factory=dict)
    kind: str = "hand_over"

    def __post_init__(self) -> None:
        """Validate object, resource selections, and optional target."""
        _validate_identifier(self.object, field_name="object")
        if (
            self.final_target is not None
            and type(self.final_target) is not TargetRefCfg
        ):
            raise TypeError("final_target must be exactly TargetRefCfg or None.")
        self.resources = _validate_resources(self.resources, field_name="resources")
        _validate_kind(self.kind, expected="hand_over", field_name="kind")


@configclass
class MoveHeldObjectCfg:
    """Transport an explicitly held object to a named task target."""

    object: str = MISSING
    at: TargetRefCfg = MISSING
    resources: dict[str, str] = field(default_factory=dict)
    kind: str = "move_held_object"

    def __post_init__(self) -> None:
        _validate_identifier(self.object, field_name="object")
        if type(self.at) is not TargetRefCfg:
            raise TypeError("at must be exactly TargetRefCfg.")
        self.resources = _validate_resources(self.resources, field_name="resources")
        _validate_kind(self.kind, expected="move_held_object", field_name="kind")


@configclass
class RegisteredSemanticCallCfg:
    """Safe declarative payload for one catalog-registered semantic call."""

    call_id: str = MISSING
    arguments: dict[str, DeclarativeCfgValue] = field(default_factory=dict)
    resources: dict[str, str] = field(default_factory=dict)
    kind: str = "registered"

    def __post_init__(self) -> None:
        """Validate the call ID and recursively executable-free arguments."""
        _validate_identifier(self.call_id, field_name="call_id")
        if _REGISTERED_CALL_ID_PATTERN.fullmatch(self.call_id) is None:
            raise ValueError(
                "call_id must contain two or more lowercase identifier segments "
                "separated by single dots."
            )
        if type(self.arguments) is not dict:
            raise TypeError("arguments must be an exact dict.")
        arguments = _snapshot_declarative_value(
            self.arguments,
            path="arguments",
        )
        assert type(arguments) is dict
        self.arguments = arguments
        self.resources = _validate_resources(self.resources, field_name="resources")
        _validate_kind(self.kind, expected="registered", field_name="kind")


SemanticCallCfg: TypeAlias = (
    PickCfg | PlaceCfg | HandOverCfg | MoveHeldObjectCfg | RegisteredSemanticCallCfg
)


@configclass
class WaitStablePostCfg:
    """Wait for one registered entity to satisfy a named stability preset."""

    entity: str = MISSING
    preset: str = "rigid_object"
    kind: str = "wait_stable"

    def __post_init__(self) -> None:
        """Validate entity, preset, and discriminator."""
        _validate_identifier(self.entity, field_name="entity")
        _validate_identifier(self.preset, field_name="preset")
        _validate_kind(self.kind, expected="wait_stable", field_name="kind")


@configclass
class HoldPostCfg:
    """Require continuous measured attachment and target pose for a duration.

    Time is in seconds, position tolerance in metres and orientation tolerance
    in radians. Every acknowledged observation must satisfy the declaration.
    """

    object: str = MISSING
    at: TargetRefCfg = MISSING
    duration_s: float = MISSING
    position_tolerance: float = 0.02
    orientation_tolerance: float = 0.1
    kind: str = "hold"

    def __post_init__(self) -> None:
        _validate_identifier(self.object, field_name="object")
        if type(self.at) is not TargetRefCfg:
            raise TypeError("at must be exactly TargetRefCfg.")
        for name in ("duration_s", "position_tolerance", "orientation_tolerance"):
            value = _validate_number(getattr(self, name), field_name=name)
            if value <= 0:
                raise ValueError(f"{name} must be positive.")
            setattr(self, name, value)
        _validate_kind(self.kind, expected="hold", field_name="kind")


PostPolicyCfg: TypeAlias = WaitStablePostCfg | HoldPostCfg


@configclass
class ObjectNearTargetValidatorCfg:
    """Validate an object's position against one resolved target."""

    object: str = MISSING
    target: str = MISSING
    position_tolerance: float = 0.03
    kind: str = "object_near_target"

    def __post_init__(self) -> None:
        """Validate reference IDs and a positive finite tolerance."""
        _validate_identifier(self.object, field_name="object")
        _validate_identifier(self.target, field_name="target")
        tolerance = _validate_number(
            self.position_tolerance,
            field_name="position_tolerance",
        )
        if tolerance <= 0.0:
            raise ValueError("position_tolerance must be positive.")
        self.position_tolerance = tolerance
        _validate_kind(
            self.kind,
            expected="object_near_target",
            field_name="kind",
        )


@configclass
class ObjectNearRelativeTargetValidatorCfg:
    """Validate an object's position relative to a freshly observed object."""

    object: str = MISSING
    reference: str = MISSING
    displacement: tuple[float, float, float] = MISSING
    position_tolerance: float = 0.03
    kind: str = "object_near_relative_target"

    def __post_init__(self) -> None:
        """Validate scene identities, displacement, and tolerance."""
        _validate_identifier(self.object, field_name="object")
        _validate_identifier(self.reference, field_name="reference")
        if type(self.displacement) not in (list, tuple) or len(self.displacement) != 3:
            raise ValueError("displacement must contain exactly three finite numbers.")
        self.displacement = tuple(  # type: ignore[assignment]
            _validate_number(value, field_name=f"displacement[{index}]")
            for index, value in enumerate(self.displacement)
        )
        tolerance = _validate_number(
            self.position_tolerance,
            field_name="position_tolerance",
        )
        if tolerance <= 0.0:
            raise ValueError("position_tolerance must be positive.")
        self.position_tolerance = tolerance
        _validate_kind(
            self.kind,
            expected="object_near_relative_target",
            field_name="kind",
        )


@configclass
class ObjectLiftedValidatorCfg:
    """Require a world-Z increase since the owning segment started.

    Args:
        object: Logical scene object whose observed height is measured.
        minimum_lift: Inclusive minimum increase in meters, relative to the
            observed pose captured before the segment starts executing.
        kind: Fixed ``object_lifted`` discriminator.
    """

    object: str = MISSING
    minimum_lift: float = 0.05
    kind: str = "object_lifted"

    def __post_init__(self) -> None:
        """Validate the object and a positive finite lift threshold."""
        _validate_identifier(self.object, field_name="object")
        self.minimum_lift = _validate_number(
            self.minimum_lift, field_name="minimum_lift"
        )
        if self.minimum_lift <= 0.0:
            raise ValueError("minimum_lift must be positive.")
        _validate_kind(self.kind, expected="object_lifted", field_name="kind")


@configclass
class ObjectRelativePositionValidatorCfg:
    """Require an object's position near a live reference plus a declared offset.

    Each tolerance is exclusive; ``None`` disables checking that axis.
    At least one axis must be checked. ``world_axes`` preserves world-oriented
    offsets and tolerances; ``parent`` measures them in the live reference frame.

    Args:
        object: Logical scene object to validate.
        reference: Logical scene object or articulation link defining the origin.
        position_offset: Desired XYZ displacement in the selected frame, in meters.
        position_tolerance: Exclusive XYZ error bounds in meters; ``None``
            disables the corresponding axis.
        reference_frame: ``world_axes`` (default) or the live reference's ``parent`` frame.
        kind: Fixed ``object_relative_position`` discriminator.
    """

    object: str = MISSING
    reference: str = MISSING
    position_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    position_tolerance: tuple[float | None, float | None, float | None] = (
        0.03,
        0.03,
        0.03,
    )
    kind: str = "object_relative_position"
    reference_frame: str = "world_axes"

    def __post_init__(self) -> None:
        """Validate two object references and three per-axis bounds."""
        _validate_identifier(self.object, field_name="object")
        _validate_identifier(self.reference, field_name="reference")
        if type(self.reference_frame) is not str or self.reference_frame not in (
            "world_axes",
            "parent",
        ):
            raise ValueError("reference_frame must be 'world_axes' or 'parent'.")
        for field_name in ("position_offset", "position_tolerance"):
            values = getattr(self, field_name)
            if type(values) not in (tuple, list) or len(values) != 3:
                raise ValueError(f"{field_name} must contain exactly three values.")
            normalized = tuple(
                (
                    None
                    if value is None and field_name == "position_tolerance"
                    else _validate_number(value, field_name=field_name)
                )
                for value in values
            )
            setattr(self, field_name, normalized)
        if not any(value is not None for value in self.position_tolerance):
            raise ValueError("position_tolerance must check at least one axis.")
        if any(value is not None and value <= 0.0 for value in self.position_tolerance):
            raise ValueError("position_tolerance values must be positive or None.")
        _validate_kind(
            self.kind, expected="object_relative_position", field_name="kind"
        )


@configclass
class ObjectUprightValidatorCfg:
    """Require the object's local Z axis to tilt less than an angle from world Z.

    Args:
        object: Logical scene object whose local Z axis is measured.
        maximum_tilt_degrees: Exclusive maximum angle from world Z in degrees.
        kind: Fixed ``object_upright`` discriminator.
    """

    object: str = MISSING
    maximum_tilt_degrees: float = 45.0
    kind: str = "object_upright"

    def __post_init__(self) -> None:
        """Validate the object and the exclusive tilt bound in degrees."""
        _validate_identifier(self.object, field_name="object")
        self.maximum_tilt_degrees = _validate_number(
            self.maximum_tilt_degrees, field_name="maximum_tilt_degrees"
        )
        if not 0.0 < self.maximum_tilt_degrees <= 180.0:
            raise ValueError("maximum_tilt_degrees must be in (0, 180].")
        _validate_kind(self.kind, expected="object_upright", field_name="kind")


@configclass
class ObjectAxisAlignedValidatorCfg:
    """Require an object-local axis to point within an angle of a world direction.

    :class:`ObjectUprightValidatorCfg` is the case ``axis=(0, 0, 1)`` and
    ``target_axis=(0, 0, 1)``. Both directions are normalized when measured, so
    only their directions matter.

    Args:
        object: Logical scene object whose axis is measured.
        axis: Nonzero direction in the object's frame.
        target_axis: Nonzero world direction the axis should point along.
        maximum_angle_degrees: Exclusive maximum angle between them in degrees.
        kind: Fixed ``object_axis_aligned`` discriminator.
    """

    object: str = MISSING
    axis: tuple[float, float, float] = MISSING
    target_axis: tuple[float, float, float] = MISSING
    maximum_angle_degrees: float = 15.0
    kind: str = "object_axis_aligned"

    def __post_init__(self) -> None:
        """Validate the object, both directions and the exclusive angle bound."""
        _validate_identifier(self.object, field_name="object")
        for field_name in ("axis", "target_axis"):
            values = getattr(self, field_name)
            if type(values) not in (tuple, list) or len(values) != 3:
                raise ValueError(f"{field_name} must contain exactly three values.")
            direction = tuple(
                _validate_number(value, field_name=field_name) for value in values
            )
            if math.hypot(*direction) <= 1.0e-9:
                raise ValueError(f"{field_name} must be a nonzero direction.")
            setattr(self, field_name, direction)
        self.maximum_angle_degrees = _validate_number(
            self.maximum_angle_degrees, field_name="maximum_angle_degrees"
        )
        if not 0.0 < self.maximum_angle_degrees <= 180.0:
            raise ValueError("maximum_angle_degrees must be in (0, 180].")
        _validate_kind(self.kind, expected="object_axis_aligned", field_name="kind")


@configclass
class ArticulationJointPositionValidatorCfg:
    """Validate one articulation joint against an inclusive position interval."""

    articulation: str = MISSING
    joint: str = MISSING
    minimum_position: float | None = None
    maximum_position: float | None = None
    kind: str = "articulation_joint_position"

    def __post_init__(self) -> None:
        """Validate joint identity, bounds, and discriminator."""
        _validate_identifier(self.articulation, field_name="articulation")
        _validate_identifier(self.joint, field_name="joint")
        if self.minimum_position is None and self.maximum_position is None:
            raise ValueError(
                "At least one of minimum_position or maximum_position is required."
            )
        if self.minimum_position is not None:
            self.minimum_position = _validate_number(
                self.minimum_position,
                field_name="minimum_position",
            )
        if self.maximum_position is not None:
            self.maximum_position = _validate_number(
                self.maximum_position,
                field_name="maximum_position",
            )
        if (
            self.minimum_position is not None
            and self.maximum_position is not None
            and self.minimum_position > self.maximum_position
        ):
            raise ValueError(
                "minimum_position must be less than or equal to maximum_position."
            )
        _validate_kind(
            self.kind,
            expected="articulation_joint_position",
            field_name="kind",
        )


@configclass
class ConditionValidatorCfg:
    """Reference a named rule owned by the deployment's evaluation component."""

    ref: str = MISSING
    kind: str = "condition"

    def __post_init__(self) -> None:
        """Validate the rule identifier and discriminator."""
        _validate_identifier(self.ref, field_name="ref")
        _validate_kind(self.kind, expected="condition", field_name="kind")


ValidatorCfg: TypeAlias = (
    ObjectNearTargetValidatorCfg
    | ObjectNearRelativeTargetValidatorCfg
    | ArticulationJointPositionValidatorCfg
    | ObjectLiftedValidatorCfg
    | ObjectRelativePositionValidatorCfg
    | ObjectUprightValidatorCfg
    | ObjectAxisAlignedValidatorCfg
    | ConditionValidatorCfg
)


@configclass
class InvokeCfg:
    """Invoke exactly one semantic call at the current program boundary."""

    call: SemanticCallCfg = MISSING
    kind: str = "invoke"

    def __post_init__(self) -> None:
        """Validate the semantic-call union and discriminator."""
        if type(self.call) not in _SEMANTIC_CALL_TYPES:
            raise TypeError("call must be an exact SemanticCallCfg value.")
        _validate_kind(self.kind, expected="invoke", field_name="kind")


@configclass
class BarrierCfg:
    """Explicit synchronization boundary owned by one parallel node."""

    name: str = "join"
    timeout_steps: int = 1_000
    failure_policy: str = "fail_fast"
    kind: str = "barrier"

    def __post_init__(self) -> None:
        """Validate deterministic timeout and cancellation semantics."""
        _validate_kind(self.kind, expected="barrier", field_name="kind")
        _validate_identifier(self.name, field_name="name")
        if type(self.timeout_steps) is not int or self.timeout_steps <= 0:
            raise ValueError("timeout_steps must be a positive integer.")
        if self.failure_policy != "fail_fast":
            raise ValueError("failure_policy must be exactly 'fail_fast'.")


@configclass
class SequenceCfg:
    """Execute one non-empty ordered tuple of program nodes."""

    items: tuple[ProgramNodeCfg, ...] = MISSING
    kind: str = "sequence"

    def __post_init__(self) -> None:
        """Validate ordered child nodes and discriminator."""
        _validate_kind(self.kind, expected="sequence", field_name="kind")
        if type(self.items) not in (list, tuple) or not self.items:
            raise ValueError("items must contain at least one program node.")
        items = tuple(self.items)
        if not all(type(item) in _PROGRAM_NODE_TYPES for item in items):
            raise TypeError("items must contain exact ProgramNodeCfg values.")
        self.items = items  # type: ignore[assignment]


@configclass
class RepeatCfg:
    """Repeat one child node a finite validated number of times."""

    count: int = MISSING
    body: ProgramNodeCfg = MISSING
    kind: str = "repeat"

    def __post_init__(self) -> None:
        """Validate a bounded positive repeat and its child node."""
        if type(self.count) is not int or not 1 <= self.count <= MAX_REPEAT_COUNT:
            raise ValueError(f"count must be an integer in [1, {MAX_REPEAT_COUNT}].")
        if type(self.body) not in _PROGRAM_NODE_TYPES:
            raise TypeError("body must be an exact ProgramNodeCfg value.")
        _validate_kind(self.kind, expected="repeat", field_name="kind")


@configclass
class SegmentEvidenceCfg:
    """One evidence source referenced by a segment acceptance contract.

    State and condition references use logical names. Call effects, validators,
    and post-policies use zero-based indices local to the segment. An unsupported
    capability produces unavailable evidence and may be diagnostic-only.
    """

    kind: Literal[
        "held",
        "released",
        "condition",
        "call_effect",
        "validator",
        "post_policy",
        "unsupported",
    ] = MISSING
    ref: str | int = MISSING
    assurance: Literal["projected", "verified"] | None = None
    required: bool = True

    def __post_init__(self) -> None:
        """Validate the reference shape and allowed assurance."""
        if self.kind in ("held", "released", "condition", "unsupported"):
            _validate_identifier(self.ref, field_name="ref")
        elif self.kind in ("call_effect", "validator", "post_policy"):
            if type(self.ref) is not int or self.ref < 0:
                raise ValueError("ref must be a nonnegative local index.")
        else:
            raise ValueError(f"Unknown segment evidence kind {self.kind!r}.")
        if self.kind == "call_effect":
            if self.assurance not in ("projected", "verified"):
                raise ValueError(
                    "call_effect requires projected or verified assurance."
                )
        elif self.assurance is not None:
            raise ValueError("Only call_effect can declare assurance.")
        if type(self.required) is not bool or (
            not self.required and self.kind != "unsupported"
        ):
            raise ValueError("Only unsupported capability evidence may be optional.")


@configclass
class SegmentContractCfg:
    """Incoming prerequisites and outcome evidence for a described subgoal."""

    prerequisites: tuple[SegmentEvidenceCfg, ...] = field(default_factory=tuple)
    outcomes: tuple[SegmentEvidenceCfg, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        """Own the declared prerequisites and outcomes in authoring order."""
        for field_name in ("prerequisites", "outcomes"):
            entries = getattr(self, field_name)
            if type(entries) not in (tuple, list) or any(
                type(entry) is not SegmentEvidenceCfg for entry in entries
            ):
                raise TypeError(
                    f"{field_name} must contain segment evidence declarations."
                )
            setattr(self, field_name, tuple(entries))
        if any(
            entry.kind not in ("held", "released", "condition")
            for entry in self.prerequisites
        ):
            raise ValueError(
                "Prerequisites require symbolic state or a current condition."
            )
        if not any(entry.required for entry in self.outcomes):
            raise ValueError("A segment contract needs at least one required outcome.")
        if any(entry.kind == "condition" for entry in self.outcomes):
            raise ValueError(
                "Outcome conditions must reference an existing validator by index."
            )


@configclass
class SegmentCfg:
    """Logical transaction with optional segment-specific language instruction.

    ``instruction`` describes this segment for dataset annotation. When omitted,
    Gym demonstrations fall back to the episode's overall task instruction.
    """

    name: str = MISSING
    steps: ProgramNodeCfg = MISSING
    post: tuple[PostPolicyCfg, ...] = field(default_factory=tuple)
    validators: tuple[ValidatorCfg, ...] = field(default_factory=tuple)
    kind: str = "segment"
    instruction: str | None = None
    contract: SegmentContractCfg | None = field(
        default=None, metadata={"omit_none_from_provenance": True}
    )

    def __post_init__(self) -> None:
        """Validate the segment boundary and its declarative hooks."""
        _validate_identifier(self.name, field_name="name")
        if self.instruction is not None:
            _validate_identifier(self.instruction, field_name="instruction")
        if self.contract is not None and type(self.contract) is not SegmentContractCfg:
            raise TypeError("contract must be exactly SegmentContractCfg or None.")
        if type(self.steps) not in _PROGRAM_NODE_TYPES:
            raise TypeError("steps must be an exact ProgramNodeCfg value.")
        if type(self.post) not in (list, tuple):
            raise TypeError("post must be a list or tuple.")
        if type(self.validators) not in (list, tuple):
            raise TypeError("validators must be a list or tuple.")
        post = tuple(self.post)
        validators = tuple(self.validators)
        if not all(type(value) in _POST_POLICY_TYPES for value in post):
            raise TypeError("post must contain exact PostPolicyCfg values.")
        if not all(type(value) in _VALIDATOR_TYPES for value in validators):
            raise TypeError("validators must contain exact ValidatorCfg values.")
        self.post = post  # type: ignore[assignment]
        self.validators = validators  # type: ignore[assignment]
        _validate_kind(self.kind, expected="segment", field_name="kind")


@configclass
class ParallelCfg:
    """Execute two or more branches concurrently and join at one barrier."""

    branches: tuple[ProgramNodeCfg, ...] = MISSING
    barrier: BarrierCfg = MISSING
    kind: str = "parallel"

    def __post_init__(self) -> None:
        """Validate branch ownership and an explicit synchronization node."""
        _validate_kind(self.kind, expected="parallel", field_name="kind")
        if type(self.branches) not in (list, tuple) or len(self.branches) < 2:
            raise ValueError("branches must contain at least two program nodes.")
        branches = tuple(self.branches)
        if not all(type(branch) in _PROGRAM_NODE_TYPES for branch in branches):
            raise TypeError("branches must contain exact ProgramNodeCfg values.")
        if any(type(branch) in (ParallelCfg, BarrierCfg) for branch in branches):
            raise ValueError(
                "Nested Parallel and standalone Barrier branches are forbidden."
            )
        if type(self.barrier) is not BarrierCfg:
            raise TypeError("barrier must be exactly BarrierCfg.")
        self.branches = branches  # type: ignore[assignment]


ProgramNodeCfg: TypeAlias = (
    SequenceCfg | RepeatCfg | SegmentCfg | InvokeCfg | ParallelCfg
)

_SEMANTIC_CALL_TYPES = (
    PickCfg,
    PlaceCfg,
    HandOverCfg,
    MoveHeldObjectCfg,
    RegisteredSemanticCallCfg,
)
_POST_POLICY_TYPES = (
    WaitStablePostCfg,
    HoldPostCfg,
)
_VALIDATOR_TYPES = (
    ObjectLiftedValidatorCfg,
    ObjectRelativePositionValidatorCfg,
    ObjectUprightValidatorCfg,
    ObjectAxisAlignedValidatorCfg,
    ObjectNearTargetValidatorCfg,
    ObjectNearRelativeTargetValidatorCfg,
    ArticulationJointPositionValidatorCfg,
    ConditionValidatorCfg,
)
_PROGRAM_NODE_TYPES = (
    SequenceCfg,
    RepeatCfg,
    SegmentCfg,
    InvokeCfg,
    ParallelCfg,
)


def _validate_target_reference(target: str, targets: dict[str, TargetCfg]) -> None:
    """Require one target reference to exist in the top-level registry."""
    if target not in targets:
        raise ValueError(f"Unknown target reference {target!r}.")


def _validate_program(
    node: ProgramNodeCfg,
    *,
    targets: dict[str, TargetCfg],
    depth: int,
    budget: list[int],
    inside_parallel: bool = False,
) -> int:
    """Validate references and return the statically expanded call count."""
    if depth > MAX_PROGRAM_DEPTH:
        raise ValueError(f"Program exceeds depth limit {MAX_PROGRAM_DEPTH}.")
    budget[0] -= 1
    if budget[0] < 0:
        raise ValueError(f"Program exceeds node limit {MAX_PROGRAM_NODES}.")
    if type(node) is InvokeCfg:
        call = node.call
        if type(call) in (PlaceCfg, MoveHeldObjectCfg) and call.at is not None:
            _validate_target_reference(call.at.target, targets)
        if type(call) is HandOverCfg and call.final_target is not None:
            _validate_target_reference(call.final_target.target, targets)
        return 1
    if type(node) is SequenceCfg:
        expanded = sum(
            _validate_program(
                child,
                targets=targets,
                depth=depth + 1,
                budget=budget,
                inside_parallel=inside_parallel,
            )
            for child in node.items
        )
    elif type(node) is RepeatCfg:
        expanded = node.count * _validate_program(
            node.body,
            targets=targets,
            depth=depth + 1,
            budget=budget,
            inside_parallel=inside_parallel,
        )
    elif type(node) is SegmentCfg:
        if inside_parallel:
            raise ValueError(
                "Parallel branches may contain only Invoke, Sequence, and Repeat "
                "nodes; wrap the Parallel node in one Segment instead."
            )
        for post in node.post:
            if type(post) is HoldPostCfg:
                _validate_target_reference(post.at.target, targets)
        for validator in node.validators:
            if type(validator) is ObjectNearTargetValidatorCfg:
                _validate_target_reference(validator.target, targets)
        expanded = _validate_program(
            node.steps,
            targets=targets,
            depth=depth + 1,
            budget=budget,
            inside_parallel=inside_parallel,
        )
    elif type(node) is ParallelCfg:
        if inside_parallel:
            raise ValueError("Nested Parallel nodes are forbidden.")
        branch_counts = tuple(
            _validate_program(
                branch,
                targets=targets,
                depth=depth + 1,
                budget=budget,
                inside_parallel=True,
            )
            for branch in node.branches
        )
        if any(count <= 0 for count in branch_counts):
            raise ValueError("Every Parallel branch must contain a semantic call.")
        expanded = sum(branch_counts)
    else:  # pragma: no cover - exact construction prevents this branch
        raise TypeError("program must contain exact ProgramNodeCfg values.")
    if expanded > MAX_EXPANDED_CALLS:
        raise ValueError(
            f"Program expands to more than {MAX_EXPANDED_CALLS} semantic calls."
        )
    return expanded


@configclass
class TaskProgramCfg:
    """Strict, executable-free Task Program configuration.

    ``instruction`` describes the overall task independently of the selected
    embodiment and recorder. Segment instructions describe individual phases.
    """

    program_id: str = MISSING
    integration: TaskProgramIntegrationCfg = MISSING
    program: ProgramNodeCfg = MISSING
    targets: dict[str, TargetCfg] = field(default_factory=dict)
    instruction: str | None = None
    rewards: dict[str, DeclarativeCfgValue] | None = None

    def __post_init__(self) -> None:
        """Validate the complete static configuration and target graph."""
        _validate_identifier(self.program_id, field_name="program_id")
        if self.instruction is not None:
            _validate_identifier(self.instruction, field_name="instruction")
        if type(self.integration) is not TaskProgramIntegrationCfg:
            raise TypeError("integration must be TaskProgramIntegrationCfg.")
        if type(self.targets) is not dict:
            raise TypeError("targets must be an exact dict.")
        targets: dict[str, TargetCfg] = {}
        for target_id, target in self.targets.items():
            normalized_id = _validate_identifier(
                target_id,
                field_name="target IDs",
            )
            if type(target) not in (
                CyclicPoseTargetCfg,
                PoseTargetCfg,
                SceneRelativePoseTargetCfg,
            ):
                raise TypeError("targets must contain exact TargetCfg values.")
            targets[normalized_id] = target
        if type(self.program) not in _PROGRAM_NODE_TYPES:
            raise TypeError("program must be an exact ProgramNodeCfg value.")
        expanded = _validate_program(
            self.program,
            targets=targets,
            depth=0,
            budget=[MAX_PROGRAM_NODES],
        )
        if expanded <= 0:
            raise ValueError("program must contain at least one semantic call.")
        self.targets = targets
        if self.rewards is not None:
            if type(self.rewards) is not dict or set(self.rewards) - {
                "discount",
                "weight",
                "skills",
                "success",
                "failure",
                "milestone_budget",
                "time_cost",
                "profiles",
            }:
                raise ValueError("Program rewards accept discount, weight and skills")
            self.rewards = _snapshot_declarative_value(self.rewards, path="rewards")


__all__: list[str] = []
