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

"""Explicit simulation bindings for declarative Task Programs.

The values in this module bridge task-owned, executable-free declarations to
the existing :class:`SceneRegistry` and :class:`RobotSkillProfile` contracts.
They deliberately do not scan the simulation or infer semantic capabilities
from names. Every simulation entity, articulation member, control part, and
semantic command is selected explicitly and validated while the binding is
built.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
import hashlib
import math
from types import MappingProxyType
from typing import Any, TYPE_CHECKING

import torch

from embodichain.lab.sim.affordance import (
    AntipodalAffordance,
    AxisAlignAffordance,
    create_rigidized_articulation_antipodal_affordance,
)
from embodichain.lab.sim.atomic_skills import ControlPartCommandProfile, EntityState
from embodichain.lab.sim.affordance.articulation_geometry import (
    _rigidized_articulation_tolerance,
)
from embodichain.lab.sim.shapes import CubeCfg, CylinderCfg, MeshCfg, SphereCfg
from embodichain.lab.task_program.semantics.profiles import (
    ControlPartEndpoint,
    ResourceEndpoint,
    ResourceBinding,
    RobotResource,
    RobotSkillProfile,
    SkillPolicyPreset,
)
from embodichain.lab.task_program.semantics.integration import (
    SceneEntityManifest,
    SceneManifest,
)
from embodichain.lab.task_program.semantics.scene import (
    ContainerAffordance,
    GRASP_AFFORDANCE_CAPABILITY,
    PLACEMENT_TARGET_AFFORDANCE_REVISION,
    PLACE_IN_AFFORDANCE_CAPABILITY,
    PLACE_ON_AFFORDANCE_CAPABILITY,
    SceneAffordanceRef,
    SceneArticulationRef,
    SceneCollisionRole,
    SceneCollisionWorldMode,
    SceneDynamics,
    SceneEntityRef,
    SceneEntityRegistration,
    SceneEntityStateProvider,
    SceneGeometryProvider,
    SceneLinkRef,
    SceneObjectRef,
    SceneRegistry,
    SupportSurfaceAffordance,
)

if TYPE_CHECKING:
    from embodichain.lab.sim.objects import Robot
    from embodichain.lab.sim.sim_manager import SimulationManager


_IDENTITY_POSE = (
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
_LOCKED_LIMIT_COINCIDENCE_TOLERANCE = 1.0e-6


def _identifier(value: str, *, field_name: str) -> str:
    """Return one exact non-empty identifier."""
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(
            f"{field_name} must be a non-empty string without outer whitespace."
        )
    return value


def _optional_identifier(value: str | None, *, field_name: str) -> str | None:
    """Validate one optional identifier."""
    if value is not None:
        _identifier(value, field_name=field_name)
    return value


def _identifier_tuple(
    values: tuple[str, ...],
    *,
    field_name: str,
) -> tuple[str, ...]:
    """Own a duplicate-free tuple of exact identifiers."""
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{field_name} must be an iterable of identifiers.")
    normalized = tuple(values)
    for value in normalized:
        _identifier(value, field_name=field_name)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{field_name} must contain unique identifiers.")
    return normalized


def _finite(value: float, *, field_name: str) -> float:
    """Return one finite non-boolean float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a finite number.")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{field_name} must be finite.")
    return normalized


def _pose_tuple(
    values: tuple[float, ...],
    *,
    field_name: str,
) -> tuple[float, ...]:
    """Own and validate one flattened SE(3) matrix."""
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{field_name} must contain 16 finite numbers.")
    normalized = tuple(
        _finite(value, field_name=f"{field_name}[{index}]")
        for index, value in enumerate(values)
    )
    if len(normalized) != 16:
        raise ValueError(f"{field_name} must contain exactly 16 numbers.")
    pose = torch.tensor(normalized, dtype=torch.float64).reshape(4, 4)
    bottom = torch.tensor((0.0, 0.0, 0.0, 1.0), dtype=torch.float64)
    if not torch.allclose(pose[3], bottom, atol=1.0e-6, rtol=0.0):
        raise ValueError(f"{field_name} must have bottom row [0, 0, 0, 1].")
    rotation = pose[:3, :3]
    if not torch.allclose(
        rotation.T @ rotation,
        torch.eye(3, dtype=torch.float64),
        atol=1.0e-6,
        rtol=0.0,
    ) or not torch.isclose(
        torch.linalg.det(rotation),
        torch.tensor(1.0, dtype=torch.float64),
        atol=1.0e-6,
        rtol=0.0,
    ):
        raise ValueError(f"{field_name} must contain a proper SE(3) rotation.")
    return normalized


def _pose_tensor(values: tuple[float, ...]) -> torch.Tensor:
    """Materialize an owned float32 pose matrix."""
    return torch.tensor(values, dtype=torch.float32).reshape(4, 4)


def _pose_metadata(values: tuple[float, ...]) -> tuple[float, ...]:
    """Canonicalize static pose metadata to the live registry precision."""
    return tuple(_pose_tensor(values).reshape(-1).tolist())


def _validate_scene_classification(
    dynamics: SceneDynamics,
    collision_role: SceneCollisionRole,
) -> None:
    """Validate exact scene-enum values."""
    if not isinstance(dynamics, SceneDynamics):
        raise TypeError("dynamics must be a SceneDynamics value.")
    if not isinstance(collision_role, SceneCollisionRole):
        raise TypeError("collision_role must be a SceneCollisionRole value.")


@dataclass(frozen=True, slots=True)
class _SimulationCableBinding:
    """Material-state identity, deliberately without a rigid object pose."""

    entity_id: str
    simulation_uid: str

    def __post_init__(self) -> None:
        _identifier(self.entity_id, field_name="entity_id")
        _identifier(self.simulation_uid, field_name="simulation_uid")


@dataclass(frozen=True, slots=True)
class SimulationRigidObjectBinding:
    """Explicit binding for one simulation rigid object."""

    entity_id: str
    simulation_uid: str
    aliases: tuple[str, ...] = ()
    dynamics: SceneDynamics = SceneDynamics.UNKNOWN
    collision_role: SceneCollisionRole = SceneCollisionRole.NONE
    semantic_type: str | None = None
    default_grasp_affordance: str | None = None
    geometry_provider: SceneGeometryProvider | None = None

    def __post_init__(self) -> None:
        _identifier(self.entity_id, field_name="entity_id")
        _identifier(self.simulation_uid, field_name="simulation_uid")
        object.__setattr__(
            self,
            "aliases",
            _identifier_tuple(self.aliases, field_name="aliases"),
        )
        _validate_scene_classification(self.dynamics, self.collision_role)
        _optional_identifier(self.semantic_type, field_name="semantic_type")
        _optional_identifier(
            self.default_grasp_affordance,
            field_name="default_grasp_affordance",
        )


@dataclass(frozen=True, slots=True)
class SimulationRigidizedArticulationObjectBinding:
    """Bind one locked, floating articulation as a semantic object.

    Args:
        entity_id: Canonical scene object ID.
        simulation_uid: Explicit native articulation UID.
        locked_qpos: Exact locked position for every native joint.
        aliases: Optional non-authoritative lookup aliases.
        dynamics: Semantic dynamics classification.
        collision_role: Collision-world participation role.
        semantic_type: Optional semantic object classification.
        default_grasp_affordance: Optional default grasp affordance ID.
        geometry_provider: Optional planner-facing collision geometry provider.
        joint_position_tolerance: Positive joint-state tolerance no greater than
            ``1e-3``. Configured limit coincidence uses a separate fixed epsilon.
        link_transform_tolerance: Positive cross-arena transform tolerance no
            greater than ``1e-5``.

    .. attention::
       Live configured assembly accepts only floating roots whose native joint
       limits are finite and coincident at every declared lock position. The
       coincidence proof uses a fixed safety epsilon and cannot be weakened by
       an authoring tolerance.
    """

    entity_id: str
    simulation_uid: str
    locked_qpos: Mapping[str, float]
    aliases: tuple[str, ...] = ()
    dynamics: SceneDynamics = SceneDynamics.UNKNOWN
    collision_role: SceneCollisionRole = SceneCollisionRole.NONE
    semantic_type: str | None = None
    default_grasp_affordance: str | None = None
    geometry_provider: SceneGeometryProvider | None = None
    joint_position_tolerance: float = 1.0e-3
    link_transform_tolerance: float = 1.0e-5

    def __post_init__(self) -> None:
        _identifier(self.entity_id, field_name="entity_id")
        _identifier(self.simulation_uid, field_name="simulation_uid")
        if not isinstance(self.locked_qpos, Mapping):
            raise TypeError("locked_qpos must be a mapping.")
        locked_qpos: dict[str, float] = {}
        for joint_name, position in self.locked_qpos.items():
            _identifier(joint_name, field_name="locked_qpos joint names")
            locked_qpos[joint_name] = _finite(
                position,
                field_name=f"locked_qpos[{joint_name!r}]",
            )
        if not locked_qpos:
            raise ValueError("locked_qpos must not be empty.")
        object.__setattr__(self, "locked_qpos", MappingProxyType(locked_qpos))
        object.__setattr__(
            self,
            "aliases",
            _identifier_tuple(self.aliases, field_name="aliases"),
        )
        _validate_scene_classification(self.dynamics, self.collision_role)
        _optional_identifier(self.semantic_type, field_name="semantic_type")
        _optional_identifier(
            self.default_grasp_affordance,
            field_name="default_grasp_affordance",
        )
        for field_name in (
            "joint_position_tolerance",
            "link_transform_tolerance",
        ):
            tolerance = _rigidized_articulation_tolerance(
                getattr(self, field_name),
                field_name=field_name,
            )
            object.__setattr__(self, field_name, tolerance)


@dataclass(frozen=True, slots=True)
class SimulationArticulationBinding:
    """Explicit binding for one simulation articulation."""

    entity_id: str
    simulation_uid: str
    aliases: tuple[str, ...] = ()
    dynamics: SceneDynamics = SceneDynamics.UNKNOWN
    collision_role: SceneCollisionRole = SceneCollisionRole.NONE
    semantic_type: str | None = None
    geometry_provider: SceneGeometryProvider | None = None

    def __post_init__(self) -> None:
        _identifier(self.entity_id, field_name="entity_id")
        _identifier(self.simulation_uid, field_name="simulation_uid")
        object.__setattr__(
            self,
            "aliases",
            _identifier_tuple(self.aliases, field_name="aliases"),
        )
        _validate_scene_classification(self.dynamics, self.collision_role)
        _optional_identifier(self.semantic_type, field_name="semantic_type")


@dataclass(frozen=True, slots=True)
class SimulationArticulationLinkBinding:
    """Explicit canonical link backed by one native articulation link."""

    entity_id: str
    articulation_id: str
    native_link_name: str
    aliases: tuple[str, ...] = ()
    dynamics: SceneDynamics = SceneDynamics.UNKNOWN
    semantic_type: str | None = None

    def __post_init__(self) -> None:
        _identifier(self.entity_id, field_name="entity_id")
        _identifier(self.articulation_id, field_name="articulation_id")
        _identifier(self.native_link_name, field_name="native_link_name")
        object.__setattr__(
            self,
            "aliases",
            _identifier_tuple(self.aliases, field_name="aliases"),
        )
        if not isinstance(self.dynamics, SceneDynamics):
            raise TypeError("dynamics must be a SceneDynamics value.")
        _optional_identifier(self.semantic_type, field_name="semantic_type")


def _validate_grasp_calibration(
    binding: (
        AntipodalGraspAffordanceBinding | RigidizedArticulationAntipodalGraspBinding
    ),
) -> None:
    """Own rigid transforms on a scene grasp declaration."""
    if binding.pick_open_fraction is not None:
        fraction = _finite(binding.pick_open_fraction, field_name="pick_open_fraction")
        if binding.pick_object_to_eef is None or not 0.0 < fraction <= 1.0:
            raise ValueError(
                "pick_open_fraction requires a calibrated pickup and a value in (0, 1]."
            )
    for name in ("pick_object_to_eef", "receive_object_to_eef"):
        value = getattr(binding, name)
        if value is not None:
            object.__setattr__(binding, name, _pose_tuple(value, field_name=name))


def _grasp_calibration(
    binding: (
        AntipodalGraspAffordanceBinding | RigidizedArticulationAntipodalGraspBinding
    ),
) -> dict[str, torch.Tensor | float]:
    """Create the explicitly configured end-effector transforms."""
    values: dict[str, torch.Tensor | float] = {
        name: _pose_tensor(value)
        for name in ("pick_object_to_eef", "receive_object_to_eef")
        if (value := getattr(binding, name)) is not None
    }
    if binding.pick_open_fraction is not None:
        values["pick_open_fraction"] = binding.pick_open_fraction
    return values


@dataclass(frozen=True, slots=True)
class AntipodalGraspAffordanceBinding:
    """Build one antipodal grasp affordance from a selected rigid-object mesh.

    ``internal_axis`` upgrades the payload to :class:`AxisAlignAffordance` while
    preserving the same antipodal grasp capability.  The axis is expressed in
    the rigid object's local frame and can be reused by held-object skills such
    as ``Pour``.
    """

    entity_id: str
    object_id: str
    native_name: str
    revision: str
    aliases: tuple[str, ...] = ()
    relative_pose: tuple[float, ...] = _IDENTITY_POSE
    mesh_env_id: int = 0
    internal_axis: tuple[float, float, float] | None = None
    pick_open_fraction: float | None = field(
        default=None, kw_only=True, metadata={"omit_none_from_provenance": True}
    )
    pick_object_to_eef: tuple[float, ...] | None = field(
        default=None, metadata={"omit_none_from_provenance": True}
    )
    receive_object_to_eef: tuple[float, ...] | None = field(
        default=None, metadata={"omit_none_from_provenance": True}
    )

    def __post_init__(self) -> None:
        for field_name in ("entity_id", "object_id", "native_name", "revision"):
            _identifier(getattr(self, field_name), field_name=field_name)
        object.__setattr__(
            self,
            "aliases",
            _identifier_tuple(self.aliases, field_name="aliases"),
        )
        object.__setattr__(
            self,
            "relative_pose",
            _pose_tuple(self.relative_pose, field_name="relative_pose"),
        )
        if (
            isinstance(self.mesh_env_id, bool)
            or not isinstance(self.mesh_env_id, int)
            or self.mesh_env_id < 0
        ):
            raise ValueError("mesh_env_id must be a non-negative integer.")
        _validate_grasp_calibration(self)
        if self.internal_axis is not None:
            axis = tuple(
                _finite(value, field_name=f"internal_axis[{index}]")
                for index, value in enumerate(self.internal_axis)
            )
            if len(axis) != 3:
                raise ValueError("internal_axis must contain exactly three numbers.")
            if math.sqrt(sum(value * value for value in axis)) <= 1.0e-6:
                raise ValueError("internal_axis must be non-zero.")
            object.__setattr__(self, "internal_axis", axis)


@dataclass(frozen=True, slots=True)
class RigidizedArticulationAntipodalGraspBinding:
    """Build a root-frame grasp mesh from one rigidized articulation link.

    Args:
        entity_id: Canonical affordance ID.
        object_id: Parent rigidized-articulation object ID.
        grasp_link: Native link supplying the grasp mesh.
        native_name: Stable native name for the affordance.
        revision: Affordance payload revision.
        aliases: Optional non-authoritative lookup aliases.
        relative_pose: Flattened affordance-to-object SE(3) transform.
    """

    entity_id: str
    object_id: str
    grasp_link: str
    native_name: str
    revision: str
    aliases: tuple[str, ...] = ()
    relative_pose: tuple[float, ...] = _IDENTITY_POSE
    pick_open_fraction: float | None = field(
        default=None, kw_only=True, metadata={"omit_none_from_provenance": True}
    )
    pick_object_to_eef: tuple[float, ...] | None = field(
        default=None, metadata={"omit_none_from_provenance": True}
    )
    receive_object_to_eef: tuple[float, ...] | None = field(
        default=None, metadata={"omit_none_from_provenance": True}
    )

    def __post_init__(self) -> None:
        for field_name in (
            "entity_id",
            "object_id",
            "grasp_link",
            "native_name",
            "revision",
        ):
            _identifier(getattr(self, field_name), field_name=field_name)
        object.__setattr__(
            self,
            "aliases",
            _identifier_tuple(self.aliases, field_name="aliases"),
        )
        object.__setattr__(
            self,
            "relative_pose",
            _pose_tuple(self.relative_pose, field_name="relative_pose"),
        )
        _validate_grasp_calibration(self)


def _validate_placement_binding(value: object) -> None:
    """Validate fields shared by built-in placement-frame declarations."""
    clearance = getattr(value, "approach_clearance")
    if clearance is not None:
        height = _finite(clearance, field_name="approach_clearance")
        if height < 0.0:
            raise ValueError("approach_clearance must be non-negative.")
        object.__setattr__(value, "approach_clearance", height)
    for field_name in ("entity_id", "parent_id", "native_name"):
        _identifier(getattr(value, field_name), field_name=field_name)
    object.__setattr__(
        value,
        "aliases",
        _identifier_tuple(getattr(value, "aliases"), field_name="aliases"),
    )
    object.__setattr__(
        value,
        "object_target_pose",
        _pose_tuple(
            getattr(value, "object_target_pose"),
            field_name="object_target_pose",
        ),
    )
    minimum_confidence = _finite(
        getattr(value, "minimum_confidence"),
        field_name="minimum_confidence",
    )
    if not 0.0 <= minimum_confidence <= 1.0:
        raise ValueError("minimum_confidence must be in [0, 1].")
    object.__setattr__(value, "minimum_confidence", minimum_confidence)
    if getattr(value, "object_target_frame") not in {"parent", "world_axes"}:
        raise ValueError("object_target_frame must be 'parent' or 'world_axes'.")
    if type(getattr(value, "is_default")) is not bool:
        raise TypeError("is_default must be a bool.")


@dataclass(frozen=True, slots=True)
class SupportSurfaceAffordanceBinding:
    """Declare one exact object target frame on a support parent.

    Args:
        entity_id: Canonical ID of the placement affordance.
        parent_id: Canonical object, articulation, or link parent ID.
        native_name: Stable native name of this target frame.
        aliases: Optional non-authoritative lookup aliases.
        object_target_pose: Desired object pose relative to the parent.
        object_target_frame: ``parent`` composes the complete parent transform;
            ``world_axes`` adds its translation to the parent position while
            keeping the declared orientation and offset in world axes.
        minimum_confidence: Minimum parent/affordance observation confidence.
        approach_object_axis: Signed local axis pointing out along the support.
        approach_clearance: Optional vertical approach distance in metres.
        is_default: Whether this is the parent's default ``Place(on=...)`` frame.
    """

    entity_id: str
    parent_id: str
    native_name: str
    aliases: tuple[str, ...] = ()
    object_target_pose: tuple[float, ...] = _IDENTITY_POSE
    minimum_confidence: float = 0.0
    is_default: bool = False
    object_target_frame: str = "parent"
    approach_clearance: float | None = None
    approach_object_axis: str | None = None

    def __post_init__(self) -> None:
        _validate_placement_binding(self)
        if self.approach_object_axis is not None:
            if (
                self.approach_object_axis not in ("x", "-x", "y", "-y", "z", "-z")
                or self.approach_clearance is None
            ):
                raise ValueError(
                    "approach_object_axis requires an object axis and approach_clearance."
                )


@dataclass(frozen=True, slots=True)
class ContainerAffordanceBinding:
    """Declare one exact object target frame inside a container parent.

    Args:
        entity_id: Canonical ID of the placement affordance.
        parent_id: Canonical object, articulation, or link parent ID.
        native_name: Stable native name of this target frame.
        aliases: Optional non-authoritative lookup aliases.
        object_target_pose: Desired object pose relative to the parent.
        object_target_frame: ``parent`` composes the parent transform;
            ``world_axes`` uses its position with world-oriented target axes.
        minimum_confidence: Minimum parent/affordance observation confidence.
        approach_clearance: Optional vertical approach distance in metres.
        release_clearance: Non-negative local-z release offset in metres. The
            declared object target remains the final semantic target.
        is_default: Whether this is the parent's default ``Place(inside=...)`` frame.
    """

    entity_id: str
    parent_id: str
    native_name: str
    aliases: tuple[str, ...] = ()
    object_target_pose: tuple[float, ...] = _IDENTITY_POSE
    minimum_confidence: float = 0.0
    release_clearance: float = field(default=0.0, kw_only=True)
    is_default: bool = False
    object_target_frame: str = "parent"
    approach_clearance: float | None = None

    def __post_init__(self) -> None:
        _validate_placement_binding(self)
        release_clearance = _finite(
            self.release_clearance,
            field_name="release_clearance",
        )
        if release_clearance < 0.0:
            raise ValueError("release_clearance must be non-negative.")
        object.__setattr__(self, "release_clearance", release_clearance)


@dataclass(frozen=True, slots=True)
class _WorldAxesPlacementStateProvider:
    """Follow a parent's measured position without inheriting its orientation."""

    parent: SceneEntityStateProvider
    target_pose: tuple[float, ...]

    def observe(self, *, timestamp: float, env_ids: torch.Tensor) -> EntityState:
        state = self.parent.observe(timestamp=timestamp, env_ids=env_ids)
        parent_pose = state.pose
        target = _pose_tensor(self.target_pose).to(
            device=parent_pose.device, dtype=parent_pose.dtype
        )
        pose = target.expand_as(parent_pose).clone()
        pose[..., :3, 3] += parent_pose[..., :3, 3]
        return EntityState(pose, confidence=state.confidence)


def _placement_pose_source_revision(
    binding: SupportSurfaceAffordanceBinding | ContainerAffordanceBinding,
) -> str | None:
    """Retain provider-backed target declarations in static/live scene identity."""
    if binding.object_target_frame == "parent":
        return None
    digest = hashlib.sha256(repr(binding.object_target_pose).encode()).hexdigest()
    return f"world_axes:{digest}"


@dataclass(frozen=True, slots=True)
class _SimulationArticulationLinkStateProvider:
    """Read one selected native link pose with an optional local offset."""

    articulation: Any
    native_link_name: str
    local_offset: torch.Tensor = field(repr=False)

    def observe(
        self,
        *,
        timestamp: float,
        env_ids: torch.Tensor,
    ) -> EntityState:
        del timestamp
        getter = getattr(self.articulation, "get_link_pose", None)
        if not callable(getter):
            raise TypeError("Simulation articulation must provide get_link_pose().")
        pose = getter(
            self.native_link_name,
            env_ids=env_ids.detach().to("cpu").tolist(),
            to_matrix=True,
        )
        if not isinstance(pose, torch.Tensor):
            raise TypeError(
                "Simulation articulation get_link_pose() must return a tensor."
            )
        offset = self.local_offset.to(device=pose.device, dtype=pose.dtype)
        return EntityState(torch.matmul(pose, offset))


def _require_native_entity(
    simulation: SimulationManager,
    *,
    getter_name: str,
    registry_id: str,
    simulation_uid: str,
) -> Any:
    """Resolve one explicitly selected native entity or fail closed."""
    getter = getattr(simulation, getter_name, None)
    if not callable(getter):
        raise TypeError(f"simulation must provide {getter_name}().")
    entity = getter(simulation_uid)
    if entity is None:
        raise KeyError(
            f"Simulation UID {simulation_uid!r} selected for registry entity "
            f"{registry_id!r} was not found."
        )
    return entity


def _native_names(entity: Any, *, attribute: str, owner: str) -> tuple[str, ...]:
    """Read and validate one existing native-name collection."""
    values = getattr(entity, attribute, None)
    if values is None:
        raise TypeError(f"{owner} must expose {attribute}.")
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{owner}.{attribute} must be an iterable of names.")
    try:
        names = tuple(values)
    except TypeError as exc:
        raise TypeError(f"{owner}.{attribute} must be an iterable of names.") from exc
    for name in names:
        _identifier(name, field_name=f"{owner}.{attribute}")
    if len(set(names)) != len(names):
        raise ValueError(f"{owner}.{attribute} must contain unique names.")
    return names


def _require_coincident_locked_limits(
    articulation: Any,
    binding: SimulationRigidizedArticulationObjectBinding,
) -> None:
    """Require every declared joint to be physically pinned at its lock value."""
    joint_names = _native_names(
        articulation,
        attribute="joint_names",
        owner=f"articulation {binding.entity_id!r}",
    )
    declared = set(binding.locked_qpos)
    missing = sorted(set(joint_names) - declared)
    unknown = sorted(declared - set(joint_names))
    if missing or unknown:
        raise ValueError(
            f"locked_qpos for rigidized articulation {binding.entity_id!r} must "
            f"declare every native joint exactly; missing {missing}, unknown "
            f"{unknown}."
        )
    getter = getattr(articulation, "get_qpos_limits", None)
    if not callable(getter):
        raise TypeError("Rigidized articulation must provide get_qpos_limits().")
    limits = torch.as_tensor(getter()).detach().cpu().to(torch.float64)
    joint_count = len(joint_names)
    if limits.numel() == 0 or limits.numel() % (joint_count * 2):
        raise ValueError(
            "Rigidized articulation qpos limits must contain lower and upper "
            "values for every arena and joint."
        )
    limits = limits.reshape(-1, joint_count, 2)
    if not bool(torch.isfinite(limits).all().item()):
        raise ValueError("Rigidized articulation qpos limits must be finite.")
    expected = torch.tensor(
        [binding.locked_qpos[name] for name in joint_names],
        dtype=torch.float64,
    ).reshape(1, joint_count)
    tolerance = _LOCKED_LIMIT_COINCIDENCE_TOLERANCE
    coincident = (
        ((limits[..., 1] - limits[..., 0]).abs() <= tolerance)
        & ((limits[..., 0] - expected).abs() <= tolerance)
        & ((limits[..., 1] - expected).abs() <= tolerance)
    )
    if not bool(coincident.all().item()):
        flat_index = int(torch.argmin(coincident.flatten().to(torch.uint8)).item())
        arena, joint = divmod(flat_index, joint_count)
        raise ValueError(
            f"Joint {joint_names[joint]!r} of rigidized articulation "
            f"{binding.entity_id!r} must have finite coincident limits at "
            f"{float(expected[0, joint]):.6f}; arena {arena} reports "
            f"[{float(limits[arena, joint, 0]):.6f}, "
            f"{float(limits[arena, joint, 1]):.6f}]."
        )


def _mesh_tensor(
    entity: Any,
    *,
    getter_name: str,
    mesh_env_id: int,
    vertices: bool,
) -> torch.Tensor:
    """Read one explicitly selected mesh row with strict shape validation."""
    getter = getattr(entity, getter_name, None)
    if not callable(getter):
        raise TypeError(f"Simulation rigid object must provide {getter_name}().")
    semantic_getter = getattr(entity, "get_semantic_mesh", None)
    if callable(semantic_getter):
        value = semantic_getter([mesh_env_id])[0 if vertices else 1]
    elif vertices:
        value = getter(env_ids=[mesh_env_id], scale=True)
    else:
        value = getter(env_ids=[mesh_env_id])
    if not isinstance(value, torch.Tensor):
        raise TypeError(
            f"Simulation rigid object {getter_name}() must return a tensor."
        )
    if value.dim() != 3 or value.shape[0] != 1 or value.shape[2] != 3:
        raise ValueError(
            f"Simulation rigid object {getter_name}() must return shape (1, N, 3)."
        )
    selected = value[0].detach().clone()
    if selected.shape[0] == 0:
        raise ValueError(f"Simulation rigid object {getter_name}() returned no data.")
    if vertices:
        if not selected.is_floating_point() or not torch.isfinite(selected).all():
            raise ValueError("Antipodal mesh vertices must be finite floating values.")
    elif selected.dtype == torch.bool or selected.is_floating_point():
        raise TypeError("Antipodal mesh triangles must use an integer dtype.")
    return selected


def _simulated_collision(shape: Any) -> dict[str, Any] | None:
    """Return the collision shape the simulation builds for a grasp target.

    Grasps are validated on one mesh, which can carry a mesh's declared
    representation, else one convex hull, as for a convex primitive. The parts
    of a compound shape are separate collision shapes that one mesh cannot
    represent; for them, as for a shape unknown here, None keeps the
    validation's default decomposition.
    """
    if isinstance(shape, MeshCfg):
        if shape.collision is not None:
            return shape.collision.to_dict()
        return {"approximation": "convex_hull"}
    if isinstance(shape, (CubeCfg, CylinderCfg, SphereCfg)):
        return {"approximation": "convex_hull"}
    return None


def _antipodal_affordance(
    binding: AntipodalGraspAffordanceBinding,
    entity: Any,
) -> AntipodalAffordance | AxisAlignAffordance:
    """Build and validate one owned antipodal affordance payload."""
    vertices = _mesh_tensor(
        entity,
        getter_name="get_vertices",
        mesh_env_id=binding.mesh_env_id,
        vertices=True,
    )
    triangles = _mesh_tensor(
        entity,
        getter_name="get_triangles",
        mesh_env_id=binding.mesh_env_id,
        vertices=False,
    )
    if bool((triangles < 0).any()) or int(triangles.max().item()) >= vertices.shape[0]:
        raise ValueError("Antipodal mesh triangles reference invalid vertex indices.")
    kwargs = {
        "mesh_vertices": vertices,
        "mesh_triangles": triangles,
    }
    cfg = getattr(entity, "cfg", None)
    # An environment replacement owns that environment's shape and physics.
    cfg = (getattr(cfg, "env_variants", None) or {}).get(binding.mesh_env_id, cfg)
    attrs = getattr(cfg, "attrs", None)
    if attrs is not None:
        kwargs["validation_attrs"] = attrs.to_dict()
    collision = _simulated_collision(getattr(cfg, "shape", None))
    if collision is not None:
        kwargs["validation_attrs"] = {
            **kwargs.get("validation_attrs", {}),
            "collision": collision,
        }
    kwargs.update(_grasp_calibration(binding))
    if binding.internal_axis is None:
        return AntipodalAffordance(**kwargs)
    return AxisAlignAffordance(
        **kwargs,
        internal_axis=torch.tensor(binding.internal_axis, dtype=torch.float32),
    )


def _placement_parent_ref(
    parent_id: str,
    *,
    objects: Mapping[str, SimulationRigidObjectBinding],
    rigidized_articulations: Mapping[str, SimulationRigidizedArticulationObjectBinding],
    articulations: Mapping[str, SimulationArticulationBinding],
    links: Mapping[str, SimulationArticulationLinkBinding],
) -> SceneEntityRef:
    """Resolve an explicitly declared placement parent to its exact ref type."""
    if parent_id in objects:
        return SceneObjectRef(parent_id)
    if parent_id in rigidized_articulations:
        return SceneObjectRef(parent_id)
    if parent_id in articulations:
        return SceneArticulationRef(parent_id)
    if parent_id in links:
        return SceneLinkRef(parent_id)
    raise KeyError(f"Placement affordance references unbound parent {parent_id!r}.")


def _placement_defaults(
    support_surfaces: tuple[SupportSurfaceAffordanceBinding, ...],
    containers: tuple[ContainerAffordanceBinding, ...],
) -> Mapping[str, Mapping[str, SceneAffordanceRef]]:
    """Collect explicitly selected capability-scoped placement defaults."""
    defaults: dict[str, dict[str, SceneAffordanceRef]] = {}
    for capability, bindings in (
        (PLACE_ON_AFFORDANCE_CAPABILITY, support_surfaces),
        (PLACE_IN_AFFORDANCE_CAPABILITY, containers),
    ):
        for binding in bindings:
            if not binding.is_default:
                continue
            parent_defaults = defaults.setdefault(binding.parent_id, {})
            previous = parent_defaults.get(capability)
            if previous is not None:
                raise ValueError(
                    f"Placement parent {binding.parent_id!r} has multiple default "
                    f"affordances for capability {capability!r}: "
                    f"{previous.entity_id!r} and {binding.entity_id!r}."
                )
            parent_defaults[capability] = SceneAffordanceRef(binding.entity_id)
    return defaults


@dataclass(frozen=True, slots=True)
class SimulationSceneBinding:
    """Build one authoritative registry from explicit simulation bindings."""

    registry_id: str
    cables: tuple[_SimulationCableBinding, ...] = field(default=(), kw_only=True)
    rigid_objects: tuple[SimulationRigidObjectBinding, ...] = ()
    rigidized_articulations: tuple[
        SimulationRigidizedArticulationObjectBinding, ...
    ] = field(default=(), kw_only=True)
    articulations: tuple[SimulationArticulationBinding, ...] = ()
    links: tuple[SimulationArticulationLinkBinding, ...] = ()
    antipodal_grasps: tuple[AntipodalGraspAffordanceBinding, ...] = ()
    rigidized_articulation_grasps: tuple[
        RigidizedArticulationAntipodalGraspBinding, ...
    ] = field(default=(), kw_only=True)
    support_surfaces: tuple[SupportSurfaceAffordanceBinding, ...] = ()
    containers: tuple[ContainerAffordanceBinding, ...] = ()
    collision_world_mode: SceneCollisionWorldMode | None = None

    def __post_init__(self) -> None:
        _identifier(self.registry_id, field_name="registry_id")
        expected_types = {
            "cables": _SimulationCableBinding,
            "rigid_objects": SimulationRigidObjectBinding,
            "rigidized_articulations": SimulationRigidizedArticulationObjectBinding,
            "articulations": SimulationArticulationBinding,
            "links": SimulationArticulationLinkBinding,
            "antipodal_grasps": AntipodalGraspAffordanceBinding,
            "rigidized_articulation_grasps": (
                RigidizedArticulationAntipodalGraspBinding
            ),
            "support_surfaces": SupportSurfaceAffordanceBinding,
            "containers": ContainerAffordanceBinding,
        }
        all_ids: list[str] = []
        for field_name, expected_type in expected_types.items():
            values = tuple(getattr(self, field_name))
            if not all(type(value) is expected_type for value in values):
                raise TypeError(
                    f"{field_name} must contain exact {expected_type.__name__} values."
                )
            object.__setattr__(self, field_name, values)
            all_ids.extend(value.entity_id for value in values)
        duplicates = sorted(
            entity_id for entity_id in set(all_ids) if all_ids.count(entity_id) > 1
        )
        if duplicates:
            raise ValueError(f"Scene binding entity IDs must be unique: {duplicates}.")
        if self.collision_world_mode is not None and not isinstance(
            self.collision_world_mode,
            SceneCollisionWorldMode,
        ):
            raise TypeError(
                "collision_world_mode must be SceneCollisionWorldMode or None."
            )
        _placement_defaults(self.support_surfaces, self.containers)

    def declare(self) -> SceneManifest:
        """Project the complete provider-free scene declaration."""
        objects = {item.entity_id: item for item in self.rigid_objects}
        rigidized_articulations = {
            item.entity_id: item for item in self.rigidized_articulations
        }
        articulations = {item.entity_id: item for item in self.articulations}
        links = {item.entity_id: item for item in self.links}
        placement_defaults = _placement_defaults(
            self.support_surfaces,
            self.containers,
        )
        entries: list[SceneEntityManifest] = []

        for binding in self.rigid_objects:
            native_aliases = (
                ()
                if binding.simulation_uid == binding.entity_id
                else (binding.simulation_uid,)
            )
            defaults = dict(placement_defaults.get(binding.entity_id, {}))
            if binding.default_grasp_affordance is not None:
                defaults[GRASP_AFFORDANCE_CAPABILITY] = SceneAffordanceRef(
                    binding.default_grasp_affordance
                )
            entries.append(
                SceneEntityManifest(
                    ref=SceneObjectRef(binding.entity_id),
                    aliases=(*native_aliases, *binding.aliases),
                    dynamics=binding.dynamics,
                    collision_role=binding.collision_role,
                    semantic_type=binding.semantic_type,
                    default_affordances=defaults,
                )
            )

        for binding in self.rigidized_articulations:
            native_aliases = (
                ()
                if binding.simulation_uid == binding.entity_id
                else (binding.simulation_uid,)
            )
            defaults = dict(placement_defaults.get(binding.entity_id, {}))
            if binding.default_grasp_affordance is not None:
                defaults[GRASP_AFFORDANCE_CAPABILITY] = SceneAffordanceRef(
                    binding.default_grasp_affordance
                )
            entries.append(
                SceneEntityManifest(
                    ref=SceneObjectRef(binding.entity_id),
                    aliases=(*native_aliases, *binding.aliases),
                    dynamics=binding.dynamics,
                    collision_role=binding.collision_role,
                    semantic_type=binding.semantic_type,
                    default_affordances=defaults,
                )
            )

        for binding in self.articulations:
            native_aliases = (
                ()
                if binding.simulation_uid == binding.entity_id
                else (binding.simulation_uid,)
            )
            defaults = dict(placement_defaults.get(binding.entity_id, {}))
            entries.append(
                SceneEntityManifest(
                    ref=SceneArticulationRef(binding.entity_id),
                    aliases=(*native_aliases, *binding.aliases),
                    dynamics=binding.dynamics,
                    collision_role=binding.collision_role,
                    semantic_type=binding.semantic_type,
                    default_affordances=defaults,
                )
            )

        for binding in self.links:
            if binding.articulation_id not in articulations:
                raise KeyError(
                    f"Link {binding.entity_id!r} references unbound articulation "
                    f"{binding.articulation_id!r}."
                )
            entries.append(
                SceneEntityManifest(
                    ref=SceneLinkRef(binding.entity_id),
                    aliases=binding.aliases,
                    parent=SceneArticulationRef(binding.articulation_id),
                    native_name=binding.native_link_name,
                    dynamics=binding.dynamics,
                    semantic_type=binding.semantic_type,
                    default_affordances=placement_defaults.get(
                        binding.entity_id,
                        {},
                    ),
                )
            )

        for binding in self.antipodal_grasps:
            if binding.object_id not in objects:
                raise KeyError(
                    f"Grasp affordance {binding.entity_id!r} references unbound "
                    f"object {binding.object_id!r}."
                )
            payload_type = (
                AntipodalAffordance
                if binding.internal_axis is None
                else AxisAlignAffordance
            )
            entries.append(
                SceneEntityManifest(
                    ref=SceneAffordanceRef(binding.entity_id),
                    aliases=binding.aliases,
                    parent=SceneObjectRef(binding.object_id),
                    native_name=binding.native_name,
                    affordance_capabilities=frozenset({GRASP_AFFORDANCE_CAPABILITY}),
                    affordance_payload_type=payload_type,
                    affordance_revision=binding.revision,
                    relative_pose=_pose_metadata(binding.relative_pose),
                )
            )

        for binding in self.rigidized_articulation_grasps:
            if binding.object_id not in rigidized_articulations:
                raise KeyError(
                    f"Rigidized grasp affordance {binding.entity_id!r} references "
                    f"unbound rigidized articulation {binding.object_id!r}."
                )
            entries.append(
                SceneEntityManifest(
                    ref=SceneAffordanceRef(binding.entity_id),
                    aliases=binding.aliases,
                    parent=SceneObjectRef(binding.object_id),
                    native_name=binding.native_name,
                    affordance_capabilities=frozenset({GRASP_AFFORDANCE_CAPABILITY}),
                    affordance_payload_type=AntipodalAffordance,
                    affordance_revision=binding.revision,
                    relative_pose=_pose_metadata(binding.relative_pose),
                )
            )

        for capability, payload_type, bindings in (
            (
                PLACE_ON_AFFORDANCE_CAPABILITY,
                SupportSurfaceAffordance,
                self.support_surfaces,
            ),
            (
                PLACE_IN_AFFORDANCE_CAPABILITY,
                ContainerAffordance,
                self.containers,
            ),
        ):
            for binding in bindings:
                parent = _placement_parent_ref(
                    binding.parent_id,
                    objects=objects,
                    rigidized_articulations=rigidized_articulations,
                    articulations=articulations,
                    links=links,
                )
                entries.append(
                    SceneEntityManifest(
                        ref=SceneAffordanceRef(binding.entity_id),
                        aliases=binding.aliases,
                        parent=parent,
                        native_name=binding.native_name,
                        affordance_capabilities=frozenset({capability}),
                        affordance_payload_type=payload_type,
                        affordance_revision=PLACEMENT_TARGET_AFFORDANCE_REVISION,
                        pose_source_revision=_placement_pose_source_revision(binding),
                        relative_pose=(
                            _pose_metadata(binding.object_target_pose)
                            if binding.object_target_frame == "parent"
                            else None
                        ),
                    )
                )

        return SceneManifest(
            entries,
            collision_world_mode=self.collision_world_mode,
        )

    def build(self, simulation: SimulationManager) -> SceneRegistry:
        """Build the existing authoritative scene registry.

        Args:
            simulation: Live simulation used only for explicitly named lookups.

        Returns:
            Immutable registry with typed roots, links, and affordances.
        """
        for binding in self.cables:
            if simulation.get_cable_object(binding.simulation_uid) is None:
                raise ValueError(
                    f"Cable {binding.simulation_uid!r} is absent from the live scene."
                )
        objects = {item.entity_id: item for item in self.rigid_objects}
        rigidized_articulations = {
            item.entity_id: item for item in self.rigidized_articulations
        }
        object_bindings = {**objects, **rigidized_articulations}
        articulations = {item.entity_id: item for item in self.articulations}
        placement_defaults = _placement_defaults(
            self.support_surfaces,
            self.containers,
        )
        geometry = {
            item.entity_id: item.geometry_provider
            for item in (
                *self.rigid_objects,
                *self.rigidized_articulations,
                *self.articulations,
            )
            if item.geometry_provider is not None
        }
        roles = {
            item.entity_id: item.collision_role
            for item in (
                *self.rigid_objects,
                *self.rigidized_articulations,
                *self.articulations,
            )
        }
        native_rigidized_articulations: dict[str, Any] = {}
        for binding in self.rigidized_articulations:
            articulation = _require_native_entity(
                simulation,
                getter_name="get_articulation",
                registry_id=binding.entity_id,
                simulation_uid=binding.simulation_uid,
            )
            fixed_base = getattr(
                getattr(getattr(articulation, "cfg", None), "root_props", None),
                "fixed_base",
                None,
            )
            if fixed_base is not False:
                raise ValueError(
                    f"Rigidized articulation {binding.entity_id!r} must have a "
                    "floating root (root_props.fixed_base: false)."
                )
            _require_coincident_locked_limits(articulation, binding)
            native_rigidized_articulations[binding.entity_id] = articulation
        base = SceneRegistry.from_simulation(
            simulation,
            rigid_objects={
                item.entity_id: item.simulation_uid for item in self.rigid_objects
            },
            articulation_objects={
                item.entity_id: item.simulation_uid
                for item in self.rigidized_articulations
            },
            articulations={
                item.entity_id: item.simulation_uid for item in self.articulations
            },
            collision_roles=roles,
            geometry_providers=geometry,
            collision_world_mode=self.collision_world_mode,
        )

        registrations: list[SceneEntityRegistration] = []
        for registration in base.registrations:
            entity_id = registration.ref.entity_id
            if isinstance(registration.ref, SceneObjectRef):
                binding = object_bindings[entity_id]
                defaults = dict(placement_defaults.get(entity_id, {}))
                if binding.default_grasp_affordance is not None:
                    defaults[GRASP_AFFORDANCE_CAPABILITY] = SceneAffordanceRef(
                        binding.default_grasp_affordance
                    )
            else:
                binding = articulations[entity_id]
                defaults = dict(placement_defaults.get(entity_id, {}))
            registrations.append(
                replace(
                    registration,
                    aliases=(*registration.aliases, *binding.aliases),
                    dynamics=binding.dynamics,
                    semantic_type=binding.semantic_type,
                    default_affordances=defaults,
                )
            )

        native_articulations: dict[str, Any] = {}
        links: dict[str, SimulationArticulationLinkBinding] = {}
        for binding in self.links:
            articulation_binding = articulations.get(binding.articulation_id)
            if articulation_binding is None:
                raise KeyError(
                    f"Link {binding.entity_id!r} references unbound articulation "
                    f"{binding.articulation_id!r}."
                )
            articulation = native_articulations.setdefault(
                binding.articulation_id,
                _require_native_entity(
                    simulation,
                    getter_name="get_articulation",
                    registry_id=binding.articulation_id,
                    simulation_uid=articulation_binding.simulation_uid,
                ),
            )
            native_links = _native_names(
                articulation,
                attribute="link_names",
                owner=f"articulation {binding.articulation_id!r}",
            )
            if binding.native_link_name not in native_links:
                raise KeyError(
                    f"Native link {binding.native_link_name!r} selected for "
                    f"{binding.entity_id!r} was not found; available links are "
                    f"{sorted(native_links)}."
                )
            links[binding.entity_id] = binding
            registrations.append(
                SceneEntityRegistration(
                    ref=SceneLinkRef(binding.entity_id),
                    state_provider=_SimulationArticulationLinkStateProvider(
                        articulation,
                        binding.native_link_name,
                        _pose_tensor(_IDENTITY_POSE),
                    ),
                    aliases=binding.aliases,
                    parent=SceneArticulationRef(binding.articulation_id),
                    native_name=binding.native_link_name,
                    dynamics=binding.dynamics,
                    semantic_type=binding.semantic_type,
                    default_affordances=placement_defaults.get(
                        binding.entity_id,
                        {},
                    ),
                )
            )

        native_objects: dict[str, Any] = {}
        for binding in self.antipodal_grasps:
            object_binding = objects.get(binding.object_id)
            if object_binding is None:
                raise KeyError(
                    f"Grasp affordance {binding.entity_id!r} references unbound "
                    f"object {binding.object_id!r}."
                )
            entity = native_objects.setdefault(
                binding.object_id,
                _require_native_entity(
                    simulation,
                    getter_name="get_rigid_object",
                    registry_id=binding.object_id,
                    simulation_uid=object_binding.simulation_uid,
                ),
            )
            registrations.append(
                SceneEntityRegistration(
                    ref=SceneAffordanceRef(binding.entity_id),
                    aliases=binding.aliases,
                    parent=SceneObjectRef(binding.object_id),
                    native_name=binding.native_name,
                    affordance=_antipodal_affordance(binding, entity),
                    affordance_capabilities=frozenset({GRASP_AFFORDANCE_CAPABILITY}),
                    affordance_revision=binding.revision,
                    relative_pose=_pose_tensor(binding.relative_pose),
                )
            )

        for binding in self.rigidized_articulation_grasps:
            object_binding = rigidized_articulations.get(binding.object_id)
            if object_binding is None:
                raise KeyError(
                    f"Rigidized grasp affordance {binding.entity_id!r} references "
                    f"unbound rigidized articulation {binding.object_id!r}."
                )
            articulation = native_rigidized_articulations[binding.object_id]
            registrations.append(
                SceneEntityRegistration(
                    ref=SceneAffordanceRef(binding.entity_id),
                    aliases=binding.aliases,
                    parent=SceneObjectRef(binding.object_id),
                    native_name=binding.native_name,
                    affordance=replace(
                        create_rigidized_articulation_antipodal_affordance(
                            articulation,
                            grasp_link=binding.grasp_link,
                            locked_qpos=object_binding.locked_qpos,
                            joint_position_tolerance=(
                                object_binding.joint_position_tolerance
                            ),
                            link_transform_tolerance=(
                                object_binding.link_transform_tolerance
                            ),
                        ),
                        **_grasp_calibration(binding),
                    ),
                    affordance_capabilities=frozenset({GRASP_AFFORDANCE_CAPABILITY}),
                    affordance_revision=binding.revision,
                    relative_pose=_pose_tensor(binding.relative_pose),
                )
            )

        for capability, payload_type, bindings in (
            (
                PLACE_ON_AFFORDANCE_CAPABILITY,
                SupportSurfaceAffordance,
                self.support_surfaces,
            ),
            (
                PLACE_IN_AFFORDANCE_CAPABILITY,
                ContainerAffordance,
                self.containers,
            ),
        ):
            for binding in bindings:
                parent = _placement_parent_ref(
                    binding.parent_id,
                    objects=objects,
                    rigidized_articulations=rigidized_articulations,
                    articulations=articulations,
                    links=links,
                )
                parent_provider = next(
                    item.state_provider for item in registrations if item.ref == parent
                )
                world_axes = binding.object_target_frame == "world_axes"
                if world_axes and parent_provider is None:
                    raise ValueError(
                        f"Placement parent {parent.entity_id!r} has no state provider."
                    )
                registrations.append(
                    SceneEntityRegistration(
                        ref=SceneAffordanceRef(binding.entity_id),
                        aliases=binding.aliases,
                        parent=parent,
                        native_name=binding.native_name,
                        affordance=(
                            ContainerAffordance(
                                minimum_confidence=binding.minimum_confidence,
                                release_clearance=binding.release_clearance,
                                approach_clearance=binding.approach_clearance,
                            )
                            if type(binding) is ContainerAffordanceBinding
                            else SupportSurfaceAffordance(
                                minimum_confidence=binding.minimum_confidence,
                                approach_clearance=binding.approach_clearance,
                                approach_object_axis=binding.approach_object_axis,
                            )
                        ),
                        affordance_capabilities=frozenset({capability}),
                        affordance_revision=PLACEMENT_TARGET_AFFORDANCE_REVISION,
                        pose_source_revision=_placement_pose_source_revision(binding),
                        relative_pose=(
                            None
                            if world_axes
                            else _pose_tensor(binding.object_target_pose)
                        ),
                        state_provider=(
                            _WorldAxesPlacementStateProvider(
                                parent_provider, binding.object_target_pose
                            )
                            if world_axes
                            else None
                        ),
                    )
                )

        return SceneRegistry(
            registrations,
            collision_world_mode=self.collision_world_mode,
        )


@dataclass(frozen=True, slots=True)
class ControlPartCommandPreset:
    """Named one-dimensional joint commands for one exact control part."""

    preset_id: str
    control_part: str
    commands: Mapping[str, tuple[float, ...]]

    def __post_init__(self) -> None:
        _identifier(self.preset_id, field_name="preset_id")
        _identifier(self.control_part, field_name="control_part")
        if not isinstance(self.commands, Mapping):
            raise TypeError("commands must be a mapping.")
        commands: dict[str, tuple[float, ...]] = {}
        for command_id, positions in self.commands.items():
            _identifier(command_id, field_name="command IDs")
            if isinstance(positions, (str, bytes)):
                raise TypeError("command positions must be an iterable of numbers.")
            normalized = tuple(
                _finite(value, field_name=f"commands[{command_id!r}][{index}]")
                for index, value in enumerate(positions)
            )
            if not normalized:
                raise ValueError("command positions must not be empty.")
            commands[command_id] = normalized
        object.__setattr__(self, "commands", MappingProxyType(commands))

    def build(self, *, control_dof: int) -> ControlPartCommandProfile:
        """Build a command profile after validating the native control width."""
        for command_id, positions in self.commands.items():
            if len(positions) != control_dof:
                raise ValueError(
                    f"Command {command_id!r} in preset {self.preset_id!r} has "
                    f"{len(positions)} positions, but control part "
                    f"{self.control_part!r} has {control_dof} joints."
                )
        return ControlPartCommandProfile.joint_positions(
            **{
                command_id: torch.tensor(positions, dtype=torch.float32)
                for command_id, positions in self.commands.items()
            }
        )

    def declare(self) -> ControlPartCommandProfile:
        """Build a provider-free command profile from declared tuple widths."""
        widths = {len(positions) for positions in self.commands.values()}
        if len(widths) > 1:
            raise ValueError(
                f"Command preset {self.preset_id!r} declares inconsistent command "
                f"widths {sorted(widths)}."
            )
        return ControlPartCommandProfile.joint_positions(
            **{
                command_id: torch.tensor(positions, dtype=torch.float32)
                for command_id, positions in self.commands.items()
            }
        )


def _bind_evaluation_joint_names(conditions, robot):
    """Resolve preset joint identities through the Robot's expanded control parts."""
    fields = {
        field for spec in conditions.values() for field in spec._preset_joint_names()
    }
    layouts = {}
    for field in fields:
        owner, part, quantity = field.split("/")
        if owner != "robot" or quantity != "qpos":
            raise ValueError("Command presets require a native robot qpos channel.")
        owner, native_part = _evaluation_part(robot, part)
        _require_control_part_dof(owner, native_part)
        layouts[field] = tuple(
            owner.joint_names[index] for index in owner.get_joint_ids(name=native_part)
        )
    cache = {}
    return {
        ref: spec._bind_joint_names(layouts, cache=cache)
        for ref, spec in conditions.items()
    }


def _evaluation_part(robot: Robot, part: str) -> tuple[Robot, str]:
    """Read the native joint layout used by the control part and preset."""
    from embodichain.lab.calibration.session import CalibrationSession

    session = getattr(robot, "session", None)
    return (
        session.native_part(part)
        if isinstance(session, CalibrationSession)
        else (robot, part)
    )


def _require_control_part_dof(robot: Robot, control_part: str) -> int:
    """Validate one native joint-backed control part and return its width."""
    control_parts = getattr(robot, "control_parts", None)
    if not isinstance(control_parts, Mapping):
        raise TypeError("robot must expose a control_parts mapping.")
    get_joint_ids = getattr(robot, "get_joint_ids", None)
    if not callable(get_joint_ids):
        raise TypeError("robot must provide get_joint_ids().")
    if control_part not in control_parts:
        raise KeyError(
            f"Robot control part {control_part!r} was not found; available "
            f"control parts are {sorted(str(key) for key in control_parts)}."
        )
    joint_ids = tuple(get_joint_ids(name=control_part))
    if not joint_ids:
        raise ValueError(f"Robot control part {control_part!r} contains no joints.")
    if not all(
        isinstance(joint_id, int) and not isinstance(joint_id, bool) and joint_id >= 0
        for joint_id in joint_ids
    ):
        raise ValueError(
            f"Robot control part {control_part!r} returned invalid joint IDs."
        )
    if len(set(joint_ids)) != len(joint_ids):
        raise ValueError(
            f"Robot control part {control_part!r} contains duplicate joint IDs."
        )
    return len(joint_ids)


@dataclass(frozen=True, slots=True)
class ControlPartEndpointBinding:
    """Profile endpoint backed by one explicit robot control part."""

    endpoint_id: str
    control_part: str
    capabilities: frozenset[str]
    command_preset: str | None = None

    def __post_init__(self) -> None:
        _identifier(self.endpoint_id, field_name="endpoint_id")
        _identifier(self.control_part, field_name="control_part")
        if isinstance(self.capabilities, (str, bytes)):
            raise TypeError("capabilities must be an iterable of identifiers.")
        capabilities = frozenset(self.capabilities)
        for capability in capabilities:
            _identifier(capability, field_name="capabilities")
        object.__setattr__(self, "capabilities", capabilities)
        _optional_identifier(self.command_preset, field_name="command_preset")

    def build(self, robot: Robot) -> ResourceEndpoint:
        """Build a joint-backed endpoint after native control-part validation."""
        _require_control_part_dof(robot, self.control_part)
        return self.declare()

    def declare(self) -> ResourceEndpoint:
        """Return the endpoint contract without reading a robot."""
        return ControlPartEndpoint(
            control_part=self.control_part,
            command_profile=self.command_preset,
            capabilities=self.capabilities,
        )


@dataclass(frozen=True, slots=True)
class ControlPartResourceBinding:
    """Joint-backed robot resource containing control-part endpoints."""

    resource_id: str
    endpoints: tuple[ControlPartEndpointBinding, ...] = ()
    members: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _identifier(self.resource_id, field_name="resource_id")
        endpoints = tuple(self.endpoints)
        if not all(
            type(endpoint) is ControlPartEndpointBinding for endpoint in endpoints
        ):
            raise TypeError(
                "endpoints must contain exact ControlPartEndpointBinding values."
            )
        endpoint_ids = [endpoint.endpoint_id for endpoint in endpoints]
        if len(set(endpoint_ids)) != len(endpoint_ids):
            raise ValueError("endpoint_id values must be unique within a resource.")
        object.__setattr__(self, "endpoints", endpoints)
        object.__setattr__(
            self,
            "members",
            _identifier_tuple(self.members, field_name="members"),
        )

    def build(self, robot: Robot) -> RobotResource:
        """Build a resource containing strictly validated control-part endpoints."""
        endpoints: dict[str, ResourceEndpoint] = {}
        for binding in self.endpoints:
            endpoint = binding.build(robot)
            if type(endpoint) is not ControlPartEndpoint:
                raise TypeError(
                    "ControlPartEndpointBinding.build() must return exactly "
                    "ControlPartEndpoint."
                )
            endpoints[binding.endpoint_id] = endpoint
        return RobotResource(
            resource_id=self.resource_id,
            endpoints=endpoints,
            members=self.members,
        )

    def declare(self) -> RobotResource:
        """Return the resource graph without reading native control parts."""
        return RobotResource(
            resource_id=self.resource_id,
            endpoints={
                binding.endpoint_id: binding.declare() for binding in self.endpoints
            },
            members=self.members,
        )


def _owned_nested_identifier_mapping(
    values: Mapping[str, Mapping[str, str]],
    *,
    field_name: str,
) -> Mapping[str, Mapping[str, str]]:
    """Own a strict two-level identifier mapping."""
    if not isinstance(values, Mapping):
        raise TypeError(f"{field_name} must be a mapping.")
    outer: dict[str, Mapping[str, str]] = {}
    for key, nested in values.items():
        _identifier(key, field_name=f"{field_name} keys")
        if not isinstance(nested, Mapping):
            raise TypeError(f"{field_name}[{key!r}] must be a mapping.")
        normalized: dict[str, str] = {}
        for nested_key, nested_value in nested.items():
            _identifier(nested_key, field_name=f"{field_name} slot IDs")
            _identifier(nested_value, field_name=f"{field_name} resource IDs")
            normalized[nested_key] = nested_value
        outer[key] = MappingProxyType(normalized)
    return MappingProxyType(outer)


def _owned_identifier_mapping(
    values: Mapping[str, str],
    *,
    field_name: str,
) -> Mapping[str, str]:
    """Own one strict identifier mapping."""
    if not isinstance(values, Mapping):
        raise TypeError(f"{field_name} must be a mapping.")
    normalized: dict[str, str] = {}
    for key, value in values.items():
        _identifier(key, field_name=f"{field_name} keys")
        _identifier(value, field_name=f"{field_name} values")
        normalized[key] = value
    return MappingProxyType(normalized)


@dataclass(frozen=True, slots=True)
class SimulationRobotSkillProfileBinding:
    """Build a profile from typed resources with strict native validation."""

    profile_id: str
    resources: tuple[ControlPartResourceBinding | RobotResource, ...]
    command_presets: tuple[ControlPartCommandPreset, ...] = ()
    defaults: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    presets: tuple[SkillPolicyPreset, ...] = ()
    default_preset: str | None = None
    skill_presets: Mapping[str, str] = field(default_factory=dict)
    grounding_providers: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _identifier(self.profile_id, field_name="profile_id")
        resources = tuple(self.resources)
        if not all(
            type(resource) is RobotResource
            or type(resource) is ControlPartResourceBinding
            for resource in resources
        ):
            raise TypeError(
                "resources must contain exact RobotResource or "
                "ControlPartResourceBinding values."
            )
        for resource in resources:
            _identifier(resource.resource_id, field_name="resource_id")
            _identifier_tuple(resource.members, field_name="resource members")
        resource_ids = [resource.resource_id for resource in resources]
        if len(set(resource_ids)) != len(resource_ids):
            raise ValueError("resource_id values must be unique.")
        object.__setattr__(self, "resources", resources)
        command_presets = tuple(self.command_presets)
        if not all(
            type(preset) is ControlPartCommandPreset for preset in command_presets
        ):
            raise TypeError(
                "command_presets must contain exact ControlPartCommandPreset values."
            )
        command_preset_ids = [preset.preset_id for preset in command_presets]
        if len(set(command_preset_ids)) != len(command_preset_ids):
            raise ValueError("command preset IDs must be unique.")
        object.__setattr__(self, "command_presets", command_presets)
        object.__setattr__(
            self,
            "defaults",
            _owned_nested_identifier_mapping(self.defaults, field_name="defaults"),
        )
        presets = tuple(self.presets)
        if not all(type(preset) is SkillPolicyPreset for preset in presets):
            raise TypeError("presets must contain exact SkillPolicyPreset values.")
        preset_ids = [preset.preset_id for preset in presets]
        if len(set(preset_ids)) != len(preset_ids):
            raise ValueError("policy preset IDs must be unique.")
        object.__setattr__(self, "presets", presets)
        _optional_identifier(self.default_preset, field_name="default_preset")
        object.__setattr__(
            self,
            "skill_presets",
            _owned_identifier_mapping(
                self.skill_presets,
                field_name="skill_presets",
            ),
        )
        object.__setattr__(
            self,
            "grounding_providers",
            _owned_identifier_mapping(
                self.grounding_providers,
                field_name="grounding_providers",
            ),
        )

    def build(self, robot: Robot) -> RobotSkillProfile:
        """Build the existing profile after validating every typed resource.

        Args:
            robot: Live robot selected by the simulation factory.

        Returns:
            Reusable, engine-independent robot skill profile.
        """
        control_dofs: dict[str, int] = {}

        def require_control_part(control_part: str) -> int:
            if control_part not in control_dofs:
                control_dofs[control_part] = _require_control_part_dof(
                    robot,
                    control_part,
                )
            return control_dofs[control_part]

        command_presets = {preset.preset_id: preset for preset in self.command_presets}
        command_profiles: dict[str, ControlPartCommandProfile] = {}
        for preset in self.command_presets:
            command_profiles[preset.preset_id] = preset.build(
                control_dof=require_control_part(preset.control_part)
            )

        resources: dict[str, RobotResource] = {}
        for resource_binding in self.resources:
            resource = (
                resource_binding.snapshot()
                if type(resource_binding) is RobotResource
                else resource_binding.build(robot)
            )
            if type(resource) is not RobotResource:
                raise TypeError(
                    f"Resource binding {resource_binding.resource_id!r} must build "
                    "exactly RobotResource."
                )
            if resource.resource_id != resource_binding.resource_id:
                raise ValueError(
                    f"Resource binding {resource_binding.resource_id!r} built "
                    f"resource ID {resource.resource_id!r}."
                )
            if resource.members != tuple(resource_binding.members):
                raise ValueError(
                    f"Resource binding {resource_binding.resource_id!r} changed its "
                    "declared resource members while building."
                )
            for endpoint_id, endpoint in resource.endpoints.items():
                if not isinstance(endpoint, ControlPartEndpoint):
                    continue
                require_control_part(endpoint.control_part)
                profile_id = (
                    endpoint.control_part
                    if endpoint.command_profile is None
                    else endpoint.command_profile
                )
                command_preset = command_presets.get(profile_id)
                if endpoint.command_profile is not None and command_preset is None:
                    raise KeyError(
                        f"Endpoint {resource.resource_id!r}.{endpoint_id!r} "
                        "references unknown command "
                        f"preset {profile_id!r}."
                    )
                if (
                    command_preset is not None
                    and command_preset.control_part != endpoint.control_part
                ):
                    raise ValueError(
                        f"Endpoint {resource.resource_id!r}.{endpoint_id!r} uses "
                        "control part "
                        f"{endpoint.control_part!r}, but command preset "
                        f"{profile_id!r} targets "
                        f"{command_preset.control_part!r}."
                    )
            resources[resource.resource_id] = resource

        return RobotSkillProfile(
            profile_id=self.profile_id,
            resources=resources,
            command_profiles=command_profiles,
            defaults={
                skill_id: ResourceBinding(resources=bindings)
                for skill_id, bindings in self.defaults.items()
            },
            presets={preset.preset_id: preset for preset in self.presets},
            default_preset=self.default_preset,
            skill_presets=self.skill_presets,
            grounding_providers=self.grounding_providers,
        )

    def declare(self) -> RobotSkillProfile:
        """Project the complete provider-free robot skill profile."""
        resources: dict[str, RobotResource] = {}
        for binding in self.resources:
            resource = (
                binding.snapshot()
                if type(binding) is RobotResource
                else binding.declare()
            )
            if type(resource) is not RobotResource:
                raise TypeError(
                    f"Resource binding {binding.resource_id!r} must declare "
                    "exactly RobotResource."
                )
            if resource.resource_id != binding.resource_id:
                raise ValueError(
                    f"Resource binding {binding.resource_id!r} declared "
                    f"resource ID {resource.resource_id!r}."
                )
            if resource.members != tuple(binding.members):
                raise ValueError(
                    f"Resource binding {binding.resource_id!r} changed its "
                    "declared resource members."
                )
            resources[resource.resource_id] = resource

        command_presets = {preset.preset_id: preset for preset in self.command_presets}
        for resource in resources.values():
            for endpoint_id, endpoint in resource.endpoints.items():
                if not isinstance(endpoint, ControlPartEndpoint):
                    continue
                preset_id = endpoint.command_profile
                if preset_id is None:
                    continue
                preset = command_presets.get(preset_id)
                if preset is None:
                    raise KeyError(
                        f"Endpoint {resource.resource_id!r}.{endpoint_id!r} "
                        f"references unknown command preset {preset_id!r}."
                    )
                if preset.control_part != endpoint.control_part:
                    raise ValueError(
                        f"Endpoint {resource.resource_id!r}.{endpoint_id!r} uses "
                        f"control part {endpoint.control_part!r}, but command "
                        f"preset {preset_id!r} targets {preset.control_part!r}."
                    )

        return RobotSkillProfile(
            profile_id=self.profile_id,
            resources=resources,
            command_profiles={
                preset.preset_id: preset.declare() for preset in self.command_presets
            },
            defaults={
                skill_id: ResourceBinding(resources=bindings)
                for skill_id, bindings in self.defaults.items()
            },
            presets={preset.preset_id: preset for preset in self.presets},
            default_preset=self.default_preset,
            skill_presets=self.skill_presets,
            grounding_providers=self.grounding_providers,
        )


__all__: list[str] = []
