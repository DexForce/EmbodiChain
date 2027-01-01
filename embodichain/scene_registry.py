# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Lightweight scene catalog, anchor/entity metadata, and compatibility checks.

Each ``embodichain.scenes`` entry point provides a mapping from scene IDs to
pure-metadata specifications. Catalogs must defer imports of runtime models,
PyTorch, Open3D, DexSim, ``embodichain.data``, and ``embodichain.lab`` so CLI,
MCP, and website discovery remain fast and runtime-free.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from threading import RLock
from types import MappingProxyType
from typing import Any

__all__ = [
    "SceneAnchorSpec",
    "SceneArtifactSpec",
    "SceneCompatibilityResult",
    "SceneControlHintSpec",
    "SceneEntityDecl",
    "SceneEvidenceSpec",
    "SceneExpansionPresetSpec",
    "SceneJointDecl",
    "SceneParamSpec",
    "ScenePresentationPackSpec",
    "SceneRegionSpec",
    "SceneRuntimeSpec",
    "SceneSpec",
    "VALID_CONTROL_MODES",
    "VALID_ENTITY_KINDS",
    "VALID_EVIDENCE_STATUSES",
    "VALID_PARAM_TYPES",
    "VALID_SCENE_KINDS",
    "check_scene_compatibility",
    "clear_scene_registry_cache",
    "get_scene_spec",
    "list_scene_ids",
    "list_scene_specs",
    "load_scene_manifest",
    "register_scene_spec",
    "unregister_scene_spec",
    "validate_scene_params",
]

_SCENE_ENTRY_POINT_GROUP = "embodichain.scenes"
VALID_SCENE_KINDS: tuple[str, ...] = (
    "usd",
    "fragment",
    "procedural",
    "generated",
    "hybrid",
)
_VALID_SCENE_KINDS = frozenset(VALID_SCENE_KINDS)
VALID_ENTITY_KINDS: tuple[str, ...] = (
    "rigid",
    "articulation",
    "visual",
    "static_collider",
    "terrain",
)
_VALID_ENTITY_KINDS = frozenset(VALID_ENTITY_KINDS)
VALID_EVIDENCE_STATUSES: tuple[str, ...] = (
    "verified",
    "unverified",
    "unsupported",
)
_VALID_EVIDENCE_STATUSES = frozenset(VALID_EVIDENCE_STATUSES)
VALID_PARAM_TYPES: tuple[str, ...] = ("int", "float", "bool", "str", "enum")
_VALID_PARAM_TYPES = frozenset(VALID_PARAM_TYPES)
VALID_CONTROL_MODES: tuple[str, ...] = ("revolute", "prismatic", "press", "twist")
_VALID_CONTROL_MODES = frozenset(VALID_CONTROL_MODES)
_VALID_BODY_TYPES = frozenset({"static", "dynamic", "kinematic"})
_VALID_JOINT_TYPES = frozenset({"revolute", "prismatic", "continuous", "fixed"})
_VALID_PHYSICS_BACKENDS = frozenset({"default", "newton"})
_VALID_SOURCES = frozenset({"official", "community", "local", "custom"})
_VALID_STATUSES = frozenset({"verified", "example", "experimental"})
_VALID_MODES = frozenset({"viewer", "viser", "web", "headless"})


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _euler_xyz_deg_to_quat_xyzw(
    euler_deg: Sequence[float],
) -> tuple[float, float, float, float]:
    """Convert intrinsic/extrinsic XYZ Euler degrees to a unit XYZW quaternion."""
    rx, ry, rz = (math.radians(float(angle)) * 0.5 for angle in euler_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # Match scipy Rotation.from_euler("XYZ", angles, degrees=True): R = Rx @ Ry @ Rz.
    qw = cx * cy * cz - sx * sy * sz
    qx = sx * cy * cz + cx * sy * sz
    qy = cx * sy * cz - sx * cy * sz
    qz = cx * cy * sz + sx * sy * cz
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 0.0:
        return (0.0, 0.0, 0.0, 1.0)
    return (qx / norm, qy / norm, qz / norm, qw / norm)


@dataclass(frozen=True, slots=True)
class SceneAnchorSpec:
    """Declare one named 3D anchor transform in the scene's Z-up metre frame."""

    name: str
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    role: str = "generic"
    description: str = ""

    def to_matrix(self) -> tuple[tuple[float, float, float, float], ...]:
        """Return the 4x4 rigid transform matrix as nested immutable tuples."""
        x, y, z, w = self.quat_xyzw
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        px, py, pz = self.pos
        return (
            (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), px),
            (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), py),
            (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), pz),
            (0.0, 0.0, 0.0, 1.0),
        )

    def to_euler_xyz_deg(self) -> tuple[float, float, float]:
        """Return intrinsic XYZ Euler angles in degrees matching ``R = Rx @ Ry @ Rz``."""
        mat = self.to_matrix()
        r02 = max(-1.0, min(1.0, mat[0][2]))
        ry = math.asin(r02)
        if abs(math.cos(ry)) > 1e-6:
            rx = math.atan2(-mat[1][2], mat[2][2])
            rz = math.atan2(-mat[0][1], mat[0][0])
        else:
            rx = math.atan2(mat[2][1], mat[1][1])
            rz = 0.0
        return (math.degrees(rx), math.degrees(ry), math.degrees(rz))

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "name": self.name,
            "pos": list(self.pos),
            "quat_xyzw": list(self.quat_xyzw),
            "role": self.role,
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class SceneRegionSpec:
    """Declare one named 2D/3D axis-aligned region in the scene's Z-up metre frame."""

    name: str
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    role: str = "workspace"
    support_uid: str | None = None
    description: str = ""

    def size(self) -> tuple[float, float, float]:
        """Return ``(dx, dy, dz)`` extents in metres."""
        return (
            self.bounds_max[0] - self.bounds_min[0],
            self.bounds_max[1] - self.bounds_min[1],
            self.bounds_max[2] - self.bounds_min[2],
        )

    def center(self) -> tuple[float, float, float]:
        """Return region center ``(cx, cy, cz)`` in metres."""
        return (
            0.5 * (self.bounds_min[0] + self.bounds_max[0]),
            0.5 * (self.bounds_min[1] + self.bounds_max[1]),
            0.5 * (self.bounds_min[2] + self.bounds_max[2]),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "name": self.name,
            "bounds_min": list(self.bounds_min),
            "bounds_max": list(self.bounds_max),
            "role": self.role,
            "support_uid": self.support_uid,
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class SceneParamSpec:
    """Declare one typed procedural or configurable parameter for a scene."""

    name: str
    value_type: str
    default: Any
    min_value: float | None = None
    max_value: float | None = None
    choices: tuple[Any, ...] = ()
    description: str = ""

    def validate(self, value: Any) -> Any:
        """Validate and normalize one parameter value against this schema."""
        if self.value_type == "bool":
            if not isinstance(value, bool):
                raise ValueError(
                    f"Parameter {self.name!r} expects a bool, got {value!r}."
                )
            return value
        if self.value_type == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    f"Parameter {self.name!r} expects an int, got {value!r}."
                )
            if self.min_value is not None and value < self.min_value:
                raise ValueError(
                    f"Parameter {self.name!r}={value} is below minimum {self.min_value}."
                )
            if self.max_value is not None and value > self.max_value:
                raise ValueError(
                    f"Parameter {self.name!r}={value} exceeds maximum {self.max_value}."
                )
            if self.choices and value not in self.choices:
                raise ValueError(
                    f"Parameter {self.name!r}={value} must be one of {list(self.choices)}."
                )
            return int(value)
        if self.value_type == "float":
            if not _is_finite_real(value):
                raise ValueError(
                    f"Parameter {self.name!r} expects a finite float, got {value!r}."
                )
            fval = float(value)
            if self.min_value is not None and fval < self.min_value:
                raise ValueError(
                    f"Parameter {self.name!r}={fval} is below minimum {self.min_value}."
                )
            if self.max_value is not None and fval > self.max_value:
                raise ValueError(
                    f"Parameter {self.name!r}={fval} exceeds maximum {self.max_value}."
                )
            return fval
        if self.value_type == "str":
            if not isinstance(value, str):
                raise ValueError(
                    f"Parameter {self.name!r} expects a str, got {value!r}."
                )
            if self.choices and value not in self.choices:
                raise ValueError(
                    f"Parameter {self.name!r}={value!r} must be one of {list(self.choices)}."
                )
            return value
        if self.value_type == "enum":
            if value not in self.choices:
                raise ValueError(
                    f"Parameter {self.name!r}={value!r} must be one of {list(self.choices)}."
                )
            return value
        raise ValueError(f"Unsupported parameter value_type {self.value_type!r}.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "name": self.name,
            "value_type": self.value_type,
            "default": self.default,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "choices": list(self.choices),
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class SceneControlHintSpec:
    """Declare explicit manipulation control metadata for an articulated joint."""

    joint_name: str
    control_mode: str
    closed_qpos: float | None = None
    open_qpos: float | None = None
    handle_link: str | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "joint_name": self.joint_name,
            "control_mode": self.control_mode,
            "closed_qpos": self.closed_qpos,
            "open_qpos": self.open_qpos,
            "handle_link": self.handle_link,
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class SceneExpansionPresetSpec:
    """Declare one scene-owned expansion preset consumable by ExpansionEngine."""

    preset_id: str
    description: str = ""
    support_uid: str | None = None
    parent_by_uid: Mapping[str, str] = field(default_factory=dict)
    movable_entity_ids: tuple[str, ...] = ()
    fixed_entity_ids: tuple[str, ...] = ()
    physics_ranges: Mapping[str, Mapping[str, tuple[float, float]]] = field(
        default_factory=dict
    )
    joint_init_ranges: Mapping[str, Mapping[str, tuple[float, float]]] = field(
        default_factory=dict
    )
    asset_swap_slots: Mapping[str, str] = field(default_factory=dict)
    visual_variations: tuple[str, ...] = ()
    custom_source: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "preset_id": self.preset_id,
            "description": self.description,
            "support_uid": self.support_uid,
            "parent_by_uid": dict(self.parent_by_uid),
            "movable_entity_ids": list(self.movable_entity_ids),
            "fixed_entity_ids": list(self.fixed_entity_ids),
            "physics_ranges": {
                uid: {prop: list(bounds) for prop, bounds in props.items()}
                for uid, props in self.physics_ranges.items()
            },
            "joint_init_ranges": {
                uid: {jname: list(bounds) for jname, bounds in joints.items()}
                for uid, joints in self.joint_init_ranges.items()
            },
            "asset_swap_slots": dict(self.asset_swap_slots),
            "visual_variations": list(self.visual_variations),
            "custom_source": self.custom_source,
        }


@dataclass(frozen=True, slots=True)
class ScenePresentationPackSpec:
    """Declare one switchable visual presentation pack (shell + lighting)."""

    pack_id: str
    title: str
    description: str = ""
    room_shell_asset: str | None = None
    lighting_preset: str = "studio"
    default: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "pack_id": self.pack_id,
            "title": self.title,
            "description": self.description,
            "room_shell_asset": self.room_shell_asset,
            "lighting_preset": self.lighting_preset,
            "default": self.default,
        }


@dataclass(frozen=True, slots=True)
class SceneJointDecl:
    """Declare one articulated joint exposed by a scene entity."""

    name: str
    joint_type: str
    limits: tuple[float, float] | None = None
    role: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "name": self.name,
            "joint_type": self.joint_type,
            "limits": list(self.limits) if self.limits is not None else None,
            "role": self.role,
        }


@dataclass(frozen=True, slots=True)
class SceneEntityDecl:
    """Declare one stable scene entity with its collider, mass, and joints."""

    uid: str
    kind: str
    body_type: str | None = None
    has_collider: bool = True
    mass_kg: float | None = None
    joints: tuple[SceneJointDecl, ...] = ()
    control_hints: tuple[SceneControlHintSpec, ...] = ()
    role: str | None = None
    source_asset: str | None = None
    when_params: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        out: dict[str, Any] = {
            "uid": self.uid,
            "kind": self.kind,
            "body_type": self.body_type,
            "has_collider": self.has_collider,
            "mass_kg": self.mass_kg,
            "joints": [joint.to_dict() for joint in self.joints],
            "control_hints": [hint.to_dict() for hint in self.control_hints],
            "role": self.role,
            "source_asset": self.source_asset,
        }
        if self.when_params:
            out["when_params"] = dict(self.when_params)
        return out


@dataclass(frozen=True, slots=True)
class SceneEvidenceSpec:
    """Track five independent verification dimensions without cross-implication."""

    rendering: str = "unverified"
    physical_stepping: str = "unverified"
    robot_interaction: str = "unverified"
    task_execution: str = "unverified"
    rl_readiness: str = "unverified"
    notes: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "rendering": self.rendering,
            "physical_stepping": self.physical_stepping,
            "robot_interaction": self.robot_interaction,
            "task_execution": self.task_execution,
            "rl_readiness": self.rl_readiness,
            "notes": dict(self.notes),
        }


@dataclass(frozen=True, slots=True)
class SceneArtifactSpec:
    """Declare downloadable data assets, revisions, digests, source, and license."""

    requires_prepare: bool = False
    data_assets: tuple[str, ...] = ()
    entry_path: str | None = None
    revision: str | None = None
    sha256: Mapping[str, str] = field(default_factory=dict)
    source: str | None = None
    license: str | None = None
    attribution: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "requires_prepare": self.requires_prepare,
            "data_assets": list(self.data_assets),
            "entry_path": self.entry_path,
            "revision": self.revision,
            "sha256": dict(self.sha256),
            "source": self.source,
            "license": self.license,
            "attribution": self.attribution,
        }


@dataclass(frozen=True, slots=True)
class SceneRuntimeSpec:
    """Declare coordinate convention, physics backend support, and viewer modes."""

    physics_backends: tuple[str, ...] = ("default", "newton")
    default_physics_backend: str = "newton"
    coordinate_frame: str = "Z-up"
    units: str = "m"
    enable_ground_plane: bool = False
    visual_only: bool = False
    deterministic_reset: bool = True
    supports_viewer: bool = True
    supports_viser: bool = True
    supports_web: bool = True
    supports_headless: bool = True
    default_physics_dt: float = 0.01
    default_seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "physics_backends": list(self.physics_backends),
            "default_physics_backend": self.default_physics_backend,
            "coordinate_frame": self.coordinate_frame,
            "units": self.units,
            "enable_ground_plane": self.enable_ground_plane,
            "visual_only": self.visual_only,
            "deterministic_reset": self.deterministic_reset,
            "supports_viewer": self.supports_viewer,
            "supports_viser": self.supports_viser,
            "supports_web": self.supports_web,
            "supports_headless": self.supports_headless,
            "default_physics_dt": self.default_physics_dt,
            "default_seed": self.default_seed,
        }


@dataclass(frozen=True, slots=True)
class SceneSpec:
    """Complete pure-metadata descriptor for one reusable EmbodiChain scene."""

    scene_id: str
    title: str
    description: str
    kind: str
    provider_path: str
    runtime: SceneRuntimeSpec = field(default_factory=SceneRuntimeSpec)
    anchors: tuple[SceneAnchorSpec, ...] = ()
    regions: tuple[SceneRegionSpec, ...] = ()
    entities: tuple[SceneEntityDecl, ...] = ()
    params: tuple[SceneParamSpec, ...] = ()
    expansion_presets: tuple[SceneExpansionPresetSpec, ...] = ()
    presentation_packs: tuple[ScenePresentationPackSpec, ...] = ()
    artifacts: SceneArtifactSpec = field(default_factory=SceneArtifactSpec)
    evidence: SceneEvidenceSpec = field(default_factory=SceneEvidenceSpec)
    tags: tuple[str, ...] = ()
    source: str = "official"
    status: str = "verified"
    supports_editable_gensim: bool = False
    supports_multi_env: bool = True
    provider_config: Mapping[str, Any] = field(default_factory=dict)

    def anchor_map(self) -> dict[str, SceneAnchorSpec]:
        """Return anchors indexed by their unique name."""
        return {anchor.name: anchor for anchor in self.anchors}

    def region_map(self) -> dict[str, SceneRegionSpec]:
        """Return named regions indexed by their unique name."""
        return {region.name: region for region in self.regions}

    def entity_map(self) -> dict[str, SceneEntityDecl]:
        """Return declared entities indexed by their unique UID."""
        return {entity.uid: entity for entity in self.entities}

    def active_entities(
        self, params: Mapping[str, Any] | None = None
    ) -> tuple[SceneEntityDecl, ...]:
        """Return entities active under the resolved scene parameter values."""
        resolved = {param.name: param.default for param in self.params}
        if params:
            for key, value in params.items():
                resolved[key] = value
        active: list[SceneEntityDecl] = []
        for entity in self.entities:
            if entity.when_params and any(
                resolved.get(k) != v for k, v in entity.when_params.items()
            ):
                continue
            active.append(entity)
        return tuple(active)

    def param_map(self) -> dict[str, SceneParamSpec]:
        """Return declared scene parameters indexed by name."""
        return {param.name: param for param in self.params}

    def expansion_preset_map(self) -> dict[str, SceneExpansionPresetSpec]:
        """Return declared expansion presets indexed by preset_id."""
        return {preset.preset_id: preset for preset in self.expansion_presets}

    def presentation_pack_map(self) -> dict[str, ScenePresentationPackSpec]:
        """Return declared presentation packs indexed by pack_id."""
        return {pack.pack_id: pack for pack in self.presentation_packs}

    def default_presentation_pack(self) -> str | None:
        """Return the default presentation pack ID when packs are declared."""
        for pack in self.presentation_packs:
            if pack.default:
                return pack.pack_id
        if self.presentation_packs:
            return self.presentation_packs[0].pack_id
        return None

    def resolve_params(
        self, overrides: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Validate and resolve scene parameters against declared defaults."""
        return validate_scene_params(self, overrides)

    def fingerprint(
        self,
        *,
        params: Mapping[str, Any] | None = None,
        seed: int | None = None,
        presentation_pack: str | None = None,
        physics_backend: str | None = None,
    ) -> str:
        """Return a deterministic SHA-256 content fingerprint for provenance tracking."""
        resolved_params = (
            self.resolve_params(params) if self.params else dict(params or {})
        )
        payload = {
            "scene_id": self.scene_id,
            "kind": self.kind,
            "provider_path": self.provider_path,
            "physics_backend": physics_backend or self.runtime.default_physics_backend,
            "seed": self.runtime.default_seed if seed is None else seed,
            "params": resolved_params,
            "presentation_pack": presentation_pack,
            "revision": self.artifacts.revision,
            "sha256": dict(sorted(self.artifacts.sha256.items())),
            "data_assets": list(self.artifacts.data_assets),
            "entry_path": self.artifacts.entry_path,
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return f"scene-fp:{hashlib.sha256(encoded).hexdigest()}"

    def has_articulations(self) -> bool:
        """Return whether the scene declares at least one articulated entity."""
        return any(
            entity.kind == "articulation" or bool(entity.joints)
            for entity in self.entities
        )

    def is_interactive(self) -> bool:
        """Return whether the scene has physical dynamic or articulated elements."""
        if self.runtime.visual_only:
            return False
        return any(
            entity.kind == "articulation"
            or bool(entity.joints)
            or (entity.kind == "rigid" and entity.body_type == "dynamic")
            for entity in self.entities
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "scene_id": self.scene_id,
            "title": self.title,
            "description": self.description,
            "kind": self.kind,
            "provider_path": self.provider_path,
            "runtime": self.runtime.to_dict(),
            "anchors": [anchor.to_dict() for anchor in self.anchors],
            "regions": [region.to_dict() for region in self.regions],
            "entities": [entity.to_dict() for entity in self.entities],
            "params": [param.to_dict() for param in self.params],
            "expansion_presets": [p.to_dict() for p in self.expansion_presets],
            "presentation_packs": [p.to_dict() for p in self.presentation_packs],
            "artifacts": self.artifacts.to_dict(),
            "evidence": self.evidence.to_dict(),
            "tags": list(self.tags),
            "source": self.source,
            "status": self.status,
            "interactive": self.is_interactive(),
            "supports_editable_gensim": self.supports_editable_gensim,
            "supports_multi_env": self.supports_multi_env,
            "fingerprint": self.fingerprint(),
            "provider_config": deepcopy(dict(self.provider_config)),
        }


@dataclass(frozen=True, slots=True)
class SceneCompatibilityResult:
    """Structured diagnostic returned by :func:`check_scene_compatibility`."""

    compatible: bool
    scene_id: str
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "compatible": self.compatible,
            "scene_id": self.scene_id,
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
        }


def _require_nonempty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{label} must be a non-empty string.")
    return value.strip()


def _require_identifier(value: Any, label: str) -> str:
    text = _require_nonempty_str(value, label)
    if "/" in text:
        raise ValueError(f"{label} cannot contain '/': {text!r}.")
    return text


def _require_str_tuple(
    value: Any, label: str, *, allow_empty: bool = True
) -> tuple[str, ...]:
    if value is None:
        items: tuple[str, ...] = ()
    elif isinstance(value, (list, tuple)):
        items = tuple(_require_nonempty_str(item, f"{label} entry") for item in value)
    else:
        raise TypeError(f"{label} must be a sequence of strings.")
    if not allow_empty and not items:
        raise ValueError(f"{label} must not be empty.")
    return items


def _parse_anchor(raw: Any, scene_id: str) -> SceneAnchorSpec:
    if isinstance(raw, SceneAnchorSpec):
        anchor = raw
    elif isinstance(raw, Mapping):
        name = _require_identifier(raw.get("name"), f"Scene {scene_id!r} anchor.name")
        raw_pos = raw.get("pos", (0.0, 0.0, 0.0))
        if not isinstance(raw_pos, (list, tuple)) or len(raw_pos) != 3:
            raise ValueError(
                f"Scene {scene_id!r} anchor {name!r} pos must have 3 finite numbers."
            )
        if not all(_is_finite_real(v) for v in raw_pos):
            raise ValueError(
                f"Scene {scene_id!r} anchor {name!r} pos must contain finite numbers."
            )
        pos = (float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2]))
        if "quat_xyzw" in raw and "rot_euler_xyz_deg" in raw:
            raise ValueError(
                f"Scene {scene_id!r} anchor {name!r} cannot declare both "
                "quat_xyzw and rot_euler_xyz_deg."
            )
        if "rot_euler_xyz_deg" in raw and raw["rot_euler_xyz_deg"] is not None:
            raw_euler = raw["rot_euler_xyz_deg"]
            if (
                not isinstance(raw_euler, (list, tuple))
                or len(raw_euler) != 3
                or not all(_is_finite_real(v) for v in raw_euler)
            ):
                raise ValueError(
                    f"Scene {scene_id!r} anchor {name!r} rot_euler_xyz_deg must have 3 finite numbers."
                )
            quat_xyzw = _euler_xyz_deg_to_quat_xyzw(raw_euler)
        else:
            raw_quat = raw.get("quat_xyzw", (0.0, 0.0, 0.0, 1.0))
            if (
                not isinstance(raw_quat, (list, tuple))
                or len(raw_quat) != 4
                or not all(_is_finite_real(v) for v in raw_quat)
            ):
                raise ValueError(
                    f"Scene {scene_id!r} anchor {name!r} quat_xyzw must have 4 finite numbers."
                )
            quat_xyzw = tuple(float(v) for v in raw_quat)  # type: ignore[assignment]
        anchor = SceneAnchorSpec(
            name=name,
            pos=pos,
            quat_xyzw=quat_xyzw,
            role=_require_nonempty_str(
                raw.get("role", "generic"), f"Scene {scene_id!r} anchor.role"
            ),
            description=str(raw.get("description", "")),
        )
    else:
        raise TypeError(
            f"Scene {scene_id!r} anchor must be a mapping or SceneAnchorSpec."
        )

    norm_sq = sum(v * v for v in anchor.quat_xyzw)
    if not math.isclose(norm_sq, 1.0, abs_tol=1e-4):
        raise ValueError(
            f"Scene {scene_id!r} anchor {anchor.name!r} quaternion must be unit-length."
        )
    return anchor


def _parse_region(raw: Any, scene_id: str) -> SceneRegionSpec:
    if isinstance(raw, SceneRegionSpec):
        region = raw
    elif isinstance(raw, Mapping):
        name = _require_identifier(raw.get("name"), f"Scene {scene_id!r} region.name")
        raw_min = raw.get("bounds_min")
        raw_max = raw.get("bounds_max")
        if (
            not isinstance(raw_min, (list, tuple))
            or len(raw_min) != 3
            or not all(_is_finite_real(v) for v in raw_min)
            or not isinstance(raw_max, (list, tuple))
            or len(raw_max) != 3
            or not all(_is_finite_real(v) for v in raw_max)
        ):
            raise ValueError(
                f"Scene {scene_id!r} region {name!r} bounds_min/bounds_max must be 3 finite numbers."
            )
        bmin = (float(raw_min[0]), float(raw_min[1]), float(raw_min[2]))
        bmax = (float(raw_max[0]), float(raw_max[1]), float(raw_max[2]))
        support_uid = raw.get("support_uid")
        if support_uid is not None:
            support_uid = _require_identifier(
                support_uid, f"Scene {scene_id!r} region {name!r} support_uid"
            )
        region = SceneRegionSpec(
            name=name,
            bounds_min=bmin,
            bounds_max=bmax,
            role=_require_nonempty_str(
                raw.get("role", "workspace"), f"Scene {scene_id!r} region.role"
            ),
            support_uid=support_uid,
            description=str(raw.get("description", "")),
        )
    else:
        raise TypeError(
            f"Scene {scene_id!r} region must be a mapping or SceneRegionSpec."
        )
    if any(
        lo > hi for lo, hi in zip(region.bounds_min, region.bounds_max, strict=True)
    ):
        raise ValueError(
            f"Scene {scene_id!r} region {region.name!r} bounds_min exceeds bounds_max."
        )
    return region


def _parse_param(raw: Any, scene_id: str) -> SceneParamSpec:
    if isinstance(raw, SceneParamSpec):
        param = raw
    elif isinstance(raw, Mapping):
        name = _require_identifier(raw.get("name"), f"Scene {scene_id!r} param.name")
        value_type = _require_nonempty_str(
            raw.get("value_type"), f"Scene {scene_id!r} param {name!r} value_type"
        )
        if "default" not in raw:
            raise ValueError(
                f"Scene {scene_id!r} param {name!r} must declare a default value."
            )
        min_val = raw.get("min_value")
        max_val = raw.get("max_value")
        if min_val is not None and not _is_finite_real(min_val):
            raise ValueError(
                f"Scene {scene_id!r} param {name!r} min_value must be finite."
            )
        if max_val is not None and not _is_finite_real(max_val):
            raise ValueError(
                f"Scene {scene_id!r} param {name!r} max_value must be finite."
            )
        choices_raw = raw.get("choices") or ()
        if not isinstance(choices_raw, (list, tuple)):
            raise TypeError(
                f"Scene {scene_id!r} param {name!r} choices must be a sequence."
            )
        param = SceneParamSpec(
            name=name,
            value_type=value_type,
            default=raw["default"],
            min_value=None if min_val is None else float(min_val),
            max_value=None if max_val is None else float(max_val),
            choices=tuple(choices_raw),
            description=str(raw.get("description", "")),
        )
    else:
        raise TypeError(
            f"Scene {scene_id!r} param must be a mapping or SceneParamSpec."
        )
    if param.value_type not in _VALID_PARAM_TYPES:
        raise ValueError(
            f"Scene {scene_id!r} param {param.name!r} has unsupported value_type "
            f"{param.value_type!r}; expected one of {VALID_PARAM_TYPES}."
        )
    if param.value_type == "enum" and not param.choices:
        raise ValueError(
            f"Scene {scene_id!r} enum param {param.name!r} must declare non-empty choices."
        )
    if (
        param.min_value is not None
        and param.max_value is not None
        and param.min_value > param.max_value
    ):
        raise ValueError(
            f"Scene {scene_id!r} param {param.name!r} min_value exceeds max_value."
        )
    param.validate(param.default)
    return param


def _parse_control_hint(raw: Any, scene_id: str, uid: str) -> SceneControlHintSpec:
    if isinstance(raw, SceneControlHintSpec):
        hint = raw
    elif isinstance(raw, Mapping):
        joint_name = _require_nonempty_str(
            raw.get("joint_name"),
            f"Scene {scene_id!r} entity {uid!r} control_hint.joint_name",
        )
        mode = _require_nonempty_str(
            raw.get("control_mode"),
            f"Scene {scene_id!r} control_hint {joint_name!r} control_mode",
        )
        closed_q = raw.get("closed_qpos")
        open_q = raw.get("open_qpos")
        if closed_q is not None and not _is_finite_real(closed_q):
            raise ValueError(
                f"Scene {scene_id!r} control_hint {joint_name!r} closed_qpos must be finite."
            )
        if open_q is not None and not _is_finite_real(open_q):
            raise ValueError(
                f"Scene {scene_id!r} control_hint {joint_name!r} open_qpos must be finite."
            )
        handle_link = raw.get("handle_link")
        if handle_link is not None:
            handle_link = _require_nonempty_str(
                handle_link,
                f"Scene {scene_id!r} control_hint {joint_name!r} handle_link",
            )
        hint = SceneControlHintSpec(
            joint_name=joint_name,
            control_mode=mode,
            closed_qpos=None if closed_q is None else float(closed_q),
            open_qpos=None if open_q is None else float(open_q),
            handle_link=handle_link,
            description=str(raw.get("description", "")),
        )
    else:
        raise TypeError(
            f"Scene {scene_id!r} entity {uid!r} control_hint must be a mapping or SceneControlHintSpec."
        )
    if hint.control_mode not in _VALID_CONTROL_MODES:
        raise ValueError(
            f"Scene {scene_id!r} control_hint {hint.joint_name!r} has unsupported control_mode "
            f"{hint.control_mode!r}; expected one of {VALID_CONTROL_MODES}."
        )
    return hint


def _parse_nested_ranges(
    raw: Any, label: str
) -> dict[str, dict[str, tuple[float, float]]]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise TypeError(f"{label} must be a mapping.")
    parsed: dict[str, dict[str, tuple[float, float]]] = {}
    for uid, props in raw.items():
        uid_s = _require_identifier(uid, f"{label} entity key")
        if not isinstance(props, Mapping):
            raise TypeError(f"{label}[{uid_s!r}] must be a mapping.")
        parsed[uid_s] = {}
        for prop, bounds in props.items():
            prop_s = _require_nonempty_str(prop, f"{label}[{uid_s!r}] property key")
            if (
                not isinstance(bounds, (list, tuple))
                or len(bounds) != 2
                or not all(_is_finite_real(v) for v in bounds)
                or float(bounds[0]) > float(bounds[1])
            ):
                raise ValueError(
                    f"{label}[{uid_s!r}][{prop_s!r}] must be an ordered [min, max] finite pair."
                )
            parsed[uid_s][prop_s] = (float(bounds[0]), float(bounds[1]))
    return parsed


def _parse_expansion_preset(raw: Any, scene_id: str) -> SceneExpansionPresetSpec:
    if isinstance(raw, SceneExpansionPresetSpec):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError(
            f"Scene {scene_id!r} expansion_preset must be a mapping or SceneExpansionPresetSpec."
        )
    preset_id = _require_identifier(
        raw.get("preset_id"), f"Scene {scene_id!r} expansion_preset.preset_id"
    )
    support_uid = raw.get("support_uid")
    if support_uid is not None:
        support_uid = _require_identifier(
            support_uid,
            f"Scene {scene_id!r} expansion_preset {preset_id!r} support_uid",
        )
    parent_raw = raw.get("parent_by_uid") or {}
    if not isinstance(parent_raw, Mapping):
        raise TypeError(
            f"Scene {scene_id!r} expansion_preset {preset_id!r} parent_by_uid must be a mapping."
        )
    parent_by_uid = {
        _require_identifier(k, "parent_by_uid child"): _require_identifier(
            v, "parent_by_uid parent"
        )
        for k, v in parent_raw.items()
    }
    swap_raw = raw.get("asset_swap_slots") or {}
    if not isinstance(swap_raw, Mapping):
        raise TypeError(
            f"Scene {scene_id!r} expansion_preset {preset_id!r} asset_swap_slots must be a mapping."
        )
    swap_slots = {
        _require_identifier(k, "asset_swap_slots uid"): _require_nonempty_str(
            v, "asset_swap_slots pool"
        )
        for k, v in swap_raw.items()
    }
    return SceneExpansionPresetSpec(
        preset_id=preset_id,
        description=str(raw.get("description", "")),
        support_uid=support_uid,
        parent_by_uid=parent_by_uid,
        movable_entity_ids=_require_str_tuple(
            raw.get("movable_entity_ids"),
            f"Scene {scene_id!r} expansion_preset {preset_id!r} movable_entity_ids",
        ),
        fixed_entity_ids=_require_str_tuple(
            raw.get("fixed_entity_ids"),
            f"Scene {scene_id!r} expansion_preset {preset_id!r} fixed_entity_ids",
        ),
        physics_ranges=_parse_nested_ranges(
            raw.get("physics_ranges"),
            f"Scene {scene_id!r} expansion_preset {preset_id!r} physics_ranges",
        ),
        joint_init_ranges=_parse_nested_ranges(
            raw.get("joint_init_ranges"),
            f"Scene {scene_id!r} expansion_preset {preset_id!r} joint_init_ranges",
        ),
        asset_swap_slots=swap_slots,
        visual_variations=_require_str_tuple(
            raw.get("visual_variations"),
            f"Scene {scene_id!r} expansion_preset {preset_id!r} visual_variations",
        ),
        custom_source=bool(raw.get("custom_source", False)),
    )


def _parse_presentation_pack(raw: Any, scene_id: str) -> ScenePresentationPackSpec:
    if isinstance(raw, ScenePresentationPackSpec):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError(
            f"Scene {scene_id!r} presentation_pack must be a mapping or ScenePresentationPackSpec."
        )
    pack_id = _require_identifier(
        raw.get("pack_id"), f"Scene {scene_id!r} presentation_pack.pack_id"
    )
    title = _require_nonempty_str(
        raw.get("title", pack_id),
        f"Scene {scene_id!r} presentation_pack {pack_id!r} title",
    )
    shell = raw.get("room_shell_asset")
    if shell is not None:
        shell = _require_nonempty_str(
            shell, f"Scene {scene_id!r} presentation_pack {pack_id!r} room_shell_asset"
        )
    return ScenePresentationPackSpec(
        pack_id=pack_id,
        title=title,
        description=str(raw.get("description", "")),
        room_shell_asset=shell,
        lighting_preset=_require_nonempty_str(
            raw.get("lighting_preset", "studio"),
            f"Scene {scene_id!r} presentation_pack {pack_id!r} lighting_preset",
        ),
        default=bool(raw.get("default", False)),
    )


def _parse_joint(raw: Any, scene_id: str, uid: str) -> SceneJointDecl:
    if isinstance(raw, SceneJointDecl):
        joint = raw
    elif isinstance(raw, Mapping):
        name = _require_nonempty_str(
            raw.get("name"), f"Scene {scene_id!r} entity {uid!r} joint.name"
        )
        joint_type = _require_nonempty_str(
            raw.get("joint_type"), f"Scene {scene_id!r} joint {name!r} joint_type"
        )
        raw_limits = raw.get("limits")
        limits: tuple[float, float] | None = None
        if raw_limits is not None:
            if (
                not isinstance(raw_limits, (list, tuple))
                or len(raw_limits) != 2
                or not all(_is_finite_real(v) for v in raw_limits)
            ):
                raise ValueError(
                    f"Scene {scene_id!r} joint {name!r} limits must be a 2-element finite pair."
                )
            lower, upper = float(raw_limits[0]), float(raw_limits[1])
            if lower > upper:
                raise ValueError(
                    f"Scene {scene_id!r} joint {name!r} lower limit exceeds upper limit."
                )
            limits = (lower, upper)
        joint = SceneJointDecl(
            name=name,
            joint_type=joint_type,
            limits=limits,
            role=str(raw.get("role", "")),
        )
    else:
        raise TypeError(
            f"Scene {scene_id!r} entity {uid!r} joint must be a mapping or SceneJointDecl."
        )

    if joint.joint_type not in _VALID_JOINT_TYPES:
        raise ValueError(
            f"Scene {scene_id!r} joint {joint.name!r} has unsupported joint_type "
            f"{joint.joint_type!r}; expected one of {sorted(_VALID_JOINT_TYPES)}."
        )
    return joint


def _parse_entity(raw: Any, scene_id: str) -> SceneEntityDecl:
    if isinstance(raw, SceneEntityDecl):
        entity = raw
    elif isinstance(raw, Mapping):
        uid = _require_identifier(raw.get("uid"), f"Scene {scene_id!r} entity.uid")
        kind = _require_nonempty_str(raw.get("kind"), f"Scene {scene_id!r} entity.kind")
        body_type = raw.get("body_type")
        if body_type is not None:
            body_type = _require_nonempty_str(
                body_type, f"Scene {scene_id!r} entity {uid!r} body_type"
            )
        has_collider = raw.get("has_collider", kind != "visual")
        if not isinstance(has_collider, bool):
            raise TypeError(
                f"Scene {scene_id!r} entity {uid!r} has_collider must be a bool."
            )
        mass_kg = raw.get("mass_kg")
        if mass_kg is not None:
            if not _is_finite_real(mass_kg) or float(mass_kg) <= 0.0:
                raise ValueError(
                    f"Scene {scene_id!r} entity {uid!r} mass_kg must be a positive finite number."
                )
            mass_kg = float(mass_kg)
        raw_joints = raw.get("joints") or ()
        if not isinstance(raw_joints, (list, tuple)):
            raise TypeError(
                f"Scene {scene_id!r} entity {uid!r} joints must be a sequence."
            )
        joints = tuple(_parse_joint(item, scene_id, uid) for item in raw_joints)
        raw_hints = raw.get("control_hints") or ()
        if not isinstance(raw_hints, (list, tuple)):
            raise TypeError(
                f"Scene {scene_id!r} entity {uid!r} control_hints must be a sequence."
            )
        control_hints = tuple(
            _parse_control_hint(item, scene_id, uid) for item in raw_hints
        )
        role = raw.get("role")
        if role is not None:
            role = _require_nonempty_str(
                role, f"Scene {scene_id!r} entity {uid!r} role"
            )
        source_asset = raw.get("source_asset")
        if source_asset is not None:
            source_asset = _require_nonempty_str(
                source_asset, f"Scene {scene_id!r} entity {uid!r} source_asset"
            )
        raw_when = raw.get("when_params") or {}
        if not isinstance(raw_when, Mapping):
            raise TypeError(
                f"Scene {scene_id!r} entity {uid!r} when_params must be a mapping."
            )
        when_params = MappingProxyType({str(k): v for k, v in raw_when.items()})
        entity = SceneEntityDecl(
            uid=uid,
            kind=kind,
            body_type=body_type,
            has_collider=has_collider,
            mass_kg=mass_kg,
            joints=joints,
            control_hints=control_hints,
            role=role,
            source_asset=source_asset,
            when_params=when_params,
        )
    else:
        raise TypeError(
            f"Scene {scene_id!r} entity must be a mapping or SceneEntityDecl."
        )

    if entity.kind not in _VALID_ENTITY_KINDS:
        raise ValueError(
            f"Scene {scene_id!r} entity {entity.uid!r} has unsupported kind "
            f"{entity.kind!r}; expected one of {VALID_ENTITY_KINDS}."
        )
    if entity.body_type is not None and entity.body_type not in _VALID_BODY_TYPES:
        raise ValueError(
            f"Scene {scene_id!r} entity {entity.uid!r} has unsupported body_type "
            f"{entity.body_type!r}; expected one of {sorted(_VALID_BODY_TYPES)}."
        )
    if entity.kind == "visual" and entity.has_collider:
        raise ValueError(
            f"Scene {scene_id!r} visual entity {entity.uid!r} cannot declare has_collider=True."
        )
    joint_names = [joint.name for joint in entity.joints]
    if len(set(joint_names)) != len(joint_names):
        raise ValueError(
            f"Scene {scene_id!r} entity {entity.uid!r} declares duplicate joint names."
        )
    return entity


def _parse_evidence(raw: Any, scene_id: str) -> SceneEvidenceSpec:
    if raw is None:
        return SceneEvidenceSpec()
    if isinstance(raw, SceneEvidenceSpec):
        ev = raw
    elif isinstance(raw, Mapping):
        notes_raw = raw.get("notes") or {}
        if not isinstance(notes_raw, Mapping):
            raise TypeError(f"Scene {scene_id!r} evidence.notes must be a mapping.")
        ev = SceneEvidenceSpec(
            rendering=str(raw.get("rendering", "unverified")),
            physical_stepping=str(raw.get("physical_stepping", "unverified")),
            robot_interaction=str(raw.get("robot_interaction", "unverified")),
            task_execution=str(raw.get("task_execution", "unverified")),
            rl_readiness=str(raw.get("rl_readiness", "unverified")),
            notes={str(k): str(v) for k, v in notes_raw.items()},
        )
    else:
        raise TypeError(
            f"Scene {scene_id!r} evidence must be a mapping or SceneEvidenceSpec."
        )

    for axis in (
        "rendering",
        "physical_stepping",
        "robot_interaction",
        "task_execution",
        "rl_readiness",
    ):
        status = getattr(ev, axis)
        if status not in _VALID_EVIDENCE_STATUSES:
            raise ValueError(
                f"Scene {scene_id!r} evidence.{axis} has invalid status {status!r}; "
                f"expected one of {VALID_EVIDENCE_STATUSES}."
            )
    return ev


def _parse_artifacts(raw: Any, scene_id: str) -> SceneArtifactSpec:
    if raw is None:
        return SceneArtifactSpec()
    if isinstance(raw, SceneArtifactSpec):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError(
            f"Scene {scene_id!r} artifacts must be a mapping or SceneArtifactSpec."
        )
    sha_raw = raw.get("sha256") or {}
    if not isinstance(sha_raw, Mapping):
        raise TypeError(f"Scene {scene_id!r} artifacts.sha256 must be a mapping.")
    entry_path = raw.get("entry_path")
    if entry_path is not None:
        entry_path = _require_nonempty_str(
            entry_path, f"Scene {scene_id!r} artifacts.entry_path"
        )
    return SceneArtifactSpec(
        requires_prepare=bool(raw.get("requires_prepare", False)),
        data_assets=_require_str_tuple(
            raw.get("data_assets"), f"Scene {scene_id!r} artifacts.data_assets"
        ),
        entry_path=entry_path,
        revision=(
            None
            if raw.get("revision") is None
            else _require_nonempty_str(
                raw["revision"], f"Scene {scene_id!r} artifacts.revision"
            )
        ),
        sha256={str(k): str(v) for k, v in sha_raw.items()},
        source=(
            None
            if raw.get("source") is None
            else _require_nonempty_str(
                raw["source"], f"Scene {scene_id!r} artifacts.source"
            )
        ),
        license=(
            None
            if raw.get("license") is None
            else _require_nonempty_str(
                raw["license"], f"Scene {scene_id!r} artifacts.license"
            )
        ),
        attribution=(
            None
            if raw.get("attribution") is None
            else _require_nonempty_str(
                raw["attribution"], f"Scene {scene_id!r} artifacts.attribution"
            )
        ),
    )


def _parse_runtime(raw: Any, scene_id: str) -> SceneRuntimeSpec:
    if raw is None:
        runtime = SceneRuntimeSpec()
    elif isinstance(raw, SceneRuntimeSpec):
        runtime = raw
    elif isinstance(raw, Mapping):
        backends = _require_str_tuple(
            raw.get("physics_backends", ("default", "newton")),
            f"Scene {scene_id!r} runtime.physics_backends",
            allow_empty=False,
        )
        default_backend = _require_nonempty_str(
            raw.get("default_physics_backend", backends[0]),
            f"Scene {scene_id!r} runtime.default_physics_backend",
        )
        default_dt = raw.get("default_physics_dt", 0.01)
        if not _is_finite_real(default_dt) or float(default_dt) <= 0.0:
            raise ValueError(
                f"Scene {scene_id!r} runtime.default_physics_dt must be positive and finite."
            )
        default_seed = raw.get("default_seed")
        if default_seed is not None and (
            not isinstance(default_seed, int) or isinstance(default_seed, bool)
        ):
            raise TypeError(
                f"Scene {scene_id!r} runtime.default_seed must be an int or None."
            )
        runtime = SceneRuntimeSpec(
            physics_backends=backends,
            default_physics_backend=default_backend,
            coordinate_frame=_require_nonempty_str(
                raw.get("coordinate_frame", "Z-up"),
                f"Scene {scene_id!r} runtime.coordinate_frame",
            ),
            units=_require_nonempty_str(
                raw.get("units", "m"), f"Scene {scene_id!r} runtime.units"
            ),
            enable_ground_plane=bool(raw.get("enable_ground_plane", False)),
            visual_only=bool(raw.get("visual_only", False)),
            deterministic_reset=bool(raw.get("deterministic_reset", True)),
            supports_viewer=bool(raw.get("supports_viewer", True)),
            supports_viser=bool(raw.get("supports_viser", True)),
            supports_web=bool(raw.get("supports_web", True)),
            supports_headless=bool(raw.get("supports_headless", True)),
            default_physics_dt=float(default_dt),
            default_seed=default_seed,
        )
    else:
        raise TypeError(
            f"Scene {scene_id!r} runtime must be a mapping or SceneRuntimeSpec."
        )

    for backend in runtime.physics_backends:
        if backend not in _VALID_PHYSICS_BACKENDS:
            raise ValueError(
                f"Scene {scene_id!r} has unsupported physics backend {backend!r}; "
                f"expected one of {sorted(_VALID_PHYSICS_BACKENDS)}."
            )
    if runtime.default_physics_backend not in runtime.physics_backends:
        raise ValueError(
            f"Scene {scene_id!r} default_physics_backend "
            f"{runtime.default_physics_backend!r} must be listed in physics_backends."
        )
    if runtime.coordinate_frame != "Z-up":
        raise ValueError(
            f"Scene {scene_id!r} runtime coordinate_frame must be 'Z-up', "
            f"got {runtime.coordinate_frame!r}."
        )
    if runtime.units != "m":
        raise ValueError(
            f"Scene {scene_id!r} runtime units must be 'm', got {runtime.units!r}."
        )
    return runtime


def _normalize_scene_spec(
    raw: SceneSpec | Mapping[str, Any], *, expected_id: str | None = None
) -> SceneSpec:
    if isinstance(raw, SceneSpec):
        spec = raw
    elif isinstance(raw, Mapping):
        scene_id = _require_identifier(raw.get("scene_id", expected_id), "scene_id")
        title = _require_nonempty_str(raw.get("title"), f"Scene {scene_id!r} title")
        description = _require_nonempty_str(
            raw.get("description"), f"Scene {scene_id!r} description"
        )
        kind = _require_nonempty_str(raw.get("kind"), f"Scene {scene_id!r} kind")
        provider_path = _require_nonempty_str(
            raw.get("provider_path"), f"Scene {scene_id!r} provider_path"
        )
        runtime = _parse_runtime(raw.get("runtime"), scene_id)
        anchors_raw = raw.get("anchors") or ()
        if not isinstance(anchors_raw, (list, tuple)):
            raise TypeError(f"Scene {scene_id!r} anchors must be a sequence.")
        anchors = tuple(_parse_anchor(item, scene_id) for item in anchors_raw)
        regions_raw = raw.get("regions") or ()
        if not isinstance(regions_raw, (list, tuple)):
            raise TypeError(f"Scene {scene_id!r} regions must be a sequence.")
        regions = tuple(_parse_region(item, scene_id) for item in regions_raw)
        entities_raw = raw.get("entities") or ()
        if not isinstance(entities_raw, (list, tuple)):
            raise TypeError(f"Scene {scene_id!r} entities must be a sequence.")
        entities = tuple(_parse_entity(item, scene_id) for item in entities_raw)
        params_raw = raw.get("params") or ()
        if not isinstance(params_raw, (list, tuple)):
            raise TypeError(f"Scene {scene_id!r} params must be a sequence.")
        params = tuple(_parse_param(item, scene_id) for item in params_raw)
        presets_raw = raw.get("expansion_presets") or ()
        if not isinstance(presets_raw, (list, tuple)):
            raise TypeError(f"Scene {scene_id!r} expansion_presets must be a sequence.")
        expansion_presets = tuple(
            _parse_expansion_preset(item, scene_id) for item in presets_raw
        )
        packs_raw = raw.get("presentation_packs") or ()
        if not isinstance(packs_raw, (list, tuple)):
            raise TypeError(
                f"Scene {scene_id!r} presentation_packs must be a sequence."
            )
        presentation_packs = tuple(
            _parse_presentation_pack(item, scene_id) for item in packs_raw
        )
        artifacts = _parse_artifacts(raw.get("artifacts"), scene_id)
        evidence = _parse_evidence(raw.get("evidence"), scene_id)
        tags = _require_str_tuple(raw.get("tags"), f"Scene {scene_id!r} tags")
        source = _require_nonempty_str(
            raw.get("source", "official"), f"Scene {scene_id!r} source"
        )
        status = _require_nonempty_str(
            raw.get("status", "verified"), f"Scene {scene_id!r} status"
        )
        provider_config = raw.get("provider_config") or {}
        if not isinstance(provider_config, Mapping):
            raise TypeError(f"Scene {scene_id!r} provider_config must be a mapping.")
        spec = SceneSpec(
            scene_id=scene_id,
            title=title,
            description=description,
            kind=kind,
            provider_path=provider_path,
            runtime=runtime,
            anchors=anchors,
            regions=regions,
            entities=entities,
            params=params,
            expansion_presets=expansion_presets,
            presentation_packs=presentation_packs,
            artifacts=artifacts,
            evidence=evidence,
            tags=tags,
            source=source,
            status=status,
            supports_editable_gensim=bool(raw.get("supports_editable_gensim", False)),
            supports_multi_env=bool(raw.get("supports_multi_env", True)),
            provider_config=deepcopy(dict(provider_config)),
        )
    else:
        raise TypeError("Scene specification must be a SceneSpec or mapping.")

    if expected_id is not None and spec.scene_id != expected_id:
        raise ValueError(
            f"Scene catalog key {expected_id!r} does not match scene_id {spec.scene_id!r}."
        )
    if spec.kind not in _VALID_SCENE_KINDS:
        raise ValueError(
            f"Scene {spec.scene_id!r} has unsupported kind {spec.kind!r}; "
            f"expected one of {VALID_SCENE_KINDS}."
        )
    if ":" not in spec.provider_path:
        raise ValueError(
            f"Scene {spec.scene_id!r} provider_path {spec.provider_path!r} "
            "must use 'module.path:Symbol' syntax."
        )
    if spec.source not in _VALID_SOURCES:
        raise ValueError(
            f"Scene {spec.scene_id!r} has unsupported source {spec.source!r}; "
            f"expected one of {sorted(_VALID_SOURCES)}."
        )
    if spec.status not in _VALID_STATUSES:
        raise ValueError(
            f"Scene {spec.scene_id!r} has unsupported status {spec.status!r}; "
            f"expected one of {sorted(_VALID_STATUSES)}."
        )
    anchor_names = [anchor.name for anchor in spec.anchors]
    if len(set(anchor_names)) != len(anchor_names):
        raise ValueError(f"Scene {spec.scene_id!r} declares duplicate anchor names.")
    region_names = [region.name for region in spec.regions]
    if len(set(region_names)) != len(region_names):
        raise ValueError(f"Scene {spec.scene_id!r} declares duplicate region names.")
    entity_uids = [entity.uid for entity in spec.entities]
    if len(set(entity_uids)) != len(entity_uids):
        raise ValueError(f"Scene {spec.scene_id!r} declares duplicate entity UIDs.")
    param_names = [param.name for param in spec.params]
    if len(set(param_names)) != len(param_names):
        raise ValueError(f"Scene {spec.scene_id!r} declares duplicate param names.")
    preset_ids = [preset.preset_id for preset in spec.expansion_presets]
    if len(set(preset_ids)) != len(preset_ids):
        raise ValueError(
            f"Scene {spec.scene_id!r} declares duplicate expansion_preset IDs."
        )
    pack_ids = [pack.pack_id for pack in spec.presentation_packs]
    if len(set(pack_ids)) != len(pack_ids):
        raise ValueError(
            f"Scene {spec.scene_id!r} declares duplicate presentation_pack IDs."
        )
    if spec.runtime.visual_only:
        for entity in spec.entities:
            if entity.has_collider or entity.mass_kg is not None or entity.joints:
                raise ValueError(
                    f"Visual-only scene {spec.scene_id!r} entity {entity.uid!r} "
                    "cannot declare colliders, mass, or joints."
                )
    return spec


_CACHE_LOCK = RLock()
_ENTRY_POINT_SPECS: dict[str, SceneSpec] | None = None
_MANUAL_SPECS: dict[str, SceneSpec] = {}


def clear_scene_registry_cache() -> None:
    """Clear the cached entry-point scene catalog."""
    global _ENTRY_POINT_SPECS
    with _CACHE_LOCK:
        _ENTRY_POINT_SPECS = None


def _discover_scene_specs() -> dict[str, SceneSpec]:
    global _ENTRY_POINT_SPECS
    with _CACHE_LOCK:
        if _ENTRY_POINT_SPECS is not None:
            return dict(_ENTRY_POINT_SPECS)

    discovered: dict[str, SceneSpec] = {}
    seen_casefold: dict[str, str] = {}
    for entry_point in metadata.entry_points(group=_SCENE_ENTRY_POINT_GROUP):
        catalog = entry_point.load()
        if not isinstance(catalog, Mapping):
            raise TypeError(
                f"Scene catalog entry point {entry_point.name!r} must provide a mapping."
            )
        for key, raw_spec in catalog.items():
            spec = _normalize_scene_spec(raw_spec, expected_id=str(key))
            folded = spec.scene_id.casefold()
            if folded in seen_casefold:
                raise ValueError(
                    f"Duplicate scene ID {spec.scene_id!r} collides with "
                    f"{seen_casefold[folded]!r}."
                )
            seen_casefold[folded] = spec.scene_id
            discovered[spec.scene_id] = spec

    with _CACHE_LOCK:
        _ENTRY_POINT_SPECS = discovered
        return dict(discovered)


def _all_scene_specs() -> dict[str, SceneSpec]:
    merged = _discover_scene_specs()
    with _CACHE_LOCK:
        for manual_id, manual_spec in _MANUAL_SPECS.items():
            folded = manual_id.casefold()
            stale = [key for key in merged if key.casefold() == folded]
            for key in stale:
                del merged[key]
            merged[manual_id] = manual_spec
    return merged


def register_scene_spec(
    spec: SceneSpec | Mapping[str, Any], *, override: bool = False
) -> SceneSpec:
    """Register a scene specification in the process-local runtime registry."""
    normalized = _normalize_scene_spec(spec)
    all_specs = _all_scene_specs()
    existing_key = next(
        (key for key in all_specs if key.casefold() == normalized.scene_id.casefold()),
        None,
    )
    if existing_key is not None and not override:
        raise ValueError(
            f"Scene {normalized.scene_id!r} is already registered as {existing_key!r}. "
            "Pass override=True to replace it."
        )
    with _CACHE_LOCK:
        folded = normalized.scene_id.casefold()
        for key in [k for k in _MANUAL_SPECS if k.casefold() == folded]:
            del _MANUAL_SPECS[key]
        _MANUAL_SPECS[normalized.scene_id] = normalized
    return normalized


def unregister_scene_spec(scene_id: str) -> None:
    """Remove a dynamically registered scene specification."""
    with _CACHE_LOCK:
        if scene_id not in _MANUAL_SPECS:
            raise KeyError(
                f"Scene {scene_id!r} is not dynamically registered and cannot be unregistered."
            )
        del _MANUAL_SPECS[scene_id]


def list_scene_ids() -> tuple[str, ...]:
    """Return sorted registered scene IDs without importing runtime backends."""
    return tuple(sorted(_all_scene_specs(), key=str.casefold))


def get_scene_spec(scene_id: str) -> SceneSpec:
    """Look up a registered :class:`SceneSpec` by ID (case-insensitive fallback)."""
    specs = _all_scene_specs()
    if scene_id in specs:
        return specs[scene_id]
    folded = scene_id.casefold()
    for key, spec in specs.items():
        if key.casefold() == folded:
            return spec
    available = ", ".join(sorted(specs)) or "<none>"
    raise ValueError(f"Unknown scene ID {scene_id!r}. Available scenes: {available}.")


def list_scene_specs(
    *,
    kind: str | None = None,
    physics_backend: str | None = None,
    interactive: bool | None = None,
    visual_only: bool | None = None,
    tags: Sequence[str] | None = None,
) -> tuple[SceneSpec, ...]:
    """List registered scenes matching optional metadata filters."""
    if kind is not None and kind not in _VALID_SCENE_KINDS:
        raise ValueError(
            f"Unsupported scene kind {kind!r}; expected one of {VALID_SCENE_KINDS}."
        )
    if physics_backend is not None and physics_backend not in _VALID_PHYSICS_BACKENDS:
        raise ValueError(
            f"Unsupported physics_backend {physics_backend!r}; "
            f"expected one of {sorted(_VALID_PHYSICS_BACKENDS)}."
        )
    required_tags = frozenset(tags or ())
    matched: list[SceneSpec] = []
    for spec in _all_scene_specs().values():
        if kind is not None and spec.kind != kind:
            continue
        if (
            physics_backend is not None
            and physics_backend not in spec.runtime.physics_backends
        ):
            continue
        if interactive is not None and spec.is_interactive() != interactive:
            continue
        if visual_only is not None and spec.runtime.visual_only != visual_only:
            continue
        if required_tags and not required_tags.issubset(spec.tags):
            continue
        matched.append(spec)
    matched.sort(key=lambda item: (item.kind, item.scene_id.casefold()))
    return tuple(matched)


def _resolve_manifest_path(value: str, base_dir: Path) -> str:
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    if value.startswith(("./", "../")):
        return str((base_dir / candidate).resolve())
    local = (base_dir / candidate).resolve()
    if local.exists():
        return str(local)
    return value


def load_scene_manifest(
    path: str | Path, *, register: bool = False, override: bool = False
) -> SceneSpec:
    """Load and validate a standalone ``schema_version: 1`` scene manifest."""
    resolved = Path(path).expanduser().resolve()
    text = resolved.read_text(encoding="utf-8")
    if resolved.suffix.lower() == ".json":
        payload = json.loads(text)
    else:
        import yaml

        payload = yaml.safe_load(text)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Scene manifest must be a mapping: {resolved}")
    schema_version = payload.get("schema_version")
    if schema_version != 1:
        raise ValueError(
            f"Unsupported scene manifest schema_version {schema_version!r}; expected 1."
        )

    data = deepcopy(dict(payload))
    data.pop("schema_version", None)
    data.setdefault("source", "local")
    base_dir = resolved.parent

    artifacts = data.get("artifacts")
    if isinstance(artifacts, dict) and isinstance(artifacts.get("entry_path"), str):
        artifacts["entry_path"] = _resolve_manifest_path(
            artifacts["entry_path"], base_dir
        )

    provider_config = data.get("provider_config")
    if isinstance(provider_config, dict):
        for key in ("usd_file", "entry_path", "scene_export_dir", "config_path"):
            if isinstance(provider_config.get(key), str):
                provider_config[key] = _resolve_manifest_path(
                    provider_config[key], base_dir
                )

    spec = _normalize_scene_spec(data)
    if register:
        return register_scene_spec(spec, override=override)
    return spec


def validate_scene_params(
    scene: str | SceneSpec,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and resolve scene parameter overrides against declared schemas.

    Args:
        scene: Registered scene ID or :class:`SceneSpec`.
        overrides: Optional mapping of parameter overrides.

    Returns:
        Resolved parameter mapping containing defaults updated with validated
        overrides.

    Raises:
        ValueError: If an unknown parameter name is supplied or a value fails
            its :class:`SceneParamSpec` validation.
    """
    spec = scene if isinstance(scene, SceneSpec) else get_scene_spec(scene)
    param_specs = spec.param_map()
    resolved = {name: p.default for name, p in param_specs.items()}
    if not overrides:
        return resolved
    if not isinstance(overrides, Mapping):
        raise TypeError("Scene parameter overrides must be a mapping.")
    if not param_specs:
        unknown = sorted(str(k) for k in overrides)
        raise ValueError(
            f"Scene {spec.scene_id!r} declares no configurable params; "
            f"unexpected overrides: {unknown}."
        )
    for key, value in overrides.items():
        if key not in param_specs:
            raise ValueError(
                f"Unknown parameter {key!r} for scene {spec.scene_id!r}. "
                f"Allowed params: {sorted(param_specs)}."
            )
        resolved[key] = param_specs[key].validate(value)
    return resolved


def check_scene_compatibility(
    scene: str | SceneSpec,
    *,
    physics_backend: str | None = None,
    require_physical: bool = False,
    require_articulated: bool = False,
    require_multi_env: bool = False,
    required_anchors: Sequence[str] = (),
    required_regions: Sequence[str] = (),
    required_roles: Sequence[str] = (),
    expansion_preset: str | None = None,
    presentation_pack: str | None = None,
    params: Mapping[str, Any] | None = None,
    mode: str | None = None,
) -> SceneCompatibilityResult:
    """Validate whether a scene satisfies requested runtime and structural contracts."""
    spec = scene if isinstance(scene, SceneSpec) else get_scene_spec(scene)
    reasons: list[str] = []
    warnings: list[str] = []

    if physics_backend is not None:
        if physics_backend not in _VALID_PHYSICS_BACKENDS:
            reasons.append(f"Unsupported physics backend {physics_backend!r}.")
        elif physics_backend not in spec.runtime.physics_backends:
            reasons.append(
                f"Scene {spec.scene_id!r} supports physics backends "
                f"{list(spec.runtime.physics_backends)}, not {physics_backend!r}."
            )

    if require_physical and spec.runtime.visual_only:
        reasons.append(
            f"Scene {spec.scene_id!r} is visual-only (no colliders) and cannot "
            "satisfy a physical interaction requirement."
        )

    resolved_params: dict[str, Any] = {}
    if params:
        try:
            resolved_params = validate_scene_params(spec, params)
        except (TypeError, ValueError) as exc:
            reasons.append(str(exc))
            resolved_params = {
                **{p.name: p.default for p in spec.params},
                **(dict(params) if isinstance(params, Mapping) else {}),
            }
    else:
        resolved_params = {p.name: p.default for p in spec.params}

    active_entities = spec.active_entities(resolved_params)

    if require_articulated and not any(
        entity.kind == "articulation" or bool(entity.joints)
        for entity in active_entities
    ):
        suffix = f" for params={resolved_params!r}" if resolved_params else ""
        reasons.append(
            f"Scene {spec.scene_id!r} declares no articulated entities{suffix}."
        )

    if require_multi_env and not spec.supports_multi_env:
        reasons.append(
            f"Scene {spec.scene_id!r} does not declare multi-environment support."
        )

    anchors = spec.anchor_map()
    for anchor_name in required_anchors:
        if anchor_name not in anchors:
            reasons.append(
                f"Scene {spec.scene_id!r} does not declare required anchor "
                f"{anchor_name!r}. Available anchors: {sorted(anchors)}."
            )

    regions = spec.region_map()
    for region_name in required_regions:
        if region_name not in regions:
            reasons.append(
                f"Scene {spec.scene_id!r} does not declare required region "
                f"{region_name!r}. Available regions: {sorted(regions)}."
            )

    declared_roles = {
        entity.role for entity in active_entities if entity.role is not None
    }
    for role in required_roles:
        if role not in declared_roles:
            reasons.append(
                f"Scene {spec.scene_id!r} does not declare required entity role "
                f"{role!r}. Declared roles: {sorted(declared_roles)}."
            )

    if expansion_preset is not None:
        presets = spec.expansion_preset_map()
        if expansion_preset not in presets:
            reasons.append(
                f"Scene {spec.scene_id!r} does not declare expansion preset "
                f"{expansion_preset!r}. Available presets: {sorted(presets)}."
            )

    if presentation_pack is not None:
        packs = spec.presentation_pack_map()
        if presentation_pack not in packs:
            reasons.append(
                f"Scene {spec.scene_id!r} does not declare presentation pack "
                f"{presentation_pack!r}. Available packs: {sorted(packs)}."
            )

    if mode is not None:
        if mode not in _VALID_MODES:
            reasons.append(
                f"Unsupported execution mode {mode!r}; expected one of {sorted(_VALID_MODES)}."
            )
        elif not getattr(spec.runtime, f"supports_{mode}"):
            reasons.append(
                f"Scene {spec.scene_id!r} does not support execution mode {mode!r}."
            )

    if spec.runtime.visual_only and not require_physical:
        warnings.append(
            f"Scene {spec.scene_id!r} is visual-only and supplies no physical colliders."
        )
    if spec.artifacts.license is None:
        warnings.append(
            f"Scene {spec.scene_id!r} has an undeclared upstream asset license."
        )

    return SceneCompatibilityResult(
        compatible=not reasons,
        scene_id=spec.scene_id,
        reasons=tuple(reasons),
        warnings=tuple(warnings),
    )
