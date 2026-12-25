# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Lightweight scene catalog, anchor/entity metadata, and compatibility checks.

Each ``embodichain.scenes`` entry point provides a mapping from scene IDs to
pure-metadata specifications. Catalogs must defer imports of runtime models,
PyTorch, Open3D, DexSim, ``embodichain.data``, and ``embodichain.lab`` so CLI,
MCP, and website discovery remain fast and runtime-free.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from threading import RLock
from typing import Any

__all__ = [
    "SceneAnchorSpec",
    "SceneArtifactSpec",
    "SceneCompatibilityResult",
    "SceneEntityDecl",
    "SceneEvidenceSpec",
    "SceneJointDecl",
    "SceneRuntimeSpec",
    "SceneSpec",
    "VALID_ENTITY_KINDS",
    "VALID_EVIDENCE_STATUSES",
    "VALID_SCENE_KINDS",
    "check_scene_compatibility",
    "clear_scene_registry_cache",
    "get_scene_spec",
    "list_scene_ids",
    "list_scene_specs",
    "load_scene_manifest",
    "register_scene_spec",
    "unregister_scene_spec",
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
    role: str | None = None
    source_asset: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize into plain JSON-compatible primitives."""
        return {
            "uid": self.uid,
            "kind": self.kind,
            "body_type": self.body_type,
            "has_collider": self.has_collider,
            "mass_kg": self.mass_kg,
            "joints": [joint.to_dict() for joint in self.joints],
            "role": self.role,
            "source_asset": self.source_asset,
        }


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
    entities: tuple[SceneEntityDecl, ...] = ()
    artifacts: SceneArtifactSpec = field(default_factory=SceneArtifactSpec)
    evidence: SceneEvidenceSpec = field(default_factory=SceneEvidenceSpec)
    tags: tuple[str, ...] = ()
    source: str = "official"
    status: str = "verified"
    provider_config: Mapping[str, Any] = field(default_factory=dict)

    def anchor_map(self) -> dict[str, SceneAnchorSpec]:
        """Return anchors indexed by their unique name."""
        return {anchor.name: anchor for anchor in self.anchors}

    def entity_map(self) -> dict[str, SceneEntityDecl]:
        """Return declared entities indexed by their unique UID."""
        return {entity.uid: entity for entity in self.entities}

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
            "entities": [entity.to_dict() for entity in self.entities],
            "artifacts": self.artifacts.to_dict(),
            "evidence": self.evidence.to_dict(),
            "tags": list(self.tags),
            "source": self.source,
            "status": self.status,
            "interactive": self.is_interactive(),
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
        entity = SceneEntityDecl(
            uid=uid,
            kind=kind,
            body_type=body_type,
            has_collider=has_collider,
            mass_kg=mass_kg,
            joints=joints,
            role=role,
            source_asset=source_asset,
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
        entities_raw = raw.get("entities") or ()
        if not isinstance(entities_raw, (list, tuple)):
            raise TypeError(f"Scene {scene_id!r} entities must be a sequence.")
        entities = tuple(_parse_entity(item, scene_id) for item in entities_raw)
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
            entities=entities,
            artifacts=artifacts,
            evidence=evidence,
            tags=tags,
            source=source,
            status=status,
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
    entity_uids = [entity.uid for entity in spec.entities]
    if len(set(entity_uids)) != len(entity_uids):
        raise ValueError(f"Scene {spec.scene_id!r} declares duplicate entity UIDs.")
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
        merged.update(_MANUAL_SPECS)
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


def check_scene_compatibility(
    scene: str | SceneSpec,
    *,
    physics_backend: str | None = None,
    require_physical: bool = False,
    require_articulated: bool = False,
    required_anchors: Sequence[str] = (),
    required_roles: Sequence[str] = (),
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

    if require_articulated and not spec.has_articulations():
        reasons.append(f"Scene {spec.scene_id!r} declares no articulated entities.")

    anchors = spec.anchor_map()
    for anchor_name in required_anchors:
        if anchor_name not in anchors:
            reasons.append(
                f"Scene {spec.scene_id!r} does not declare required anchor "
                f"{anchor_name!r}. Available anchors: {sorted(anchors)}."
            )

    declared_roles = {
        entity.role for entity in spec.entities if entity.role is not None
    }
    for role in required_roles:
        if role not in declared_roles:
            reasons.append(
                f"Scene {spec.scene_id!r} does not declare required entity role "
                f"{role!r}. Declared roles: {sorted(declared_roles)}."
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
