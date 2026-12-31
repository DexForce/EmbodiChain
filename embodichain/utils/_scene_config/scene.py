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

"""Immutable scene proposals, independent of task and execution lifecycles."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from collections.abc import Mapping

__all__: list[str] = []


from .values import _identifier, _nonnegative_integer, _rigid_pose


def _finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be strictly positive")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}")
    return out


def _variant_id(
    parent_scene_id: str,
    seed: int,
    ordinal: int,
    pose_changes: tuple,
    metadata: tuple,
    *,
    physics_changes: tuple = (),
    joint_init_changes: tuple = (),
    asset_swaps: tuple = (),
) -> str:
    """Hash already validated, canonically ordered proposal values."""
    payload: dict[str, object] = {
        "schema": "scene-variant/v1",
        "parent_scene_id": parent_scene_id,
        "seed": seed,
        "ordinal": ordinal,
        "pose_changes": pose_changes,
        "metadata": metadata,
    }
    # Preserve bit-for-bit identical scene-variant/v1 IDs for pose-only variants.
    if physics_changes:
        payload["physics_changes"] = physics_changes
    if joint_init_changes:
        payload["joint_init_changes"] = joint_init_changes
    if asset_swaps:
        payload["asset_swaps"] = asset_swaps
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return "scene-variant:" + hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ScenePoseChange:
    """A proposed pose for one existing physical entity.

    Args:
        entity_uid: Stable physical entity UID, independent of environment slots.
        arena_pose: Homogeneous 4x4 transform from the entity frame into its
            local Z-up arena frame. Inputs are copied into immutable tuples.

    .. attention::
        An arena pose excludes replication offsets. The host converts it to
        backend coordinates when applying the candidate. This contract does
        not establish support, collision freedom, or manipulation feasibility.
    """

    entity_uid: str
    arena_pose: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        _identifier(self.entity_uid, "entity_uid")
        object.__setattr__(self, "arena_pose", _rigid_pose(self.arena_pose))


@dataclass(frozen=True)
class ScenePhysicsChange:
    """Proposed rigid-body physical parameter overrides for one entity.

    Args:
        entity_uid: Stable physical entity UID.
        mass: Optional strictly positive mass in kilograms.
        static_friction: Optional nonnegative static friction coefficient.
        dynamic_friction: Optional nonnegative dynamic friction coefficient.
        restitution: Optional restitution coefficient in ``[0.0, 1.0]``.
    """

    entity_uid: str
    mass: float | None = None
    static_friction: float | None = None
    dynamic_friction: float | None = None
    restitution: float | None = None

    def __post_init__(self) -> None:
        _identifier(self.entity_uid, "entity_uid")
        mass = (
            None
            if self.mass is None
            else _finite_float(self.mass, "mass", strictly_positive=True)
        )
        static_friction = (
            None
            if self.static_friction is None
            else _finite_float(self.static_friction, "static_friction", min_value=0.0)
        )
        dynamic_friction = (
            None
            if self.dynamic_friction is None
            else _finite_float(self.dynamic_friction, "dynamic_friction", min_value=0.0)
        )
        restitution = (
            None
            if self.restitution is None
            else _finite_float(
                self.restitution, "restitution", min_value=0.0, max_value=1.0
            )
        )
        if (
            mass is None
            and static_friction is None
            and dynamic_friction is None
            and restitution is None
        ):
            raise ValueError(
                "ScenePhysicsChange requires at least one physical parameter override"
            )
        object.__setattr__(self, "mass", mass)
        object.__setattr__(self, "static_friction", static_friction)
        object.__setattr__(self, "dynamic_friction", dynamic_friction)
        object.__setattr__(self, "restitution", restitution)

    def _canonical_tuple(self) -> tuple[object, ...]:
        return (
            self.entity_uid,
            self.mass,
            self.static_friction,
            self.dynamic_friction,
            self.restitution,
        )


@dataclass(frozen=True)
class SceneJointInitChange:
    """Proposed initial joint positions for one articulated entity.

    Args:
        entity_uid: Stable articulation entity UID.
        joint_qpos: Nonempty mapping or pair sequence of ``(joint_name, value)``
            entries in radians or metres. Stored canonically sorted by joint name.
    """

    entity_uid: str
    joint_qpos: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        _identifier(self.entity_uid, "entity_uid")
        raw = self.joint_qpos
        if isinstance(raw, Mapping):
            items = tuple(raw.items())
        else:
            try:
                entries = tuple(raw)
                if any(isinstance(entry, str) for entry in entries):
                    raise ValueError(
                        "joint_qpos must contain (joint_name, value) pairs"
                    )
                items = tuple(tuple(entry) for entry in entries)
            except TypeError as exc:
                raise ValueError(
                    "joint_qpos must contain (joint_name, value) pairs"
                ) from exc
        if not items or any(len(entry) != 2 for entry in items):
            raise ValueError(
                "joint_qpos must be nonempty and contain (joint_name, value) pairs"
            )
        normalized: list[tuple[str, float]] = []
        seen: set[str] = set()
        for joint_name, value in items:
            _identifier(joint_name, "joint_name")
            if joint_name in seen:
                raise ValueError(f"joint_qpos contains duplicate joint {joint_name!r}")
            seen.add(joint_name)
            normalized.append((joint_name, _finite_float(value, f"joint {joint_name}")))
        object.__setattr__(
            self, "joint_qpos", tuple(sorted(normalized, key=lambda pair: pair[0]))
        )

    def _canonical_tuple(self) -> tuple[object, ...]:
        return (self.entity_uid, self.joint_qpos)


@dataclass(frozen=True)
class SceneAssetSwapChange:
    """Proposed asset-slot substitution for one replaceable entity.

    Args:
        entity_uid: Stable physical entity UID.
        asset_pool: Named asset pool or slot identifier.
        selected_asset: Concrete asset identifier selected from the pool.
    """

    entity_uid: str
    asset_pool: str
    selected_asset: str

    def __post_init__(self) -> None:
        _identifier(self.entity_uid, "entity_uid")
        _identifier(self.asset_pool, "asset_pool")
        _identifier(self.selected_asset, "selected_asset")

    def _canonical_tuple(self) -> tuple[object, ...]:
        return (self.entity_uid, self.asset_pool, self.selected_asset)


@dataclass(frozen=True)
class SceneVariant:
    """An immutable scene proposal with reproducible proposal identity.

    Args:
        parent_scene_id: Content/revision identity of the original scene.
        seed: Nonnegative proposal-generation seed.
        ordinal: Nonnegative position in the candidate source.
        pose_changes: Unique existing entities and their proposed arena poses.
        metadata: Unique string key/value provenance entries. Entries and pose
            changes are sorted so equivalent input ordering has one identity.
        physics_changes: Optional unique per-entity rigid physics overrides.
        joint_init_changes: Optional unique per-articulation initial joint positions.
        asset_swaps: Optional unique per-entity asset-slot swaps.

    .. attention::
        ``variant_id`` identifies a proposal, not a settled initial state or a
        successful execution. Hosts record those identities and evidence
        separately. Metadata describes provenance, not executable operations.
        Since ``ordinal`` participates in the hash, consuming the same layout
        at a different source position changes ``variant_id``. File-backed
        consumers should retain the original layout identity and proposal
        ordinal in metadata for provenance across selection orders; this ID
        is not a geometry-only deduplication key.
    """

    parent_scene_id: str
    seed: int
    ordinal: int
    pose_changes: tuple[ScenePoseChange, ...]
    metadata: tuple[tuple[str, str], ...] = ()
    physics_changes: tuple[ScenePhysicsChange, ...] = ()
    joint_init_changes: tuple[SceneJointInitChange, ...] = ()
    asset_swaps: tuple[SceneAssetSwapChange, ...] = ()

    def __post_init__(self) -> None:
        _identifier(self.parent_scene_id, "parent_scene_id")
        _nonnegative_integer(self.seed, "seed")
        _nonnegative_integer(self.ordinal, "ordinal")
        try:
            changes = tuple(self.pose_changes)
        except TypeError as exc:
            raise ValueError(
                "pose_changes must contain ScenePoseChange values"
            ) from exc
        if any(not isinstance(change, ScenePoseChange) for change in changes):
            raise ValueError("pose_changes must contain ScenePoseChange values")
        if len({change.entity_uid for change in changes}) != len(changes):
            raise ValueError("pose_changes must contain unique entity UIDs")
        object.__setattr__(
            self,
            "pose_changes",
            tuple(sorted(changes, key=lambda change: change.entity_uid)),
        )
        try:
            entries = tuple(self.metadata)
            if any(isinstance(entry, str) for entry in entries):
                raise ValueError("metadata must contain string key/value pairs")
            metadata = tuple(tuple(entry) for entry in entries)
        except TypeError as exc:
            raise ValueError("metadata must contain string key/value pairs") from exc
        if any(len(entry) != 2 for entry in metadata):
            raise ValueError("metadata must contain string key/value pairs")
        for key, value in metadata:
            _identifier(key, "metadata key")
            if not isinstance(value, str):
                raise ValueError("metadata values must be strings")
        if len({key for key, _ in metadata}) != len(metadata):
            raise ValueError("metadata must contain unique keys")
        object.__setattr__(self, "metadata", tuple(sorted(metadata)))

        for field_name, item_cls in (
            ("physics_changes", ScenePhysicsChange),
            ("joint_init_changes", SceneJointInitChange),
            ("asset_swaps", SceneAssetSwapChange),
        ):
            raw_items = getattr(self, field_name)
            try:
                typed_items = tuple(raw_items)
            except TypeError as exc:
                raise ValueError(
                    f"{field_name} must contain {item_cls.__name__} values"
                ) from exc
            if any(not isinstance(item, item_cls) for item in typed_items):
                raise ValueError(
                    f"{field_name} must contain {item_cls.__name__} values"
                )
            if len({item.entity_uid for item in typed_items}) != len(typed_items):
                raise ValueError(f"{field_name} must contain unique entity UIDs")
            object.__setattr__(
                self,
                field_name,
                tuple(sorted(typed_items, key=lambda item: item.entity_uid)),
            )

    def _plain_dict(self) -> dict[str, object]:
        """Serialize canonical fields, omitting empty multi-modal channels for legacy IDs."""
        data: dict[str, object] = {
            "parent_scene_id": self.parent_scene_id,
            "seed": self.seed,
            "ordinal": self.ordinal,
            "pose_changes": self.pose_changes,
            "metadata": self.metadata,
        }
        if self.physics_changes:
            data["physics_changes"] = self.physics_changes
        if self.joint_init_changes:
            data["joint_init_changes"] = self.joint_init_changes
        if self.asset_swaps:
            data["asset_swaps"] = self.asset_swaps
        return data

    @property
    def variant_id(self) -> str:
        """Return a stable identity including geometry, source, seed, and ordinal.

        Returns:
            SHA-256 identity independent of Python hash randomization and
            temporary physical environment assignments.
        """
        return _variant_id(
            self.parent_scene_id,
            self.seed,
            self.ordinal,
            tuple(
                (change.entity_uid, change.arena_pose) for change in self.pose_changes
            ),
            self.metadata,
            physics_changes=tuple(
                change._canonical_tuple() for change in self.physics_changes
            ),
            joint_init_changes=tuple(
                change._canonical_tuple() for change in self.joint_init_changes
            ),
            asset_swaps=tuple(change._canonical_tuple() for change in self.asset_swaps),
        )
