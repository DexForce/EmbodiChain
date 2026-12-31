# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Composable declarative spatial constraints and multi-modal variant sampling.

Core owns these domain-agnostic spatial constraint primitives, bounded
rejection sampling, and multi-modal variant application helpers. Concrete
scenes in ``embodichain.extensions.scenes`` declare domain constraints and
parameter ranges using these contracts rather than duplicating rejection loops.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .cfg import SceneExpansionCfg
from .contracts import (
    SceneAssetSwapChange,
    SceneJointInitChange,
    ScenePhysicsChange,
    ScenePoseChange,
    SceneVariant,
    _identifier,
)
from .source import FixedSceneCandidateSource

if TYPE_CHECKING:
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.scene import SceneFragment

__all__ = [
    "ConstrainedExpansionSpec",
    "EntityPlacementSpec",
    "MinPairwiseClearance",
    "PlanarBoxExclusion",
    "PlanarCircleExclusion",
    "PlanarRegionConstraint",
    "apply_scene_variant_extras",
    "apply_scene_variant_to_fragment",
    "sample_constrained_variants",
]


def _yaw_pose_matrix(
    x: float, y: float, z: float, yaw_rad: float
) -> tuple[tuple[float, ...], ...]:
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    return (
        (c, -s, 0.0, float(x)),
        (s, c, 0.0, float(y)),
        (0.0, 0.0, 1.0, float(z)),
        (0.0, 0.0, 0.0, 1.0),
    )


def _rotated_half_extents(
    half_extents_xy: tuple[float, float], yaw_rad: float
) -> tuple[float, float]:
    """Return the axis-aligned XY half-extents of a box rotated by ``yaw_rad``."""
    hx, hy = float(half_extents_xy[0]), float(half_extents_xy[1])
    c = abs(math.cos(float(yaw_rad)))
    s = abs(math.sin(float(yaw_rad)))
    return (c * hx + s * hy, s * hx + c * hy)


@dataclass(frozen=True)
class PlanarRegionConstraint:
    """Axis-aligned XY sampling domain in local arena coordinates.

    Args:
        bounds_min_xy: Lower ``(x_min, y_min)`` corner in metres.
        bounds_max_xy: Upper ``(x_max, y_max)`` corner in metres.
        margin_m: Nonnegative inward safety margin applied around entity
            footprints.
    """

    bounds_min_xy: tuple[float, float]
    bounds_max_xy: tuple[float, float]
    margin_m: float = 0.0

    def __post_init__(self) -> None:
        if len(self.bounds_min_xy) != 2 or len(self.bounds_max_xy) != 2:
            raise ValueError("PlanarRegionConstraint bounds must be 2D (x, y) tuples")
        lo = (float(self.bounds_min_xy[0]), float(self.bounds_min_xy[1]))
        hi = (float(self.bounds_max_xy[0]), float(self.bounds_max_xy[1]))
        margin = float(self.margin_m)
        if not all(math.isfinite(v) for v in (*lo, *hi, margin)):
            raise ValueError("PlanarRegionConstraint values must be finite")
        if lo[0] > hi[0] or lo[1] > hi[1]:
            raise ValueError(
                "PlanarRegionConstraint requires bounds_min_xy <= bounds_max_xy"
            )
        if margin < 0.0:
            raise ValueError("PlanarRegionConstraint margin_m must be nonnegative")
        object.__setattr__(self, "bounds_min_xy", lo)
        object.__setattr__(self, "bounds_max_xy", hi)
        object.__setattr__(self, "margin_m", margin)

    def effective_bounds(
        self, half_extents_xy: tuple[float, float]
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return valid center ``((x_lo, y_lo), (x_hi, y_hi))`` for an entity."""
        hx, hy = float(half_extents_xy[0]), float(half_extents_xy[1])
        x_lo = self.bounds_min_xy[0] + hx + self.margin_m
        x_hi = self.bounds_max_xy[0] - hx - self.margin_m
        y_lo = self.bounds_min_xy[1] + hy + self.margin_m
        y_hi = self.bounds_max_xy[1] - hy - self.margin_m
        return (x_lo, y_lo), (x_hi, y_hi)

    def contains(
        self, x: float, y: float, half_extents_xy: tuple[float, float] = (0.0, 0.0)
    ) -> bool:
        """Return ``True`` when the entity footprint lies within this region."""
        (x_lo, y_lo), (x_hi, y_hi) = self.effective_bounds(half_extents_xy)
        return x_lo <= x <= x_hi and y_lo <= y <= y_hi


@dataclass(frozen=True)
class PlanarBoxExclusion:
    """Axis-aligned XY keep-out box (e.g. door sweep or fixture footprint)."""

    bounds_min_xy: tuple[float, float]
    bounds_max_xy: tuple[float, float]
    margin_m: float = 0.0

    def __post_init__(self) -> None:
        if len(self.bounds_min_xy) != 2 or len(self.bounds_max_xy) != 2:
            raise ValueError("PlanarBoxExclusion bounds must be 2D (x, y) tuples")
        lo = (float(self.bounds_min_xy[0]), float(self.bounds_min_xy[1]))
        hi = (float(self.bounds_max_xy[0]), float(self.bounds_max_xy[1]))
        margin = float(self.margin_m)
        if not all(math.isfinite(v) for v in (*lo, *hi, margin)):
            raise ValueError("PlanarBoxExclusion values must be finite")
        if lo[0] > hi[0] or lo[1] > hi[1]:
            raise ValueError(
                "PlanarBoxExclusion requires bounds_min_xy <= bounds_max_xy"
            )
        if margin < 0.0:
            raise ValueError("PlanarBoxExclusion margin_m must be nonnegative")
        object.__setattr__(self, "bounds_min_xy", lo)
        object.__setattr__(self, "bounds_max_xy", hi)
        object.__setattr__(self, "margin_m", margin)

    def violates(
        self, x: float, y: float, half_extents_xy: tuple[float, float] = (0.0, 0.0)
    ) -> bool:
        """Return ``True`` if the entity footprint intersects this keep-out box."""
        hx = float(half_extents_xy[0]) + self.margin_m
        hy = float(half_extents_xy[1]) + self.margin_m
        return not (
            x + hx < self.bounds_min_xy[0]
            or x - hx > self.bounds_max_xy[0]
            or y + hy < self.bounds_min_xy[1]
            or y - hy > self.bounds_max_xy[1]
        )


@dataclass(frozen=True)
class PlanarCircleExclusion:
    """Circular XY keep-out zone (e.g. obstacle-free robot spawn pad)."""

    center_xy: tuple[float, float]
    radius_m: float

    def __post_init__(self) -> None:
        if len(self.center_xy) != 2:
            raise ValueError("PlanarCircleExclusion center_xy must be a 2D tuple")
        cx, cy = float(self.center_xy[0]), float(self.center_xy[1])
        r = float(self.radius_m)
        if not all(math.isfinite(v) for v in (cx, cy, r)) or r < 0.0:
            raise ValueError(
                "PlanarCircleExclusion requires finite center_xy and nonnegative radius_m"
            )
        object.__setattr__(self, "center_xy", (cx, cy))
        object.__setattr__(self, "radius_m", r)

    def violates(
        self,
        x: float,
        y: float,
        half_extents_xy: tuple[float, float] = (0.0, 0.0),
        *,
        yaw_rad: float | None = None,
    ) -> bool:
        """Return ``True`` if the entity footprint intrudes within ``radius_m`` of ``center_xy``."""
        hx, hy = float(half_extents_xy[0]), float(half_extents_xy[1])
        if yaw_rad is not None:
            dx = self.center_xy[0] - float(x)
            dy = self.center_xy[1] - float(y)
            c = math.cos(float(yaw_rad))
            s = math.sin(float(yaw_rad))
            local_x = c * dx + s * dy
            local_y = -s * dx + c * dy
            nearest_dx = max(abs(local_x) - hx, 0.0)
            nearest_dy = max(abs(local_y) - hy, 0.0)
            return math.hypot(nearest_dx, nearest_dy) < self.radius_m
        footprint_r = math.hypot(hx, hy)
        return math.hypot(x - self.center_xy[0], y - self.center_xy[1]) < (
            self.radius_m + footprint_r
        )


def _point_to_obb_distance_2d(
    px: float, py: float, cx: float, cy: float, hx: float, hy: float, yaw: float
) -> float:
    dx = px - cx
    dy = py - cy
    c = math.cos(yaw)
    s = math.sin(yaw)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    return math.hypot(max(abs(lx) - hx, 0.0), max(abs(ly) - hy, 0.0))


def _obb_corners_2d(
    cx: float, cy: float, hx: float, hy: float, yaw: float
) -> tuple[tuple[float, float], ...]:
    c = math.cos(yaw)
    s = math.sin(yaw)
    ux, uy = c * hx, s * hx
    vx, vy = -s * hy, c * hy
    return (
        (cx + ux + vx, cy + uy + vy),
        (cx + ux - vx, cy + uy - vy),
        (cx - ux + vx, cy - uy + vy),
        (cx - ux - vx, cy - uy - vy),
    )


def _obbs_overlap_2d(
    x1: float,
    y1: float,
    hx1: float,
    hy1: float,
    yaw1: float,
    x2: float,
    y2: float,
    hx2: float,
    hy2: float,
    yaw2: float,
    *,
    strict_interior: bool = False,
    eps: float = 1e-12,
) -> bool:
    dx = x2 - x1
    dy = y2 - y1
    c1, s1 = math.cos(yaw1), math.sin(yaw1)
    c2, s2 = math.cos(yaw2), math.sin(yaw2)
    u1x, u1y = c1, s1
    v1x, v1y = -s1, c1
    u2x, u2y = c2, s2
    v2x, v2y = -s2, c2
    for ax, ay in ((u1x, u1y), (v1x, v1y), (u2x, u2y), (v2x, v2y)):
        dist = abs(dx * ax + dy * ay)
        r1 = hx1 * abs(u1x * ax + u1y * ay) + hy1 * abs(v1x * ax + v1y * ay)
        r2 = hx2 * abs(u2x * ax + u2y * ay) + hy2 * abs(v2x * ax + v2y * ay)
        if strict_interior:
            if dist >= r1 + r2 - eps:
                return False
        elif dist > r1 + r2:
            return False
    return True


def _obb_distance_2d(
    x1: float,
    y1: float,
    hx1: float,
    hy1: float,
    yaw1: float,
    x2: float,
    y2: float,
    hx2: float,
    hy2: float,
    yaw2: float,
) -> float:
    if _obbs_overlap_2d(x1, y1, hx1, hy1, yaw1, x2, y2, hx2, hy2, yaw2):
        return 0.0
    best = math.inf
    for px, py in _obb_corners_2d(x1, y1, hx1, hy1, yaw1):
        d = _point_to_obb_distance_2d(px, py, x2, y2, hx2, hy2, yaw2)
        if d < best:
            best = d
    for px, py in _obb_corners_2d(x2, y2, hx2, hy2, yaw2):
        d = _point_to_obb_distance_2d(px, py, x1, y1, hx1, hy1, yaw1)
        if d < best:
            best = d
    return best


@dataclass(frozen=True)
class MinPairwiseClearance:
    """Minimum pairwise clearance enforced between placed movable entities.

    Args:
        clearance_m: Nonnegative minimum separation beyond entity footprints.
        metric: ``"aabb"`` checks axis-aligned half-extent separation;
            ``"euclidean"`` checks exact oriented-box edge-to-edge distance when
            ``yaw_rad_1`` and ``yaw_rad_2`` are supplied, or conservative
            circumradius (half-diagonal) separation otherwise.
    """

    clearance_m: float
    metric: Literal["aabb", "euclidean"] = "euclidean"

    def __post_init__(self) -> None:
        clearance = float(self.clearance_m)
        if not math.isfinite(clearance) or clearance < 0.0:
            raise ValueError("clearance_m must be finite and nonnegative")
        if self.metric not in ("aabb", "euclidean"):
            raise ValueError("metric must be 'aabb' or 'euclidean'")
        object.__setattr__(self, "clearance_m", clearance)

    def violates(
        self,
        x1: float,
        y1: float,
        half_xy_1: tuple[float, float],
        x2: float,
        y2: float,
        half_xy_2: tuple[float, float],
        *,
        yaw_rad_1: float | None = None,
        yaw_rad_2: float | None = None,
    ) -> bool:
        """Return ``True`` if two entity placements violate the clearance rule."""
        if self.metric == "aabb":
            return abs(x1 - x2) < (
                half_xy_1[0] + half_xy_2[0] + self.clearance_m
            ) and abs(y1 - y2) < (half_xy_1[1] + half_xy_2[1] + self.clearance_m)
        if yaw_rad_1 is not None and yaw_rad_2 is not None:
            if _obbs_overlap_2d(
                x1,
                y1,
                half_xy_1[0],
                half_xy_1[1],
                yaw_rad_1,
                x2,
                y2,
                half_xy_2[0],
                half_xy_2[1],
                yaw_rad_2,
                strict_interior=True,
            ):
                return True
            if self.clearance_m == 0.0:
                return False
            return (
                _obb_distance_2d(
                    x1,
                    y1,
                    half_xy_1[0],
                    half_xy_1[1],
                    yaw_rad_1,
                    x2,
                    y2,
                    half_xy_2[0],
                    half_xy_2[1],
                    yaw_rad_2,
                )
                < self.clearance_m
            )
        r1 = math.hypot(half_xy_1[0], half_xy_1[1])
        r2 = math.hypot(half_xy_2[0], half_xy_2[1])
        return math.hypot(x1 - x2, y1 - y2) < (r1 + r2 + self.clearance_m)


@dataclass(frozen=True)
class EntityPlacementSpec:
    """Declarative placement specification for one movable scene entity.

    Args:
        entity_uid: Stable physical entity UID.
        nominal_pos: Fallback nominal ``(x, y, z)`` position in local arena frame.
        half_extents_xy: Planar half-extents ``(hx, hy)`` in metres.
        region: Optional entity-specific :class:`PlanarRegionConstraint` overriding
            ``ConstrainedExpansionSpec.default_region``.
        yaw_range_rad: Inclusive ``(min_yaw, max_yaw)`` sampling range in radians.
        exclusions: Optional entity-specific exclusions in addition to scene-wide
            exclusions.
        ignore_global_exclusions: If ``True``, skip scene-wide exclusions for this
            entity (useful when the entity itself defines a dynamic exclusion pad).
        dynamic_exclusion_half_extents_xy: When set, after this entity is placed
            at ``(x, y)``, subsequent entities in the same variant cannot overlap
            the box ``[x - ex, x + ex] x [y - ey, y + ey]``.
        participates_in_pairwise_clearance: Whether this entity is checked against
            ``MinPairwiseClearance`` with other placed entities.
        height_fn: Optional callback ``(x, y) -> z`` evaluating surface height on
            non-flat terrain meshes.
        fallback_pos: Optional fallback ``(x, y, z)`` if rejection sampling exhausts
            attempts; defaults to ``nominal_pos``.
    """

    entity_uid: str
    nominal_pos: tuple[float, float, float]
    half_extents_xy: tuple[float, float] = (0.0, 0.0)
    region: PlanarRegionConstraint | None = None
    yaw_range_rad: tuple[float, float] = (-math.pi, math.pi)
    exclusions: tuple[PlanarBoxExclusion | PlanarCircleExclusion, ...] = ()
    ignore_global_exclusions: bool = False
    dynamic_exclusion_half_extents_xy: tuple[float, float] | None = None
    participates_in_pairwise_clearance: bool = True
    height_fn: Callable[[float, float], float] | None = None
    fallback_pos: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        _identifier(self.entity_uid, "entity_uid")
        if len(self.nominal_pos) != 3:
            raise ValueError("nominal_pos must be a 3D (x, y, z) tuple")
        pos = tuple(float(v) for v in self.nominal_pos)
        if not all(math.isfinite(v) for v in pos):
            raise ValueError("nominal_pos must contain finite values")
        hx, hy = float(self.half_extents_xy[0]), float(self.half_extents_xy[1])
        if not (math.isfinite(hx) and math.isfinite(hy)) or hx < 0.0 or hy < 0.0:
            raise ValueError("half_extents_xy must be finite and nonnegative")
        y0, y1 = float(self.yaw_range_rad[0]), float(self.yaw_range_rad[1])
        if not (math.isfinite(y0) and math.isfinite(y1)) or y0 > y1:
            raise ValueError("yaw_range_rad must be finite with min <= max")
        object.__setattr__(self, "nominal_pos", pos)
        object.__setattr__(self, "half_extents_xy", (hx, hy))
        object.__setattr__(self, "yaw_range_rad", (y0, y1))
        if self.fallback_pos is not None:
            fb = tuple(float(v) for v in self.fallback_pos)
            if len(fb) != 3 or not all(math.isfinite(v) for v in fb):
                raise ValueError("fallback_pos must be a finite 3D tuple")
            object.__setattr__(self, "fallback_pos", fb)
        if self.dynamic_exclusion_half_extents_xy is not None:
            ex, ey = (
                float(self.dynamic_exclusion_half_extents_xy[0]),
                float(self.dynamic_exclusion_half_extents_xy[1]),
            )
            if not (math.isfinite(ex) and math.isfinite(ey)) or ex < 0.0 or ey < 0.0:
                raise ValueError(
                    "dynamic_exclusion_half_extents_xy must be finite and nonnegative"
                )
            object.__setattr__(self, "dynamic_exclusion_half_extents_xy", (ex, ey))


@dataclass(frozen=True)
class ConstrainedExpansionSpec:
    """Complete declarative expansion specification consumed by core sampling.

    Args:
        scene_id: Registered scene identifier.
        placements: Ordered movable entities to sample per variant.
        default_region: Default XY sampling domain when an entity omits ``region``.
        exclusions: Scene-wide keep-out boxes or circles.
        pairwise_clearance: Optional pairwise separation constraint between entities.
        physics_ranges: Mapping ``entity_uid -> {param_name: (low, high)}`` matching
            :attr:`SceneExpansionPresetSpec.physics_ranges`.
        joint_init_ranges: Mapping ``entity_uid -> {joint_name: (low, high)}``
            matching :attr:`SceneExpansionPresetSpec.joint_init_ranges`.
        asset_swap_slots: Mapping ``entity_uid -> (candidate_assets...)`` matching
            :attr:`SceneExpansionPresetSpec.asset_swap_slots`.
        max_attempts_per_entity: Bounded rejection attempts per entity per variant.
        metadata: Immutable provenance entries attached to every emitted variant.
    """

    scene_id: str
    placements: tuple[EntityPlacementSpec, ...]
    default_region: PlanarRegionConstraint | None = None
    exclusions: tuple[PlanarBoxExclusion | PlanarCircleExclusion, ...] = ()
    pairwise_clearance: MinPairwiseClearance | None = None
    physics_ranges: Mapping[str, Mapping[str, tuple[float, float]]] = field(
        default_factory=dict
    )
    joint_init_ranges: Mapping[str, Mapping[str, tuple[float, float]]] = field(
        default_factory=dict
    )
    asset_swap_slots: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    max_attempts_per_entity: int = 64
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _identifier(self.scene_id, "scene_id")
        if self.max_attempts_per_entity < 1:
            raise ValueError("max_attempts_per_entity must be >= 1")
        uids = [p.entity_uid for p in self.placements]
        if len(set(uids)) != len(uids):
            raise ValueError("placements must contain unique entity UIDs")


def _sample_range(
    rng: np.random.Generator, bounds: tuple[float, float], name: str
) -> float:
    low, high = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(low) and math.isfinite(high)) or low > high:
        raise ValueError(f"Invalid range {bounds!r} for {name}")
    if low == high:
        return low
    return float(rng.uniform(low, high))


def sample_constrained_variants(
    spec: ConstrainedExpansionSpec,
    *,
    seed: int = 0,
    candidate_count: int = 16,
) -> FixedSceneCandidateSource:
    """Deterministically sample bounded multi-modal variants honoring all constraints.

    Args:
        spec: Declarative spatial constraints and multi-modal parameter ranges.
        seed: Nonnegative deterministic RNG seed.
        candidate_count: Positive number of candidate variants to generate.

    Returns:
        :class:`FixedSceneCandidateSource` carrying pose, physics, joint-init,
        and asset-swap channels on each immutable :class:`SceneVariant`.
    """
    if candidate_count < 1:
        raise ValueError("candidate_count must be >= 1")
    rng = np.random.default_rng(int(seed))
    movable_uids = tuple(p.entity_uid for p in spec.placements)
    variants: list[SceneVariant] = []

    for ordinal in range(int(candidate_count)):
        placed: list[
            tuple[float, float, tuple[float, float], tuple[float, float], float]
        ] = []
        dynamic_exclusions: list[PlanarBoxExclusion] = []
        pose_changes: list[ScenePoseChange] = []
        failed_entity: str | None = None

        for entity in spec.placements:
            region = entity.region or spec.default_region
            if region is None:
                raise ValueError(
                    f"Entity {entity.entity_uid!r} has neither entity.region nor default_region"
                )
            active_exclusions: list[PlanarBoxExclusion | PlanarCircleExclusion] = [
                *entity.exclusions,
                *dynamic_exclusions,
            ]
            if not entity.ignore_global_exclusions:
                active_exclusions.extend(spec.exclusions)

            def _is_valid(
                cand_x: float,
                cand_y: float,
                cand_half: tuple[float, float],
                cand_yaw: float,
            ) -> bool:
                if not region.contains(cand_x, cand_y, cand_half):
                    return False
                for excl in active_exclusions:
                    if isinstance(excl, PlanarCircleExclusion):
                        if excl.violates(
                            cand_x,
                            cand_y,
                            entity.half_extents_xy,
                            yaw_rad=cand_yaw,
                        ):
                            return False
                    elif excl.violates(cand_x, cand_y, cand_half):
                        return False
                if (
                    entity.participates_in_pairwise_clearance
                    and spec.pairwise_clearance is not None
                    and any(
                        (
                            spec.pairwise_clearance.violates(
                                cand_x,
                                cand_y,
                                entity.half_extents_xy,
                                px,
                                py,
                                porig_half,
                                yaw_rad_1=cand_yaw,
                                yaw_rad_2=pyaw,
                            )
                            if spec.pairwise_clearance.metric == "euclidean"
                            else spec.pairwise_clearance.violates(
                                cand_x, cand_y, cand_half, px, py, phalf
                            )
                        )
                        for px, py, phalf, porig_half, pyaw in placed
                    )
                ):
                    return False
                return True

            chosen: tuple[float, float, float, float, tuple[float, float]] | None = None
            yaw_lo, yaw_hi = entity.yaw_range_rad
            for _attempt in range(spec.max_attempts_per_entity):
                yaw = (
                    float(rng.uniform(yaw_lo, yaw_hi))
                    if yaw_lo < yaw_hi
                    else float(yaw_lo)
                )
                rot_half = _rotated_half_extents(entity.half_extents_xy, yaw)
                (x_lo, y_lo), (x_hi, y_hi) = region.effective_bounds(rot_half)
                if x_lo > x_hi or y_lo > y_hi:
                    if yaw_lo == yaw_hi:
                        break
                    continue
                x = float(rng.uniform(x_lo, x_hi)) if x_lo < x_hi else x_lo
                y = float(rng.uniform(y_lo, y_hi)) if y_lo < y_hi else y_lo
                if not _is_valid(x, y, rot_half, yaw):
                    continue
                z = (
                    float(entity.height_fn(x, y))
                    if entity.height_fn is not None
                    else float(entity.nominal_pos[2])
                )
                chosen = (x, y, z, yaw, rot_half)
                break

            if chosen is None:
                fallback = entity.fallback_pos or entity.nominal_pos
                fb_yaw = 0.0 if yaw_lo <= 0.0 <= yaw_hi else float(yaw_lo)
                fb_half = _rotated_half_extents(entity.half_extents_xy, fb_yaw)
                if _is_valid(float(fallback[0]), float(fallback[1]), fb_half, fb_yaw):
                    fb_z = (
                        float(entity.height_fn(float(fallback[0]), float(fallback[1])))
                        if entity.height_fn is not None
                        else float(fallback[2])
                    )
                    chosen = (
                        float(fallback[0]),
                        float(fallback[1]),
                        fb_z,
                        fb_yaw,
                        fb_half,
                    )
                else:
                    failed_entity = entity.entity_uid
                    break

            cx, cy, cz, cyaw, chalf = chosen
            if entity.participates_in_pairwise_clearance:
                placed.append((cx, cy, chalf, entity.half_extents_xy, cyaw))
            if entity.dynamic_exclusion_half_extents_xy is not None:
                ex, ey = _rotated_half_extents(
                    entity.dynamic_exclusion_half_extents_xy, cyaw
                )
                dynamic_exclusions.append(
                    PlanarBoxExclusion(
                        bounds_min_xy=(cx - ex, cy - ey),
                        bounds_max_xy=(cx + ex, cy + ey),
                    )
                )

            pose_changes.append(
                ScenePoseChange(
                    entity_uid=entity.entity_uid,
                    arena_pose=_yaw_pose_matrix(cx, cy, cz, cyaw),
                )
            )

        if failed_entity is not None:
            continue

        physics_changes: list[ScenePhysicsChange] = []
        for uid in sorted(spec.physics_ranges):
            params = spec.physics_ranges[uid]
            if not params:
                continue
            kwargs: dict[str, float] = {}
            for key in sorted(params):
                if key not in (
                    "mass",
                    "static_friction",
                    "dynamic_friction",
                    "restitution",
                ):
                    raise ValueError(
                        f"Unsupported physics_ranges parameter {key!r} for {uid!r}"
                    )
                kwargs[key] = _sample_range(rng, params[key], f"{uid}.{key}")
            if kwargs:
                physics_changes.append(ScenePhysicsChange(entity_uid=uid, **kwargs))

        joint_init_changes: list[SceneJointInitChange] = []
        for uid in sorted(spec.joint_init_ranges):
            joints = spec.joint_init_ranges[uid]
            if not joints:
                continue
            sampled_joints = tuple(
                (
                    joint_name,
                    _sample_range(rng, joints[joint_name], f"{uid}.{joint_name}"),
                )
                for joint_name in sorted(joints)
            )
            joint_init_changes.append(
                SceneJointInitChange(entity_uid=uid, joint_qpos=sampled_joints)
            )

        asset_swaps: list[SceneAssetSwapChange] = []
        for uid in sorted(spec.asset_swap_slots):
            pool_choices = tuple(spec.asset_swap_slots[uid])
            if not pool_choices:
                continue
            selected = str(pool_choices[int(rng.integers(0, len(pool_choices)))])
            asset_swaps.append(
                SceneAssetSwapChange(
                    entity_uid=uid,
                    asset_pool=uid,
                    selected_asset=selected,
                )
            )

        variants.append(
            SceneVariant(
                parent_scene_id=spec.scene_id,
                seed=int(seed),
                ordinal=len(variants),
                pose_changes=tuple(pose_changes),
                metadata=spec.metadata,
                physics_changes=tuple(physics_changes),
                joint_init_changes=tuple(joint_init_changes),
                asset_swaps=tuple(asset_swaps),
            )
        )

    if not variants:
        raise RuntimeError(
            f"Constrained expansion sampling exhausted for scene {spec.scene_id!r}: "
            "no candidate satisfied all placement bounds, exclusions, and clearances."
        )

    exp_cfg = SceneExpansionCfg(
        seed=int(seed),
        max_candidates=max(1, len(variants)),
        movable_entity_ids=movable_uids,
    )
    return FixedSceneCandidateSource.from_variants(
        exp_cfg,
        spec.scene_id,
        variants,
        metadata=spec.metadata,
    )


def apply_scene_variant_to_fragment(
    fragment: SceneFragment,
    variant: SceneVariant,
    *,
    joint_order_by_uid: Mapping[str, Sequence[str]] | None = None,
) -> SceneFragment:
    """Return a copy of ``fragment`` updated with pose, physics, and joint changes.

    Args:
        fragment: Source :class:`SceneFragment`.
        variant: Validated :class:`SceneVariant` proposal.
        joint_order_by_uid: Optional full ordered joint-name lists per
            articulation UID used when applying ``joint_init_changes`` onto an
            :class:`ArticulationCfg` that does not already declare
            ``init_qpos_joint_names``.

    Returns:
        Updated copy of ``fragment`` with original anchors preserved.
    """
    from scipy.spatial.transform import Rotation

    from embodichain.lab.sim.cfg import ArticulationCfg, RigidBodyPhysicsCfg
    from embodichain.lab.sim.scene import SceneFragment as _SceneFragment

    cloned_entities = [deepcopy(cfg) for cfg in fragment.entities]
    by_uid = {cfg.uid: cfg for cfg in cloned_entities}

    for pose_change in variant.pose_changes:
        cfg = by_uid.get(pose_change.entity_uid)
        if cfg is None:
            raise ValueError(
                f"Variant pose change references unknown entity {pose_change.entity_uid!r}"
            )
        mat = np.asarray(pose_change.arena_pose, dtype=np.float64)
        cfg.init_pos = tuple(float(v) for v in mat[:3, 3])
        euler_deg = Rotation.from_matrix(mat[:3, :3]).as_euler("XYZ", degrees=True)
        cfg.init_rot = tuple(float(v) for v in euler_deg)
        if hasattr(cfg, "init_local_pose"):
            cfg.init_local_pose = None

    for phys_change in variant.physics_changes:
        cfg = by_uid.get(phys_change.entity_uid)
        if cfg is None:
            raise ValueError(
                f"Variant physics change references unknown entity {phys_change.entity_uid!r}"
            )
        base_attrs = (
            cfg.attrs.to_dict() if getattr(cfg, "attrs", None) is not None else {}
        )
        merged = deepcopy(base_attrs)
        if phys_change.mass is not None:
            mass_props = dict(merged.get("mass_props") or {})
            mass_props["mass"] = float(phys_change.mass)
            merged["mass_props"] = mass_props
        if (
            phys_change.static_friction is not None
            or phys_change.dynamic_friction is not None
            or phys_change.restitution is not None
        ):
            mat_props = dict(merged.get("material_props") or {})
            if phys_change.static_friction is not None:
                mat_props["static_friction"] = float(phys_change.static_friction)
            if phys_change.dynamic_friction is not None:
                mat_props["dynamic_friction"] = float(phys_change.dynamic_friction)
            if phys_change.restitution is not None:
                mat_props["restitution"] = float(phys_change.restitution)
            merged["material_props"] = mat_props
        cfg.attrs = RigidBodyPhysicsCfg.from_dict(merged)

    joint_orders = dict(joint_order_by_uid or {})
    for joint_change in variant.joint_init_changes:
        cfg = by_uid.get(joint_change.entity_uid)
        if cfg is None or not isinstance(cfg, ArticulationCfg):
            raise ValueError(
                f"Variant joint change requires an ArticulationCfg for {joint_change.entity_uid!r}"
            )
        patch = dict(joint_change.joint_qpos)
        if cfg.init_qpos_joint_names is not None:
            names = list(cfg.init_qpos_joint_names)
            values = (
                [float(v) for v in cfg.init_qpos]
                if cfg.init_qpos is not None
                else [0.0] * len(names)
            )
        elif joint_change.entity_uid in joint_orders:
            names = list(joint_orders[joint_change.entity_uid])
            values = (
                [float(v) for v in cfg.init_qpos]
                if cfg.init_qpos is not None and len(cfg.init_qpos) == len(names)
                else [0.0] * len(names)
            )
        else:
            raise ValueError(
                f"Cannot apply partial joint_init_changes to {joint_change.entity_uid!r} "
                "without ArticulationCfg.init_qpos_joint_names or joint_order_by_uid."
            )
        unknown_joints = sorted(set(patch) - set(names))
        if unknown_joints:
            raise ValueError(
                f"Variant joint change for {joint_change.entity_uid!r} references "
                f"unknown joints: {unknown_joints}"
            )
        for jname, jval in patch.items():
            values[names.index(jname)] = float(jval)
        cfg.init_qpos = values
        cfg.init_qpos_joint_names = names

    return _SceneFragment(cloned_entities, anchors=deepcopy(dict(fragment.anchors)))


def _preflight_variant_extras(
    sim: SimulationManager,
    variants: Sequence[SceneVariant],
    *,
    env_ids: Sequence[int],
    baseline: Any | None = None,
) -> tuple[
    Any | None,
    Any | None,
    dict[str, Any],
    dict[str, Any],
    list[tuple[Any, int, list[int], list[float], str]],
]:
    """Validate all physics, joint, and asset-swap channels before any write."""
    import torch

    from embodichain.lab.sim.scene.physics import capture_rigid_physics
    from embodichain.lab.sim.scene.query import SceneView

    rows = [int(i) for i in env_ids]
    if len(rows) != len(variants):
        raise ValueError("One variant is required for each selected row.")
    if len(set(rows)) != len(rows) or any(i < 0 or i >= sim.num_envs for i in rows):
        raise ValueError("env_ids must contain unique valid environment rows.")

    physics_by_uid: dict[str, list[tuple[int, ScenePhysicsChange]]] = {}
    joints_by_uid: dict[str, list[tuple[int, SceneJointInitChange]]] = {}

    for row_idx, variant in enumerate(variants):
        if not isinstance(variant, SceneVariant):
            raise TypeError("variants must contain SceneVariant objects")
        if variant.asset_swaps:
            swapped = [swap.entity_uid for swap in variant.asset_swaps]
            raise ValueError(
                f"Live variant application does not support asset_swaps ({swapped}); "
                "rebuild the scene with swapped assets instead."
            )
        for phys_change in variant.physics_changes:
            if phys_change.restitution is not None:
                raise ValueError(
                    f"Live rigid physics updates do not support restitution for "
                    f"{phys_change.entity_uid!r}."
                )
            if (
                phys_change.static_friction is not None
                and phys_change.dynamic_friction is not None
                and not math.isclose(
                    phys_change.static_friction,
                    phys_change.dynamic_friction,
                    rel_tol=0.0,
                    abs_tol=1e-6,
                )
            ):
                raise ValueError(
                    f"Live rigid physics updates use a single friction coefficient and "
                    f"cannot represent distinct static_friction={phys_change.static_friction} "
                    f"and dynamic_friction={phys_change.dynamic_friction} for "
                    f"{phys_change.entity_uid!r}."
                )
            physics_by_uid.setdefault(phys_change.entity_uid, []).append(
                (row_idx, phys_change)
            )
        for joint_change in variant.joint_init_changes:
            joints_by_uid.setdefault(joint_change.entity_uid, []).append(
                (row_idx, joint_change)
            )

    view = None
    resolved_baseline = baseline
    mass_scale: dict[str, torch.Tensor] = {}
    friction: dict[str, torch.Tensor] = {}
    if physics_by_uid:
        uids = tuple(sorted(physics_by_uid))
        view = SceneView(sim, env_ids=tuple(rows))
        if resolved_baseline is None:
            resolved_baseline = capture_rigid_physics(view, uids)
        base_mass_by_uid = {
            uid: masses for uid, masses, _, _ in resolved_baseline.bodies
        }
        base_fric_by_uid = {uid: frics for uid, _, _, frics in resolved_baseline.bodies}
        for uid, entries in physics_by_uid.items():
            scales = [1.0] * len(rows)
            frics = list(base_fric_by_uid[uid])
            has_mass = False
            has_fric = False
            for row_idx, change in entries:
                if change.mass is not None:
                    base_m = float(base_mass_by_uid[uid][row_idx])
                    scales[row_idx] = float(change.mass) / base_m
                    has_mass = True
                target_fric = (
                    change.static_friction
                    if change.static_friction is not None
                    else change.dynamic_friction
                )
                if target_fric is not None:
                    frics[row_idx] = float(target_fric)
                    has_fric = True
            if has_mass:
                mass_scale[uid] = torch.tensor(
                    scales, dtype=torch.float32, device=sim.device
                )
            if has_fric:
                friction[uid] = torch.tensor(
                    frics, dtype=torch.float32, device=sim.device
                )

    joint_writes: list[tuple[Any, int, list[int], list[float], str]] = []
    if joints_by_uid:
        available_artics = set(sim.get_articulation_uid_list())
        for uid in sorted(joints_by_uid):
            if uid not in available_artics:
                raise ValueError(
                    f"Variant joint_init_changes references unknown articulation {uid!r}"
                )
            art = sim.get_articulation(uid)
            if art is None:
                raise ValueError(
                    f"Variant joint_init_changes articulation {uid!r} is unavailable"
                )
            joint_names = list(art.joint_names)
            for row_idx, change in joints_by_uid[uid]:
                env_id = rows[row_idx]
                j_ids: list[int] = []
                j_vals: list[float] = []
                for jname, jval in change.joint_qpos:
                    if jname not in joint_names:
                        raise ValueError(
                            f"Articulation {uid!r} has no joint {jname!r}; "
                            f"available: {joint_names}"
                        )
                    j_ids.append(joint_names.index(jname))
                    j_vals.append(float(jval))
                joint_writes.append((art, env_id, j_ids, j_vals, uid))

    return view, resolved_baseline, mass_scale, friction, joint_writes


def apply_scene_variant_extras(
    sim: SimulationManager,
    variants: Sequence[SceneVariant],
    *,
    env_ids: Sequence[int],
) -> dict[str, tuple[str, ...]]:
    """Apply live physics and joint-initialization channels from ``variants``.

    Complements :func:`apply_scene_variants` (which writes rigid poses) by
    preflighting every physics and joint target across the batch, then applying
    ``physics_changes`` through :mod:`embodichain.lab.sim.scene.physics` and
    ``joint_init_changes`` through :meth:`Articulation.set_qpos` on the
    selected environment rows.

    Args:
        sim: Prepared caller-owned :class:`SimulationManager`.
        variants: One :class:`SceneVariant` per environment row in ``env_ids``.
        env_ids: Unique selected environment indices.

    Returns:
        Dictionary ``{"physics": (uids...), "joints": (uids...)}`` naming only
        the entities actually written in each channel.
    """
    import torch

    from embodichain.lab.sim.scene.physics import apply_rigid_physics

    view, baseline, mass_scale, friction, joint_writes = _preflight_variant_extras(
        sim, variants, env_ids=env_ids
    )

    applied_physics: tuple[str, ...] = ()
    if view is not None and baseline is not None and (mass_scale or friction):
        apply_rigid_physics(
            view,
            baseline,
            mass_scale=mass_scale or None,
            friction=friction or None,
        )
        applied_physics = tuple(sorted(set(mass_scale) | set(friction)))

    applied_joints: list[str] = []
    if joint_writes:
        for art, env_id, j_ids, j_vals, uid in joint_writes:
            qpos = torch.tensor([j_vals], dtype=torch.float32, device=sim.device)
            art.set_qpos(qpos, joint_ids=j_ids, env_ids=[env_id], target=False)
            if uid not in applied_joints:
                applied_joints.append(uid)
        if hasattr(sim, "sync_render_state"):
            sim.sync_render_state()

    return {
        "physics": applied_physics,
        "joints": tuple(sorted(applied_joints)),
    }
