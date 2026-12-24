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

"""Contact-frame proposals and aligned hand postures."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from embodichain.compute.geometry.dexterous import DexterousHand, GraspTarget
from .config import DexterousGraspPoseGeneratorCfg, DexterousHandCfg

__all__ = []


def _unit(v: np.ndarray) -> np.ndarray:
    x = np.asarray(v, float)
    if x.shape != (3,) or not np.isfinite(x).all() or np.linalg.norm(x) < 1e-9:
        raise ValueError("Expected a finite nonzero direction of shape (3,)")
    return x / np.linalg.norm(x)


def _pose(value: np.ndarray) -> np.ndarray:
    x = np.asarray(value, float)
    if (
        x.shape != (4, 4)
        or not np.isfinite(x).all()
        or not np.allclose(x[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
        or not np.allclose(x[:3, :3].T @ x[:3, :3], np.eye(3), atol=1e-6, rtol=0)
        or np.linalg.det(x[:3, :3]) < 0
    ):
        raise ValueError("Expected a finite, proper 4x4 rigid transform")
    return x


@dataclass(frozen=True)
class _Template:
    start: np.ndarray
    change: np.ndarray
    jitter: np.ndarray


def _templates(hand: DexterousHand, cfg: DexterousHandCfg) -> list[_Template]:
    kin = hand.kin
    names = kin.active_names
    if cfg.palm_link != kin.root or not cfg.preshapes:
        raise ValueError(
            "Specify the fixed URDF root as palm_link and at least one preshape"
        )
    _pose(cfg.palm_from_tcp)
    _pose(cfg.palm_from_contact_frame)
    if not 0 < cfg.min_span_m < cfg.max_span_m < np.inf:
        raise ValueError("Expected ordered positive finite antipodal span bounds")
    lower, upper, jitter = np.asarray(
        [cfg.rotation_min_rad, cfg.rotation_max_rad, cfg.offset_jitter_m], float
    )
    if (
        lower.shape != (3,)
        or not np.isfinite([lower, upper, jitter]).all()
        or (upper < lower).any()
        or (jitter < 0).any()
    ):
        raise ValueError("Invalid palm rotation ranges or offset jitter")
    travel = np.zeros(len(names))
    for f, g in zip(cfg.fingers, hand.groups, strict=True):
        _unit(f.tip_axis)
        if f.pad_normal is not None:
            _unit(f.pad_normal)
        if f.min_projection_m is not None and not np.isfinite(f.min_projection_m):
            raise ValueError("Invalid fingertip region")
        if not (
            -1 <= f.min_pad_cosine <= 1
            and 0 < f.travel < np.inf
            and 0 <= f.preload_scale < np.inf
        ):
            raise ValueError("Invalid pad cosine, group travel or preload scale")
        travel[g] = f.travel
    result = []
    for template in cfg.preshapes:
        adjustments = np.asarray([template.offset_m, template.rotation_rad], float)
        if adjustments.shape != (2, 3) or not np.isfinite(adjustments).all():
            raise ValueError("Expected finite XYZ preshape offsets and rotations")
        if (
            set(template.pregrasp_qpos) != set(names)
            or set(template.closing_direction) != set(names)
            or not set(template.jitter) <= set(names)
        ):
            raise ValueError(
                "Each preshape must cover exactly the named independent joints"
            )
        start = np.array([template.pregrasp_qpos[j] for j in names], float)
        direction = np.array([template.closing_direction[j] for j in names], float)
        jitter = np.array([template.jitter.get(j, 0.0) for j in names], float)
        if np.any(jitter < 0) or np.any(direction[travel == 0] != 0):
            raise ValueError(
                "Jitter must be nonnegative and ungrouped joints must be fixed"
            )
        change = direction * travel
        if any(not np.any(change[g]) for g in hand.groups):
            raise ValueError("Each closing group needs nonzero travel")
        # All URDF couplings are affine, so checking extrema covers the jitter box.
        end = start + change
        kin.expand(
            np.stack((start - jitter, start + jitter, end - jitter, end + jitter))
        )
        result.append(_Template(start, change, jitter))
    return result


@dataclass(frozen=True, slots=True)
class _Variant:
    direction_id: int
    roll: float
    pose: np.ndarray
    approach: np.ndarray
    alignment: float


def _roll_angles(cfg: DexterousGraspPoseGeneratorCfg) -> np.ndarray:
    """Include the nominal approach for odd counts, without repeating a full turn."""
    n, limit = cfg.approach_direction_samples, cfg.approach_deviation_angle
    if n == 1 or limit == 0:
        return np.zeros(1)
    if limit == np.pi:
        return np.arange(n) * (2 * np.pi / n)
    return np.linspace(-limit, limit, n)


def _variants(
    axis: np.ndarray,
    midpoint: np.ndarray,
    frames: list[tuple[int, np.ndarray, np.ndarray]],
    rolls: np.ndarray,
    palm_rotation: np.ndarray,
    offset: np.ndarray,
    palm_approach: np.ndarray,
) -> Iterator[_Variant]:
    """Pivot the complete calibrated hand around the line through the pair."""
    distinct: dict[tuple[float, ...], _Variant] = {}
    for direction_id, direction, normal in frames:
        tangent = np.cross(normal, axis)
        for angle in rolls:
            # Apply the roll in the pair frame, before the shared hand alignment.
            c, s = np.cos(angle), np.sin(angle)
            z = c * normal - s * tangent
            y = c * tangent + s * normal
            pose = np.eye(4)
            rotation = np.column_stack((axis, y, z)) @ palm_rotation
            pose[:3, :3] = rotation
            pose[:3, 3] = midpoint - rotation @ offset
            approach = rotation @ palm_approach
            variant = _Variant(
                direction_id,
                float(angle),
                pose,
                approach,
                float(np.clip(approach @ direction, -1.0, 1.0)),
            )
            if len(frames) == 1:
                yield variant
                continue
            # Coincident projections can have very different alignment errors.
            # Match against the best request before the angular acceptance check.
            key = tuple(z.round(12))
            if key not in distinct or variant.alignment > distinct[key].alignment:
                distinct[key] = variant
    yield from distinct.values()


def _proposals(
    target: GraspTarget,
    pairs: np.ndarray,
    hand: DexterousHandCfg,
    cfg: DexterousGraspPoseGeneratorCfg,
    directions: np.ndarray,
    region: np.ndarray | None,
    *,
    top_down: bool = False,
) -> Iterator[tuple[int, int, float, Iterator[_Variant]]]:
    """Draw a pair and hand alignment once, then stream its approach variants."""
    center = target.bounds.mean(0)
    mids = pairs.mean(1)
    axes = pairs[:, 1] - pairs[:, 0]
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    # Explicit direction sets replace the automatic side/top split.
    automatic = directions.ndim == 1
    side = automatic and cfg.side_axis is not None and not top_down
    directions = np.atleast_2d(directions)
    side_axis = _unit(cfg.side_axis) if side else None
    dist = np.linalg.norm(mids - center, axis=1)
    eligible = np.zeros(len(axes), dtype=bool)
    # Avoid materializing the product of all mesh pairs and all directions.
    for direction in directions:
        ref = side_axis if side else direction
        lengths = np.linalg.norm(np.cross(ref, axes), axis=1)
        eligible |= lengths >= np.cos(np.pi / 4) if top_down else lengths > 1.0e-8
    if region is not None:
        projection = target.mesh.vertices @ region
        eligible &= mids @ region > 0.5 * (projection.min() + projection.max())
    if cfg.center_radius_m is not None:
        eligible &= dist <= cfg.center_radius_m
    valid = np.flatnonzero(eligible)
    if not len(valid):
        return
    rng = np.random.default_rng([cfg.seed, int(top_down)])
    count = cfg.proposal_count
    if automatic and cfg.include_top_down:
        count = (count + int(not top_down)) // 2
    selected = rng.choice(valid, count, replace=len(valid) < count)
    calibration = np.asarray(hand.palm_from_contact_frame)
    jitter = np.asarray(hand.offset_jitter_m)
    scale = np.linalg.norm(np.ptp(target.bounds, axis=0)) * 0.5
    rolls = _roll_angles(cfg)
    for i, index in enumerate(selected):
        template_id = i % len(hand.preshapes)
        template = hand.preshapes[template_id]
        x = axes[index]
        frames = []
        for j, direction in enumerate(directions):
            z = np.cross(side_axis, x) if side else direction - (x @ direction) * x
            length = np.linalg.norm(z)
            if length > 1.0e-8:
                frames.append((j, direction, z / length))
        angles = (
            rng.uniform(hand.rotation_min_rad, hand.rotation_max_rad)
            + template.rotation_rad
        )
        rotation = (
            calibration[:3, :3].T
            @ Rotation.from_euler("yxz", angles[[1, 0, 2]]).as_matrix()
        )
        offset = calibration[:3, 3] + template.offset_m + rng.uniform(-jitter, jitter)
        yield template_id, int(index), dist[index] / scale, _variants(
            x, mids[index], frames, rolls, rotation, offset, calibration[:3, 2]
        )
