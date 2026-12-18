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

"""Generate open-hand templates from joint limits and fingertip FK."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from embodichain.compute.geometry.dexterous import DexterousHand

from ._proposals import _pose, _unit
from .config import DexterousHandCfg, DexterousPreshapeCfg

__all__ = []


def _pad_frame(
    hand: DexterousHand, cfg: DexterousHandCfg, start: np.ndarray, stroke: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Estimate an extra contact frame from the opposing pads during closure."""
    groups = cfg.required_tip_groups
    if len(groups) != 2 or len(groups[0]) != 1:
        return None
    fingers = {f.tip: f for f in cfg.fingers}
    pads = []
    for link in (*groups[0], *groups[1]):
        finger = fingers[link]
        if finger.pad_normal is None:
            return None
        normal = _unit(finger.pad_normal)
        vertices = hand.meshes[link].vertices
        if finger.min_projection_m is not None:
            projection = vertices @ _unit(finger.tip_axis)
            vertices = vertices[projection >= finger.min_projection_m]
        if not len(vertices):
            return None
        # Use the inner third of the pad to avoid the back of the distal link.
        depth = vertices @ normal
        center = vertices[depth >= np.quantile(depth, 2 / 3)].mean(0)
        pads.append((hand.idx[link], center, normal))

    frame = _pose(cfg.palm_from_contact_frame)
    # Evaluate the nominal closing arc in one FK call. This is an anchor
    # estimate only, independent of the object and of the final contact solve.
    poses = hand.kin.fk(np.linspace(start, start + stroke, 65))
    points = np.stack(
        [poses[:, i, :3, :3] @ p + poses[:, i, :3, 3] for i, p, _ in pads], 1
    )
    normals = np.stack([poses[:, i, :3, :3] @ n for i, _, n in pads], 1)
    # Use the two nearest opposing fingers at most. Far fingers can miss
    # a compact object even when the opposed contacts are well aligned.
    distance = np.linalg.norm(points[:, 1:] - points[:, :1], axis=2)
    neighbors = np.argsort(distance, axis=1)[:, :2] + 1
    rows = np.arange(len(poses))[:, None]
    other = points[rows, neighbors].mean(1)
    delta = other - points[:, 0]
    inward = normals[:, 0] - normals[rows, neighbors].mean(1)

    def unit(v: np.ndarray) -> np.ndarray:
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-10)

    x = unit(unit(delta) + unit(inward))
    y = unit(np.cross(frame[:3, 2], x))
    width = np.sum(delta * x, axis=1)
    valid = (
        (width > 0)
        & (np.sum(delta * inward, axis=1) > 0)
        & (np.linalg.norm(y, axis=1) > 0.99)
    )
    if not valid.any():
        return None
    error = abs(width - (cfg.min_span_m + cfg.max_span_m) / 2)
    i = int(np.argmin(np.where(valid, error, np.inf)))
    axes = np.column_stack([x[i], y[i], np.cross(x[i], y[i])])
    angles = Rotation.from_matrix(frame[:3, :3] @ axes.T).as_euler("yxz")[[1, 0, 2]]
    center = (points[i, 0] + other[i]) / 2
    return center - frame[:3, 3], angles - np.mean(
        [cfg.rotation_min_rad, cfg.rotation_max_rad], 0
    )


def _expand_preshapes(
    hand: DexterousHand, cfg: DexterousHandCfg
) -> tuple[DexterousPreshapeCfg, ...]:
    """Expand each opposition sweep once, before object-dependent sampling."""
    result = []
    names = hand.kin.active_names
    for recipe in cfg.preshapes:
        joint = recipe.sample_joint
        if joint is None:
            result.append(recipe)
            continue
        if joint not in names or set(recipe.closing_direction) != set(names):
            raise ValueError("Specify a known sample_joint and all closing directions")
        if type(recipe.sample_count) is not int or recipe.sample_count < 1:
            raise ValueError("sample_count must be a positive integer")
        if recipe.jitter or any(recipe.offset_m) or any(recipe.rotation_rad):
            raise ValueError(
                "Sampled preshapes use the hand calibration without template overrides"
            )
        direction = np.array([recipe.closing_direction[j] for j in names], float)
        fixed = {j for j, d in zip(names, direction) if d == 0 and j != joint}
        index = names.index(joint)
        if direction[index] or set(recipe.pregrasp_qpos) != fixed:
            raise ValueError(
                "Fix only the unsampled zero-stroke joints in pregrasp_qpos"
            )
        low, high = hand.kin.limits.T
        start = np.where(direction < 0, high, low)
        for j, q in recipe.pregrasp_qpos.items():
            start[names.index(j)] = q
        if not np.isfinite([*start, high[index]]).all() or low[index] >= high[index]:
            raise ValueError(
                "Open-hand sampling requires finite limits and nonzero sweep"
            )
        # Scan one coordinate without enumerating combinations of finger angles.
        n = max(181, recipe.sample_count)
        grid = np.tile(start, (n, 1))
        grid[:, index] = np.linspace(low[index], high[index], n)
        clear = np.flatnonzero(~hand.self_collision_mask(grid))
        if not len(clear):
            raise ValueError("No collision-free sampled open posture")
        count = min(len(clear), recipe.sample_count)
        slots = (
            np.linspace(0, len(clear) - 1, count).round().astype(int)
            if count > 1
            else [len(clear) // 2]
        )
        stroke = direction.copy()
        for group, finger in zip(hand.groups, cfg.fingers, strict=True):
            stroke[group] *= finger.travel
        for slot in slots:
            q = grid[clear[slot]]
            template = DexterousPreshapeCfg(
                pregrasp_qpos=dict(zip(names, q.tolist(), strict=True)),
                closing_direction=recipe.closing_direction.copy(),
            )
            result.append(template)
            anchor = _pad_frame(hand, cfg, q, stroke)
            if anchor is not None:
                pinch = template.copy()
                pinch.offset_m = tuple(anchor[0].tolist())
                pinch.rotation_rad = tuple(anchor[1].tolist())
                result.append(pinch)
    return tuple(result)
