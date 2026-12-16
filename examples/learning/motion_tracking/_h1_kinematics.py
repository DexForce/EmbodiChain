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

"""Kinematics specific to LAFAN1's 29-DoF Unitree G1 and the 31-DoF DexForce H1."""

from __future__ import annotations

from typing import NamedTuple
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

__all__: list[str] = []

# H1 joint columns in the torso-rooted DexUni model, excluding the floating base.
_ARMS = (slice(2, 9), slice(9, 16))
_LEGS = (slice(19, 25), slice(25, 31))
_SCALE = 0.640 / 0.654162  # Ratio of neutral hip-to-ankle lengths.
_G1_PADS = np.array(
    [
        [-0.05, 0.025, -0.03],
        [-0.05, -0.025, -0.03],
        [0.12, 0.03, -0.03],
        [0.12, -0.03, -0.03],
    ]
)


class Targets(NamedTuple):
    """H1 MuJoCo poses and world-space targets for scoring a whole clip."""

    poses: np.ndarray
    ankles: np.ndarray
    clearance: np.ndarray
    wrists_from_shoulders: np.ndarray


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-8)


def _forward_g1(
    model: ET.Element, q: np.ndarray, names: tuple[str, ...]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Follow the actuated G1 chains from the pelvis using named joint columns."""
    poses = {"pelvis": (q[:, :3], Rotation.from_quat(q[:, 3:7]).as_matrix())}
    joints = {j.get("name"): j for j in model.iterfind("joint")}
    for i, name in enumerate(names):
        j = joints[name]
        parent = j.find("parent").attrib["link"]
        pos, rot = poses[parent]
        origin = j.find("origin")
        offset = np.fromstring(origin.attrib["xyz"], sep=" ")
        rpy = np.fromstring(origin.attrib["rpy"], sep=" ")
        axis = np.fromstring(j.find("axis").attrib["xyz"], sep=" ")
        child = j.find("child").attrib["link"]
        poses[child] = (
            pos + rot @ offset,
            rot
            @ Rotation.from_euler("xyz", rpy).as_matrix()
            @ Rotation.from_rotvec(q[:, 7 + i, None] * axis).as_matrix(),
        )
    return poses


def _solve_limb(
    seed: np.ndarray,
    goal: np.ndarray,
    bend: np.ndarray,
    orientation: np.ndarray,
    bounds: np.ndarray,
) -> np.ndarray:
    """Batched damped least squares with an active-bound correction per frame.

    The first three axes intersect at the hip or shoulder. The fourth moves
    the endpoint about the knee or elbow. Distal axes only change orientation.
    """
    frames, dof = seed.shape
    arm = dof == 7
    axes = np.eye(3)[[1, 0, 2, 1, 0, 1, 2] if arm else [1, 0, 2, 1, 1, 0]]
    upper = np.array([0, 0, -0.256 if arm else -0.32])
    lower = np.array([0.256, 0, 0] if arm else [0, 0, -0.32])
    mid_weight, rot_weight, prior_weight = (
        (0.52, 0.0049, 0.0009) if arm else (0.038, 0.0324, 0.00028)
    )
    prior = seed.clip(*bounds.T)
    q = prior.copy()
    identity = np.eye(dof)
    converged = np.zeros(frames, dtype=bool)
    for _ in range(9):
        local = (
            Rotation.from_rotvec((q[..., None] * axes).reshape(-1, 3))
            .as_matrix()
            .reshape(frames, dof, 3, 3)
        )
        rot = np.broadcast_to(np.eye(3), (frames, 3, 3))
        world_axes = np.empty((frames, dof, 3))
        for i, axis in enumerate(axes):
            world_axes[:, i] = rot @ axis
            rot = rot @ local[:, i]
            if i == 2:
                mid = rot @ upper
            if i == 3:
                end = mid + rot @ lower
        # Store transposed Jacobians for batched normal equations.
        je = np.zeros_like(world_axes)
        jm = np.zeros_like(world_axes)
        je[:, :3] = np.cross(world_axes[:, :3], end[:, None])
        jm[:, :3] = np.cross(world_axes[:, :3], mid[:, None])
        je[:, 3] = np.cross(world_axes[:, 3], end - mid)
        error = Rotation.from_matrix(orientation @ rot.transpose(0, 2, 1)).as_rotvec()
        h = (
            je @ je.transpose(0, 2, 1)
            + mid_weight * (jm @ jm.transpose(0, 2, 1))
            + rot_weight * (world_axes @ world_axes.transpose(0, 2, 1))
            + (prior_weight + 0.00018) * identity
        )
        g = (
            je @ (goal - end)[..., None]
            + mid_weight * (jm @ (bend - mid)[..., None])
            + rot_weight * (world_axes @ error[..., None])
            + prior_weight * (prior - q)[..., None]
        )
        dq = np.linalg.solve(h, g)[..., 0]
        constrained = (q + dq).clip(*bounds.T) - q
        active = abs(constrained - dq) > 1e-8
        if active.any():
            fixed = np.where(active, constrained, 0.0)
            rhs = g[..., 0] - (h @ fixed[..., None])[..., 0]
            h = np.where(active[:, :, None] | active[:, None, :], identity, h)
            dq = np.linalg.solve(h, np.where(active, fixed, rhs)[..., None])[..., 0]
        scale = 0.95 * np.minimum(
            1.0, 0.20 / abs(dq).max(axis=1, keepdims=True).clip(1e-8)
        )
        q = np.where(converged[:, None], q, (q + scale * dq).clip(*bounds.T))
        converged |= (dq**2).sum(axis=1) < 1e-10
        if converged.all():
            break
    return q


def _local(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("nji,nj->ni", r, v)


def transfer(
    g1: ET.Element,
    qpos: np.ndarray,
    names: tuple[str, ...],
    bounds: np.ndarray,
    pads: np.ndarray,
) -> Targets:
    """Move G1 pelvis trajectories to H1 torso poses and fit each limb."""
    q = qpos.astype(np.float64)
    q[:, :2] -= q[0, :2].copy()
    p = _forward_g1(g1, q, names)
    pelvis, rp = p["pelvis"]
    x = np.zeros((len(q), 38))
    joints = x[:, 7:]
    # Waist chains run in opposite directions. The two head joints start neutral.
    joints[:, 16:19] = np.clip(-q[:, [21, 20, 19]], *bounds[16:19].T)
    rt = rp @ Rotation.from_euler("ZXY", -joints[:, [18, 17, 16]]).as_matrix()
    x[:, 3:7] = Rotation.from_matrix(rt).as_quat()[:, [3, 0, 1, 2]]
    hip = (pelvis + rp @ np.array([0.0, 0.0, -0.1027])) * _SCALE
    sole_offset = 0.041 - 0.035 * _SCALE
    hip[:, 2] += sole_offset
    x[:, :3] = (
        hip + rp @ np.array([0.0, 0.0, 0.156]) + rt @ np.array([0.0, 0.0, 0.2265])
    )
    feet, gaps, hands = [], [], []
    for i, side in enumerate(("left", "right")):
        ankle, ra = p[f"{side}_ankle_roll_link"]
        # Preserve the lowest sole point through heel strike and toe-off.
        gap = ankle[:, 2] + (ra[:, 2] @ _G1_PADS.T).min(1) - 0.005
        target = _SCALE * ankle
        target[:, 2] = _SCALE * gap.clip(0) - ((ra[:, 2] @ pads.T).min(1) - 0.005)
        feet.append(target)
        gaps.append(gap)
        knee = p[f"{side}_knee_link"][0] * _SCALE + [0, 0, sole_offset]
        base = hip + rp @ np.array([0, (1 - 2 * i) * 0.136, 0])
        joints[:, _LEGS[i]] = _solve_limb(
            q[:, 7 + 6 * i : 13 + 6 * i],
            _local(rp, target - base),
            _local(rp, knee - base),
            rp.transpose(0, 2, 1) @ ra,
            bounds[_LEGS[i]],
        )
        shoulder = p[f"{side}_shoulder_roll_link"][0]
        elbow = p[f"{side}_elbow_link"][0]
        wrist, rw = p[f"{side}_wrist_yaw_link"]
        mid = 0.256 * _unit(elbow - shoulder)
        end = mid + 0.256 * _unit(wrist - elbow)
        hands.append(end)
        joints[:, _ARMS[i]] = _solve_limb(
            q[:, 22 + 7 * i : 29 + 7 * i],
            _local(rt, end),
            _local(rt, mid),
            rt.transpose(0, 2, 1) @ rw,
            bounds[_ARMS[i]],
        )
    return Targets(
        x, np.stack(feet, axis=1), np.stack(gaps, axis=1), np.stack(hands, axis=1)
    )
