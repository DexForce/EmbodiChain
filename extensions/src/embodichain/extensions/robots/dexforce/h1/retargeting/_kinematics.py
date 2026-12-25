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

from ._layout import NQ, PAD_RADIUS, ROOT_Q
from ._model import ARM_LINK, LEG_LINK, SCALE, SIDES, WAIST, Side, unit

__all__: list[str] = []


class Limb(NamedTuple):
    """G1 seed joints, H1 axes and segment offsets, and IK objective weights."""

    seed_joints: tuple[str, ...]
    axes: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    mid_weight: float
    rot_weight: float
    prior_weight: float


ARM = Limb(
    (
        "shoulder_pitch",
        "shoulder_roll",
        "shoulder_yaw",
        "elbow",
        "wrist_roll",
        "wrist_pitch",
        "wrist_yaw",
    ),
    np.eye(3)[[1, 0, 2, 1, 0, 1, 2]],
    np.array([0, 0, -ARM_LINK]),
    np.array([ARM_LINK, 0, 0]),
    mid_weight=0.52,
    rot_weight=0.0049,
    prior_weight=0.0009,
)
LEG = Limb(
    ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"),
    np.eye(3)[[1, 0, 2, 1, 1, 0]],
    np.array([0, 0, -LEG_LINK]),
    np.array([0, 0, -LEG_LINK]),
    mid_weight=0.038,
    rot_weight=0.0324,
    prior_weight=0.00028,
)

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
            @ Rotation.from_rotvec(q[:, ROOT_Q + i, None] * axis).as_matrix(),
        )
    return poses


def solve_limb(
    limb: Limb,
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
    axes, upper, lower = limb.axes, limb.upper, limb.lower
    mid_weight, rot_weight, prior_weight = (
        limb.mid_weight,
        limb.rot_weight,
        limb.prior_weight,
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
    columns = dict(zip(names, q[:, ROOT_Q:].T, strict=True))

    def seed(side: Side, limb: Limb) -> np.ndarray:
        return np.column_stack(
            [columns[f"{side.name}_{name}_joint"] for name in limb.seed_joints]
        )

    x = np.zeros((len(q), NQ))
    joints = x[:, ROOT_Q:]
    # G1 starts at the pelvis. Traverse its waist in reverse to root H1 at the torso.
    # The two H1 head joints have no G1 counterpart and stay neutral in this seed.
    waist = np.column_stack(
        [columns[f"waist_{axis}_joint"] for axis in ("pitch", "roll", "yaw")]
    )
    joints[:, WAIST] = np.clip(-waist, *bounds[WAIST].T)
    rt = rp @ Rotation.from_euler("ZXY", -joints[:, WAIST][:, ::-1]).as_matrix()
    x[:, 3:7] = Rotation.from_matrix(rt).as_quat()[:, [3, 0, 1, 2]]
    hip = (pelvis + rp @ np.array([0.0, 0.0, -0.1027])) * SCALE
    sole_offset = PAD_RADIUS - pads[:, 2].min() - 0.035 * SCALE
    hip[:, 2] += sole_offset
    x[:, :3] = (
        hip + rp @ np.array([0.0, 0.0, 0.156]) + rt @ np.array([0.0, 0.0, 0.2265])
    )
    feet, gaps, hands = [], [], []
    for side in SIDES:
        ankle, ra = p[f"{side.name}_ankle_roll_link"]
        # Preserve the lowest sole point through heel strike and toe-off.
        gap = ankle[:, 2] + (ra[:, 2] @ _G1_PADS.T).min(1) - 0.005
        target = SCALE * ankle
        target[:, 2] = SCALE * gap.clip(0) - ((ra[:, 2] @ pads.T).min(1) - PAD_RADIUS)
        feet.append(target)
        gaps.append(gap)
        knee = p[f"{side.name}_knee_link"][0] * SCALE + [0, 0, sole_offset]
        base = hip + rp @ np.array([0, side.sign * 0.136, 0])
        joints[:, side.leg] = solve_limb(
            LEG,
            seed(side, LEG),
            _local(rp, target - base),
            _local(rp, knee - base),
            rp.transpose(0, 2, 1) @ ra,
            bounds[side.leg],
        )
        shoulder = p[f"{side.name}_shoulder_roll_link"][0]
        elbow = p[f"{side.name}_elbow_link"][0]
        wrist, rw = p[f"{side.name}_wrist_yaw_link"]
        mid = ARM_LINK * unit(elbow - shoulder)
        end = mid + ARM_LINK * unit(wrist - elbow)
        hands.append(end)
        joints[:, side.arm] = solve_limb(
            ARM,
            seed(side, ARM),
            _local(rt, end),
            _local(rt, mid),
            rt.transpose(0, 2, 1) @ rw,
            bounds[side.arm],
        )
    return Targets(
        x, np.stack(feet, axis=1), np.stack(gaps, axis=1), np.stack(hands, axis=1)
    )
