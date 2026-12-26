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

"""Swept collision checks on the stored float32 trajectory, independent of training."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from embodichain.compute.trajectory._constraints import limit_rate

__all__: list[str] = []


def collision_model(path: Path, root: str, capsule_length: str) -> mj.MjModel:
    """Compile the collision-only URDF with a free joint, preserving link names."""
    doc = ET.parse(path).getroot()
    for tag in doc.findall("mujoco"):
        doc.remove(tag)
    for link in doc.findall("link"):
        for v in link.findall("visual"):
            link.remove(v)
    for mesh in doc.iter("mesh"):
        mesh.set("filename", str((path.parent / mesh.attrib["filename"]).resolve()))
    if capsule_length == "total":
        # Newton uses tip-to-tip capsule lengths in this convention.
        for c in doc.iter("capsule"):
            length = float(c.attrib["length"]) - 2 * float(c.attrib["radius"])
            if length <= 0:
                raise ValueError("Invalid total capsule length")
            c.set("length", str(length))
    ET.SubElement(
        ET.SubElement(doc, "mujoco"),
        "compiler",
        strippath="false",
        fusestatic="false",
        discardvisual="true",
    )
    ET.SubElement(doc, "link", name="world")
    free = ET.SubElement(doc, "joint", name="floating_root", type="floating")
    ET.SubElement(free, "parent", link="world")
    ET.SubElement(free, "child", link=root)
    spec = mj.MjSpec.from_string(ET.tostring(doc, encoding="unicode"))
    spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.01])
    return spec.compile()


def swept(x: np.ndarray) -> np.ndarray:
    """Insert the three 200 Hz subframes between consecutive 50 Hz poses."""
    block = np.empty((4 * len(x) - 3, x.shape[1]), np.float64)
    block[::4] = x
    for j in (1, 2, 3):
        block[j::4] = x[:-1] + (j / 4) * (x[1:] - x[:-1])
    block[:, 3:7] /= np.linalg.norm(block[:, 3:7], axis=1, keepdims=True)
    return block


class Projector:
    """Project self contacts along relative point Jacobians, retaining root travel."""

    def __init__(
        self,
        model: mj.MjModel,
        joints: tuple[str, ...],
        limits: tuple[float, ...],
        escape: dict[int, int],
    ) -> None:
        self.model = model
        self.escape = escape
        self.data = mj.MjData(model)
        self.order = np.array([int(model.joint(n).qposadr[0]) for n in joints])
        if sorted(self.order) != list(range(7, model.nq)):
            raise ValueError("Unexpected floating joint order")
        self.bounds = model.jnt_range[self.order - 6].T + np.array([[1e-4], [-1e-4]])
        self.rates = np.array(limits) * 0.999 / 50
        self.jac = np.empty((2, 3, model.nv))
        self.columns = np.r_[0, 1, 2, 4, 5, 6, 3, self.order]
        self.velocity_indices = self.order - 1

    def inspect(
        self, x: np.ndarray, repair: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return floor depth, self penetration and a correction for each sample."""
        m, d = self.model, self.data
        floor = np.zeros(len(x))
        depth = np.zeros(len(x))
        correction = np.zeros_like(x[:, 7:])
        states = np.empty_like(x, dtype=np.float64)
        states[:, self.columns] = x
        for i, pose in enumerate(states):
            d.qpos[:] = pose
            mj.mj_fwdPosition(m, d)
            for c in d.contact:
                if c.dist >= 0:
                    continue
                b0, b1 = m.geom_bodyid[c.geom]
                if not b0 or not b1:
                    floor[i] = max(floor[i], -c.dist)
                    continue
                depth[i] = max(depth[i], -c.dist)
                if repair:
                    mj.mj_jac(m, d, self.jac[0], None, c.pos, b0)
                    mj.mj_jac(m, d, self.jac[1], None, c.pos, b1)
                    row = (c.frame[:3] @ (self.jac[1] - self.jac[0]))[
                        self.velocity_indices
                    ]
                    residual = 0.0006 - c.dist - row @ correction[i]
                    if residual > 0:
                        correction[i] += row * (residual / (row @ row + 1e-6))
        return floor, depth, correction

    def refine(self, poses: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Check every swept sample; repair local conflicts without altering timing."""
        x = np.asarray(poses, dtype=np.float64).copy()
        if not np.isfinite(x).all() or (np.linalg.norm(x[:, 3:7], axis=1) < 1e-6).any():
            raise ValueError("Non-finite or degenerate IK solution")
        q = x[:, 3:7]
        q[1:] *= np.cumprod(np.where((q[:-1] * q[1:]).sum(1) < 0, -1, 1))[:, None]
        q[:] /= np.linalg.norm(q, axis=1, keepdims=True)
        joints = x[:, 7:]
        joints[:] = limit_rate(joints.clip(*self.bounds), self.rates)
        # Only recheck intervals adjacent to modified joints.
        index = np.arange(len(x) * 4 - 3)
        floors = np.zeros(len(index))
        depths = np.zeros(len(index))
        weight = (index % 4) / 4
        for attempt in range(130):
            stored = x.astype(np.float32)
            block = swept(stored)
            floor, depth, delta = self.inspect(block[index], True)
            floors[index], depths[index] = floor, depth
            if depths.max() <= 0.0001:
                break
            active = index[depth > 0.00005]
            left = active // 4
            right = np.minimum(left + 1, len(x) - 1)
            w = weight[active, None]
            shift = np.zeros_like(joints)
            step = delta[depth > 0.00005].clip(-0.15, 0.15)
            np.add.at(shift, left, (1 - w) * step)
            np.add.at(shift, right, w * step)
            count = np.zeros(len(x))
            np.add.at(count, left, 1 - w[:, 0])
            np.add.at(count, right, w[:, 0])
            shift /= np.maximum(1.0, count[:, None])
            shift += 0.30 * gaussian_filter1d(shift, 1.0, axis=0, mode="nearest")
            if attempt in (6, 12, 19, 27):
                # Opposing contact normals can trap a limb on the wrong side of
                # a collider. Retry from both neighbours of a widening window.
                radius = (attempt // 3) + 1
                ids = np.flatnonzero(maximum_filter1d(count, 2 * radius + 1) > 0)
                before = joints[np.maximum(0, ids - radius)]
                after = joints[np.minimum(len(x) - 1, ids + radius)]
                shift[ids] = 0.65 * ((before + after) * 0.5 - joints[ids])
            shift = shift.clip(-0.16, 0.16)
            if attempt >= 32 and attempt % 8 == 0:
                # A swept crossing may have feasible endpoints on opposite
                # sides. Retract only coordinates with a contact Jacobian in
                # this interval toward their common zero calibration.
                mask = maximum_filter1d(abs(shift) > 1e-6, 21, axis=0)
                taper = gaussian_filter1d(mask.astype(float), 4, axis=0)
                shift = (-joints * taper * 0.4).clip(-0.16, 0.16)
                # Rotate a trapped shoulder away from the sagittal plane.
                # The rig supplies the sign; a leg-only conflict has zero mask.
                for axis, sign in self.escape.items():
                    shift[:, axis] = sign * 0.65 * taper[:, axis]
            update = limit_rate((joints + shift).clip(*self.bounds), self.rates)
            changed = (update.astype(np.float32) != stored[:, 7:]).any(axis=1)
            joints[:] = update
            touch = changed[:-1] | changed[1:]
            index = np.flatnonzero(
                np.r_[np.repeat(touch, 4), changed[-1]] | (depths > 0.0001)
            )
        if depths.max() > 0.0001:
            raise ValueError(
                f"Residual swept self penetration {depths.max()*1000:.3f} mm"
            )
        # Raise both endpoints of every penetrating interval. Never pull down
        # aerial frames, including hands and knees during floor routines.
        lift = maximum_filter1d(floors, 7, mode="nearest")[::4]
        if lift.max() > 0:
            lift = np.maximum(lift, gaussian_filter1d(lift, 1.2))
            stored[:, 2] += np.where(lift > 0, lift + 0.00001, 0.0)
        return stored, dict(
            projection_passes=attempt,
            self_penetration_m=float(depths.max()),
            floor_lift_m=float(lift.max()),
            peak_joint_speed=float(abs(np.diff(stored[:, 7:], axis=0)).max() * 50),
        )
