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

"""Transfer the packaged G1 motion corpus to the 28-joint RP1."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from embodichain.data import get_data_path
from embodichain.data_pipeline.datasets.motion import MotionLibrary
from ..._motion import limit_rate, load_tracking_profile

__all__ = ["retarget_g1_library"]


def _vector(node: ET.Element, key: str) -> np.ndarray:
    return np.fromstring(node.attrib[key], sep=" ")


class _Leg:
    """Batched root-relative FK and sole support height for the two pinned assets."""

    def __init__(self, urdf: ET.Element, names: tuple[str, ...], side: str) -> None:
        self.indices = [
            names.index(f"{side}_{joint}_joint")
            for joint in (
                "hip_pitch",
                "hip_roll",
                "hip_yaw",
                "knee",
                "ankle_pitch",
                "ankle_roll",
            )
        ]
        self.chain = []
        for i in self.indices:
            joint = urdf.find(f"joint[@name='{names[i]}']")
            origin = joint.find("origin")
            axis = _vector(joint.find("axis"), "xyz")
            self.chain.append(
                (
                    _vector(origin, "xyz"),
                    Rotation.from_euler("xyz", _vector(origin, "rpy")).as_matrix(),
                    axis / np.linalg.norm(axis),
                )
            )
        self.sole = []
        for shape in urdf.findall(f"link[@name='{side}_ankle_roll_link']/collision"):
            primitive = shape.find("geometry")[0]
            origin = shape.find("origin")
            center = _vector(origin, "xyz")
            if primitive.tag == "cylinder":
                axis = Rotation.from_euler("xyz", _vector(origin, "rpy")).as_matrix()[
                    :, 2
                ]
                half = float(primitive.get("length")) / 2
            elif primitive.tag == "sphere":
                axis = np.zeros(3)
                half = 0.0
            else:
                raise ValueError(f"Unexpected foot geometry {primitive.tag}")
            self.sole.append((center, axis, half, float(primitive.get("radius"))))

    def forward(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = np.zeros((len(q), 3))
        rot = np.broadcast_to(np.eye(3), (len(q), 3, 3))
        origins, axes = [], []
        for angles, (offset, fixed, axis) in zip(q.T, self.chain, strict=True):
            pos = pos + rot @ offset
            rot = rot @ fixed
            origins.append(pos)
            axes.append(rot @ axis)
            rot = rot @ Rotation.from_rotvec(angles[:, None] * axis).as_matrix()
        axes = np.stack(axes, 1)
        jac = np.cross(axes, pos[:, None] - np.stack(origins, 1))
        return pos, rot, np.concatenate((jac, 0.12 * axes), axis=2)

    def bottom(self, up: np.ndarray, p: np.ndarray, r: np.ndarray) -> np.ndarray:
        local = (up[:, None] @ r)[:, 0]
        base = (up * p).sum(1)
        height = np.full(len(p), np.inf)
        for center, axis, half, radius in self.sole:
            z = local @ axis
            extent = half * np.abs(z) + radius * np.sqrt(np.maximum(0, 1 - z * z))
            height = np.minimum(height, base + local @ center - extent)
        return height


def _fit(
    leg: _Leg, seed: np.ndarray, bounds: np.ndarray, p: np.ndarray, r: np.ndarray
) -> np.ndarray:
    """Fit both ankle position and orientation with damping near straight knees."""
    x = seed.copy()
    for _ in range(4):
        pos, rot, jac = leg.forward(x)
        delta = Rotation.from_matrix(r @ rot.transpose(0, 2, 1)).as_rotvec()
        residual = np.concatenate((p - pos, 0.12 * delta), axis=1)
        normal = jac @ jac.transpose(0, 2, 1) + 0.0025 * np.eye(6)
        rhs = jac @ residual[..., None] + 0.0025 * (seed - x)[..., None]
        x = np.clip(
            x + np.linalg.solve(normal, rhs)[..., 0].clip(-0.25, 0.25), *bounds.T
        )
    return gaussian_filter1d(x, 0.65, axis=0)


def retarget_g1_library(source: Path, output: Path) -> Path:
    """Retarget each G1 clip independently, preserving frame order and airtime.

    Args:
        source: Directory produced by prepare_lafan1.py including the G1 URDF.
        output: Directory for a new RP1 motion archive. Existing motions are protected.

    Returns:
        The path to the 50 Hz RP1 archive in MotionLibrary format.
    """
    path = output / "motion.npz"
    if path.exists():
        raise FileExistsError(path)
    g1 = load_tracking_profile("unitree/g1")
    rp = load_tracking_profile("roboparty/rp1")
    original = ET.parse(source / "robot/g1_29dof_rev_1_0.urdf").getroot()
    target = ET.parse(get_data_path(rp.replay_asset)).getroot()
    library = MotionLibrary.from_npz(
        source / "motion.npz", g1.joint_names, quaternion_order="xyzw"
    )
    if library.fps != 50 or min(library.lengths.tolist()) < 2:
        raise ValueError("Expected 50 Hz G1 clips with at least two frames")
    columns = [g1.joint_names.index(n) for n in rp.joint_names]
    limits, signs = [], []
    for name in rp.joint_names:
        key = f"joint[@name='{name}']"
        a, b = original.find(key), target.find(key)
        dot = _vector(a.find("axis"), "xyz") @ _vector(b.find("axis"), "xyz")
        if abs(dot) < 0.95:
            raise ValueError(f"Incompatible joint axes for {name}")
        signs.append(np.sign(dot))
        limits.append([float(b.find("limit").get(k)) for k in ("lower", "upper")])
    bounds = np.asarray(limits)
    # Leave margin for float32 rounding after the per-clip rate projection.
    step_limit = (
        np.array([rp.drives["max_velocity"][n] for n in rp.joint_names])
        * 0.999
        / library.fps
    )
    legs = [
        (_Leg(original, g1.joint_names, side), _Leg(target, rp.joint_names, side))
        for side in ("left", "right")
    ]

    # Use the neutral sole reach to set one stride scale for every clip.
    def reach(leg: _Leg) -> float:
        p, r, _ = leg.forward(np.zeros((1, 6)))
        return -leg.bottom(np.array([[0.0, 0.0, 1.0]]), p, r)[0]

    scale = reach(legs[0][1]) / reach(legs[0][0])
    poses, velocities = [], []
    for start, length in zip(
        library.starts.tolist(), library.lengths.tolist(), strict=True
    ):
        clip = library.frame(torch.arange(start, start + length))
        pos = clip["pos"].numpy().astype(float) * scale
        src = clip["q"].numpy().astype(float)
        q = np.clip(src[:, columns] * signs, *bounds.T)
        up = clip["rot"].numpy()[:, 2].astype(float)
        low_src = low_dst = np.full(length, np.inf)
        for a, b in legs:
            p, r, _ = a.forward(src[:, a.indices])
            low_src = np.minimum(low_src, a.bottom(up, p, r))
            q[:, b.indices] = _fit(b, q[:, b.indices], bounds[b.indices], p * scale, r)
        q = limit_rate(q, step_limit)
        for _, b in legs:
            p, r, _ = b.forward(q[:, b.indices])
            low_dst = np.minimum(low_dst, b.bottom(up, p, r))
        clearance = np.maximum(0, pos[:, 2] + low_src * scale)
        pos[:, 2] = clearance - low_dst
        quat = Rotation.from_matrix(clip["rot"].numpy()).as_quat()
        poses.append(np.column_stack((pos, quat, q)).astype(np.float32))
        speeds = np.gradient(np.column_stack((pos, q)), 1 / library.fps, axis=0)
        velocities.append(
            np.column_stack((speeds[:, :3], clip["w"].numpy(), speeds[:, 3:])).astype(
                np.float32
            )
        )
    result = MotionLibrary(
        np.concatenate(poses),
        np.concatenate(velocities),
        library.lengths.tolist(),
        library.names,
        rp.joint_names,
        library.fps,
        quaternion_order="xyzw",
    )
    output.mkdir(parents=True, exist_ok=True)
    result.save_npz(path)
    return path
