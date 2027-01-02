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

"""Colour image of the Kuka-Allegro scene from a fixed camera.

By default the arm, the hand and the object are drawn as soft disks over a
fixed picture of the table, so the image has a gradient with respect to the
joint positions and the object pose. Each disk is evaluated on a square window
of pixels around its centre and the windows are summed into the image. A
deployment that configures a scene camera reads the image from the renderer
instead; that image carries no gradient.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation._diff_kuka import (
    KUKA_URDF,
    DiffKukaAllegroEnv,
    rotate,
)

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffKukaAllegroCameraEnv", "KukaCamera"]

_SIZE = 64
_PIXELS = _SIZE * _SIZE
#: Table top centre and half extents in the arena frame, in metres.
_TABLE_CENTRE: tuple[float, float, float] = (-0.55, 0.0, 0.255)
_TABLE_HALF: tuple[float, float] = (0.4, 0.75)


def _splat(
    disks: torch.Tensor, colors: torch.Tensor, offsets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Accumulate soft disks on the pixels of a square window around each centre.

    Args:
        disks: Centre column and row, radius and blending weight of each disk in
            pixels, shaped ``(B, D, 4)``.
        colors: Colour of each disk shaped ``(D, 3)``.
        offsets: Pixel offsets of the window shaped ``(W, 2)``.

    Returns:
        Coverage ``(B, P)``, summed weight ``(B, P)`` and weighted colour
        ``(B, P, 3)`` of every pixel.
    """
    batch = disks.shape[0]
    u, v, radius, weight = (x[..., None] for x in disks.unbind(dim=-1))
    column = u.detach().floor().long() + offsets[:, 0]
    row = v.detach().floor().long() + offsets[:, 1]
    inside = (column >= 0) & (column < _SIZE) & (row >= 0) & (row < _SIZE)
    dx = column.float() + 0.5 - u
    dy = row.float() + 0.5 - v
    reach = radius + 0.8
    square = dx * dx + dy * dy
    ramp = ((reach - torch.sqrt(square + 1.0e-6)) * 0.625).clamp(0.0, 1.0)
    ramp = torch.where(inside & (square < reach * reach), ramp, 0.0)
    alpha = ramp * ramp * (3.0 - 2.0 * ramp)
    index = (row.clamp(0, _SIZE - 1) * _SIZE + column.clamp(0, _SIZE - 1)).flatten(1)
    blend = weight * alpha
    coverage = alpha.new_zeros(batch, _PIXELS).scatter_add(1, index, alpha.flatten(1))
    total = alpha.new_zeros(batch, _PIXELS).scatter_add(1, index, blend.flatten(1))
    tint = (blend[..., None] * colors[None, :, None]).flatten(1, 2)
    color = alpha.new_zeros(batch, _PIXELS, 3).scatter_add(
        1, index[..., None].expand(-1, -1, 3), tint
    )
    return coverage, total, color


def _window(half: int, device: torch.device) -> torch.Tensor:
    side = torch.arange(-half, half + 1, device=device)
    row, column = torch.meshgrid(side, side, indexing="ij")
    return torch.stack((column.flatten(), row.flatten()), dim=1)


def _floats(text: str | None) -> list[float]:
    return [float(x) for x in (text or "0 0 0").split()]


def _matrix(xyz: list[float], rpy: list[float]) -> np.ndarray:
    """Homogeneous transform of a URDF origin."""
    (sr, cr), (sp, cp), (sy, cy) = ((math.sin(a), math.cos(a)) for a in rpy)
    out = np.eye(4)
    out[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    out[:3, 3] = xyz
    return out


class KukaCamera:
    """Project the arm, the hand and the object into a 64 x 64 colour image.

    Args:
        urdf: URDF of the arm; every moving joint turns about its z axis.
        joint_names: Joint order of the position tensor passed to the call.
        device: Device of the constants.
    """

    def __init__(
        self, urdf: Path, joint_names: tuple[str, ...], device: torch.device
    ) -> None:
        def tensor(values: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.as_tensor(np.asarray(values), dtype=dtype, device=device)

        # Camera looking along -z of its frame, with the Isaac Lab calibration.
        x, y, z, w = 0.6124, 0.3536, 0.3536, 0.6124
        basis = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        ) / (x * x + y * y + z * z + w * w)
        self._eye = tensor([0.57, -0.8, 0.5])
        self._basis = tensor(basis @ np.diag([1.0, -1.0, -1.0]))
        self._focal = _SIZE * 24.0 / 20.955

        # Fixed picture of the table and the floor behind it.
        coord = torch.arange(_SIZE, device=device, dtype=torch.float32) - 31.5
        v, u = torch.meshgrid(coord, coord, indexing="ij")
        rays = (
            torch.stack((u / self._focal, v / self._focal, torch.ones_like(u)), dim=-1)
            @ self._basis.T
        )
        distance = (_TABLE_CENTRE[2] - self._eye[2]) / rays[..., 2].clamp(max=-1.0e-5)
        xy = self._eye[:2] + distance[..., None] * rays[..., :2]
        inside = (tensor(_TABLE_HALF) - (xy - tensor(_TABLE_CENTRE[:2])).abs()).amin(
            dim=-1
        )
        mask = torch.sigmoid(inside * 100.0) * (distance < 2.5)
        floor = torch.sigmoid((v - 13.0) * 1.5)[..., None]
        background = tensor([0.18, 0.23, 0.29]) + floor * tensor([0.10, 0.10, 0.09])
        self._background = torch.lerp(
            background, tensor([0.62, 0.54, 0.43]), mask[..., None]
        ).reshape(-1, 3)

        # Body tree: index 0 is the URDF root, the others follow the link order.
        root = ET.parse(urdf).getroot()
        names = [link.get("name") for link in root.iter("link")]
        index = {name: i for i, name in enumerate(names)}
        columns = {name: i for i, name in enumerate(joint_names)}
        count = len(names)
        fixed = np.tile(np.eye(4), (count, 1, 1))
        column = np.full(count, len(joint_names))
        parent = np.zeros(count, dtype=np.int64)
        offset = np.zeros((count, 3))
        for joint in root.iter("joint"):
            child = index[joint.find("child").get("link")]
            origin = joint.find("origin")
            fixed[child] = _matrix(
                _floats(origin.get("xyz")), _floats(origin.get("rpy"))
            )
            offset[child] = _floats(origin.get("xyz"))
            parent[child] = index[joint.find("parent").get("link")]
            if joint.get("type") != "fixed":
                if _floats(joint.find("axis").get("xyz")) != [0.0, 0.0, 1.0]:
                    raise ValueError("The camera expects joints about the z axis.")
                column[child] = columns[joint.get("name")]
        self._fixed = tensor(fixed)
        self._column = tensor(column, torch.long)
        self._ancestors: list[torch.Tensor] = []
        ancestor = parent.copy()
        while ancestor.any():
            self._ancestors.append(tensor(ancestor, torch.long))
            ancestor = ancestor[ancestor]

        # Cover each collider along its longest axis with overlapping disks.
        first = index["iiwa7_link_0"]
        hand = index["allegro_mount"]
        bodies, points, radii, colors = [], [], [], []
        for name, link in zip(names, root.iter("link")):
            body = index[name]
            for collision in link.iter("collision"):
                origin = collision.find("origin")
                frame = _matrix(_floats(origin.get("xyz")), _floats(origin.get("rpy")))
                geometry = collision.find("geometry")[0]
                if geometry.tag == "capsule":
                    radius = float(geometry.get("radius"))
                    half = 0.5 * float(geometry.get("length")) - radius
                    axis = 2
                else:
                    size = 0.5 * np.array(_floats(geometry.get("size")))
                    axis = int(np.argmax(size))
                    radius = float(np.delete(size, axis).mean())
                    half = float(size[axis]) - radius
                if body < hand:
                    color = [0.94, 0.47, 0.12]
                elif body <= hand + 1:
                    color = [0.85, 0.88, 0.91]
                else:
                    color = [0.46, 0.50, 0.57]
                steps = max(1, int(math.ceil(2.0 * half / radius)) + 1)
                for t in np.linspace(-half, half, steps):
                    bodies.append(body)
                    points.append([*(frame[:3, 3] + frame[:3, axis] * t), 1.0])
                    radii.append(radius)
                    colors.append(color)
        # Some arm links carry no collider; draw their shafts between the joints.
        for child in range(first + 1, hand + 2):
            arm = child <= first + 6
            radius = 0.053 if arm else 0.035
            steps = int(math.ceil(np.linalg.norm(offset[child]) / radius)) + 1
            for t in np.linspace(0.0, 1.0, steps):
                bodies.append(parent[child])
                points.append([*(t * offset[child]), 1.0])
                radii.append(radius)
                colors.append([0.87, 0.34, 0.09] if arm else [0.63, 0.68, 0.75])
        self._bodies = tensor(bodies, torch.long)
        self._points = tensor(points)[..., None]
        self._arm_radius = tensor(radii)
        self._arm_colors = tensor(colors)
        self._object_color = tensor([0.16, 0.82, 0.69])
        # Pixels a disk can touch: arm disks stay below 16 pixels of radius unless
        # a link comes within 0.35 m of the camera, object points below 3.
        self._arm_window = _window(16, device)
        self._object_window = _window(3, device)

    def _disks(
        self,
        q: torch.Tensor,
        position: torch.Tensor,
        quat: torch.Tensor,
        points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        angles = torch.cat((q, torch.zeros_like(q[:, :1])), dim=1)
        angles = angles.index_select(1, self._column)
        c, s = angles.cos(), angles.sin()
        z, o = torch.zeros_like(c), torch.ones_like(c)
        turn = torch.stack((c, -s, z, z, s, c, z, z, z, z, o, z, z, z, z, o), dim=-1)
        frames = self._fixed @ turn.view(*c.shape, 4, 4)
        for ancestor in self._ancestors:
            frames = torch.index_select(frames, 1, ancestor) @ frames
        arm = (torch.index_select(frames, 1, self._bodies) @ self._points)[..., :3, 0]
        cloud = rotate(quat[:, None], points) + position[:, None]
        radius = torch.cat(
            (self._arm_radius, self._arm_radius.new_full((points.shape[1],), 0.006))
        )
        camera = (torch.cat((arm, cloud), dim=1) - self._eye) @ self._basis
        depth = camera[..., 2]
        scale = self._focal / depth.clamp(0.01, 2.5)
        u = torch.where(
            (depth >= 0.01) & (depth <= 2.5),
            32.0 + scale * camera[..., 0],
            torch.full_like(depth, -1.0e4),
        )
        v = 32.0 + scale * camera[..., 1]
        weight = torch.exp(((1.25 - depth + radius) * 12.0).clamp(-18.0, 18.0))
        colors = torch.cat(
            (self._arm_colors, self._object_color.expand(points.shape[1], 3))
        )
        return torch.stack((u, v, scale * radius, weight), dim=-1), colors

    def __call__(
        self,
        q: torch.Tensor,
        position: torch.Tensor,
        quat: torch.Tensor,
        points: torch.Tensor,
    ) -> torch.Tensor:
        """Render one image per world.

        Args:
            q: Joint positions shaped ``(B, J)``.
            position: Object positions in the arena frame shaped ``(B, 3)``.
            quat: Object orientations shaped ``(B, 4)``.
            points: Object surface points in the object frame shaped ``(B, P, 3)``.

        Returns:
            Channel-first images flattened to ``(B, 3 * 64 * 64)``, in [-0.5, 0.5].
        """
        disks, colors = self._disks(q, position, quat, points)
        arm = self._arm_radius.shape[0]
        coverage, total, color = (
            near + far
            for near, far in zip(
                _splat(disks[:, :arm], colors[:arm], self._arm_window),
                _splat(disks[:, arm:], colors[arm:], self._object_window),
            )
        )
        rgb = color / (total[..., None] + 1.0e-15)
        cover = coverage.clamp(max=1.0)
        opacity = (cover * cover * (3.0 - 2.0 * cover))[..., None]
        image = self._background + (rgb - self._background) * opacity
        return image.transpose(1, 2).reshape(q.shape[0], -1) - 0.5


class DiffKukaAllegroCameraEnv(DiffKukaAllegroEnv):
    """Kuka-Allegro object task observed through a fixed colour camera.

    The observation is the state observation of :class:`DiffKukaAllegroEnv`
    followed by a 3 x 64 x 64 image of the arm, the hand and the object. A policy
    is meant to read the proprioceptive part and the image; the full state is
    there for a critic.

    The image is drawn differentiably by :class:`KukaCamera` unless the
    deployment configures the sensor named :attr:`CAMERA`. In that case it is
    read from that scene camera, which sits where :class:`KukaCamera` looks
    from; it then carries no gradient and the task cannot be captured in a
    CUDA graph.
    """

    _camera_observations = True
    CAMERA: str = "camera"
    _IMAGE_DIM: int = 3 * _PIXELS

    def _observation_dim(self) -> int:
        return self._STATE_DIM + self._IMAGE_DIM

    def _setup_differentiation(self) -> None:
        super()._setup_differentiation()
        if not self._reads_cameras:
            self._camera = KukaCamera(
                KUKA_URDF, self.dynamics_view.controlled_joints, self.device
            )

    def _scene_image(self, state: FunctionalSolverState) -> torch.Tensor:
        """Return the scene camera image of ``state`` in the layout of :class:`KukaCamera`."""
        color = self._camera_observation(state)[self.CAMERA]["color"]
        if tuple(color.shape[1:3]) != (_SIZE, _SIZE):
            raise ValueError(
                f"{type(self).__name__} expects {_SIZE} x {_SIZE} images from "
                f"sensor {self.CAMERA!r}, got {tuple(color.shape[1:3])}."
            )
        image = color[..., :3].permute(0, 3, 1, 2).float() / 255.0
        return image.reshape(color.shape[0], -1) - 0.5

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        obs = super()._observe(state, task)
        if self._reads_cameras:
            return torch.cat((obs, self._scene_image(state)), dim=1)
        x = self.dynamics_view.mujoco_state(state)
        q, _, position, quat, _ = self._split(x)
        return torch.cat((obs, self._camera(q, position, quat, self._points)), dim=1)
