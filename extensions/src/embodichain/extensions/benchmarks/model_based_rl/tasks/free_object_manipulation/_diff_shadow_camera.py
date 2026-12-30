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

"""Synthetic camera and cube pose encoder of the Shadow hand camera task.

The camera is a fixed top-down pinhole camera that ray-casts the cube, the palm
and the finger links of one hand into colour, depth and segmentation channels.
The image is produced without gradients: nothing can be differentiated through
it. Quaternions are ``(x, y, z, w)``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import warp as wp
from torch import nn

from embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation._diff_hand import (
    HandChain,
)
from embodichain.utils.device_utils import current_warp_stream
from embodichain.utils.math import quat_apply

__all__ = [
    "CUBE_FACE_COLOURS",
    "CUBE_SEGMENTATION",
    "HAND_SEGMENTATION",
    "IMAGE_SIZE",
    "CubePoseEncoder",
    "HandCamera",
]

#: Image side in pixels.
IMAGE_SIZE = 120
#: Segmentation colour of the cube.
CUBE_SEGMENTATION: tuple[float, float, float] = (0.93, 0.31, 0.46)
#: Segmentation colour of the hand.
HAND_SEGMENTATION: tuple[float, float, float] = (0.24, 0.69, 0.78)
#: Colour of the cube faces with outward normal -X, +X, -Y, +Y, -Z and +Z.
CUBE_FACE_COLOURS: tuple[tuple[float, float, float], ...] = (
    (0.95, 0.28, 0.15),
    (0.13, 0.57, 0.91),
    (0.24, 0.76, 0.39),
    (0.96, 0.72, 0.04),
    (0.80, 0.82, 0.91),
    (0.64, 0.24, 0.8),
)
_SIZE = IMAGE_SIZE
#: Colour (3), depth (1) and segmentation colour (3).
_CHANNELS = 7
#: Half edge of the cube, in metres.
_CUBE_HALF = 0.03
#: Three links whose origins bound the drawn segments of each finger, and the
#: link whose tip ends the last segment.
_FINGERS: tuple[tuple[str, str, str, str], ...] = (
    ("ffproximal", "ffmiddle", "index_link_3", "index_link_3"),
    ("mfproximal", "mfmiddle", "middle_link_3", "middle_link_3"),
    ("rfproximal", "rfmiddle", "ring_link_3", "ring_link_3"),
    ("lfproximal", "lfmiddle", "little_link_3", "little_link_3"),
    ("thproximal", "thhub", "thmiddle", "thumb_link_3"),
)
#: Radius of the three segments of each finger, in metres.
_RADII: tuple[float, ...] = (0.010, 0.00805, 0.00705) * 4 + (0.013, 0.011, 0.00918)
#: Fingertip end in the frame of the last link of each finger.
_TIP_ENDS: tuple[tuple[float, float, float], ...] = ((0.0, 0.0, 0.024),) * 4 + (
    (0.0, 0.0, 0.026),
)
#: Centre of the drawn palm box in the palm link frame.
_PALM_CENTER: tuple[float, float, float] = (0.0, 0.0, 0.038)


@wp.func
def _slab(eye: wp.vec3, d: wp.vec3, half: wp.vec3):
    """Entry depth and entered face of a ray through an axis-aligned box."""
    near = float(0.1)
    far = float(20.0)
    side = int(0)
    for axis in range(3):
        v = d[axis]
        if wp.abs(v) < 1.0e-7:
            v = 1.0e-7
        t0 = (-half[axis] - eye[axis]) / v
        t1 = (half[axis] - eye[axis]) / v
        t = wp.min(t0, t1)
        if near < t:
            near = t
            side = 2 * axis
            if v < 0.0:
                side += 1
        far = wp.min(far, wp.max(t0, t1))
    if far < near:
        near = 21.0
    return wp.vec2(near, float(side))


@wp.kernel(enable_backward=False)
def _draw(
    cube: wp.array(dtype=wp.vec3),
    orientation: wp.array(dtype=wp.quat),
    palm: wp.array(dtype=wp.vec3),
    palm_q: wp.array(dtype=wp.quat),
    links: wp.array2d(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    image: wp.array3d(dtype=float),
):
    b, i = wp.tid()
    # World camera convention: +X forward, +Y left, +Z up before pitching down.
    eye = wp.vec3(0.0, -0.35, 1.0)
    f = 120.0 * 24.0 / 20.955
    ray = wp.vec3((59.5 - float(i // 120)) / f, (59.5 - float(i % 120)) / f, -1.0)
    q = orientation[b]
    hit = _slab(
        wp.quat_rotate_inv(q, eye - cube[b]),
        wp.quat_rotate_inv(q, ray),
        wp.vec3(0.03, 0.03, 0.03),
    )
    depth = hit[0]
    col = wp.vec3(0.12, 0.15, 0.19)
    seg = wp.vec3(0.0, 0.0, 0.0)
    if depth < 20.0:
        seg = wp.vec3(0.93, 0.31, 0.46)
        face = int(hit[1])
        col = wp.vec3(0.95, 0.28, 0.15)
        if face == 1:
            col = wp.vec3(0.13, 0.57, 0.91)
        elif face == 2:
            col = wp.vec3(0.24, 0.76, 0.39)
        elif face == 3:
            col = wp.vec3(0.96, 0.72, 0.04)
        elif face == 4:
            col = wp.vec3(0.80, 0.82, 0.91)
        elif face == 5:
            col = wp.vec3(0.64, 0.24, 0.8)
    pq = palm_q[b]
    hand = _slab(
        wp.quat_rotate_inv(pq, eye - palm[b]),
        wp.quat_rotate_inv(pq, ray),
        wp.vec3(0.042, 0.0111, 0.047),
    )
    closest = hand[0]
    # Ray to line-segment distance, clamped to both capsule caps.
    rr = wp.dot(ray, ray)
    for j in range(15):
        a = links[b, 2 * j] - eye
        d = links[b, 2 * j + 1] - eye - a
        ra = wp.dot(a, ray)
        rd = wp.dot(d, ray)
        t = wp.clamp(
            (rd * ra - rr * wp.dot(a, d))
            / wp.max(1.0e-12, rr * wp.dot(d, d) - rd * rd),
            0.0,
            1.0,
        )
        point = a + t * d
        z = wp.dot(ray, point) / rr
        err = point - z * ray
        rad = radius[j]
        inside = rad * rad - wp.dot(err, err)
        if inside > 0.0 and z > 0.1:
            closest = wp.min(closest, z - wp.sqrt(inside / rr))
    if closest < depth:
        depth = closest
        col = wp.vec3(0.65, 0.71, 0.78)
        seg = wp.vec3(0.24, 0.69, 0.78)
    if depth >= 20.0:
        depth = 0.0
    image[b, i, 0] = col[0]
    image[b, i, 1] = col[1]
    image[b, i, 2] = col[2]
    image[b, i, 3] = depth
    image[b, i, 4] = seg[0]
    image[b, i, 5] = seg[1]
    image[b, i, 6] = seg[2]


class CubePoseEncoder(nn.Module):
    """Convolutional network from the camera image to the cube pose features.

    The output holds the cube centre and its eight corners, 27 values. The
    layout follows the image encoder of the Isaac Lab Shadow hand camera task.
    """

    def __init__(self) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        size = _SIZE
        channels = _CHANNELS
        for width, kernel in ((16, 6), (32, 4), (64, 4), (128, 3)):
            size = (size - kernel) // 2 + 1
            blocks.extend(
                (
                    nn.Conv2d(channels, width, kernel, stride=2),
                    nn.ReLU(),
                    nn.LayerNorm([width, size, size]),
                )
            )
            channels = width
        self.cnn = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1))
        self.linear = nn.Sequential(nn.Linear(128, 27))
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]), persistent=False
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images shaped ``(B, H, W, 7)`` to features shaped ``(B, 27)``."""
        rgb, depth, seg = images.split((3, 1, 3), -1)
        seg = seg - seg.mean((1, 2), keepdim=True)
        # Scaled by the largest depth of the batch, as the Isaac Lab feature
        # extractor does: the features of one image depend on the others.
        depth = depth / depth.amax().clamp_min(1.0e-6)
        x = torch.cat(
            ((rgb - self.mean) / self.std, depth, (seg - self.mean) / self.std), -1
        )
        return self.linear(self.cnn(x.permute(0, 3, 1, 2)).flatten(1))


class HandCamera:
    """Fixed top-down camera over one Shadow hand and its cube.

    Args:
        urdf: URDF of the hand.
        joint_names: Joint order of the joint positions passed to :meth:`render`.
        device: Device of the images.
    """

    def __init__(
        self, urdf: Path, joint_names: Sequence[str], device: torch.device
    ) -> None:
        self._device = device
        links = ("palm_link", *(link for finger in _FINGERS for link in finger))
        self._chain = HandChain(urdf, links, joint_names, device)

        def new(values: Sequence[object]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.float32, device=device)

        self._radii = wp.from_torch(new(_RADII), dtype=wp.float32)
        self._corners = new(
            [
                [_CUBE_HALF * (1 - 2 * ((i >> j) & 1)) for j in range(3)]
                for i in range(8)
            ]
        )[None]
        self._tip_ends = new(_TIP_ENDS)[None]
        self._palm_center = new(_PALM_CENTER)[None]

    def cube_corners(self, quat: torch.Tensor) -> torch.Tensor:
        """Corners of the cube about its centre for the given orientations.

        Args:
            quat: Orientations shaped ``(B, 4)``.

        Returns:
            Corner offsets shaped ``(B, 8, 3)``.
        """
        count = quat.shape[0]
        return quat_apply(
            quat[:, None].expand(count, 8, 4), self._corners.expand(count, 8, 3)
        )

    @torch.no_grad()
    def render(
        self, hand_q: torch.Tensor, cube_position: torch.Tensor, cube_quat: torch.Tensor
    ) -> torch.Tensor:
        """Draw one image per environment.

        Args:
            hand_q: Joint positions shaped ``(B, J)``.
            cube_position: Cube centres in the hand base frame, shaped ``(B, 3)``.
            cube_quat: Cube orientations shaped ``(B, 4)``.

        Returns:
            Images shaped ``(B, 120, 120, 7)``: colour, depth in metres along
            the optical axis (zero where nothing is hit) and segmentation colour.
        """
        count = hand_q.shape[0]
        position, quat, _, _ = self._chain.tips(hand_q, torch.zeros_like(hand_q))
        palm = position[:, 0] + quat_apply(
            quat[:, 0], self._palm_center.expand(count, 3)
        )
        fingers = position[:, 1:].view(count, len(_FINGERS), 4, 3)
        tip_quat = quat[:, 1:].view(count, len(_FINGERS), 4, 4)[:, :, 3]
        end = fingers[:, :, 3] + quat_apply(
            tip_quat, self._tip_ends.expand(count, len(_FINGERS), 3)
        )
        first, second, third = fingers[:, :, 0], fingers[:, :, 1], fingers[:, :, 2]
        segments = torch.stack((first, second, second, third, third, end), dim=2)
        image = torch.empty(
            (count, _SIZE * _SIZE, _CHANNELS), dtype=torch.float32, device=self._device
        )
        wp.launch(
            _draw,
            dim=(count, _SIZE * _SIZE),
            inputs=[
                wp.from_torch(cube_position.contiguous(), dtype=wp.vec3),
                wp.from_torch(cube_quat.contiguous(), dtype=wp.quat),
                wp.from_torch(palm.contiguous(), dtype=wp.vec3),
                wp.from_torch(quat[:, 0].contiguous(), dtype=wp.quat),
                wp.from_torch(segments.reshape(count, 30, 3), dtype=wp.vec3),
                self._radii,
            ],
            outputs=[wp.from_torch(image, dtype=wp.float32)],
            device=str(self._device),
            stream=current_warp_stream(self._device),
        )
        return image.view(count, _SIZE, _SIZE, _CHANNELS)
