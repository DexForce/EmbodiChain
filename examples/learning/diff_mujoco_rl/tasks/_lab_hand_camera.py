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
"""Top-down pinhole camera with RGB, depth and instance colours, no downloads."""

from __future__ import annotations

import torch
from torch import nn
import warp as wp
from ._lab_dex import rotate, mul

__all__: list[str] = ["Vision", "Encoder"]


@wp.func
def _slab(eye: wp.vec3, d: wp.vec3, half: wp.vec3):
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


@wp.kernel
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


class Encoder(nn.Module):
    """Same stride, channel widths, LayerNorms and output as the direct CNN."""

    def __init__(self) -> None:
        super().__init__()
        blocks = []
        size = 120
        channels = 7
        for width, k in ((16, 6), (32, 4), (64, 4), (128, 3)):
            size = (size - k) // 2 + 1
            blocks.extend(
                (
                    nn.Conv2d(channels, width, k, stride=2),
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
        rgb, depth, seg = images.split((3, 1, 3), -1)
        seg = seg - seg.mean((1, 2), keepdim=True)
        depth = depth / depth.amax().clamp_min(1.0e-6)
        x = torch.cat(
            ((rgb - self.mean) / self.std, depth, (seg - self.mean) / self.std), -1
        )
        return self.linear(self.cnn(x.permute(0, 3, 1, 2)).flatten(1))


class Vision:
    def _extra_init(self) -> None:
        self.corners = self.q.new_tensor(
            [[0.03 * (1 - 2 * ((i >> j) & 1)) for j in range(3)] for i in range(8)]
        )
        self.radii = self.q.new_tensor(
            [0.010, 0.00805, 0.00705] * 4 + [0.013, 0.011, 0.00918]
        )
        self.palm_center = self.q.new_tensor([0.0, 0.0, 0.038])
        self.ends = self.q.new_tensor([[0.0, 0.0, 0.024]] * 4 + [[0.0, 0.0, 0.026]])
        self.vpos = self.q.new_tensor([4, 4, 4, 5, 4], dtype=torch.long)
        self.encoder = Encoder().to(self.device)
        self.optim = torch.optim.Adam(
            self.encoder.parameters(), lr=1.0e-4, capturable=True
        )
        self.embedding = self.q.new_zeros(self.num_envs, 27)
        self.loss = self.q.new_zeros(())
        self.vision_training = False
        self._vision_stream = wp.stream_from_torch(torch.cuda.current_stream())

    def vision_state(self) -> dict[str, torch.Tensor]:
        return self.encoder.state_dict()

    def load_vision(self, ck: dict[str, torch.Tensor]) -> None:
        self.encoder.load_state_dict(ck)
        self.encoder.eval()
        self.vision_training = False

    def keypoints(self, rot: torch.Tensor) -> torch.Tensor:
        n = rot.shape[0]
        return rotate(
            rot[:, None].expand(-1, 8, -1), self.corners[None].expand(n, -1, -1)
        )

    def links(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        p = x.new_zeros(x.shape[0], 5, 3)
        r = self.rootq.expand(*p.shape[:2], 4)
        pts = []
        for i, (offset, turn, idx, axis, on) in enumerate(self.tables):
            p = p + rotate(r, offset.expand_as(p))
            r = mul(r, turn.expand_as(r))
            h = 0.5 * x.index_select(1, idx).unsqueeze(-1) * on
            r = mul(r, torch.cat((h.cos(), h.sin() * axis), -1))
            if i == 2:
                palm = p[:, 0] + rotate(r[:, 0], self.palm_center.expand_as(p[:, 0]))
                pq = r[:, 0]
            pts.append(p)
        positions = torch.stack(pts, 2)
        forward = self.ends[None].expand_as(p)
        last = p + rotate(r, forward)
        segments = []
        for i in (0, 1, 2):
            ix = (self.vpos + i)[None, :, None, None].expand(x.shape[0], 5, 1, 3)
            segments.append(positions.gather(2, ix).squeeze(2))
        seg = torch.stack(
            (segments[0], segments[1], segments[1], segments[2], segments[2], last), 2
        )
        return palm, pq, seg.reshape(x.shape[0], 30, 3)

    @torch.no_grad()
    def render_images(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        palm, pq, links = self.links(x)
        out = x.new_empty(n, 14400, 7)
        stream = self._vision_stream
        if (
            hasattr(self, "adjoint")
            and torch.cuda.current_stream() == self.adjoint.capture_stream
        ):
            stream = self.adjoint._warp_stream
        arrays = [
            wp.from_torch(v.contiguous(), dtype=d)
            for v, d in (
                (x[:, 24:27], wp.vec3),
                (x[:, 27:31].roll(-1, 1), wp.quat),
                (palm, wp.vec3),
                (pq.roll(-1, 1), wp.quat),
                (links, wp.vec3),
                (self.radii, wp.float32),
                (out, wp.float32),
            )
        ]
        if torch.cuda.is_current_stream_capturing():
            with wp.ScopedCapture(
                stream=stream,
                force_module_load=False,
                external=True,
                capture_mode=wp.CaptureMode.THREAD_LOCAL,
            ):
                wp.launch(_draw, dim=(n, 14400), inputs=arrays, stream=stream)
        else:
            wp.launch(_draw, dim=(n, 14400), inputs=arrays, stream=stream)
        return out.view(n, 120, 120, 7)

    def encode(self, x: torch.Tensor, learn: bool = False) -> torch.Tensor:
        # Pool the loss over the full batch in memory-bounded chunks. The CNN
        # is supervised separately and its output is detached in the Lab task.
        outputs = []
        if learn:
            self.optim.zero_grad(set_to_none=True)
        with torch.inference_mode(False), torch.set_grad_enabled(learn):
            loss = x.new_zeros(())
            for chunk in x.detach().split(512):
                images = self.render_images(chunk)
                pose = self.encoder(images)
                if learn:
                    center = chunk[:, 24:27]
                    label = torch.cat(
                        (
                            center,
                            (self.keypoints(chunk[:, 27:31]) + center[:, None]).flatten(
                                1
                            ),
                        ),
                        1,
                    )
                    mse = (pose - label).square().sum() * (100.0 / (x.shape[0] * 27))
                    mse.backward()
                    loss = loss + mse.detach()
                outputs.append(pose.detach())
            if learn:
                self.optim.step()
                self.loss = loss
        return torch.cat(outputs)
