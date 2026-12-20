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
"""Single base RGB camera with smooth, depth-weighted splats on the MuJoCo model."""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import Tensor
import warp as wp

from ._lab_dex import rotate
from ._lab_kuka import Kuka
from ._kuka_grad import KukaGrad
from ._kuka_wm import KukaWM

__all__ = ["Camera", "CameraKuka", "CameraGrad", "CameraWM"]
STATE = 1595
PROPRIO = 635
RGB = 3 * 64 * 64


@wp.kernel(enable_backward=False)
def _raster(
    disks: wp.array2d(dtype=wp.vec4),
    colors: wp.array(dtype=wp.vec3),
    table: wp.array(dtype=wp.vec3),
    image: wp.array2d(dtype=wp.vec3),
    depth: wp.array2d(dtype=wp.vec4),
    opacity: wp.array2d(dtype=float),
):
    b, i = wp.tid()
    x = float(i % 64) + 0.5
    y = float(i // 64) + 0.5
    numerator = wp.vec3(0.0)
    denominator = float(1.0e-15)
    coverage = float(0.0)
    for k in range(disks.shape[1]):
        p = disks[b, k]
        dx = x - p[0]
        dy = y - p[1]
        rr = p[2] + 0.8
        d2 = dx * dx + dy * dy
        if d2 < rr * rr:
            t = wp.clamp((rr - wp.sqrt(d2 + 1.0e-6)) * 0.625, 0.0, 1.0)
            alpha = t * t * (3.0 - 2.0 * t)
            coverage += alpha
            weight = p[3] * alpha
            numerator += colors[k] * weight
            denominator += weight
    rgb = numerator / denominator
    u = wp.min(coverage, 1.0)
    a = u * u * (3.0 - 2.0 * u)
    image[b, i] = table[i] + (rgb - table[i]) * a
    depth[b, i] = wp.vec4(rgb[0], rgb[1], rgb[2], 1.0 / denominator)
    opacity[b, i] = u


@wp.kernel(enable_backward=False)
def _raster_grad(
    disks: wp.array2d(dtype=wp.vec4),
    colors: wp.array(dtype=wp.vec3),
    table: wp.array(dtype=wp.vec3),
    grad: wp.array2d(dtype=wp.vec3),
    depth: wp.array2d(dtype=wp.vec4),
    opacity: wp.array2d(dtype=float),
    out: wp.array2d(dtype=wp.vec4),
):
    b, i = wp.tid()
    u = opacity[b, i]
    if u > 0.0:
        x = float(i % 64) + 0.5
        y = float(i // 64) + 0.5
        info = depth[b, i]
        rgb = wp.vec3(info[0], info[1], info[2])
        g = grad[b, i]
        ga = 6.0 * u * (1.0 - u) * wp.dot(g, rgb - table[i])
        gc = g * (info[3] * u * u * (3.0 - 2.0 * u))
        for k in range(disks.shape[1]):
            p = disks[b, k]
            dx = x - p[0]
            dy = y - p[1]
            rr = p[2] + 0.8
            d2 = dx * dx + dy * dy
            if d2 < rr * rr:
                d = wp.sqrt(d2 + 1.0e-6)
                t = wp.clamp((rr - d) * 0.625, 0.0, 1.0)
                alpha = t * t * (3.0 - 2.0 * t)
                gw = wp.dot(gc, colors[k] - rgb)
                gr = (ga + p[3] * gw) * (3.75 * t * (1.0 - t))
                wp.atomic_add(
                    out, b, k, wp.vec4(dx * gr / d, dy * gr / d, gr, gw * alpha)
                )


def _array(data: Tensor, dtype):
    return wp.from_torch(data.detach(), dtype=dtype, requires_grad=False)


class _Draw(torch.autograd.Function):
    @staticmethod
    def forward(ctx, disks, colors, table, stream):
        batch = disks.shape[0]
        image = disks.new_empty(batch, 4096, 3)
        depth = disks.new_empty(batch, 4096, 4)
        u = disks.new_empty(batch, 4096)
        inputs = [
            _array(disks, wp.vec4),
            _array(colors, wp.vec3),
            _array(table, wp.vec3),
            _array(image, wp.vec3),
            _array(depth, wp.vec4),
            _array(u, wp.float32),
        ]
        wp.launch(
            _raster,
            dim=(batch, 4096),
            inputs=inputs,
            stream=stream,
            device=stream.device,
        )
        ctx.save_for_backward(disks, colors, table, depth, u)
        ctx.stream = stream
        return image

    @staticmethod
    def backward(ctx, grad):
        disks, colors, table, depth, u = ctx.saved_tensors
        g = grad.contiguous()
        out = torch.zeros_like(disks)
        inputs = [
            _array(disks, wp.vec4),
            _array(colors, wp.vec3),
            _array(table, wp.vec3),
            _array(g, wp.vec3),
            _array(depth, wp.vec4),
            _array(u, wp.float32),
            _array(out, wp.vec4),
        ]
        wp.launch(
            _raster_grad,
            dim=(disks.shape[0], 4096),
            inputs=inputs,
            stream=ctx.stream,
            device=ctx.stream.device,
        )
        return out, None, None, None


def _rot(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1)).as_matrix()


class Camera:
    """Project the arm, hand and object with the base camera calibration."""

    def __init__(self, model, device):
        def tensor(x, dtype=torch.float32):
            return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)

        # OpenGL camera axes, xyzw convention in the original task.
        self.eye = tensor([0.57, -0.8, 0.5])
        self.basis = tensor(
            Rotation.from_quat([0.6124, 0.3536, 0.3536, 0.6124]).as_matrix()
            @ np.diag([1.0, -1.0, -1.0])
        )
        self.focal = 64 * 24.0 / 20.955
        table = model.geom("table")
        coord = torch.arange(64, device=device, dtype=torch.float32) - 31.5
        v, u = torch.meshgrid(coord, coord, indexing="ij")
        rays = (
            torch.stack((u / self.focal, v / self.focal, torch.ones_like(u)), -1)
            @ self.basis.T
        )
        upper = float(table.pos[2] + table.size[2])
        dist = (upper - self.eye[2]) / rays[..., 2].clamp(max=-1.0e-5)
        xy = self.eye[:2] + dist[..., None] * rays[..., :2]
        inside = (tensor(table.size[:2]) - (xy - tensor(table.pos[:2])).abs()).amin(-1)
        mask = torch.sigmoid(inside * 100.0) * (dist < 2.5)
        floor = torch.sigmoid((v - 13.0) * 1.5)[..., None]
        bg = tensor([0.18, 0.23, 0.29]) + floor * tensor([0.10, 0.10, 0.09])
        self.bg = torch.lerp(bg, tensor([0.62, 0.54, 0.43]), mask[..., None]).reshape(
            -1, 3
        )

        n = model.body("object").id
        assert n == model.nbody - 1
        assert np.allclose(model.jnt_axis[:23], [0, 0, 1]) and np.allclose(
            model.jnt_pos[:23], 0
        )
        fixed = np.tile(np.eye(4), (n, 1, 1))
        fixed[:, :3, :3] = _rot(model.body_quat[:n])
        fixed[:, :3, 3] = model.body_pos[:n]
        self.fixed = tensor(fixed)
        self.joint = tensor(
            np.where(model.body_jntnum[:n] > 0, model.body_jntadr[:n], 23), torch.long
        )
        parent = model.body_parentid[:n]
        self.parents = []
        while parent.any():
            self.parents.append(tensor(parent, torch.long))
            parent = parent[parent]

        # Cover each visual proxy along its longitudinal axis with overlapping disks.
        bodies, offsets, radii, rgb = [], [], [], []
        for j, body in enumerate(model.geom_bodyid):
            if body in (0, n):
                continue
            g = model.geom(j)
            if model.geom_type[j] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                r, half, _ = g.size
                axis = 2
            else:
                assert model.geom_type[j] == mujoco.mjtGeom.mjGEOM_BOX
                axis = np.argmax(g.size)
                r = np.delete(g.size, axis).mean()
                half = g.size[axis] - r
            count = max(1, int(np.ceil(2.0 * half / r)) + 1)
            color = (
                [0.94, 0.47, 0.12]
                if body < 9
                else ([0.85, 0.88, 0.91] if body <= 10 else [0.46, 0.50, 0.57])
            )
            for t in np.linspace(-half, half, count):
                bodies.append(body)
                offsets.append([*(g.pos + _rot(g.quat)[:, axis] * t), 1.0])
                radii.append(r)
                rgb.append(color)
        # Some Kuka links have no collision geom. Draw their shafts from the
        # actual joint anchors as well, without adding contacts to the simulator.
        for child in range(2, 11):
            vec = model.body_pos[child]
            r = 0.053 if child <= 7 else 0.035
            count = int(np.ceil(np.linalg.norm(vec) / r)) + 1
            for t in np.linspace(0.0, 1.0, count):
                bodies.append(model.body_parentid[child])
                offsets.append([*(t * vec), 1.0])
                radii.append(r)
                rgb.append([0.87, 0.34, 0.09] if child <= 7 else [0.63, 0.68, 0.75])
        self.geoms = tensor(bodies, torch.long)
        self.offsets = tensor(offsets)[..., None]
        self.radius = tensor(radii + [0.006] * 64)
        self.colors = tensor(rgb + [[0.16, 0.82, 0.69]] * 64)

    def fk(self, q: Tensor) -> Tensor:
        angles = torch.cat((q[:, :23], torch.zeros_like(q[:, :1])), 1).index_select(
            1, self.joint
        )
        c, s = angles.cos(), angles.sin()
        z, o = torch.zeros_like(c), torch.ones_like(c)
        r = torch.stack((c, -s, z, z, s, c, z, z, z, z, o, z, z, z, z, o), -1).view(
            *c.shape, 4, 4
        )
        h = self.fixed @ r
        for parent in self.parents:
            h = torch.index_select(h, 1, parent) @ h
        return h

    def disks(self, q: Tensor, points: Tensor) -> Tensor:
        h = self.fk(q)
        arm = (torch.index_select(h, 1, self.geoms) @ self.offsets)[..., :3, 0]
        cloud = rotate(q[:, None, 26:30], points) + q[:, None, 23:26]
        cam = (torch.cat((arm, cloud), 1) - self.eye) @ self.basis
        z = cam[..., 2]
        scale = self.focal / z.clamp(0.01, 2.5)
        u = torch.where((z >= 0.01) & (z <= 2.5), 32.0 + scale * cam[..., 0], -1.0e4)
        v = 32.0 + scale * cam[..., 1]
        r = scale * self.radius
        weight = torch.exp(((1.25 - z + self.radius) * 12.0).clamp(-18.0, 18.0))
        return torch.stack((u, v, r, weight), -1)

    def __call__(self, q: Tensor, points: Tensor, stream=None) -> Tensor:
        if stream is None:
            stream = wp.stream_from_torch(torch.cuda.current_stream(q.device))
        disks = self.disks(q, points)
        img = _Draw.apply(disks, self.colors, self.bg, stream)
        return img.transpose(1, 2).reshape(q.shape[0], -1) - 0.5


class _BaseView:
    state_dim = STATE
    obs_dim = STATE + RGB

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.camera = Camera(self.mj_model, self.device)

    def visual(self, obs: Tensor, q: Tensor, cloud: Tensor) -> Tensor:
        graph = getattr(self, "graph_capture_mode", False)
        stream = self.adjoint._warp_stream if graph else None
        return torch.cat((obs[:, : self.state_dim], self.camera(q, cloud, stream)), 1)


class _ForwardView(_BaseView):
    def observe(self, reset, terminal=False):
        obs = super().observe(reset, terminal)
        return self.visual(obs, self.q, self.points)


class CameraKuka(_ForwardView, Kuka):
    """Critic sees full state. The actor sees only proprioception and RGB."""


class CameraEvalPolicy(CameraKuka):
    """Evaluate a policy trained without a separate privileged-state pathway."""

    state_dim = PROPRIO
    obs_dim = PROPRIO + RGB


class CameraWM(_ForwardView, KukaWM):
    state_dim = PROPRIO
    obs_dim = PROPRIO + RGB

    def _obs(self, s: Tensor, a: Tensor) -> Tensor:
        return self.visual(
            super()._obs(s, a), s[:, :30], s[:, 1694:1886].reshape(-1, 64, 3)
        )


class CameraGrad(_BaseView, KukaGrad):
    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.obs = self.visual(obs, self._x, self.points)
        return self.obs, info

    def advance(self, ctrl):
        x, contact = super().advance(ctrl)
        self.endpoint = x
        return x, contact

    def step(self, action: Tensor):
        obs, reward, term, trunc, info = super().step(action)
        info["terminal_observation"] = self.visual(
            info["terminal_observation"], self.endpoint, self.points
        )
        self.obs = self.visual(obs, self._x, self.points)
        return self.obs, reward, term, trunc, info

    def detach_state(self):
        self.obs = self.visual(super().detach_state(), self._x, self.points)
        return self.obs

    def restore_checkpoint_state(self, state_tensors, metadata):
        obs = super().restore_checkpoint_state(state_tensors, metadata)
        self.obs = self.visual(obs, self._x, self.points)
        return self.obs
