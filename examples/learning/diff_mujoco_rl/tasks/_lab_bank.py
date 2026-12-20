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
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lab lift reset bank and mesh clearance tests. BSD license in models/IsaacLab_v3_LICENSE."""

from __future__ import annotations


import xml.etree.ElementTree as ET
import json
import csv
import numpy as np
import torch
import warp as wp
import trimesh
import mujoco as mj
from scipy.spatial.transform import Rotation

from ._lab_dex import ASSETS, rotate, xyzw, choose, T


# Clearance kernels from isaaclab_tasks/core/lift/mdp/events.py
@wp.func
def _slab_signed_dist(
    point_env: wp.vec3,
    slab_top: wp.array(dtype=wp.float32),
    slab_x: wp.array2d(dtype=wp.float32),
    slab_y: wp.array2d(dtype=wp.float32),
    slab_has_x: wp.array(dtype=wp.int32),
    slab_has_y: wp.array(dtype=wp.int32),
    margin: float,
    current: float,
) -> float:
    result = current
    for s in range(slab_top.shape[0]):
        inside = True
        if slab_has_x[s] != 0 and (
            point_env[0] < slab_x[s, 0] - margin or point_env[0] > slab_x[s, 1] + margin
        ):
            inside = False
        if slab_has_y[s] != 0 and (
            point_env[1] < slab_y[s, 0] - margin or point_env[1] > slab_y[s, 1] + margin
        ):
            inside = False
        if inside:
            result = wp.min(result, point_env[2] - slab_top[s])
    return result


@wp.kernel
def _object_points_slab_min(
    env_ids: wp.array(dtype=wp.int32),
    obj_points: wp.array2d(dtype=wp.vec3),
    obj_pose: wp.array(dtype=wp.transformf),
    env_origins: wp.array(dtype=wp.vec3),
    slab_top: wp.array(dtype=wp.float32),
    slab_x: wp.array2d(dtype=wp.float32),
    slab_y: wp.array2d(dtype=wp.float32),
    slab_has_x: wp.array(dtype=wp.int32),
    slab_has_y: wp.array(dtype=wp.int32),
    margin: float,
    out_min: wp.array(dtype=wp.float32),
):
    i, k = wp.tid()
    env = env_ids[i]
    point_env = wp.transform_point(obj_pose[env], obj_points[env, k]) - env_origins[env]
    dist = _slab_signed_dist(
        point_env, slab_top, slab_x, slab_y, slab_has_x, slab_has_y, margin, out_min[i]
    )
    wp.atomic_min(out_min, i, dist)


@wp.kernel
def _robot_vertices_slab_min(
    env_ids: wp.array(dtype=wp.int32),
    vertices: wp.array(dtype=wp.vec3),
    vertex_body: wp.array(dtype=wp.int32),
    body_pose: wp.array2d(dtype=wp.transformf),
    env_origins: wp.array(dtype=wp.vec3),
    slab_top: wp.array(dtype=wp.float32),
    slab_x: wp.array2d(dtype=wp.float32),
    slab_y: wp.array2d(dtype=wp.float32),
    slab_has_x: wp.array(dtype=wp.int32),
    slab_has_y: wp.array(dtype=wp.int32),
    margin: float,
    out_min: wp.array(dtype=wp.float32),
):
    i, k = wp.tid()
    env = env_ids[i]
    point_env = (
        wp.transform_point(body_pose[env, vertex_body[k]], vertices[k])
        - env_origins[env]
    )
    dist = _slab_signed_dist(
        point_env, slab_top, slab_x, slab_y, slab_has_x, slab_has_y, margin, out_min[i]
    )
    wp.atomic_min(out_min, i, dist)


@wp.kernel
def _object_points_mesh_min(
    env_ids: wp.array(dtype=wp.int32),
    obj_points: wp.array2d(dtype=wp.vec3),
    obj_pose: wp.array(dtype=wp.transformf),
    body_pose: wp.array2d(dtype=wp.transformf),
    mesh_ids: wp.array(dtype=wp.uint64),
    mesh_body: wp.array(dtype=wp.int32),
    mesh_center: wp.array(dtype=wp.vec3),
    mesh_radius: wp.array(dtype=wp.float32),
    min_clearance: float,
    max_dist: float,
    out_min: wp.array(dtype=wp.float32),
):
    i, k = wp.tid()
    env = env_ids[i]
    point_world = wp.transform_point(obj_pose[env], obj_points[env, k])
    dist = out_min[i]
    for m in range(mesh_ids.shape[0]):
        point_local = wp.transform_point(
            wp.transform_inverse(body_pose[env, mesh_body[m]]), point_world
        )
        # bounding-sphere prefilter: |p - center| - radius lower-bounds the signed distance,
        # so skipped pairs cannot flip ``out_min >= min_clearance``
        lower_bound = wp.length(point_local - mesh_center[m]) - mesh_radius[m]
        if lower_bound > min_clearance and lower_bound > 0.0:
            continue
        query = wp.mesh_query_point_sign_winding_number(
            mesh_ids[m], point_local, max_dist
        )
        if query.result:
            mesh_dist = wp.length(
                point_local
                - wp.mesh_eval_position(mesh_ids[m], query.face, query.u, query.v)
            )
            if query.sign < 0.0:
                mesh_dist = -mesh_dist
            dist = wp.min(dist, mesh_dist)
    wp.atomic_min(out_min, i, dist)


@wp.kernel
def _robot_vertices_object_mesh_min(
    env_ids: wp.array(dtype=wp.int32),
    vertices: wp.array(dtype=wp.vec3),
    vertex_body: wp.array(dtype=wp.int32),
    body_pose: wp.array2d(dtype=wp.transformf),
    obj_pose: wp.array(dtype=wp.transformf),
    env_object_mesh: wp.array(dtype=wp.int32),
    mesh_ids: wp.array(dtype=wp.uint64),
    mesh_center: wp.array(dtype=wp.vec3),
    mesh_radius: wp.array(dtype=wp.float32),
    min_clearance: float,
    max_dist: float,
    out_min: wp.array(dtype=wp.float32),
):
    i, k = wp.tid()
    env = env_ids[i]
    mesh_index = env_object_mesh[env]
    point_world = wp.transform_point(body_pose[env, vertex_body[k]], vertices[k])
    point_local = wp.transform_point(wp.transform_inverse(obj_pose[env]), point_world)
    dist = out_min[i]

    lower_bound = (
        wp.length(point_local - mesh_center[mesh_index]) - mesh_radius[mesh_index]
    )
    if lower_bound <= min_clearance or lower_bound <= 0.0:
        query = wp.mesh_query_point_sign_winding_number(
            mesh_ids[mesh_index], point_local, max_dist
        )
        if query.result:
            mesh_dist = wp.length(
                point_local
                - wp.mesh_eval_position(
                    mesh_ids[mesh_index], query.face, query.u, query.v
                )
            )
            if query.sign < 0.0:
                mesh_dist = -mesh_dist
            dist = wp.min(dist, mesh_dist)

    wp.atomic_min(out_min, i, dist)


def euler(x):
    a, b, c = (x / 2).cos().unbind(-1)
    u, v, w = (x / 2).sin().unbind(-1)
    return torch.stack(
        (
            a * b * c + u * v * w,
            u * b * c - a * v * w,
            a * v * c + u * b * w,
            a * b * w - u * v * c,
        ),
        -1,
    )


def fps(x, count, rng):
    i = rng.integers(len(x))
    d = np.full(len(x), np.inf)
    keep = []
    for _ in range(count):
        keep.append(i)
        d = np.minimum(d, ((x - x[i]) ** 2).sum(axis=1))
        d[i] = -1
        i = d.argmax()
    return np.array(keep)


def shapes(env, seed):
    with (ASSETS / "objects.csv").open() as f:
        props = [
            getattr(trimesh.creation, x["shape"])(**json.loads(x["dimensions"]))
            for x in csv.DictReader(f)
        ]
    rng = np.random.default_rng(seed)
    points = []
    vertices = []
    # Camera-free observations sample the source surface. Measure table departure
    # separately from the collision mesh the simulator actually uses.
    hulls = [
        np.fromstring(ET.parse(f).find("asset/mesh").get("vertex"), sep=" ").reshape(
            -1, 3
        )
        for f in sorted(ASSETS.glob("kuka_*_approx.xml"))
    ]
    length = max(len(h) for h in hulls)
    for p, hull in zip(props, hulls, strict=True):
        x = trimesh.sample.sample_surface(p, 128, seed=rng)[0]
        points.append(x[fps(x, 64, rng)])
        vertices.append(np.resize(hull, (length, 3)))
    env.points = env.q.new_tensor(np.stack(points))[env.shape_id]
    env.vertices = env.q.new_tensor(np.stack(vertices))
    return props


def mesh_info(meshes, keep):
    centers = []
    radii = []
    ids = []
    for m in meshes:
        verts = np.asarray(m.vertices)
        centers.append(verts.mean(0))
        radii.append(np.linalg.norm(verts - centers[-1], axis=1).max())
        mesh = wp.Mesh(
            points=wp.array(verts, dtype=wp.vec3),
            indices=wp.array(np.array(m.faces).ravel(), dtype=wp.int32),
            support_winding_number=True,
        )
        keep.append(mesh)
        ids.append(mesh.id)
    return [
        wp.array(np.array(ids, dtype=np.uint64), dtype=wp.uint64),
        wp.array(np.stack(centers), dtype=wp.vec3),
        wp.array(radii, dtype=wp.float32),
    ]


class Clearance:
    def __init__(self, e):
        m = e.mj_model
        bodies = {}
        for i, b in enumerate(m.geom_bodyid):
            if b in (0, e.obj):
                continue
            size = m.geom_size[i]
            if m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
                g = trimesh.creation.box(extents=2 * size)
            else:
                assert m.geom_type[i] == mj.mjtGeom.mjGEOM_CAPSULE
                g = trimesh.creation.capsule(radius=size[0], height=2 * size[1])
            g.vertices = (
                Rotation.from_quat(np.roll(m.geom_quat[i], -1)).apply(g.vertices)
                + m.geom_pos[i]
            )
            bodies.setdefault(b, []).append(g)
        meshes = {i: trimesh.util.concatenate(gs) for i, gs in bodies.items()}
        self.keep = []
        self.props = mesh_info(e.props, self.keep)
        self.robot = mesh_info(meshes.values(), self.keep)
        self.robot.insert(1, wp.array(list(meshes), dtype=wp.int32))
        self.verts = []
        for omit_base in [False, True]:
            v = [
                (g.vertices, np.full(len(g.vertices), i))
                for i, g in meshes.items()
                if not omit_base or i != m.body("iiwa7_link_0").id
            ]
            x, b = map(np.concatenate, zip(*v))
            self.verts.append([wp.array(x, dtype=wp.vec3), wp.array(b, dtype=wp.int32)])
        self.slabs = [
            wp.zeros(e.num_envs, dtype=wp.vec3),
            wp.array([0.255, 0.0], dtype=wp.float32),
            wp.array([[-0.95, -0.15], [0.0, 0.0]], dtype=wp.float32),
            wp.array([[-0.75, 0.75], [0.0, 0.0]], dtype=wp.float32),
            wp.array([1, 0], dtype=wp.int32),
            wp.array([1, 0], dtype=wp.int32),
            0.02,
        ]
        self.ids = wp.from_torch(
            torch.arange(e.num_envs, dtype=torch.int32, device=e.device)
        )
        self.points = wp.from_torch(e.points, dtype=wp.vec3)
        self.which = wp.from_torch(e.shape_id.int())

    def valid(self, e):
        n = e.num_envs
        ob = wp.from_torch(
            torch.cat([e.q[:, 23:26], xyzw(e.q[:, 26:])], 1), dtype=wp.transformf
        )
        rb = wp.from_torch(torch.cat([e.xpos, xyzw(e.quat)], 2), dtype=wp.transformf)
        slab = wp.full(n, 1e6, dtype=wp.float32)
        gap = wp.full(n, 1e6, dtype=wp.float32)
        v, s = self.verts
        wp.launch(
            _object_points_slab_min,
            (n, 64),
            [self.ids, self.points, ob, *self.slabs, slab],
        )
        wp.launch(
            _robot_vertices_slab_min,
            (n, len(s[0])),
            [self.ids, *s, rb, *self.slabs, slab],
        )
        wp.launch(
            _object_points_mesh_min,
            (n, 64),
            [self.ids, self.points, ob, rb, *self.robot, 0.0, 1e6, gap],
        )
        wp.launch(
            _robot_vertices_object_mesh_min,
            (n, len(v[0])),
            [self.ids, *v, rb, ob, self.which, *self.props, 0.0, 1e6, gap],
        )
        return (T(slab) >= 0.02) & (T(gap) >= 0)


def build_bank(e, play, seed):
    size = 32 if play else 1024
    target = size if play else 2 * size
    groups = e.shape_id.cpu().numpy()
    slots = np.unique(groups)
    valid = [[] for _ in e.props]
    trials = 0
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        test = Clearance(e)
        while min(len(valid[i]) for i in slots) < target:
            trials += 1
            e.q[:] = e.initial
            e.q[:, :23] += e.random(23) - 0.5
            e.q[:, 6] = e.initial[6] + 6 * e.random() - 3
            e.q[:, :23].clamp_(e.lo, e.hi)
            e.q[:, 23:26] += e.random(3) * 0.4 - e.q.new_tensor([0.2, 0.2, 0])
            e.q[:, 26:] = euler(6.28 * (e.random(3) - 0.5))
            e.launch("kinematics", e.forward)
            palm = e.xpos[:, e.palm]
            near = e.random() < 0.25
            shift = e.random(3) * e.q.new_tensor([0.04, 0.08, 0.06]) + e.q.new_tensor(
                [0.03, -0.04, 0.02]
            )
            e.q[:, 23:26] = choose(
                near, palm + rotate(e.quat[:, e.palm], shift), e.q[:, 23:26]
            )
            e.q[:, 26:] = choose(near, e.random_quat(), e.q[:, 26:])
            keep = test.valid(e)
            far = (e.xpos[:, e.sites] - e.q[:, None, 23:26]).norm(dim=2).amax(1)
            distance = (e.q[:, 23:26] - e.q.new_tensor([-0.5, 0, 0.75])).norm(dim=1)
            rows = (
                torch.cat(
                    (
                        e.q,
                        far[:, None],
                        distance[:, None],
                        near[:, None],
                        keep[:, None],
                    ),
                    1,
                )
                .cpu()
                .numpy()
            )
            for i in slots:
                if len(valid[i]) < target:
                    valid[i].extend(rows[(groups == i) & (rows[:, -1] > 0)])
            if trials % 100 == 0:
                print("bank", trials, [len(valid[i]) for i in slots], flush=True)
    bank = np.zeros((len(valid), size, 30), dtype=np.float32)
    rng = np.random.default_rng(seed)
    counts = []
    for i in slots:
        rows = np.asarray(valid[i][:target])
        if not play:
            features = rows[:, 30:32]
            rows = rows[fps(features / np.ptp(features, axis=0).clip(1e-8), size, rng)]
        bank[i] = rows[:, :30]
        counts.append(int(rows[:, 32].sum()))
    print(
        "reset bank",
        size,
        "draws",
        trials,
        "in-hand proposals retained",
        counts,
        flush=True,
    )
    return e.q.new_tensor(bank).flatten(0, 1)


class Monitor:
    def __init__(self, e, size):
        self.size = size
        self.group = e.shape_id
        self.slots = self.group * size
        self.history = e.q.new_zeros(16 * size + 1, 10)
        self.ptr = self.group.new_zeros(16 * size)
        self.used = self.ptr.clone()

    def update(self, done, success):
        # Preserve lane order for simultaneous outcomes from the same slot.
        scratch = len(self.ptr)
        ids = torch.where(done, self.slots, scratch)
        keys, order = ids.sort(stable=True)
        count = torch.zeros_like(self.history[:, 0], dtype=torch.long).scatter_add_(
            0, ids, torch.ones_like(ids)
        )
        idx = (
            torch.arange(len(ids), device=ids.device)
            - ((count.cumsum(0) - count) + (count - 10).clamp_min(0))[keys]
        )
        dest = torch.where(idx >= 0, keys, scratch)
        self.history[dest, (self.ptr[dest.clamp_max(scratch - 1)] + idx) % 10] = (
            success[order].float()
        )
        inc = count[:-1].clamp_max(10)
        self.ptr.add_(inc).remainder_(10)
        self.used.add_(inc).clamp_max_(10)

    def draw(self, e, mask):
        rates = self.history[:-1].sum(1) / self.used.clamp_min(1)
        weights = ((rates + 1e-4) * (1 - rates + 1e-4)).sqrt().clamp_min(1e-4)
        # Draw independently with replacement for every lane within a shape.
        samples = torch.multinomial(
            weights.view(16, self.size), len(mask), replacement=True, generator=e.rng
        )
        pick = samples[self.group, torch.arange(len(mask), device=mask.device)]
        self.slots = torch.where(mask, self.group * self.size + pick, self.slots)
        return e.bank[self.slots]
