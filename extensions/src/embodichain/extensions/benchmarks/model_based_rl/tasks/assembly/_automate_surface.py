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

"""AutoMate CAD contact with nested surface witnesses and local feature derivatives."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import warp as wp
from scipy.spatial import cKDTree

from embodichain.utils.device_utils import current_warp_stream

from ._cad_contact import carrier_rotation, contact_wrench

__all__ = ["AutoMateContact"]


@wp.kernel(enable_backward=False)
def _measure(
    meshes: wp.array(dtype=wp.uint64),
    bounds: wp.array2d(dtype=wp.vec3),
    origin: wp.array(dtype=wp.vec3),
    rotations: wp.array(dtype=wp.mat33),
    bank: wp.array(dtype=wp.vec3),
    world: wp.array(dtype=int),
    distances: wp.array(dtype=float),
    faces: wp.array(dtype=int),
    bary: wp.array(dtype=wp.vec2),
):
    # One lane per point, including extra samples for larger parts. A
    # winding-number test is required even for nominally watertight sockets:
    # axis rays grazing shared vertices can flip the sign of large gaps.
    i = wp.tid()
    e = world[i]
    mesh = meshes[e]
    x = (origin[e] + rotations[e] * bank[i]) * 1000.0
    low = bounds[e, 0]
    high = bounds[e, 1]
    d = wp.float32(1500.0)
    f = wp.int32(-1)
    b = wp.vec2(0.0)
    if (
        x[0] < low[0]
        or x[1] < low[1]
        or x[2] < low[2]
        or x[0] > high[0]
        or x[1] > high[1]
        or x[2] > high[2]
    ):
        plain = wp.mesh_query_point_no_sign(mesh, x, 1500.0)
        if plain.result:
            f = plain.face
            b = wp.vec2(plain.u, plain.v)
            d = wp.length(x - wp.mesh_eval_position(mesh, f, b[0], b[1]))
    else:
        hit = wp.mesh_query_point_sign_winding_number(mesh, x, 1500.0, 2.0, 0.5)
        if hit.result:
            f = hit.face
            b = wp.vec2(hit.u, hit.v)
            d = hit.sign * wp.length(x - wp.mesh_eval_position(mesh, f, b[0], b[1]))
    distances[i] = d
    faces[i] = f
    bary[i] = b


@wp.kernel(enable_backward=False)
def _closest(
    meshes: wp.array(dtype=wp.uint64),
    offsets: wp.array2d(dtype=int),
    origin: wp.array(dtype=wp.vec3),
    rotations: wp.array(dtype=wp.mat33),
    bank: wp.array(dtype=wp.vec3),
    distances: wp.array(dtype=float),
    faces: wp.array(dtype=int),
    bary: wp.array(dtype=wp.vec2),
    chosen: wp.array2d(dtype=wp.int32),
    distance: wp.array2d(dtype=float),
    normal: wp.array2d(dtype=wp.vec3),
    edge: wp.array2d(dtype=wp.vec3),
    curvature: wp.array2d(dtype=float),
):
    env, slot = wp.tid()
    m = meshes[env]
    lo = offsets[env, slot]
    best = wp.float32(1500.0)
    picked = wp.int32(lo)
    for j in range(lo, offsets[env, slot + 1]):
        if distances[j] < best:
            best = distances[j]
            picked = j
    face = faces[picked]
    u = bary[picked][0]
    v = bary[picked][1]
    n = wp.vec3(0.0)
    a = wp.vec3(0.0)
    k = wp.float32(0.0)
    if face >= 0:
        x = (origin[env] + rotations[env] * bank[picked]) * 1000.0
        n = wp.sign(best) * wp.normalize(x - wp.mesh_eval_position(m, face, u, v))
        if wp.abs(best) < 1.0e-5:
            n = wp.mesh_eval_face_normal(m, face)
        elif u < 1.0e-5 or v < 1.0e-5 or 1.0 - u - v < 1.0e-5:
            # For an edge the closest point follows motion parallel to that
            # edge. For a vertex it is fixed. Never divide by a vanishing gap.
            if wp.abs(best) > 1.0e-4:
                k = 1000.0 / best
            p0 = wp.mesh_eval_position(m, face, 1.0, 0.0)
            p1 = wp.mesh_eval_position(m, face, 0.0, 1.0)
            p2 = wp.mesh_eval_position(m, face, 0.0, 0.0)
            if u >= 1.0e-5 and v >= 1.0e-5:
                a = wp.normalize(p0 - p1)
            elif u >= 1.0e-5 and 1.0 - u - v >= 1.0e-5:
                a = wp.normalize(p0 - p2)
            elif v >= 1.0e-5 and 1.0 - u - v >= 1.0e-5:
                a = wp.normalize(p1 - p2)
    chosen[env, slot] = picked
    distance[env, slot] = best * 0.001
    normal[env, slot] = n
    edge[env, slot] = a
    curvature[env, slot] = k


class AutoMateContact:
    """Fit AutoMate contact supports to the socket meshes.

    One witness per support contributes force. Discrete winner changes, mesh
    seams and changes in the active set are nonsmooth. Within a fixed feature
    both the signed distance and its unit normal propagate gradients.
    """

    def __init__(self, root: Path, count: int, device: torch.device) -> None:
        # The mesh solver uses the fitted anchors, not the old volume grids.
        # Keep the original 80 points for the four geometry observations.
        self.names = sorted(p.stem for p in root.glob("*.npz") if p.stem.isdigit())
        if len(self.names) != 100:
            raise ValueError("Expected 100 numbered AutoMate parts.")
        self.index = torch.arange(count, device=device) % len(self.names)
        ids = np.arange(count) % len(self.names)
        anchors = []
        travel = []
        for name in self.names:
            with np.load(root / f"{name}.npz", allow_pickle=False) as pack:
                anchors.append(pack["points"])
                travel.append(pack["travel"])
        anchors = np.stack(anchors)
        with np.load(root / "automate_p0.npz", allow_pickle=False) as pack:
            if pack["names"].tolist() != self.names:
                raise ValueError("Mismatched AutoMate part ordering.")
            support = np.concatenate((anchors, pack["points"]), axis=1)
            digest = str(pack["sha256"])
        self.points = torch.as_tensor(anchors[ids], device=device, dtype=torch.float32)
        self.offset = self.points.new_tensor([0.0, 0.0, 0.068])
        self.travel = torch.as_tensor(
            np.asarray(travel)[ids], device=device, dtype=torch.float32
        )
        path = root / "automate_p1.npz"
        wp.init()
        self._meshes = {}
        groups = {}
        ranges = {}
        limits = {}
        with np.load(path, allow_pickle=False) as data:
            points = data["points"]
            closed = data["closed"]
            if (
                data["names"].tolist() != self.names
                or points.ndim != 4
                or points.shape[0] != len(self.names)
                or points.shape[-1] != 3
                or points.shape[2] != 8
                or str(data["sha256"]) != digest
                or closed.shape != (len(self.names),)
                or not np.isfinite(points).all()
                or not np.array_equal(points[:, :, 0], support)
            ):
                raise ValueError(
                    "The AutoMate mesh sample bank does not match the fitted supports."
                )
            self._slots = points.shape[1]
            for idx in np.unique(ids):
                name = self.names[idx]
                bank = points[idx]
                if "extra" + name in data:
                    bank = np.concatenate((bank, data["extra" + name]), axis=1)
                if not np.isfinite(bank).all():
                    raise ValueError("Non-finite AutoMate surface points.")
                # Keep each original anchor, then assign all remaining samples
                # to the closest anchor using a stable permutation.
                anchor = bank[:, 0]
                extra = bank[:, 1:].reshape(-1, 3)
                owner = np.r_[np.arange(len(anchor)), cKDTree(anchor).query(extra)[1]]
                groups[idx] = np.vstack([anchor, extra])[
                    np.argsort(owner, kind="stable")
                ]
                ranges[idx] = np.r_[0, np.bincount(owner).cumsum()]
                vertices = data["v" + name]
                faces = data["f" + name]
                if (
                    vertices.ndim != 2
                    or vertices.shape[1] != 3
                    or not np.isfinite(vertices).all()
                    or faces.ndim != 1
                    or not faces.size
                    or faces.size % 3
                    or faces.dtype.kind not in "iu"
                    or faces.min() < 0
                    or faces.max() >= len(vertices)
                ):
                    raise ValueError(f"Invalid P1 socket geometry for {name}")
                limits[idx] = np.stack([vertices.min(0), vertices.max(0)]) * 1000
                self._meshes[idx] = wp.Mesh(
                    points=wp.array(vertices * 1000, dtype=wp.vec3, device=str(device)),
                    indices=wp.array(faces, dtype=wp.int32, device=str(device)),
                    support_winding_number=True,
                )
            self._ids = wp.array(
                [self._meshes[i].id for i in ids], dtype=wp.uint64, device=str(device)
            )
        lengths = np.array([len(groups[i]) for i in ids])
        offsets = (
            np.stack([ranges[i] for i in ids]) + (lengths.cumsum() - lengths)[:, None]
        )
        self._bank = (
            self.points.new_tensor(np.vstack([groups[i] for i in ids])) - self.offset
        )
        self._offsets = wp.array(
            offsets.astype(np.int32), dtype=wp.int32, device=str(device)
        )
        self._world = wp.array(
            np.repeat(np.arange(len(ids), dtype=np.int32), lengths),
            dtype=wp.int32,
            device=str(device),
        )
        self._bounds = wp.array(
            np.stack([limits[i] for i in ids]), dtype=wp.vec3, device=str(device)
        )
        self.sample_count = len(self._bank)

    @torch.no_grad()
    def _geometry(
        self, pose: torch.Tensor, rot: torch.Tensor, goal: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        origin = (pose[:, :3] - goal + self.offset).contiguous()
        rot = rot.detach().contiguous()
        transform = [
            wp.from_torch(origin, dtype=wp.vec3),
            wp.from_torch(rot, dtype=wp.mat33),
            wp.from_torch(self._bank, dtype=wp.vec3),
        ]
        distances = pose.new_empty((self.sample_count,))
        faces = pose.new_empty((self.sample_count,), dtype=torch.int32)
        bary = pose.new_empty((self.sample_count, 2))
        hits = [
            wp.from_torch(distances),
            wp.from_torch(faces),
            wp.from_torch(bary, dtype=wp.vec2),
        ]
        shape = (len(pose), self._slots)
        chosen = pose.new_empty(shape, dtype=torch.int32)
        distance = pose.new_empty(shape)
        n = pose.new_empty((*shape, 3))
        a = torch.empty_like(n)
        k = torch.empty_like(distance)
        device = pose.device
        stream = current_warp_stream(device)
        wp.launch(
            _measure,
            dim=self.sample_count,
            device=str(device),
            stream=stream,
            inputs=[self._ids, self._bounds, *transform, self._world],
            outputs=hits,
        )
        wp.launch(
            _closest,
            dim=shape,
            device=str(device),
            stream=stream,
            inputs=[self._ids, self._offsets, *transform, *hits],
            outputs=[
                wp.from_torch(chosen),
                wp.from_torch(distance),
                wp.from_torch(n, dtype=wp.vec3),
                wp.from_torch(a, dtype=wp.vec3),
                wp.from_torch(k),
            ],
        )
        return distance, chosen, n, a, k

    @torch.no_grad()
    def peak_depth(self, pose: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """Measure an endpoint using the same support search as the solver."""
        distance = self._geometry(pose, carrier_rotation(pose), goal)[0]
        return (-distance).relu().amax(1)

    def contact(
        self, pose: torch.Tensor, velocity: torch.Tensor, goal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute spring, damping and friction on the selected witnesses."""
        rot = carrier_rotation(pose)
        raw, chosen, n, axis, k = self._geometry(pose, rot, goal)
        picked = self._bank[chosen.long()]
        arm = picked @ rot.transpose(1, 2)
        position = (pose[:, :3] - goal)[:, None, :] + arm
        delta = position - position.detach()
        dn = (n * delta).sum(-1)
        d = raw + dn
        normal = n + k[..., None] * (
            delta - n * dn[..., None] - axis * (axis * delta).sum(-1, keepdim=True)
        )
        return contact_wrench(rot, velocity, arm, d, normal)
