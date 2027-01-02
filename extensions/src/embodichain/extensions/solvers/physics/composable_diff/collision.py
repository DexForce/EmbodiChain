# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Pluggable differentiable collision detection modules."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import newton
import numpy as np
import torch
import warp as wp

from .interfaces import DiffContactBatch

__all__ = [
    "NoCollision",
    "NewtonTangentPlaneCollision",
    "SmoothAnalyticCollision",
    "build_collision",
]


def _quat_rotate_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3-vectors ``v`` by XYZW unit quaternions ``q`` (differentiable)."""
    q_xyz = q[..., :3]
    q_w = q[..., 3:4]
    t = 2.0 * torch.cross(q_xyz, v, dim=-1)
    return v + q_w * t + torch.cross(q_xyz, t, dim=-1)


def _quat_rotate_inv_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3-vectors ``v`` by conjugate of XYZW unit quaternions ``q``."""
    q_xyz = -q[..., :3]
    q_w = q[..., 3:4]
    t = 2.0 * torch.cross(q_xyz, v, dim=-1)
    return v + q_w * t + torch.cross(q_xyz, t, dim=-1)


def _transform_point(tf: torch.Tensor, p_local: torch.Tensor) -> torch.Tensor:
    """Apply ``(pos[3], quat_xyzw[4])`` transform to ``p_local``."""
    return tf[..., :3] + _quat_rotate_xyzw(tf[..., 3:7], p_local)


def _quat_mul_xyzw(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ),
        dim=-1,
    )


def _compose_transform(body_tf: torch.Tensor, shape_tf: torch.Tensor) -> torch.Tensor:
    pos = _transform_point(body_tf, shape_tf[..., :3])
    quat = _quat_mul_xyzw(body_tf[..., 3:7], shape_tf[..., 3:7])
    return torch.cat((pos, quat), dim=-1)


class NoCollision:
    """Zero-contact pass-through collision module."""

    is_torch_native: bool = False

    def prepare(self, model: Any, device: Any, *, num_worlds: int) -> None:
        del model, device, num_worlds

    def collide_warp(
        self, model: Any, state_in: Any, *, dt: float, requires_grad: bool
    ) -> DiffContactBatch:
        del model, state_in, dt, requires_grad
        return DiffContactBatch(newton_contacts=None, is_torch_native=False)

    def collide_torch(
        self,
        body_q: torch.Tensor,
        body_qd: torch.Tensor,
        params: Mapping[str, torch.Tensor],
        *,
        dt: float,
    ) -> DiffContactBatch:
        del body_q, body_qd, params, dt
        return DiffContactBatch(torch_contacts={}, is_torch_native=True)


class NewtonTangentPlaneCollision:
    """Open-source Newton CollisionPipeline + tangent-plane AD kinematics.

    Uses :class:`newton.CollisionPipeline` (broad phase + narrow phase run with
    ``record_tape=False``) followed by :func:`newton.eval_rigid_contact_kinematics`
    recorded on the active :class:`wp.Tape` so signed contact distances and
    world-space contact points differentiate through ``state_in.body_q``.

    Each call allocates fresh step-owned :class:`newton.Contacts` and kinematics
    output buffers so multi-step BPTT never aliases prior steps.
    """

    is_torch_native: bool = False

    def __init__(
        self,
        *,
        broad_phase: Any = None,
        narrow_phase: Any = None,
        reduce_contacts: bool = False,
        rigid_contact_max: int | None = None,
        sdf_hydroelastic_config: Any = None,
        run_kinematics_augment: bool = True,
    ) -> None:
        self._broad_phase = broad_phase
        self._narrow_phase = narrow_phase
        self._reduce_contacts = bool(reduce_contacts)
        self._rigid_contact_max = rigid_contact_max
        self._sdf_hydroelastic_config = sdf_hydroelastic_config
        self._run_kinematics_augment = bool(run_kinematics_augment)
        self._pipeline: Any | None = None
        self._device: Any | None = None

    def prepare(self, model: Any, device: Any, *, num_worlds: int) -> None:
        del num_worlds
        self._device = device
        kwargs: dict[str, Any] = {
            "reduce_contacts": self._reduce_contacts,
            "requires_grad": True,
        }
        if self._broad_phase is not None:
            kwargs["broad_phase"] = self._broad_phase
        if self._narrow_phase is not None:
            kwargs["narrow_phase"] = self._narrow_phase
        if self._rigid_contact_max is not None:
            kwargs["rigid_contact_max"] = int(self._rigid_contact_max)
        if self._sdf_hydroelastic_config is not None:
            kwargs["sdf_hydroelastic_config"] = self._sdf_hydroelastic_config
        self._pipeline = newton.CollisionPipeline(model, **kwargs)

    def collide_warp(
        self, model: Any, state_in: Any, *, dt: float, requires_grad: bool
    ) -> DiffContactBatch:
        del dt
        assert self._pipeline is not None
        contacts = self._pipeline.contacts()
        self._pipeline.collide(state_in, contacts)
        dist_wp = None
        p0_wp = None
        p1_wp = None
        max_c = int(getattr(contacts, "rigid_contact_max", 0))
        if self._run_kinematics_augment and max_c > 0:
            dist_wp = wp.zeros(
                max_c,
                dtype=wp.float32,
                device=model.device,
                requires_grad=requires_grad,
            )
            p0_wp = wp.zeros(
                max_c, dtype=wp.vec3, device=model.device, requires_grad=requires_grad
            )
            p1_wp = wp.zeros(
                max_c, dtype=wp.vec3, device=model.device, requires_grad=requires_grad
            )
            newton.eval_rigid_contact_kinematics(
                model,
                state_in,
                contacts,
                out_distance=dist_wp,
                out_point0_world=p0_wp,
                out_point1_world=p1_wp,
            )
        return DiffContactBatch(
            newton_contacts=contacts,
            distance_wp=dist_wp,
            point0_world_wp=p0_wp,
            point1_world_wp=p1_wp,
            is_torch_native=False,
        )

    def collide_torch(
        self,
        body_q: torch.Tensor,
        body_qd: torch.Tensor,
        params: Mapping[str, torch.Tensor],
        *,
        dt: float,
    ) -> DiffContactBatch:
        raise NotImplementedError("NewtonTangentPlaneCollision is Warp-native.")


class SmoothAnalyticCollision:
    """EmbodiChain-owned PyTorch smooth differentiable collision module.

    Reads static shape metadata directly from the finalized Newton ``Model``
    and computes vectorized, fully differentiable contacts with exact normal
    derivatives ``dn/dq`` and non-zero pre-contact support:

    - Dynamic Sphere / Box (8-corner manifold) / Capsule vs Plane shapes;
    - Per-world pairwise Sphere-Sphere, Sphere-Box, and Box-Box (corner-SDF).
    """

    is_torch_native: bool = True

    def __init__(
        self,
        *,
        include_ground_plane: bool = True,
        include_pairwise: bool = True,
        eps: float = 1e-6,
    ) -> None:
        self._include_ground_plane = bool(include_ground_plane)
        self._include_pairwise = bool(include_pairwise)
        self._eps = float(eps)
        self._prepared = False
        self._device = torch.device("cpu")
        self._num_worlds = 1
        self._body_count = 0
        self._body_com: torch.Tensor = torch.zeros((0, 3))
        self._body_world: torch.Tensor = torch.zeros((0,), dtype=torch.long)

        self._plane_normals: list[torch.Tensor] = []
        self._plane_offsets: list[torch.Tensor] = []

        self._spheres: dict[str, torch.Tensor] = {}
        self._boxes: dict[str, torch.Tensor] = {}
        self._capsules: dict[str, torch.Tensor] = {}

        self._ss_pairs: tuple[torch.Tensor, torch.Tensor] | None = None
        self._sb_pairs: tuple[torch.Tensor, torch.Tensor] | None = None
        self._bb_pairs: tuple[torch.Tensor, torch.Tensor] | None = None
        self._corner_signs: torch.Tensor = torch.tensor(
            [
                [-1.0, -1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, -1.0],
                [1.0, 1.0, 1.0],
            ],
            dtype=torch.float32,
        )

    def prepare(self, model: Any, device: Any, *, num_worlds: int) -> None:
        self._device = torch.device(wp.device_to_torch(device))
        self._num_worlds = int(num_worlds)
        self._body_count = int(model.body_count)
        self._corner_signs = self._corner_signs.to(self._device)
        self._body_com = torch.as_tensor(
            model.body_com.numpy(), dtype=torch.float32, device=self._device
        )
        self._body_world = torch.as_tensor(
            model.body_world.numpy(), dtype=torch.long, device=self._device
        )

        n_shapes = int(model.shape_count)
        if n_shapes == 0:
            self._prepared = True
            return

        shape_type = model.shape_type.numpy()
        shape_body = model.shape_body.numpy()
        shape_world = model.shape_world.numpy()
        shape_group = model.shape_collision_group.numpy()
        shape_scale = model.shape_scale.numpy()
        shape_tf = model.shape_transform.numpy()
        shape_flags = (
            model.shape_flags.numpy()
            if getattr(model, "shape_flags", None) is not None
            else np.ones(n_shapes, dtype=np.int32)
        )
        collide_flag = int(getattr(newton.ShapeFlags, "COLLIDE_SHAPES", 1))

        geo_plane = int(newton.GeoType.PLANE)
        geo_sphere = int(newton.GeoType.SPHERE)
        geo_box = int(newton.GeoType.BOX)
        geo_capsule = int(newton.GeoType.CAPSULE)

        self._plane_normals = []
        self._plane_offsets = []

        sphere_rows: list[int] = []
        box_rows: list[int] = []
        capsule_rows: list[int] = []

        for s in range(n_shapes):
            if not (int(shape_flags[s]) & collide_flag):
                continue
            st = int(shape_type[s])
            if st == geo_plane:
                if self._include_ground_plane:
                    tf_t = torch.as_tensor(
                        shape_tf[s], dtype=torch.float32, device=self._device
                    )
                    n_local = torch.tensor(
                        [0.0, 0.0, 1.0], dtype=torch.float32, device=self._device
                    )
                    n_w = _quat_rotate_xyzw(tf_t[3:7], n_local)
                    n_w = n_w / n_w.norm().clamp_min(1e-8)
                    self._plane_normals.append(n_w)
                    self._plane_offsets.append(tf_t[:3])
                continue
            if int(shape_body[s]) < 0:
                continue
            if st == geo_sphere:
                sphere_rows.append(s)
            elif st == geo_box:
                box_rows.append(s)
            elif st == geo_capsule:
                capsule_rows.append(s)

        def _pack(rows: list[int]) -> dict[str, torch.Tensor]:
            if not rows:
                return {}
            idx = np.asarray(rows, dtype=np.int64)
            return {
                "shape_id": torch.as_tensor(idx, dtype=torch.long, device=self._device),
                "body": torch.as_tensor(
                    shape_body[idx], dtype=torch.long, device=self._device
                ),
                "world": torch.as_tensor(
                    shape_world[idx], dtype=torch.long, device=self._device
                ),
                "group": torch.as_tensor(
                    shape_group[idx], dtype=torch.long, device=self._device
                ),
                "scale": torch.as_tensor(
                    shape_scale[idx], dtype=torch.float32, device=self._device
                ),
                "tf": torch.as_tensor(
                    shape_tf[idx], dtype=torch.float32, device=self._device
                ),
            }

        self._spheres = _pack(sphere_rows)
        self._boxes = _pack(box_rows)
        self._capsules = _pack(capsule_rows)

        excluded_body_pairs: set[tuple[int, int]] = set()
        if int(model.joint_count) > 0:
            jp = model.joint_parent.numpy()
            jc = model.joint_child.numpy()
            for p, c in zip(jp, jc):
                if int(p) >= 0 and int(c) >= 0:
                    a, b = (int(p), int(c)) if int(p) < int(c) else (int(c), int(p))
                    excluded_body_pairs.add((a, b))

        def _compatible(sa: int, sb: int) -> bool:
            ba, bb = int(shape_body[sa]), int(shape_body[sb])
            if ba == bb:
                return False
            pair = (ba, bb) if ba < bb else (bb, ba)
            if pair in excluded_body_pairs:
                return False
            wa, wb = int(shape_world[sa]), int(shape_world[sb])
            if wa != wb and wa >= 0 and wb >= 0:
                return False
            ga, gb = int(shape_group[sa]), int(shape_group[sb])
            if ga == 0 or gb == 0:
                return False
            if ga < 0 and ga == gb:
                return False
            return True

        if self._include_pairwise:

            def _group_by_world(rows: list[int]) -> dict[int, list[tuple[int, int]]]:
                by_w: dict[int, list[tuple[int, int]]] = {}
                for local_i, sid in enumerate(rows):
                    by_w.setdefault(int(shape_world[sid]), []).append((local_i, sid))
                return by_w

            sp_by_w = _group_by_world(sphere_rows)
            bx_by_w = _group_by_world(box_rows)

            ss_a, ss_b = [], []
            for w, items in sp_by_w.items():
                all_items = items + (sp_by_w.get(-1, []) if w >= 0 else [])
                for i in range(len(items)):
                    li, si = items[i]
                    for j in range(i + 1, len(all_items)):
                        lj, sj = all_items[j]
                        if _compatible(si, sj):
                            ss_a.append(li)
                            ss_b.append(lj)
            if ss_a:
                self._ss_pairs = (
                    torch.tensor(ss_a, dtype=torch.long, device=self._device),
                    torch.tensor(ss_b, dtype=torch.long, device=self._device),
                )

            sb_a, sb_b = [], []
            for w, sp_items in sp_by_w.items():
                bx_items = bx_by_w.get(w, []) + (bx_by_w.get(-1, []) if w >= 0 else [])
                for li, si in sp_items:
                    for lj, sj in bx_items:
                        if _compatible(si, sj):
                            sb_a.append(li)
                            sb_b.append(lj)
            if sb_a:
                self._sb_pairs = (
                    torch.tensor(sb_a, dtype=torch.long, device=self._device),
                    torch.tensor(sb_b, dtype=torch.long, device=self._device),
                )

            bb_a, bb_b = [], []
            for w, items in bx_by_w.items():
                all_items = items + (bx_by_w.get(-1, []) if w >= 0 else [])
                for i in range(len(items)):
                    li, si = items[i]
                    for j in range(i + 1, len(all_items)):
                        lj, sj = all_items[j]
                        if _compatible(si, sj):
                            bb_a.append(li)
                            bb_b.append(lj)
            if bb_a:
                self._bb_pairs = (
                    torch.tensor(bb_a, dtype=torch.long, device=self._device),
                    torch.tensor(bb_b, dtype=torch.long, device=self._device),
                )

        self._prepared = True

    def collide_warp(
        self, model: Any, state_in: Any, *, dt: float, requires_grad: bool
    ) -> DiffContactBatch:
        raise NotImplementedError("SmoothAnalyticCollision is PyTorch-native.")

    def collide_torch(
        self,
        body_q: torch.Tensor,
        body_qd: torch.Tensor,
        params: Mapping[str, torch.Tensor],
        *,
        dt: float,
    ) -> DiffContactBatch:
        del body_qd, params, dt
        assert self._prepared
        eps = self._eps

        body_a_list: list[torch.Tensor] = []
        body_b_list: list[torch.Tensor] = []
        world_list: list[torch.Tensor] = []
        dist_list: list[torch.Tensor] = []
        normal_list: list[torch.Tensor] = []
        pa_list: list[torch.Tensor] = []
        pb_list: list[torch.Tensor] = []

        def _append(ba, bb, w, d, n, pa, pb):
            body_a_list.append(ba)
            body_b_list.append(bb)
            world_list.append(w)
            dist_list.append(d)
            normal_list.append(n)
            pa_list.append(pa)
            pb_list.append(pb)

        sp_tf = (
            _compose_transform(body_q[self._spheres["body"]], self._spheres["tf"])
            if self._spheres
            else None
        )
        bx_tf = (
            _compose_transform(body_q[self._boxes["body"]], self._boxes["tf"])
            if self._boxes
            else None
        )
        cp_tf = (
            _compose_transform(body_q[self._capsules["body"]], self._capsules["tf"])
            if self._capsules
            else None
        )

        # 1. Plane contacts (A = static plane (-1), B = dynamic shape, normal = plane_normal)
        for n_p, o_p in zip(self._plane_normals, self._plane_offsets):
            if self._spheres and sp_tf is not None:
                c = sp_tf[:, :3]
                r = self._spheres["scale"][:, 0]
                d = ((c - o_p) * n_p).sum(dim=-1) - r
                n = n_p.unsqueeze(0).expand_as(c)
                pb = c - r.unsqueeze(-1) * n
                pa = pb - d.unsqueeze(-1) * n
                ba = torch.full_like(self._spheres["body"], -1)
                _append(ba, self._spheres["body"], self._spheres["world"], d, n, pa, pb)

            if self._boxes and bx_tf is not None:
                half = self._boxes["scale"]
                corners_local = self._corner_signs.unsqueeze(0) * half.unsqueeze(1)
                tf_exp = bx_tf.unsqueeze(1).expand(-1, 8, -1)
                corners_w = _transform_point(tf_exp, corners_local).reshape(-1, 3)
                d = ((corners_w - o_p) * n_p).sum(dim=-1)
                n = n_p.unsqueeze(0).expand_as(corners_w)
                pb = corners_w
                pa = pb - d.unsqueeze(-1) * n
                bb = self._boxes["body"].unsqueeze(1).expand(-1, 8).reshape(-1)
                ww = self._boxes["world"].unsqueeze(1).expand(-1, 8).reshape(-1)
                ba = torch.full_like(bb, -1)
                _append(ba, bb, ww, d, n, pa, pb)

            if self._capsules and cp_tf is not None:
                r = self._capsules["scale"][:, 0]
                hh = self._capsules["scale"][:, 1]
                zeros = torch.zeros_like(hh)
                ends_local = torch.stack(
                    (
                        torch.stack((zeros, zeros, hh), dim=-1),
                        torch.stack((zeros, zeros, -hh), dim=-1),
                    ),
                    dim=1,
                )
                tf_exp = cp_tf.unsqueeze(1).expand(-1, 2, -1)
                ends_w = _transform_point(tf_exp, ends_local).reshape(-1, 3)
                r_rep = r.unsqueeze(1).expand(-1, 2).reshape(-1)
                d = ((ends_w - o_p) * n_p).sum(dim=-1) - r_rep
                n = n_p.unsqueeze(0).expand_as(ends_w)
                pb = ends_w - r_rep.unsqueeze(-1) * n
                pa = pb - d.unsqueeze(-1) * n
                bb = self._capsules["body"].unsqueeze(1).expand(-1, 2).reshape(-1)
                ww = self._capsules["world"].unsqueeze(1).expand(-1, 2).reshape(-1)
                ba = torch.full_like(bb, -1)
                _append(ba, bb, ww, d, n, pa, pb)

        # 2. Pairwise Sphere-Sphere (full dn/dq)
        if self._ss_pairs is not None and sp_tf is not None:
            ia, ib = self._ss_pairs
            ca, cb = sp_tf[ia, :3], sp_tf[ib, :3]
            ra, rb = self._spheres["scale"][ia, 0], self._spheres["scale"][ib, 0]
            delta = cb - ca
            dist_c = torch.sqrt((delta * delta).sum(dim=-1) + eps * eps)
            n = delta / dist_c.unsqueeze(-1)
            d = dist_c - (ra + rb)
            pa = ca + ra.unsqueeze(-1) * n
            pb = cb - rb.unsqueeze(-1) * n
            w = torch.where(
                self._spheres["world"][ia] >= 0,
                self._spheres["world"][ia],
                self._spheres["world"][ib],
            )
            _append(
                self._spheres["body"][ia], self._spheres["body"][ib], w, d, n, pa, pb
            )

        # 3. Pairwise Sphere-Box (A = Box, B = Sphere, normal A->B, full dn/dq)
        if self._sb_pairs is not None and sp_tf is not None and bx_tf is not None:
            i_sp, i_bx = self._sb_pairs
            cs = sp_tf[i_sp, :3]
            rs = self._spheres["scale"][i_sp, 0]
            b_pos = bx_tf[i_bx, :3]
            b_quat = bx_tf[i_bx, 3:7]
            b_half = self._boxes["scale"][i_bx]
            p_loc = _quat_rotate_inv_xyzw(b_quat, cs - b_pos)
            q_loc = torch.clamp(p_loc, -b_half, b_half)
            diff_loc = p_loc - q_loc
            ext_dist = torch.sqrt((diff_loc * diff_loc).sum(dim=-1) + eps * eps)
            face_gap = p_loc.abs() - b_half
            inside = face_gap.max(dim=-1).values < 0.0
            face_idx = face_gap.argmax(dim=-1)
            one_hot = torch.nn.functional.one_hot(face_idx, num_classes=3).to(
                p_loc.dtype
            )
            sign_loc = torch.where(
                p_loc >= 0.0, torch.ones_like(p_loc), -torch.ones_like(p_loc)
            )
            n_in_loc = one_hot * sign_loc
            n_out_loc = diff_loc / ext_dist.unsqueeze(-1)
            n_loc = torch.where(inside.unsqueeze(-1), n_in_loc, n_out_loc)
            d = torch.where(inside, face_gap.max(dim=-1).values - rs, ext_dist - rs)
            n = _quat_rotate_xyzw(b_quat, n_loc)
            pa = _transform_point(bx_tf[i_bx], q_loc)
            pb = cs - rs.unsqueeze(-1) * n
            w = torch.where(
                self._spheres["world"][i_sp] >= 0,
                self._spheres["world"][i_sp],
                self._boxes["world"][i_bx],
            )
            _append(
                self._boxes["body"][i_bx], self._spheres["body"][i_sp], w, d, n, pa, pb
            )

        # 4. Pairwise Box-Box via 8 corners of each box against peer box SDF
        if self._bb_pairs is not None and bx_tf is not None:
            ia, ib = self._bb_pairs
            for src_idx, dst_idx in ((ia, ib), (ib, ia)):
                src_half = self._boxes["scale"][src_idx]
                corners_local = self._corner_signs.unsqueeze(0) * src_half.unsqueeze(1)
                src_tf_exp = bx_tf[src_idx].unsqueeze(1).expand(-1, 8, -1)
                corners_w = _transform_point(src_tf_exp, corners_local).reshape(-1, 3)

                dst_tf_exp = (
                    bx_tf[dst_idx].unsqueeze(1).expand(-1, 8, -1).reshape(-1, 7)
                )
                dst_half = (
                    self._boxes["scale"][dst_idx]
                    .unsqueeze(1)
                    .expand(-1, 8, -1)
                    .reshape(-1, 3)
                )
                p_loc = _quat_rotate_inv_xyzw(
                    dst_tf_exp[:, 3:7], corners_w - dst_tf_exp[:, :3]
                )
                q_loc = torch.clamp(p_loc, -dst_half, dst_half)
                diff_loc = p_loc - q_loc
                ext_dist = torch.sqrt((diff_loc * diff_loc).sum(dim=-1) + eps * eps)
                face_gap = p_loc.abs() - dst_half
                inside = face_gap.max(dim=-1).values < 0.0
                face_idx = face_gap.argmax(dim=-1)
                one_hot = torch.nn.functional.one_hot(face_idx, num_classes=3).to(
                    p_loc.dtype
                )
                sign_loc = torch.where(
                    p_loc >= 0.0, torch.ones_like(p_loc), -torch.ones_like(p_loc)
                )
                n_loc = torch.where(
                    inside.unsqueeze(-1),
                    one_hot * sign_loc,
                    diff_loc / ext_dist.unsqueeze(-1),
                )
                d = torch.where(inside, face_gap.max(dim=-1).values, ext_dist)
                n = _quat_rotate_xyzw(dst_tf_exp[:, 3:7], n_loc)
                pa = _transform_point(dst_tf_exp, q_loc)
                pb = corners_w
                ba = self._boxes["body"][dst_idx].unsqueeze(1).expand(-1, 8).reshape(-1)
                bb = self._boxes["body"][src_idx].unsqueeze(1).expand(-1, 8).reshape(-1)
                w_src = self._boxes["world"][src_idx]
                w_dst = self._boxes["world"][dst_idx]
                ww = (
                    torch.where(w_src >= 0, w_src, w_dst)
                    .unsqueeze(1)
                    .expand(-1, 8)
                    .reshape(-1)
                )
                _append(ba, bb, ww, d, n, pa, pb)

        if not dist_list:
            return DiffContactBatch(torch_contacts={}, is_torch_native=True)

        return DiffContactBatch(
            torch_contacts={
                "body_a": torch.cat(body_a_list, dim=0),
                "body_b": torch.cat(body_b_list, dim=0),
                "world": torch.cat(world_list, dim=0),
                "distance": torch.cat(dist_list, dim=0),
                "normal": torch.cat(normal_list, dim=0),
                "point_a": torch.cat(pa_list, dim=0),
                "point_b": torch.cat(pb_list, dim=0),
                "body_com": self._body_com,
                "body_count": self._body_count,
                "num_worlds": self._num_worlds,
            },
            is_torch_native=True,
        )


def build_collision(spec: Any, options: dict[str, Any]) -> Any:
    """Resolve a collision module name or instance."""
    if not isinstance(spec, str):
        return spec
    name = spec.strip().lower()
    if name in ("none", "off", "disabled"):
        return NoCollision()
    if name in ("newton", "newton_tangent", "tangent_plane"):
        return NewtonTangentPlaneCollision(
            broad_phase=options.get("broad_phase", None),
            narrow_phase=options.get("narrow_phase", None),
            reduce_contacts=bool(options.get("reduce_contacts", False)),
            rigid_contact_max=options.get("rigid_contact_max", None),
            sdf_hydroelastic_config=options.get("sdf_hydroelastic_config", None),
            run_kinematics_augment=bool(options.get("run_kinematics_augment", True)),
        )
    if name in ("smooth", "smooth_analytic", "analytic_smooth"):
        return SmoothAnalyticCollision(
            include_ground_plane=bool(options.get("include_ground_plane", True)),
            include_pairwise=bool(options.get("include_pairwise", True)),
            eps=float(options.get("collision_eps", 1e-6)),
        )
    raise ValueError(
        f"Unknown composable collision {spec!r}; expected 'none', 'newton_tangent', "
        "'smooth_analytic', or a DiffCollisionModule instance."
    )
