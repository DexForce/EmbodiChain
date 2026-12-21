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

"""Simulation-independent, object-relative dexterous grasp generation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from embodichain.compute.geometry.dexterous import (
    ContactHit,
    DexterousHand,
    GraspFinger,
    GraspRejected,
    GraspTarget,
)
from .config import (
    DexterousHandCfg,
    DexterousGraspPoseGeneratorCfg,
    DexterousPreshapeCfg,
)
from ._preshape import _expand_preshapes
from ._proposals import _pose, _proposals, _templates, _unit

__all__ = ["DexterousGraspPoseGenerator", "DexterousGraspCandidates"]


@dataclass(frozen=True)
class DexterousGraspCandidates:
    """Aligned geometric solutions for one object pose.

    All tensors share a leading candidate dimension. Positions and normals
    are in the object frame except ``poses``, which contains world TCPs.
    Only masked contact entries are valid. Link indices refer to ``link_names``.
    ``preshape_id`` is the template index and ``top_down`` marks the top branch
    of a mixed search. ``pair_id`` indexes the mesh's prepared antipodal pairs,
    ``approach_id`` indexes the requested direction (zero in automatic mode),
    and ``roll_rad`` is the rotation about the ordered pair axis.
    ``qpos`` is the first-contact posture in ``joint_names`` order, without
    preload. Unreached fingers stay at ``pregrasp_qpos``.
    """

    poses: torch.Tensor
    object_from_tcp: torch.Tensor
    object_from_palm: torch.Tensor
    candidate_ids: torch.Tensor
    preshape_id: torch.Tensor
    top_down: torch.Tensor
    pair_id: torch.Tensor
    approach_id: torch.Tensor
    roll_rad: torch.Tensor
    pregrasp_qpos: torch.Tensor
    qpos: torch.Tensor
    qpos_full: torch.Tensor
    joint_names: tuple[str, ...]
    full_joint_names: tuple[str, ...]
    link_names: tuple[str, ...]
    contact_link_ids: torch.Tensor
    contact_points: torch.Tensor
    contact_hand_points: torch.Tensor
    contact_normals: torch.Tensor
    contact_gaps: torch.Tensor
    contact_mask: torch.Tensor
    costs: torch.Tensor
    diagnostics: dict[str, int]


@dataclass(frozen=True)
class _Solution:
    index: int
    template: int
    top_down: bool
    pair_id: int
    approach_id: int
    roll_rad: float
    pose: np.ndarray
    pre: np.ndarray
    q: np.ndarray
    hits: list[ContactHit]
    cost: float


def _numpy(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _directions(x: torch.Tensor | np.ndarray, count: int) -> np.ndarray:
    values = _numpy(x)
    if values.shape == (3,):
        values = np.broadcast_to(values, (count, 3))
    if values.shape != (count, 3):
        raise ValueError("Expected direction of shape (3,) or (B,3)")
    return np.stack([_unit(row) for row in values])


def _approaches(x: torch.Tensor, count: int) -> np.ndarray:
    """Preserve the (B, 3) contract and distinguish explicit direction sets."""
    values = _numpy(x)
    if values.shape in ((3,), (count, 3)):
        return _directions(values, count)
    if count == 1 and values.ndim == 2:
        values = values[None]
    if (
        values.ndim != 3
        or values.shape[0] not in (1, count)
        or not values.shape[1]
        or values.shape[2] != 3
    ):
        raise ValueError("Expected approaches (3,), (B,3), (1,K,3) or (B,K,3), K > 0")
    values = np.asarray(values, dtype=float)
    norms = np.linalg.norm(values, axis=2, keepdims=True)
    if not np.isfinite(norms).all() or (norms < 1e-9).any():
        raise ValueError("Expected finite nonzero approach directions")
    return np.broadcast_to(values / norms, (count, values.shape[1], 3))


class DexterousGraspPoseGenerator:
    """Find aligned TCP poses and multi-finger postures by rigid contact search.

    Args:
        hand_urdf: A rooted URDF with link collision geometry.
        hand_cfg: Active-joint order, independent fingers and calibrated preshapes.
        algorithm_cfg: Search and ranking parameters.

    Geometry runs on the CPU in double precision. Results reside on the
    object pose tensor's device. No simulation or robot registry is needed.
    """

    def __init__(
        self,
        *,
        hand_urdf: str | Path,
        hand_cfg: DexterousHandCfg,
        algorithm_cfg: DexterousGraspPoseGeneratorCfg | None = None,
    ) -> None:
        self._cfg = (
            algorithm_cfg.copy()
            if algorithm_cfg is not None
            else DexterousGraspPoseGeneratorCfg()
        )
        self._cfg.validate()
        self._calibration = hand_cfg.copy()
        self._calibration.validate()
        fingers = tuple(
            GraspFinger(tuple(f.joints), tuple(f.links), f.tip)
            for f in hand_cfg.fingers
        )
        self._hand = DexterousHand(
            hand_urdf,
            fingers,
            max_hulls=self._cfg.hull_count,
            ignored_pairs=hand_cfg.ignored_pairs,
            active_names=hand_cfg.joint_names,
        )
        self._tips = {f.tip: f for f in self._calibration.fingers}
        if any(
            not group or not set(group) <= self._tips.keys()
            for group in self._calibration.required_tip_groups
        ):
            raise ValueError("Required tip groups must contain known fingertips")
        self._calibration.preshapes = _expand_preshapes(self._hand, self._calibration)
        self._templates = _templates(self._hand, self._calibration)
        self._prepared: tuple[GraspTarget, np.ndarray] | None = None

    @property
    def preshapes(self) -> tuple[DexterousPreshapeCfg, ...]:
        """Resolved hand postures and alignments indexed by candidate preshape_id."""
        return tuple(t.copy() for t in self._calibration.preshapes)

    @property
    def link_names(self) -> tuple[str, ...]:
        """URDF link names in FK order, starting at the palm."""
        return self._hand.kin.link_names

    @property
    def collision_meshes(self) -> dict[str, list[np.ndarray]]:
        """Owned link-local convex piece vertices for visual inspection."""
        return {
            name: [v.copy() for v in parts] for name, parts in self._hand.parts.items()
        }

    def forward_kinematics(self, qpos: torch.Tensor) -> torch.Tensor:
        """Return palm-from-link matrices in link order for (..., D) active postures."""
        return torch.as_tensor(self._hand.kin.fk(_numpy(qpos)), device=qpos.device)

    def expand_qpos(self, qpos: torch.Tensor) -> torch.Tensor:
        """Expand active postures into URDF order, including mimic offsets."""
        return torch.as_tensor(self._hand.kin.expand(_numpy(qpos)), device=qpos.device)

    def preload_targets(
        self, rows: DexterousGraspCandidates, *, ratio: float = 0.1
    ) -> torch.Tensor:
        """Add per-group preload along the closing direction up to each endpoint.

        Args:
            rows: Aligned geometric candidates returned by this generator.
            ratio: Fraction of the full closing stroke, scaled by each group.

        Returns:
            Active driver targets, leaving geometric qpos untouched.
        """
        if not 0 <= ratio <= 1 or rows.joint_names != self._hand.kin.active_names:
            raise ValueError(
                "Expected this hand's joint order and preload ratio in [0,1]"
            )
        change = rows.qpos.new_tensor(np.stack([t.change for t in self._templates]))
        stroke = change[rows.preshape_id]
        scale = np.zeros(len(rows.joint_names))
        for group, finger in zip(
            self._hand.groups, self._calibration.fingers, strict=True
        ):
            scale[group] = finger.preload_scale
        end = rows.pregrasp_qpos + stroke
        command = rows.qpos + ratio * rows.qpos.new_tensor(scale) * stroke
        clamped = torch.where(
            stroke >= 0, torch.minimum(command, end), torch.maximum(command, end)
        )
        # Unreached groups have zero displacement and must remain open.
        return torch.where(rows.qpos == rows.pregrasp_qpos, rows.qpos, clamped)

    def _prepare(
        self, vertices: torch.Tensor | np.ndarray, faces: torch.Tensor | np.ndarray
    ) -> tuple[GraspTarget, np.ndarray]:
        import trimesh
        from ..pg_grasp import AntipodalSampler, AntipodalSamplerCfg

        v, f = _numpy(vertices), _numpy(faces)
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or not len(v)
            or not np.isfinite(v).all()
            or f.ndim != 2
            or f.shape[1] != 3
            or not len(f)
            or f.dtype.kind not in "iu"
            or f.min() < 0
            or f.max() >= len(v)
        ):
            raise ValueError(
                "Invalid triangle mesh. Supply finite vertices and integer face indices"
            )
        if self._prepared is not None:
            cached = self._prepared[0].mesh
            if np.array_equal(v, cached.vertices) and np.array_equal(f, cached.faces):
                return self._prepared
        mesh = trimesh.Trimesh(vertices=v.copy(), faces=f.copy(), process=False)
        target = GraspTarget(mesh)
        sampler = AntipodalSampler(
            AntipodalSamplerCfg(
                n_sample=self._cfg.sample_count,
                min_length=self._calibration.min_span_m,
                max_length=self._calibration.max_span_m,
                max_angle=self._cfg.ray_deviation_angle,
            )
        )
        pairs = sampler.sample(
            torch.tensor(mesh.vertices, dtype=torch.float32), torch.tensor(mesh.faces)
        )
        self._prepared = target, np.unique(pairs.numpy().astype(float), axis=0)
        return self._prepared

    def prepare_mesh(
        self,
        *,
        mesh_vertices: torch.Tensor | np.ndarray,
        mesh_triangles: torch.Tensor | np.ndarray,
    ) -> torch.Tensor:
        """Prepare a closed mesh and return a copy of its local (P,2,3) point pairs."""
        return torch.from_numpy(self._prepare(mesh_vertices, mesh_triangles)[1].copy())

    def _contacts(
        self,
        target: GraspTarget,
        pose: np.ndarray,
        pre: np.ndarray,
        end: np.ndarray,
        plane: np.ndarray | None,
        approach: np.ndarray,
    ) -> tuple[np.ndarray, list[ContactHit]]:
        cfg = self._cfg
        q, hits = self._hand.solve(
            target,
            pose,
            pre,
            end,
            tol=cfg.contact_tolerance_m,
            self_steps=cfg.self_steps,
            support_plane=plane,
            pregrasp_clearance_m=cfg.pregrasp_clearance_m,
            approach=(
                approach * cfg.approach_distance_m if cfg.approach_distance_m else None
            ),
            additional_contacts=self._calibration.additional_contacts,
            required_tip_groups=self._calibration.required_tip_groups,
        )
        transforms = pose @ self._hand.kin.fk(q)
        for hit in hits:
            f = self._tips.get(hit.link)
            if f is None:
                continue
            t = transforms[self._hand.idx[hit.link]]
            local = t[:3, :3].T @ (hit.hand_point - t[:3, 3])
            normal = t[:3, :3].T @ hit.inward
            if (
                f.min_projection_m is not None
                and local @ _unit(f.tip_axis) < f.min_projection_m
            ) or (
                f.pad_normal is not None
                and normal @ _unit(f.pad_normal) < f.min_pad_cosine
            ):
                raise GraspRejected("off_tip:" + hit.link)
        return q, hits

    def _redundant(self, a: _Solution, b: _Solution) -> bool:
        cfg = self._cfg
        if (
            np.linalg.norm(a.pose[:3, 3] - b.pose[:3, 3]) > cfg.nms_distance_m
            or np.max(abs(a.q - b.q)) > cfg.nms_joint_tolerance
        ):
            return False
        cosine = (np.sum(a.pose[:3, :3] * b.pose[:3, :3]) - 1) * 0.5
        return bool(cosine >= np.cos(cfg.nms_angle_rad) - 1.0e-12)

    def _search(
        self,
        target: GraspTarget,
        pairs: np.ndarray,
        world: np.ndarray,
        direction: np.ndarray,
        region: np.ndarray | None,
        device: torch.device,
    ) -> DexterousGraspCandidates:
        cfg = self._cfg
        threshold = np.cos(np.deg2rad(cfg.approach_tolerance_deg))
        plane = (
            world.T @ np.asarray(cfg.support_plane)
            if cfg.support_plane is not None
            else None
        )
        rng = np.random.default_rng([cfg.seed, 1])
        counts = Counter()
        solutions = []
        modes = [(False, direction)]
        if cfg.include_top_down and direction.ndim == 1:
            modes.append((True, -_unit(cfg.side_axis)))
        for top_down, axis in modes:
            options = _proposals(
                target, pairs, self._calibration, cfg, axis, region, top_down=top_down
            )
            for template_id, pair_id, center_cost, variants in options:
                counts["base_proposals"] += 1
                t = self._templates[template_id]
                pre = None
                for variant in variants:
                    index = counts["proposed"]
                    counts["proposed"] += 1
                    if top_down:
                        counts["proposed_top_down"] += 1
                    if variant.alignment < threshold - 1.0e-8:
                        counts["approach_direction"] += 1
                        continue
                    if pre is None:
                        pre = t.start + rng.uniform(-t.jitter, t.jitter)
                    try:
                        q, hits = self._contacts(
                            target,
                            variant.pose,
                            pre,
                            pre + t.change,
                            plane,
                            variant.approach,
                        )
                    except GraspRejected as exc:
                        counts[str(exc)] += 1
                        continue
                    counts["geometric"] += 1
                    solutions.append(
                        _Solution(
                            index,
                            template_id,
                            top_down,
                            pair_id,
                            variant.direction_id,
                            variant.roll,
                            variant.pose,
                            pre,
                            q,
                            hits,
                            0.5 * (1 - variant.alignment) + center_cost,
                        )
                    )
        selected = []
        for row in sorted(solutions, key=lambda r: r.cost):
            if any(self._redundant(row, other) for other in selected):
                counts["duplicate"] += 1
                continue
            selected.append(row)
            if len(selected) == cfg.max_candidates:
                break
        counts["retained"] = len(selected)
        return self._pack(selected, world, device, dict(counts))

    def _pack(
        self,
        rows: list[_Solution],
        world: np.ndarray,
        device: torch.device,
        counts: dict[str, int],
    ) -> DexterousGraspCandidates:
        kin = self._hand.kin
        k, d = len(rows), len(kin.active_names)
        palms = np.array([r.pose for r in rows]).reshape(k, 4, 4)
        tcp = palms @ np.asarray(self._calibration.palm_from_tcp)
        q = np.array([r.q for r in rows]).reshape(k, d)
        capacity = len(self._calibration.fingers) + len(
            self._calibration.additional_contacts
        )
        ids = np.full((k, capacity), -1, dtype=np.int64)
        # Paired object witness, hand witness, inward normal and scalar gap.
        contacts = np.zeros((k, capacity, 10))
        for i, row in enumerate(rows):
            for j, h in enumerate(row.hits):
                ids[i, j] = self._hand.idx[h.link]
                contacts[i, j] = np.r_[h.object_point, h.hand_point, h.inward, h.gap]

        def tensor(value: object, dtype: torch.dtype = torch.float64) -> torch.Tensor:
            return torch.as_tensor(value, device=device, dtype=dtype)

        return DexterousGraspCandidates(
            poses=tensor(world @ tcp),
            object_from_palm=tensor(palms),
            object_from_tcp=tensor(tcp),
            pregrasp_qpos=tensor(np.asarray([r.pre for r in rows]).reshape(k, d)),
            qpos=tensor(q),
            qpos_full=tensor(kin.expand(q)),
            candidate_ids=tensor([r.index for r in rows], torch.long),
            preshape_id=tensor([r.template for r in rows], torch.long),
            top_down=tensor([r.top_down for r in rows], torch.bool),
            pair_id=tensor([r.pair_id for r in rows], torch.long),
            approach_id=tensor([r.approach_id for r in rows], torch.long),
            roll_rad=tensor([r.roll_rad for r in rows]),
            joint_names=kin.active_names,
            full_joint_names=kin.full_names,
            link_names=kin.link_names,
            contact_points=tensor(contacts[:, :, :3]),
            contact_hand_points=tensor(contacts[:, :, 3:6]),
            contact_normals=tensor(contacts[:, :, 6:9]),
            contact_gaps=tensor(contacts[:, :, 9]),
            contact_mask=tensor(ids >= 0, torch.bool),
            contact_link_ids=tensor(ids, torch.long),
            costs=tensor([r.cost for r in rows]),
            diagnostics=counts,
        )

    def get_grasp_candidates(
        self,
        *,
        mesh_vertices: torch.Tensor | np.ndarray,
        mesh_triangles: torch.Tensor | np.ndarray,
        obj_poses: torch.Tensor,
        approach_direction: torch.Tensor,
        obj_longest_axis: torch.Tensor | None = None,
        is_positive_part: bool | torch.Tensor = True,
    ) -> list[DexterousGraspCandidates]:
        """Search a shared mesh independently for each requested world pose.

        Args:
            mesh_vertices: Object-local vertices of shape (V, 3) in metres.
            mesh_triangles: Integer triangle indices of shape (F, 3).
            obj_poses: World-from-object transforms of shape (B, 4, 4).
            approach_direction: World approach (3,) or (B, 3). Pass (1, K, 3)
                or (B, K, 3) to replace automatic side/top sampling with K
                directions per pair. For a single object (K, 3) with K > 1
                also selects this mode. Parallel projections are skipped.
            obj_longest_axis: Optional world direction defining a half-object region.
            is_positive_part: Use the positive projected half, shared or per object.

        Returns:
            One ranked geometric result per object. Failed searches have zero rows.
        """
        world = _numpy(obj_poses)
        if world.ndim != 3 or world.shape[1:] != (4, 4) or not len(world):
            raise ValueError("Expected obj_poses of shape (B,4,4), B > 0")
        directions = _approaches(approach_direction, len(world))
        axes = (
            None
            if obj_longest_axis is None
            else _directions(obj_longest_axis, len(world))
        )
        sign = np.asarray(_numpy(is_positive_part))
        if sign.dtype.kind != "b" or sign.shape not in ((), (len(world),)):
            raise ValueError(
                "is_positive_part must be a boolean or a boolean per object"
            )
        positive = np.broadcast_to(sign, (len(world),))
        target, pairs = self._prepare(mesh_vertices, mesh_triangles)
        result = []
        for i, transform in enumerate(world):
            transform = _pose(transform)
            to_object = transform[:3, :3].T
            region = (
                None
                if axes is None
                else to_object @ axes[i] * (1 if positive[i] else -1)
            )
            local = directions[i] @ to_object.T
            local /= np.linalg.norm(local, axis=-1, keepdims=True)
            result.append(
                self._search(
                    target,
                    pairs,
                    transform,
                    local,
                    region,
                    obj_poses.device,
                )
            )
        return result

    def get_valid_grasp_poses(
        self,
        *,
        mesh_vertices: torch.Tensor | np.ndarray,
        mesh_triangles: torch.Tensor | np.ndarray,
        obj_poses: torch.Tensor,
        approach_direction: torch.Tensor,
        obj_longest_axis: torch.Tensor | None = None,
        is_positive_part: bool | torch.Tensor = True,
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Return aligned (world TCPs, contact qpos, costs) per geometric query."""
        return [
            (r.poses, r.qpos, r.costs)
            for r in self.get_grasp_candidates(
                mesh_vertices=mesh_vertices,
                mesh_triangles=mesh_triangles,
                obj_poses=obj_poses,
                approach_direction=approach_direction,
                obj_longest_axis=obj_longest_axis,
                is_positive_part=is_positive_part,
            )
        ]

    def get_best_grasp_poses(
        self,
        *,
        mesh_vertices: torch.Tensor | np.ndarray,
        mesh_triangles: torch.Tensor | np.ndarray,
        obj_poses: torch.Tensor,
        approach_direction: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return a success mask, best world TCP and matching contact qpos per object.

        Failure placeholders are identity and zeros. Only successful rows may
        be submitted for physical validation.
        """
        rows = self.get_grasp_candidates(
            mesh_vertices=mesh_vertices,
            mesh_triangles=mesh_triangles,
            obj_poses=obj_poses,
            approach_direction=approach_direction,
        )
        valid = torch.tensor([len(r.qpos) > 0 for r in rows], device=obj_poses.device)
        poses = torch.eye(4, dtype=torch.float64, device=obj_poses.device).repeat(
            len(rows), 1, 1
        )
        q = poses.new_zeros((len(rows), len(self._hand.kin.active_names)))
        for i, r in enumerate(rows):
            if len(r.qpos):
                poses[i], q[i] = r.poses[0], r.qpos[0]
        return valid, poses, q
