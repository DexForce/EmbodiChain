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

"""Batched named-frame fitting followed by clip-local trajectory constraints."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
from embodichain.compute.trajectory.floating import resample_floating_trajectory
from embodichain.compute.trajectory._constraints import limit_rate
from embodichain.utils.math import matrix_from_quat

from ._rig import RetargetRig, Skeleton, FRAMES
from ._targets import robot_motion, targets, weights, Motion
from ._bvh import load_bvh
from ._stance import refine_support
from ._support import Feet, contact_offsets, leg_offsets, stabilize

__all__: list[str] = []


_HIPS = [FRAMES.index(side + "_hip") for side in ("left", "right")]
_ANKLES = [FRAMES.index(side + "_ankle") for side in ("left", "right")]


class FittedClip(NamedTuple):
    """Tracking states, scalar checks and per-frame projection diagnostics."""

    poses: np.ndarray
    velocities: np.ndarray
    quality: dict[str, float]
    corrections: np.ndarray


class Converter:
    """Keep one Newton workspace for all clips and splits of a robot pair."""

    def __init__(
        self,
        source: RetargetRig | Path,
        target: RetargetRig,
        device: str,
        batch_frames: int,
    ) -> None:
        from embodichain.lab.sim.motion.solvers.retargeting._ik import PoseFitter
        from embodichain.lab.sim.motion.solvers.retargeting._projection import (
            Projector,
            collision_model,
        )

        if batch_frames < 1:
            raise ValueError("Expected a positive IK frame budget")
        self.device = torch.empty(0, device=device).device
        self.target = Skeleton(target, self.device)
        self.mapping = source if isinstance(source, Path) else None
        self.source = (
            Skeleton(source, self.device) if isinstance(source, RetargetRig) else None
        )
        self.fitter = PoseFitter(
            self.target.xml,
            target.joints,
            self.target.links,
            weights(self.source is None, target.ik_weights),
            batch_frames,
            self.device,
        )
        escape = {}
        self.hips = {}
        for side, direction in (("left", 1), ("right", -1)):
            if target.foot_gap:
                axis, sign = self.target.seeds[side + "_hip_roll"]
                self.hips[axis] = direction * sign
            seed = self.target.seeds.get(side + "_shoulder_roll")
            elbow = self.target.seeds.get(side + "_elbow")
            if seed and elbow:
                axis, sign = seed
                escape[axis] = (direction * sign, elbow[0])
        self.projection = Projector(
            collision_model(target.asset, target.root, target.capsule_length),
            target.joints,
            target.limits,
            escape,
            tuple(self.hips),
            target.frames,
        )
        self.source_check = None
        if isinstance(source, RetargetRig):
            self.source_check = Projector(
                collision_model(source.asset, source.root, source.capsule_length),
                source.joints,
                source.limits,
                {},
            )
            if self.device.type == "cuda":
                # Neutral FK uses a single contiguous quaternion. Warm the strided
                # batch path after both rigs are calibrated, so first-call rounding
                # cannot change the first block of IK in a fresh process.
                poses = torch.zeros((2, 7 + len(source.joints)), device=self.device)
                poses[:, 6] = 1
                matrix_from_quat(poses[:, 3:7])
        self.batch = batch_frames

    def _fit(self, motion: Motion, origin: torch.Tensor) -> tuple[torch.Tensor, ...]:
        seed, goals, height, scale = targets(motion, self.target, self.source is None)
        center = motion.positions[:, _HIPS].mean(1) * scale
        return seed, goals, height, origin * scale, center, scale.expand(len(seed), 1)

    def _candidate(
        self, seed: torch.Tensor, goals: torch.Tensor, height: torch.Tensor
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        q = torch.cat(
            [
                self.fitter.solve(x, y)
                for x, y in zip(
                    seed.split(self.batch), goals.split(self.batch), strict=True
                )
            ]
        )
        poses = q.cpu().numpy().astype(np.float64)
        poses[:, 7:] = limit_rate(
            gaussian_filter1d(poses[:, 7:], 0.65, axis=0, mode="nearest").clip(
                *self.projection.bounds
            ),
            self.projection.rates,
        )
        return self._align(poses, height)

    def _align(
        self, poses: np.ndarray, height: torch.Tensor
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        # Filter complete clips before measuring support across batch boundaries.
        filtered = height.new_tensor(poses)
        chunks = [self.target.forward(x) for x in filtered.split(self.batch)]
        p, r = (torch.cat(parts) for parts in zip(*chunks))
        align = height - self.target.clearance(p, r)
        poses[:, 2] += align.cpu().numpy()
        p[:, :, 2] += align[:, None]
        return poses, p, r

    def _fit_contacts(
        self,
        candidate: tuple[np.ndarray, torch.Tensor, torch.Tensor],
        source_feet: Feet,
        travel: torch.Tensor,
        goals: torch.Tensor,
        height: torch.Tensor,
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        poses, p, r = candidate
        feet = self.target.feet(p, r)
        anchor = (goals[:, _HIPS, :2] - p[:, _HIPS, :2]).mean(1)
        delta, planted = contact_offsets(source_feet, feet, travel, anchor)
        points = feet.position + (feet.rotation @ feet.local[..., None]).squeeze(-1)
        filtered = height.new_tensor(poses)
        corrected = torch.cat(
            [
                self.target.correct_feet(*parts)
                for parts in zip(
                    filtered.split(self.batch),
                    points.split(self.batch),
                    delta.split(self.batch),
                    strict=True,
                )
            ]
        )
        poses[:, 7:] = limit_rate(
            corrected.cpu().numpy().astype(np.float64).clip(*self.projection.bounds),
            self.projection.rates,
        )
        return self._align(poses, height * (1 - planted))

    def _project(
        self,
        poses: np.ndarray,
        p: torch.Tensor,
        r: torch.Tensor,
        *,
        nominal: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        spread = None
        if self.hips:
            angle = self.target.abduction(p, r).cpu().numpy()
            spread = np.zeros_like(poses[:, 7:])
            for axis, sign in self.hips.items():
                spread[:, axis] = sign * angle
        return self.projection.refine(poses, spread, nominal=nominal)

    def clip(
        self,
        source: np.ndarray | Path,
        *,
        source_quality: dict[str, float] | None = None,
    ) -> FittedClip:
        """Fit a complete clip. No smoothing or derivative spans a clip boundary."""
        # Remove horizontal translation before FK and IK. Otherwise even two
        # identical stances can take different solver steps far from the origin.
        blocks = []
        footprints = []
        if isinstance(source, Path):
            human = load_bvh(source, self.mapping, self.device)
            source_feet = human.feet
            for i in range(0, len(human.positions), self.batch):
                span = slice(i, i + self.batch)
                points = human.positions[span]
                origin = points[:, 0, :2].clone()
                points[:, :, :2] -= origin[:, None]
                motion = Motion(
                    points,
                    human.rotations[span],
                    human.reference,
                    {},
                    Feet(*(a[span] for a in human.feet)),
                )
                blocks.append(self._fit(motion, origin))
        else:
            if (
                not np.isfinite(source).all()
                or (np.linalg.norm(source[:, 3:7], axis=1) < 1e-8).any()
            ):
                raise ValueError("Invalid source pose")
            for i in range(0, len(source), self.batch):
                x = torch.tensor(
                    source[i : i + self.batch], dtype=torch.float32, device=self.device
                )
                origin = x[:, :2].clone()
                x[:, :2] = 0
                motion = robot_motion(self.source, x)
                blocks.append(self._fit(motion, origin))
                motion.feet.position[:, :, :2] += origin[:, None]
                footprints.append(motion.feet)
            source_feet = Feet(*(torch.cat(parts) for parts in zip(*footprints)))
        seed, goals, height, travel, center, scale = (
            torch.cat(parts) for parts in zip(*blocks)
        )
        baseline = self._candidate(seed, goals, height)
        _, p, r = baseline
        adjusted = goals.clone()
        hip = p[:, _HIPS].mean(1)
        adjusted[:, _ANKLES, :3] += leg_offsets(
            source_feet,
            self.target.feet(p, r),
            travel,
            goals[:, _HIPS, :2].mean(1) - hip[:, :2],
            hip[:, 2] - center[:, 2],
            scale,
            self.target.rig.leg_adjustment,
        )
        proposal = self._fit_contacts(
            self._candidate(seed, adjusted, height), source_feet, travel, goals, height
        )
        poses = proposal[0]
        fixed, depths, quality = self._project(*proposal, nominal=baseline[0])
        goals = goals[:, :, :3]
        refine_support(
            self.target,
            self.projection,
            fixed,
            depths,
            fixed[:, 2] - poses[:, 2].astype(np.float32),
            source_feet,
            travel,
            goals,
            self.batch,
            quality,
        )
        corrections = np.column_stack(
            (
                fixed[:, 2] - poses[:, 2].astype(np.float32),
                np.abs(fixed[:, 7:] - poses[:, 7:].astype(np.float32)).max(1),
            )
        ).astype(np.float32)
        quality.update(
            self_penetration_m=float(depths.max()),
            floor_lift_m=float(corrections[:, 0].max()),
            max_joint_correction_rad=float(corrections[:, 1].max()),
            peak_joint_speed=float(abs(np.diff(fixed[:, 7:], axis=0)).max() * 50),
        )
        # All quality statistics refer to the final, stored tracking coordinates.
        final = torch.as_tensor(fixed, device=self.device)
        actual, rotation = (
            torch.cat(parts)
            for parts in zip(*(self.target.forward(x) for x in final.split(self.batch)))
        )
        target_feet = self.target.feet(actual, rotation)
        # A hip roll joint can move with pitch. Anchor the actual bilateral
        # midpoint after contact repair so the anchor follows articulation.
        hip_error = (goals[:, _HIPS, :2] - actual[:, _HIPS, :2]).mean(1)
        rig = self.target.rig
        anchor = hip_error
        if rig.hip_anchor_weight < 1:
            support = (target_feet.height < 0.025) & (source_feet.height < 0.025)
            offset = (goals[:, _ANKLES, :2] - target_feet.position[:, :, :2]) * support[
                :, :, None
            ]
            ankle_error = offset.sum(1) / support.sum(1, keepdim=True).clamp_min(1)
            anchor = torch.lerp(ankle_error, hip_error, rig.hip_anchor_weight)
        correction, stats = stabilize(
            source_feet, target_feet, travel, anchor, rig.support_radius
        )
        fixed[:, :2] += correction
        quality.update(stats)
        if source_quality is not None:
            quality.update(source_quality)
        elif self.source_check is not None:
            floor, depth, _ = self.source_check.inspect(source)
            quality.update(
                source_peak_floor_m=float(floor.max()),
                source_peak_self_m=float(depth.max()),
                source_floor_frames_1cm=int((floor > 0.01).sum()),
                source_self_frames_1cm=int((depth > 0.01).sum()),
            )
        else:
            quality.update(
                source_peak_foot_below_plane_m=float(
                    (-source_feet.height.min()).clamp_min(0)
                )
            )
        actual[:, :, :2] += torch.as_tensor(
            correction, dtype=actual.dtype, device=self.device
        )[:, None]
        errors = (actual - goals).norm(dim=-1).cpu().numpy()
        quality.update(
            mean_landmark_m=float(errors.mean()),
            p95_landmark_m=float(np.percentile(errors, 95)),
        )
        # Floor and self distances are translation invariant. Restore travel
        # once, before taking derivatives in world coordinates.
        fixed[:, :2] += travel.cpu().numpy()
        _, v = resample_floating_trajectory(torch.from_numpy(fixed), 50, 50)
        return FittedClip(fixed, v.numpy(), quality, corrections)
