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

from ._rig import RetargetRig, Skeleton, FRAMES
from ._targets import robot_motion, targets, weights, Motion
from ._bvh import load_bvh

__all__: list[str] = []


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
        )
        self.batch = batch_frames

    def _fit(
        self, motion: Motion, origin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        seed, goals, height, scale = targets(motion, self.target, self.source is None)
        solution = self.fitter.solve(seed, goals)
        return solution, goals[:, :, :3], height, origin * scale

    def clip(self, source: np.ndarray | Path) -> FittedClip:
        """Fit a complete clip. No smoothing or derivative spans a clip boundary."""
        # Remove horizontal translation before FK and IK. Otherwise even two
        # identical stances can take different solver steps far from the origin.
        blocks = []
        if isinstance(source, Path):
            human = load_bvh(source, self.mapping, self.device)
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
                    human.clearance[span],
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
                blocks.append(self._fit(robot_motion(self.source, x), origin))
        q, goals, height, travel = (torch.cat(parts) for parts in zip(*blocks))
        poses = q.cpu().numpy().astype(np.float64)
        poses[:, 7:] = limit_rate(
            gaussian_filter1d(poses[:, 7:], 0.65, axis=0, mode="nearest").clip(
                *self.projection.bounds
            ),
            self.projection.rates,
        )
        # Estimate the support-foot contribution to horizontal alignment.
        # Do not pin an airborne foot or a hand during a floor routine.
        filtered = q.new_tensor(poses)
        chunks = [self.target.forward(x) for x in filtered.split(self.batch)]
        p, r = (torch.cat(parts) for parts in zip(*chunks))
        feet = [FRAMES.index(side + "_ankle") for side in ("left", "right")]
        low = goals[:, feet, 2]
        support = (low - low.amin(1, keepdim=True) < 0.025) & (height[:, None] < 0.025)
        error = (goals[:, feet, :2] - p[:, feet, :2]) * support[:, :, None]
        offset = error.sum(1) / support.sum(1, keepdim=True).clamp_min(1)
        spread = None
        if self.hips:
            angle = self.target.abduction(p, r).cpu().numpy()
            spread = np.zeros_like(poses[:, 7:])
            for axis, sign in self.hips.items():
                spread[:, axis] = sign * angle
        poses[:, 2] += (height - self.target.clearance(p, r)).cpu().numpy()
        fixed, quality = self.projection.refine(poses, spread)
        corrections = np.column_stack(
            (
                fixed[:, 2] - poses[:, 2].astype(np.float32),
                np.abs(fixed[:, 7:] - poses[:, 7:].astype(np.float32)).max(1),
            )
        ).astype(np.float32)
        # All quality statistics refer to the final, stored tracking coordinates.
        final = torch.as_tensor(fixed, device=self.device)
        actual = torch.cat([self.target.forward(x)[0] for x in final.split(self.batch)])
        # A hip roll joint can move with pitch. Anchor the actual bilateral
        # midpoint after contact repair so the anchor follows articulation.
        hips = [FRAMES.index(side + "_hip") for side in ("left", "right")]
        hip_error = (goals[:, hips, :2] - actual[:, hips, :2]).mean(1)
        correction = torch.lerp(offset, hip_error, self.target.rig.hip_anchor_weight)
        fixed[:, :2] += gaussian_filter1d(
            correction.cpu().numpy(), 1.5, axis=0, mode="nearest"
        )
        actual[:, :, :2] += torch.as_tensor(
            fixed[:, :2] - poses[:, :2], dtype=actual.dtype, device=self.device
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
