# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Batched named-frame fitting followed by clip-local trajectory constraints."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
from embodichain.compute.trajectory import (
    limit_joint_increments,
    resample_floating_trajectory,
)
from embodichain.utils.math import matrix_from_quat

from embodichain.compute.motion import (
    ANKLES,
    HIPS,
    Feet,
    FittedClip,
    LandmarkMotion,
    RetargetRig,
)
from ._kinematics import Skeleton
from ._targets import robot_motion, targets, weights
from ._stance import refine_support
from ._support import contact_offsets, leg_offsets, stabilize

if TYPE_CHECKING:
    import mujoco as mj

__all__ = ["RetargetSolver"]


class _ClipTargets(NamedTuple):
    """Clip-local IK goals and the source motion needed for contact repair."""

    feet: Feet
    seed: torch.Tensor
    goals: torch.Tensor
    height: torch.Tensor
    travel: torch.Tensor
    hip_height: torch.Tensor
    scale: torch.Tensor


class RetargetSolver:
    """Fit 50 Hz humanoid motion with batched Newton IK and swept contact repair.

    Use a source rig for robot poses or None for decoded human landmarks.
    One instance reuses the target workspace across clips.
    """

    def __init__(
        self,
        source: RetargetRig | None,
        target: RetargetRig,
        device: str,
        batch_frames: int,
    ) -> None:
        from ._ik import PoseFitter
        from ._projection import Projector

        if batch_frames < 1:
            raise ValueError("Expected a positive IK frame budget")
        self.device = torch.empty(0, device=device).device
        self.target = Skeleton(target, self.device)
        self.source = Skeleton(source, self.device) if source is not None else None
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
            self.collision_model(target),
            target.joints,
            target.limits,
            escape,
            tuple(self.hips),
            target.frames,
        )
        self.source_check = None
        if source is not None:
            self.source_check = Projector(
                self.collision_model(source),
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

    @staticmethod
    def collision_model(rig: RetargetRig) -> mj.MjModel:
        """Create the same collision geometry for fitting and independent FK scoring."""
        from ._projection import collision_model

        return collision_model(rig.asset, rig.root, rig.capsule_length)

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
        poses[:, 7:] = limit_joint_increments(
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
        p, r = self.target.forward_batches(filtered, self.batch)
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
        anchor = (goals[:, HIPS, :2] - p[:, HIPS, :2]).mean(1)
        delta, planted = contact_offsets(source_feet, feet, travel, anchor)
        points = feet.points()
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
        poses[:, 7:] = limit_joint_increments(
            corrected.cpu().numpy().astype(np.float64).clip(*self.projection.bounds),
            self.projection.rates,
        )
        return self._align(poses, height * (1 - planted))

    def clip(
        self,
        source: np.ndarray | LandmarkMotion,
        *,
        source_quality: dict[str, float] | None = None,
    ) -> FittedClip:
        """Fit a complete clip. No smoothing or derivative spans a clip boundary."""
        inputs = self._prepare(source)
        nominal, candidate = self._initial(inputs)
        return self._repair(source, inputs, nominal, candidate, source_quality)

    def _prepare(self, source: np.ndarray | LandmarkMotion) -> _ClipTargets:
        """Express all goals in the target rig's moving horizontal frame."""
        # Remove horizontal translation before FK and IK. Otherwise even two
        # identical stances can take different solver steps far from the origin.
        blocks = []
        footprints = []
        if isinstance(source, LandmarkMotion) != (self.source is None):
            raise ValueError("Source clip must match the configured input rig")
        if isinstance(source, LandmarkMotion):
            human = source
            source_feet = human.feet
            for i in range(0, len(human.positions), self.batch):
                span = slice(i, i + self.batch)
                points = human.positions[span].clone()
                origin = points[:, 0, :2].clone()
                points[:, :, :2] -= origin[:, None]
                motion = LandmarkMotion(
                    points,
                    human.rotations[span],
                    human.reference,
                    {},
                    Feet(*(a[span] for a in human.feet)),
                )
                blocks.append(targets(motion, self.target, origin, human=True))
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
                blocks.append(targets(motion, self.target, origin, human=False))
                motion.feet.position[:, :, :2] += origin[:, None]
                footprints.append(motion.feet)
            source_feet = Feet(*(torch.cat(parts) for parts in zip(*footprints)))
        return _ClipTargets(source_feet, *(torch.cat(parts) for parts in zip(*blocks)))

    def _initial(
        self, inputs: _ClipTargets
    ) -> tuple[np.ndarray, tuple[np.ndarray, torch.Tensor, torch.Tensor]]:
        """Fit twice, retaining the first pass for local contact retries."""
        source_feet, seed, goals, height, travel, hip_height, scale = inputs
        nominal, p, r = self._candidate(seed, goals, height)
        adjusted = goals.clone()
        hip = p[:, HIPS].mean(1)
        adjusted[:, ANKLES, :3] += leg_offsets(
            source_feet,
            self.target.feet(p, r),
            travel,
            goals[:, HIPS, :2].mean(1) - hip[:, :2],
            hip[:, 2] - hip_height,
            scale,
            self.target.rig.leg_adjustment,
        )
        return nominal, self._candidate(seed, adjusted, height)

    def _repair(
        self,
        source: np.ndarray | LandmarkMotion,
        inputs: _ClipTargets,
        nominal: np.ndarray,
        candidate: tuple[np.ndarray, torch.Tensor, torch.Tensor],
        source_quality: dict[str, float] | None = None,
    ) -> FittedClip:
        """Consume a local candidate, repair contacts and restore world travel."""
        source_feet, goals, travel = inputs.feet, inputs.goals, inputs.travel
        poses, p, r = self._fit_contacts(
            candidate, source_feet, travel, goals, inputs.height
        )
        spread = None
        if self.hips:
            angle = self.target.abduction(p, r).cpu().numpy()
            spread = np.zeros_like(poses[:, 7:])
            for axis, sign in self.hips.items():
                spread[:, axis] = sign * angle
        from ._recovery import refine

        fixed, depths, quality = refine(self.projection, poses, spread, nominal=nominal)
        goals = goals[:, :, :3]
        reference_z = poses[:, 2].astype(np.float32)
        refine_support(
            self.target,
            self.projection,
            fixed,
            depths,
            fixed[:, 2] - reference_z,
            source_feet,
            travel,
            goals,
            self.batch,
            quality,
        )
        if quality["support_accepted"]:
            quality["peak_joint_speed"] = self.projection.checked_peak_speed(fixed)
        corrections = np.column_stack(
            (
                fixed[:, 2] - reference_z,
                np.abs(fixed[:, 7:] - poses[:, 7:].astype(np.float32)).max(1),
            )
        ).astype(np.float32)
        quality.update(
            self_penetration_m=float(depths.max()),
            floor_lift_m=float(corrections[:, 0].max()),
            max_joint_correction_rad=float(corrections[:, 1].max()),
        )
        # All quality statistics refer to the final, stored tracking coordinates.
        final = torch.as_tensor(fixed, device=self.device)
        actual, rotation = self.target.forward_batches(final, self.batch)
        target_feet = self.target.feet(actual, rotation)
        # A hip roll joint can move with pitch. Anchor the actual bilateral
        # midpoint after contact repair so the anchor follows articulation.
        hip_error = (goals[:, HIPS, :2] - actual[:, HIPS, :2]).mean(1)
        correction, stats = stabilize(
            source_feet, target_feet, travel, hip_error, self.target.rig.support_radius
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
