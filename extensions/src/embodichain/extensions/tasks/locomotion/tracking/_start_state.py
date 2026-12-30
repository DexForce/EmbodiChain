# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Project reference starts out of inter-leg penetration in joint coordinates."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from embodichain.utils.cuda_graph import CUDAGraphCallable

from ._clearance import SelfClearance

if TYPE_CHECKING:
    from embodichain.compute.kinematics import TreeKinematics
    from embodichain.extensions.robots.motion import TrackingProfile

__all__: list[str] = []


def start_positions(
    q: torch.Tensor,
    limits: torch.Tensor,
    separator: LegSeparator | None,
    first: torch.Tensor,
) -> torch.Tensor:
    """Bound reset joints like Articulation.set_state before correcting first frames."""
    bounded = q.clamp(*limits.unbind(1))
    if separator is not None:
        rows = first.nonzero().flatten()
        if len(rows):
            bounded[rows] = separator.project(bounded[rows])
    return bounded


class LegSeparator:
    """Apply a bounded minimum-norm correction using the profile's capsule geometry.

    Only initial joint positions are changed. The reference archive, root and
    velocities keep their original values. The requested gap is a target, not
    a guarantee for a pose constrained by joint limits.
    """

    def __init__(
        self, kin: TreeKinematics, profile: TrackingProfile, gap: float
    ) -> None:
        if not math.isfinite(gap) or gap <= 0:
            raise ValueError("The enabled start gap must be positive and finite")
        self.gap = gap
        self.kin = kin
        self.indices = kin.link_indices(profile.tracked_links)
        self.clearance = SelfClearance(profile, kin.device)
        self.rotation = torch.eye(3, device=kin.device, dtype=kin.dtype)
        self.offsets = (
            torch.eye(len(kin.joint_names), device=kin.device, dtype=kin.dtype) * 0.001
        )
        self._step_graphs: dict[int, CUDAGraphCallable] = {}

    @torch.no_grad()
    def capture(self) -> None:
        """Record exact-size correction steps before rollout streams start."""
        # Padding or combining the two probe directions can change the CUDA
        # matrix product's reduction order. Finite differences amplify even
        # ulp-scale changes. Capture only common counts to bound graph storage.
        for count in range(1, 9):
            step = CUDAGraphCallable(
                self._step,
                device=self.kin.device,
                warmup_steps=1,
                use_capture_guards=False,
                isolated_workspace=True,
            )
            x = self.rotation.new_zeros(count, len(self.kin.joint_names))
            d = x.new_zeros(count, 1)
            for _ in range(step.warmup_steps + 1):
                step(x, d)
            self._step_graphs[count] = step

    def _distance(self, q: torch.Tensor) -> torch.Tensor:
        # The mutual gap is invariant to the choice of the common root transform.
        xyz = q.new_zeros(*q.shape[:-1], 3)
        rot = self.rotation.expand(*q.shape[:-1], 3, 3)
        positions = self.kin.positions(xyz, rot, q, link_indices=self.indices)
        return self.clearance.leg_gap(positions)

    def _step(
        self, x: torch.Tensor, d: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lo, hi = self.kin.position_limits.unbind(1)
        positive = self._distance(x[:, None] + self.offsets)
        negative = self._distance(x[:, None] - self.offsets)
        grad = (positive - negative) / 0.002
        # Coincident center lines have no unique normal. Choose the
        # single direction of greatest one-sided improvement there.
        gain = torch.maximum(positive, negative) - d
        axis = gain.argmax(-1, keepdim=True)
        slope = torch.where(positive >= negative, gain, -gain) / 0.001
        fallback = torch.zeros_like(grad).scatter(1, axis, slope.gather(1, axis))
        grad = torch.where(grad.square().sum(1, keepdim=True) < 1e-8, fallback, grad)
        grad = torch.where(((x <= lo) & (grad < 0)) | ((x >= hi) & (grad > 0)), 0, grad)
        scale = (self.gap + 0.002 - d).clamp_min(0) / grad.square().sum(
            1, keepdim=True
        ).clamp_min(1e-6)
        update = (scale * grad).clamp(-0.1, 0.1)
        x = torch.where(update != 0, (x + update).clamp(lo, hi), x)
        return x, self._distance(x).unsqueeze(-1)

    @torch.no_grad()
    def project(self, q: torch.Tensor) -> torch.Tensor:
        """Separate only violating rows, including when reset runs in inference mode."""
        if not len(q):
            return q
        distances = self._distance(q)
        rows = (distances < self.gap).nonzero().flatten()
        if not len(rows):
            return q
        result = q.clone()
        # Keep the original convergence groups even on a graph cache miss.
        for ids in rows.split(128):
            step = self._step_graphs.get(len(ids), self._step)
            x = q[ids]
            d = distances[ids, None]
            for _ in range(12):
                x, d = step(x, d)
                if bool((d >= self.gap).all()):
                    break
            result[ids] = x
        return result
