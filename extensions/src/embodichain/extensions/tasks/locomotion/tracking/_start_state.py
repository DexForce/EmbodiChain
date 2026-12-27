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

"""Project reference starts out of inter-leg penetration in joint coordinates."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from ._clearance import SelfClearance

if TYPE_CHECKING:
    from embodichain.compute.kinematics import TreeKinematics
    from embodichain.extensions.robots.motion import TrackingProfile

__all__: list[str] = []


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

    def _distance(self, q: torch.Tensor) -> torch.Tensor:
        # The mutual gap is invariant to the choice of the common root transform.
        xyz = q.new_zeros(*q.shape[:-1], 3)
        rot = self.rotation.expand(*q.shape[:-1], 3, 3)
        links = self.kin.evaluate(xyz, rot, q, xyz, xyz, torch.zeros_like(q))
        return self.clearance.leg_gap(links.position.index_select(-2, self.indices))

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
        lo, hi = self.kin.position_limits.unbind(1)
        # Probe all joint directions in one FK call, only for overlapping rows.
        # Bound workspace even if a whole reset batch needs correction.
        for ids in rows.split(128):
            x = q[ids]
            d = distances[ids, None]
            for _ in range(12):
                positive = self._distance(x[:, None] + self.offsets)
                negative = self._distance(x[:, None] - self.offsets)
                grad = (positive - negative) / 0.002
                # Coincident center lines have no unique normal. Choose the
                # single direction of greatest one-sided improvement there.
                gain = torch.maximum(positive, negative) - d
                axis = gain.argmax(-1, keepdim=True)
                slope = torch.where(positive >= negative, gain, -gain) / 0.001
                fallback = torch.zeros_like(grad).scatter(
                    1, axis, slope.gather(1, axis)
                )
                grad = torch.where(
                    grad.square().sum(1, keepdim=True) < 1e-8, fallback, grad
                )
                grad = torch.where(
                    ((x <= lo) & (grad < 0)) | ((x >= hi) & (grad > 0)), 0, grad
                )
                scale = (self.gap + 0.002 - d).clamp_min(0) / grad.square().sum(
                    1, keepdim=True
                ).clamp_min(1e-6)
                update = (scale * grad).clamp(-0.1, 0.1)
                x = torch.where(update != 0, (x + update).clamp(lo, hi), x)
                d = self._distance(x).unsqueeze(-1)
                if bool((d >= self.gap).all()):
                    break
            result[ids] = x
        return result
