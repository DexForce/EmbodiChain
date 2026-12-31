# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Actor-only costs on imagined states from existing differentiable FK links."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from embodichain.utils import configclass

if TYPE_CHECKING:
    from embodichain.extensions.robots.motion import TrackingProfile

__all__: list[str] = []


@configclass
class ActorCostCfg:
    """Clearance and progress scale the best step reward, failure uses raw units.

    Progress penalizes along-track speed error over overlapping full windows
    of ``progress_steps`` controls. ``progress_speed_scale`` is in m/s.
    """

    failure_weight: float = 0.0
    failure_start: int = 0
    leg_weight: float = 0.0
    leg_margin: float = 0.05
    body_weight: float = 0.0
    body_margin: float = 0.01
    body_floor: float = 0.0
    progress_weight: float = 0.0
    progress_steps: int = 16
    progress_speed_scale: float = 0.25

    def __post_init__(self) -> None:
        if self.failure_start < 0:
            raise ValueError("Failure penalty start must be nonnegative")
        if (
            type(self.progress_steps) is not int
            or self.progress_steps < 1
            or not 0 < self.progress_speed_scale < math.inf
        ):
            raise ValueError(
                "Progress requires positive steps and finite positive speed scale"
            )
        weights = (
            self.failure_weight,
            self.leg_weight,
            self.body_weight,
            self.progress_weight,
        )
        if not all(math.isfinite(x) and x >= 0 for x in weights):
            raise ValueError("Actor cost weights must be finite and nonnegative")
        if (
            not all(
                math.isfinite(x) and x > 0 for x in (self.leg_margin, self.body_margin)
            )
            or not 0.0 <= self.body_floor <= self.body_margin
        ):
            raise ValueError(
                "Expected positive clearance margins and a floor within the body margin"
            )


class SelfClearance:
    """Signed capsule gaps from batched FK in the profile's tracked link order.

    Leg pairs form one minimum-gap constraint. Upper-body contacts are
    reference-relative. Exclude connected segments of the same limb and the
    structural overlap of the trunk with the upper arms and thighs.
    """

    def __init__(self, profile: TrackingProfile, device: torch.device) -> None:
        groups = profile.clearance
        if not groups or not all(groups.get(k) for k in ("left_leg", "right_leg")):
            raise ValueError("Clearance requires left and right leg capsules")
        pairs, radii = [], []

        def cross(first: list, second: list) -> None:
            for a, b, r in first:
                for c, d, s in second:
                    if not all(math.isfinite(x) and x > 0 for x in (r, s)):
                        raise ValueError("Expected finite positive capsule radii")
                    pairs.append([profile.tracked_links.index(x) for x in (a, b, c, d)])
                    radii.append(r + s)

        left, right = groups["left_leg"], groups["right_leg"]
        cross(left, right)
        self.leg_count = len(pairs)
        self.leg_points = tuple(i for pair in pairs for i in pair)
        arm_l, arm_r = groups.get("left_arm", []), groups.get("right_arm", [])
        cross(arm_l, arm_r)
        cross(arm_l + arm_r, left + right)
        cross(groups.get("trunk", []), arm_l[1:] + arm_r[1:] + left[1:] + right[1:])
        self.indices = torch.tensor(pairs, device=device).flatten()
        self.radii = torch.tensor(radii, device=device, dtype=torch.float32)

    def _gaps(self, position: torch.Tensor, start: int, end: int) -> torch.Tensor:
        points = position.index_select(-2, self.indices[4 * start : 4 * end])
        return self._point_gaps(points, self.radii[start:end])

    @staticmethod
    def _point_gaps(points: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
        p, b, q, d = points.unflatten(-2, (-1, 4)).unbind(-2)
        u, v, w = b - p, d - q, p - q
        # At a closest point the derivative along a free segment vanishes.
        # Holding the optimal parameters fixed also avoids differentiating
        # the ill-conditioned solve for nearly parallel segments.
        with torch.no_grad():
            uu = u.square().sum(-1, keepdim=True)
            vv = v.square().sum(-1, keepdim=True)
            uv = (u * v).sum(-1, keepdim=True)
            uw = (u * w).sum(-1, keepdim=True)
            vw = (v * w).sum(-1, keepdim=True)
            det = (uu * vv - uv.square()).clamp_min(1e-12)
            s = ((uv * vw - vv * uw) / det).clamp(0.0, 1.0)
            t = ((uv * s + vw) / vv.clamp_min(1e-12)).clamp(0.0, 1.0)
            s = ((uv * t - uw) / uu.clamp_min(1e-12)).clamp(0.0, 1.0)
        return torch.linalg.vector_norm(w + s * u - t * v, dim=-1) - radii

    def leg_gap_from_points(self, points: torch.Tensor) -> torch.Tensor:
        """Evaluate leg capsules gathered directly in endpoint order."""
        return self._point_gaps(points, self.radii[: self.leg_count]).amin(dim=-1)

    def leg_gap(self, position: torch.Tensor) -> torch.Tensor:
        """Minimum signed inter-leg distance in metres for each frame."""
        return self._gaps(position, 0, self.leg_count).amin(dim=-1)

    def cost(
        self, position: torch.Tensor, reference: torch.Tensor, cfg: ActorCostCfg
    ) -> torch.Tensor:
        """Return bounded clearance cost in multiples of the best step reward."""
        cost = position.new_zeros(position.shape[:-2])
        if cfg.leg_weight:
            gap = self.leg_gap(position)
            cost = cost + cfg.leg_weight * (1.0 - gap / cfg.leg_margin).clamp(0.0, 3.0)
        if cfg.body_weight:
            n = self.radii.numel()
            gap = self._gaps(position, self.leg_count, n)
            if cfg.body_floor == cfg.body_margin:
                target = cfg.body_margin
            else:
                target = self._gaps(reference.detach(), self.leg_count, n).clamp(
                    cfg.body_floor, cfg.body_margin
                )
            shortfall = ((target - gap) / cfg.body_margin).relu().sum(-1)
            cost = cost + cfg.body_weight * shortfall.clamp_max(3.0)
        return cost
