# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Compute common clip statistics from measured physical transitions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from .drift import root_drift, summarize_drift
from .._clearance import SelfClearance

if TYPE_CHECKING:
    from embodichain.compute.kinematics import LinkKinematics
    from ..motion_tracking import MotionTrackingEnv

__all__: list[str] = []


class ContactProxies:
    """Stream estimated slip and inter-limb overlap from measured successor FK.

    The task exposes no pre-reset contact forces. A low foot-link origin is
    only a support proxy. Overlap uses the same capsule pairs as actor costs.
    """

    height = 0.06

    def __init__(self, env: MotionTrackingEnv) -> None:
        profile = env.profile
        groups = getattr(profile, "clearance", None)
        feet = getattr(profile, "feet", ())
        if not feet and groups:
            feet = [groups[k][-1][1] for k in ("left_leg", "right_leg")]
        self.settings = dict(
            foot_links=feet,
            foot_height_max_m=self.height,
            clearance=groups,
            overlap_below_m=0.0,
        )
        self.feet = env.kin.link_indices(feet) if feet else None
        self.geometry = SelfClearance(profile, env.device) if groups else None
        self.tracked = env.task.tracked if groups else None
        self.sums = env.rest.new_zeros(3, env.num_envs)

    def observe(self, links: LinkKinematics) -> None:
        """Hold only the current state until the physical validity mask is known."""
        self.links = links

    def add(self, usable: torch.Tensor) -> None:
        """Count each supporting foot, and at most one overlap per valid frame."""
        if self.feet is not None:
            height = self.links.position.index_select(1, self.feet)[..., 2]
            velocity = self.links.linear_velocity.index_select(1, self.feet)[..., :2]
            near = (height <= self.height) & usable[:, None]
            self.sums[0].add_(torch.where(near, velocity.norm(dim=-1), 0).sum(1))
            self.sums[1].add_(near.sum(1))
        if self.geometry is not None:
            positions = self.links.position.index_select(1, self.tracked)
            gaps = self.geometry._gaps(positions, 0, self.geometry.radii.numel())
            self.sums[2].add_(usable & (gaps < 0).any(1))

    def finish(self, measured: list[int]) -> list[dict]:
        """Distinguish no observations from genuine zero slip or overlap."""
        speed, support, overlap = self.sums[:, : len(measured)].tolist()
        self.sums.zero_()
        return [
            dict(
                foot_slip_proxy_mps=v / n if n else None,
                foot_support_proxy_samples=int(n) if self.feet is not None else None,
                self_contact_proxy_rate=(
                    c / k if k and self.geometry is not None else None
                ),
            )
            for v, n, c, k in zip(speed, support, overlap, measured, strict=True)
        ]


def clip_metrics(
    sums: dict[str, torch.Tensor],
    position_error: np.ndarray,
    dt: float,
    reference_steps: int,
    failed: bool,
) -> dict:
    """Use frame zero for drift only. Include each usable successor through termination."""
    steps = len(position_error) - 1
    return dict(
        reference_steps=reference_steps,
        measured_steps=steps,
        failed=failed,
        complete=not failed and steps == reference_steps,
        coverage=steps / reference_steps,
        tracking_rmse={
            key: float((value / steps).sqrt()) if steps else None
            for key, value in sums.items()
        },
        **root_drift(position_error, dt),
    )


def summary(rows: list[dict], *, invalid: int) -> dict:
    """Reduce each clip once, using the same mask and units across deployments."""
    proxies = {}
    for key in ("foot_slip_proxy_mps", "self_contact_proxy_rate"):
        values = [r[key] for r in rows if r.get(key) is not None]
        proxies[key] = float(np.mean(values)) if values else None
        proxies[key + "_count"] = len(values)
    worst = (len(rows) + 99) // 100
    return dict(
        clips=len(rows),
        complete=sum(r["complete"] for r in rows),
        complete_under_50cm=sum(
            r["complete"] and r["tracking_rmse"]["root_pos"] <= 0.5 for r in rows
        ),
        coverage=float(np.mean([r["coverage"] for r in rows])),
        reward=sum(r["normalized_return"] for r in rows) / len(rows),
        worst_1pct_reward=sum(sorted(r["normalized_return"] for r in rows)[:worst])
        / worst,
        invalid=invalid,
        **proxies,
        **summarize_drift(rows),
    )


def by_source(rows: list[dict], sources: dict[str, str]) -> dict:
    """Macro-average full held-out clips by source, including early failures."""
    groups = {}
    for row in rows:
        groups.setdefault(sources[row["clip"]], []).append(row)
    result = {}
    for source, clips in groups.items():
        scores = summary(
            clips, invalid=sum("invalid_transition" in r["end_reasons"] for r in clips)
        )
        scores["success_rate"] = scores["complete"] / len(clips)
        for key in ("body_pos", "root_pos"):
            values = [r["tracking_rmse"][key] for r in clips if r["measured_steps"]]
            scores[key + "_rmse_m"] = float(np.mean(values)) if values else None
        result[source] = scores
    return result
