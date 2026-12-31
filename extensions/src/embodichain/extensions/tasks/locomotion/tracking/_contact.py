# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Differentiable stance matching for imagined steps only."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from embodichain.compute.kinematics import LinkKinematics
    from embodichain.data_pipeline.datasets.motion import MotionLibrary
    from embodichain.extensions.robots.motion import TrackingProfile
    from ._task import MotionTrackingTask

__all__: list[str] = []


def foot_links(profile: TrackingProfile) -> tuple[str, ...]:
    """Use the calibrated foot links or the distal ends of the leg capsules."""
    feet = getattr(profile, "feet", ())
    groups = getattr(profile, "clearance", None)
    legs = ("left_leg", "right_leg")
    if not feet and groups and all(groups.get(k) for k in legs):
        return tuple(groups[k][-1][1] for k in legs)
    return tuple(feet)


@torch.no_grad()
def _reference_contacts(
    motion: MotionLibrary, task: MotionTrackingTask, feet: torch.Tensor
) -> torch.Tensor:
    """Cache one bit-valued label per frame and foot, using each clip's own floor."""
    device = motion.device
    contact = torch.empty(
        (motion.num_frames, len(feet)), dtype=torch.bool, device=device
    )
    # Bound FK separately from the per-clip quantile. Only the latter needs a
    # whole clip, and only two scalar channels per foot survive the FK batches.
    ends = motion.ends.cpu()
    cuts = torch.arange(0, motion.num_frames, 1 << 19, device="cpu")
    blocks = torch.searchsorted(ends, cuts, right=True).unique_consecutive().tolist()
    blocks.append(motion.num_clips)
    first = 0
    for lo, hi in zip(blocks, blocks[1:]):
        stop = int(ends[hi - 1])
        count = stop - first
        height = torch.empty((count, len(feet)), device=device, dtype=torch.float32)
        stance = contact[first:stop]
        for start in range(0, count, 32768):
            end = min(start + 32768, count)
            frames = torch.arange(first + start, first + end, device=device)
            links = task.links(motion.frame(frames))
            height[start:end] = links.position.index_select(1, feet)[..., 2]
            velocity = links.linear_velocity.index_select(1, feet)[..., :2]
            stance[start:end] = velocity.norm(dim=-1) < 0.5
            del links

        # Stable grouping after a per-foot height sort preserves the ordered
        # values inside each clip. Interpolate the fifth percentile as in quantile.
        lengths = motion.lengths[lo:hi]
        ids = torch.repeat_interleave(
            torch.arange(hi - lo, device=device), lengths, output_size=count
        )
        values, order = height.sort(dim=0)
        group = torch.argsort(ids[order], dim=0, stable=True)
        values = values.gather(0, group)
        rank = (lengths - 1).float() * 0.05
        starts = motion.starts[lo:hi] - first
        floor = torch.lerp(
            values[starts + rank.floor().long()],
            values[starts + rank.ceil().long()],
            (rank - rank.floor()).unsqueeze(1),
        )
        stance.logical_and_(height < floor[ids] + 0.015)
        first = stop
    return contact


class ImaginedContact:
    """Compare foot height and horizontal speed to reference stance labels."""

    def __init__(
        self,
        motion: MotionLibrary,
        task: MotionTrackingTask,
        profile: TrackingProfile | None,
    ) -> None:
        names = foot_links(profile) if profile is not None else ()
        if not names or len(set(names)) != len(names):
            raise ValueError("Imagined contact reward requires distinct profile feet")
        self.feet = task.kinematics.link_indices(names)
        self.labels = _reference_contacts(motion, task, self.feet)
        self.height = task.cfg.imagined_contact_height
        self.weight = task.cfg.imagined_contact_weight

    def __call__(self, links: LinkKinematics, reference: torch.Tensor) -> torch.Tensor:
        """Return the unscaled tracking term, prior to multiplying by control dt."""
        z = links.position.index_select(-2, self.feet)[..., 2]
        velocity = links.linear_velocity.index_select(-2, self.feet)[..., :2]
        predicted = torch.sigmoid((self.height - z) / 0.005)
        match = 1.0 - (predicted - reference).square()
        still = torch.exp(-velocity.square().sum(-1) / 0.3**2)
        return self.weight * (match + reference * still).mean(-1)
