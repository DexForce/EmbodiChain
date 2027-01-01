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

"""Index reference events and uncommon poses once, before physical collection."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from embodichain.compute.kinematics.tree import TreeKinematics
    from embodichain.data_pipeline.datasets.motion import MotionLibrary

__all__: list[str] = []


def _classes(
    foot: torch.Tensor,
    body: torch.Tensor,
    height: torch.Tensor,
    turn: torch.Tensor,
    first: torch.Tensor,
) -> torch.Tensor:
    """Classify 10 Hz samples using only the preceding 0.8 s of the same clip.

    The seven criteria and their precedence follow XMimic (Bohlinger & Peters).
    Here clearance capsules provide cross-robot ground distance estimates.
    """
    airborne = (foot.amin(1) > 0.05) & (body > 0.05)
    single = (foot.amin(1) < 0.03) & (foot.amax(1) > 0.05) & (body >= 0.03)
    result = torch.zeros_like(first)
    index = torch.arange(len(first), device=first.device)
    # Avoid a full-library [N,9] matrix for every predicate.
    offsets = torch.arange(9, device=first.device)
    for ids in index.split(131072):
        history = ids[:, None] - offsets
        valid = history >= first[ids, None]
        past = torch.maximum(history, first[ids, None])
        z = height[past]
        pair = (airborne[past] & valid).unfold(1, 2, 1).all(-1).any(1)
        support = (single[past] & valid).unfold(1, 6, 1).all(-1).any(1)
        events = (
            pair,
            z.amax(1) - z.amin(1) > 0.25,
            support,
            body[past].amin(1) < 0.03,
            z.amin(1) < 0.5,
            turn[past].abs().amax(1) > 3,
        )
        kind = result[ids]
        for number, mask in reversed(tuple(enumerate(events, 1))):
            kind = torch.where(mask, number, kind)
        result[ids] = kind
    return result


def _visits(
    kind: torch.Tensor,
    clip: torch.Tensor,
    frame: torch.Tensor,
    stride: int,
    motion: MotionLibrary,
    *,
    rare: bool,
) -> torch.Tensor:
    """Return contiguous intervals, preserving clip boundaries and a valid successor."""
    edges = (kind[1:] != kind[:-1]) | (clip[1:] != clip[:-1])
    first = torch.cat((clip.new_zeros(1), edges.nonzero().flatten() + 1))
    last = torch.cat((first[1:], clip.new_tensor([len(kind)]))) - 1
    group, ids = kind[first], clip[first]
    begin = frame[first]
    end = (frame[last] + stride - 1).minimum(motion.ends[ids] - 1)
    if rare:
        # Retain each clip's longest visit per posture. Count clips, not duration.
        key = group * motion.num_clips + ids
        by_length = (end - begin).argsort(descending=True, stable=True)
        order = by_length[key[by_length].argsort(stable=True)]
        keys = key[order]
        take = order[
            torch.cat((keys.new_ones(1, dtype=torch.bool), keys[1:] != keys[:-1]))
        ]
    else:
        take = group.nonzero().flatten()
    return torch.stack((group[take], ids[take], begin[take], end[take]), dim=1)


def _lead(draw: torch.Tensor, fps: float, low: float = 1.5) -> torch.Tensor:
    """Discrete clip-local advance in [75, 145] at the standard 50 Hz."""
    first = round(fps * low)
    return first + (draw * (round(2.9 * fps) - first + 1)).long()


class _Groups:
    """Sample an occupied class uniformly, then an interval in that class."""

    def __init__(self, visits: torch.Tensor) -> None:
        rows = visits[visits[:, 0].argsort(stable=True)]
        _, self.count = torch.unique_consecutive(rows[:, 0], return_counts=True)
        self.base = self.count.cumsum(0) - self.count
        self.intervals = rows

    def __len__(self) -> int:
        return len(self.count)

    def draw(self, uniform: torch.Tensor, tail: int = 0) -> tuple[torch.Tensor, ...]:
        bucket = (uniform[0] * len(self.count)).long()
        row = self.base[bucket] + (uniform[1] * self.count[bucket]).long()
        group, clip, first, last = self.intervals[row].unbind(1)
        if tail:
            # Long floor contacts often end in a difficult recovery.
            first = torch.where(
                (group == 4) & (uniform[4] < 0.5), first.maximum(last - tail + 1), first
            )
        event = first + (uniform[2] * (last - first + 1)).long()
        return clip, event


class RiskStarts:
    """Device-resident start tables derived exclusively from the training library."""

    @torch.no_grad()
    def __init__(
        self,
        motion: MotionLibrary,
        kin: TreeKinematics | None,
        clearance: dict | None,
        *,
        risks: bool,
        rare: bool,
    ) -> None:
        self.motion = m = motion
        stride = max(round(m.fps / 10), 1)
        counts = (m.lengths + stride - 1) // stride
        # Work on complete clips. Only the compact intervals survive each
        # block, and no posture or contact history can cross a clip boundary.
        stops = counts.cumsum(0).cpu()
        cuts = torch.arange(0, int(stops[-1]), 524288, device="cpu")
        bounds = (
            torch.searchsorted(stops, cuts, right=True).unique_consecutive().tolist()
        )
        bounds.append(m.num_clips)
        if risks:
            if (
                kin is None
                or not clearance
                or not all(clearance.get(k) for k in ("left_leg", "right_leg"))
            ):
                raise ValueError(
                    "Risk starts require kinematics and left and right leg capsules"
                )
            feet = [clearance[k][-1][1] for k in ("left_leg", "right_leg")]
            # Project the configured capsule endpoints. Exclude the ankle end
            # of a shin from the non-foot support test.
            radii = {}
            for parts in clearance.values():
                for a, b, r in parts:
                    if not 0 < r < math.inf:
                        raise ValueError(
                            "Risk starts require finite positive capsule radii"
                        )
                    for name in (a, b):
                        radii[name] = max(radii.get(name, 0.0), r)
            links = feet + [name for name in radii if name not in feet]
            if len(links) <= 2 or feet[0] == feet[1]:
                raise ValueError("Risk starts require two distinct feet and a body")
            indices = kin.link_indices(links)
            radius = torch.tensor([radii[n] for n in links], device=m.device)
        if rare:
            i = torch.arange(32, device=m.device)
            z = 1 - (i + 0.5) / 16
            length = (1 - z.square()).sqrt()
            phi = math.pi * (1 + math.sqrt(5)) * i
            axes = torch.stack((length * phi.cos(), length * phi.sin(), z))
        empty = m.starts.new_empty((0, 4))
        risk_blocks, rare_blocks = [empty], [empty]

        def index_block(lo: int, hi: int) -> None:
            part = counts[lo:hi]
            clips = torch.arange(lo, hi, device=m.device).repeat_interleave(part)
            first = (part.cumsum(0) - part)[clips - lo]
            index = torch.arange(len(first), device=m.device)
            frames = m.starts[clips] + stride * (index - first)
            if risks:
                floor = torch.empty((len(frames), 3), device=m.device)
            if rare:
                posture = torch.empty_like(frames)
            height = torch.empty(len(frames), device=m.device)
            turn = torch.empty_like(height)
            for start in range(0, len(frames), 32768):
                batch = slice(start, start + 32768)
                state = m.frame(frames[batch])
                height[batch] = state["pos"][:, 2]
                turn[batch] = state["w"][:, 2]
                if risks:
                    p = kin.positions(
                        state["pos"], state["rot"], state["q"], link_indices=indices
                    )
                    gaps = p[..., 2] - radius
                    floor[batch, :2] = gaps[:, :2]
                    floor[batch, 2] = gaps[:, 2:].amin(1)
                if rare:
                    direction = (state["rot"][:, 2] @ axes).argmax(1)
                    posture[batch] = direction * 4 + (
                        height[batch] * 5
                    ).floor().long().clamp(0, 3)
            if risks:
                labels = _classes(floor[:, :2], floor[:, 2], height, turn, first)
                events = _visits(labels, clips, frames, stride, m, rare=False)
                deep = ((first == index) & (floor.amin(1) < -0.12)).nonzero().flatten()
                starts = frames[deep]
                events = torch.cat(
                    (
                        events,
                        torch.stack(
                            (torch.full_like(deep, 7), clips[deep], starts, starts), 1
                        ),
                    )
                )
                risk_blocks.append(events)
            if rare:
                rare_blocks.append(
                    _visits(posture, clips, frames, stride, m, rare=True)
                )

        for lo, hi in zip(bounds, bounds[1:]):
            index_block(lo, hi)
        events, poses = torch.cat(risk_blocks), torch.cat(rare_blocks)
        if rare:
            # Apply the prevalence cutoff to the whole corpus, independently
            # of how the geometry pass was partitioned.
            groups = poses[:, 0]
            frequencies = torch.bincount(groups, minlength=128)[groups]
            poses = poses[(frequencies >= 8) & (frequencies <= 0.04 * m.num_clips)]
        self.risks = _Groups(events)
        self.rare = _Groups(poses)
        # First-frame rechecks end about a second past the final event.
        last = torch.full_like(m.starts, -1)
        last.scatter_reduce_(0, events[:, 1], events[:, 3], "amax")
        self.clips = (last >= 0).nonzero().flatten()
        self.until = (last + round(m.fps)).minimum(m.ends - 1)
        self.cursor = m.starts.new_zeros(())

    def sample(
        self,
        frames: torch.Tensor,
        draw: torch.Tensor,
        generator: torch.Generator,
        *,
        risk_share: float,
        rare_share: float,
        occupied: float,
        recheck: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw starts before an event, then optionally recheck distinct risky clips."""
        m = self.motion
        picks = torch.rand((5, len(frames)), device=m.device, generator=generator)
        lead = picks[3]
        audit = torch.full_like(frames, -1)
        risky = rare = torch.zeros_like(frames, dtype=torch.bool)
        if self.risks:
            risky = (draw >= occupied) & (draw < risk_share)
            clip, event = self.risks.draw(picks, tail=round(m.fps))
            advance = _lead(lead, m.fps)
            frames = torch.where(
                risky,
                (event - advance).maximum(m.starts[clip]).minimum(m.ends[clip] - 2),
                frames,
            )
            if recheck:
                # Device cursor avoids reading back a variable count on every reset.
                ids = risky.cumsum(0) + self.cursor - 1
                active = risky & (ids < len(self.clips))
                self.cursor.add_(active.sum())
                chosen = self.clips[ids.clamp(0, len(self.clips) - 1)]
                audit = torch.where(active, self.until[chosen], audit)
                frames = torch.where(active, m.starts[chosen], frames)
        if self.rare:
            rare = draw >= 1 - rare_share
            clip, event = self.rare.draw(picks)
            start = (event - _lead(lead, m.fps, low=0)).maximum(m.starts[clip])
            frames = torch.where(rare, start.minimum(m.ends[clip] - 2), frames)
        return frames, risky, rare, audit
