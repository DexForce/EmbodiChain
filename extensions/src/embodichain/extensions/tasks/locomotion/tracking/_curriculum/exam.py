# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""First-frame exams and practice around failed transitions on training clips."""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from embodichain.data_pipeline.datasets.motion import MotionLibrary
    from .core import CurriculumCfg

__all__: list[str] = []


class ExamSampler:
    """Blend boundary uncertainty, measured training failures and uniform coverage.

    Following BlinkMimic 2, one physical exam and one prediction contribute per
    clip. A real pass clears the frontier even when a model still predicts a
    fall. Per-episode peaks and active assignments reset with physical worlds.
    """

    def __init__(
        self,
        motion: MotionLibrary,
        clips: torch.Tensor,
        rows: torch.Tensor,
        cfg: CurriculumCfg,
        generator: torch.Generator,
    ) -> None:
        self.motion = m = motion
        self.cfg, self.generator = cfg, generator
        self._clips = clips
        self._running = torch.zeros_like(rows, dtype=torch.float32)
        self._assigned = torch.full_like(rows, m.num_clips)
        # A single discard slot permits fixed-size reductions, including when
        # no episode ends. No per-step compacting or device-to-host count.
        self._measured = rows.new_zeros(m.num_clips + 1, dtype=torch.float32)
        self._measured_at = rows.new_full((m.num_clips + 1,), -1)
        self._failure = torch.full_like(self._measured_at, m.num_frames)
        self._prediction = torch.zeros_like(m.starts, dtype=torch.float32)
        self._predicted_at = torch.full_like(m.starts, -1)
        self._predicted_failure = torch.full_like(m.starts, m.num_frames)
        self._limit = rows.new_tensor(round(len(rows) * cfg.exam_share))
        self._lower = m.starts.clone()
        self._frontier = torch.zeros_like(m.starts)

    @cached_property
    def _rotation(self) -> torch.Tensor:
        # The first reset seeds named generators after environment construction.
        # Use an independent stream and retain any restored permutation.
        seed = (self.generator.initial_seed() + 7919) % 2**64
        return torch.randperm(
            self.motion.num_clips,
            device="cpu",
            generator=torch.Generator().manual_seed(seed),
        ).to(self.motion.device)

    def buffers(self) -> dict[str, torch.Tensor]:
        """Keep the last completed outcomes and the table in force until refresh."""
        return dict(
            exam_margin=self._measured[:-1],
            exam_at=self._measured_at[:-1],
            exam_failure=self._failure[:-1],
            exam_prediction=self._prediction,
            exam_predicted_at=self._predicted_at,
            exam_rotation=self._rotation,
            exam_predicted_failure=self._predicted_failure,
            exam_limit=self._limit,
            exam_lower=self._lower,
            exam_frontier=self._frontier,
        )

    def exclude(self, ids: torch.Tensor) -> None:
        """Release in-flight claims on any reset, including explicit frame requests."""
        self._assigned[ids] = self.motion.num_clips
        self._running[ids] = 0

    def observe(
        self,
        clips: torch.Tensor,
        exam_mask: torch.Tensor,
        margin: torch.Tensor,
        fall: torch.Tensor,
        complete: torch.Tensor,
        frame: torch.Tensor,
        updates: int,
    ) -> None:
        """Record the worst physical outcome if several exams finish together."""
        if updates < self.cfg.exam_start:
            return
        torch.maximum(self._running, margin, out=self._running)
        ids = torch.where(exam_mask & (fall | complete), clips, self.motion.num_clips)
        previous = self._measured[clips]
        # A fall starts at 1.0. Every consecutive failed exam adds 0.1.
        streak = torch.where(previous >= 1, previous + 0.1, 1.0)
        score = torch.where(fall, streak, self._running.clamp_max(0.999))
        failure = torch.where(fall, frame, self.motion.num_frames)
        self._measured.scatter_reduce_(0, ids, score, "amax", include_self=False)
        self._failure.scatter_reduce_(0, ids, failure, "amin", include_self=False)
        self._measured_at.index_fill_(0, ids, updates)

    def selection(
        self, updates: int, completed: int, threshold: float, rotation: int
    ) -> torch.Tensor | None:
        """Screen everything once, then all near-boundary clips and a rotating slice."""
        if not completed or not threshold:
            return None
        estimate, _ = self._estimate(updates)
        return (estimate >= threshold) | (
            self._rotation % rotation == completed % rotation
        )

    def screen(
        self,
        risk: torch.Tensor,
        practice_frame: torch.Tensor,
        updates: int,
        selected: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Refresh scored rows only. The share always uses the entire risk table."""
        rows = slice(None) if selected is None else selected
        self._prediction[rows] = risk
        self._predicted_at[rows] = updates
        self._predicted_failure[rows] = torch.where(
            risk >= 1, practice_frame, self.motion.num_frames
        )
        if self.cfg.exam_risk_ramp:
            lo, hi = self.cfg.exam_share, self.cfg.exam_share_max
            # Target the low share at 50 predicted failures, high at zero.
            fraction = 1 - (self._prediction >= 1).sum().clamp_max(50) / 50
            share = (lo + 0.1 * ((hi - lo) * fraction * 10).round()).clamp_max(hi)
            self._limit.copy_((share * len(self._assigned)).round())

        return self._prediction

    def _estimate(self, updates: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse physical and model margins according to each clip's evidence age."""

        def precision(at: torch.Tensor, noise: float) -> torch.Tensor:
            variance = noise**2 + 5e-5 * (updates - at).clamp_min(0)
            return torch.where(at >= 0, variance.reciprocal(), 0.0)

        measured, predicted = precision(self._measured_at[:-1], 0.15), precision(
            self._predicted_at, 0.2
        )
        total = measured + predicted
        estimate = (
            measured * self._measured[:-1] + predicted * self._prediction
        ) / total.clamp_min(1e-12)
        return estimate, total.sqrt()

    def refresh(self) -> None:
        """Rebuild the practice frontier, preferring physical results over predictions."""
        frame = torch.where(
            self._measured_at[:-1] >= 0, self._failure[:-1], self._predicted_failure
        )
        self._lower.copy_((frame - 50).maximum(self.motion.starts))
        self._frontier.copy_((frame < self.motion.num_frames).cumsum(0))

    def _draw(
        self, exam: torch.Tensor, updates: int, practice_failure: torch.Tensor
    ) -> torch.Tensor:
        """Sample 60/20/20 using fresh evidence, independently of frontier refresh."""
        estimate, inv_std = self._estimate(updates)
        z = (1 - estimate) * inv_std
        priority = torch.where(z <= 3, inv_std * (-0.5 * z.square()).exp(), 0.0)
        prior = torch.zeros_like(priority).scatter_reduce_(
            0, self._clips, practice_failure, "amax"
        )
        m = self.motion
        n = len(exam)
        options = dict(device=m.device, generator=self.generator)
        clips = torch.randint(m.num_clips, (n,), **options)
        source = torch.rand(n, **options)
        busy = torch.zeros(m.num_clips + 1, dtype=torch.bool, device=m.device)
        busy.index_fill_(0, self._assigned, True)
        remaining = exam
        for threshold, mass in ((0.6, priority), (0.8, prior)):
            # Independent exponential races give weighted draws without
            # replacement. Only the uniform fallback may duplicate a clip.
            race = torch.empty_like(mass).exponential_(generator=self.generator)
            weight = mass.masked_fill(busy[:-1], 0) / race.clamp_min_(1e-20)
            values, indices = weight.topk(min(n, m.num_clips))
            requested = remaining & (source < threshold)
            rank = requested.cumsum(0) - 1
            index = rank.clamp(0, len(values) - 1)
            use = requested & (rank < len(values)) & (values[index] > 0)
            clips = torch.where(use, indices[index], clips)
            remaining = remaining & ~use
            busy.index_fill_(0, torch.where(use, clips, m.num_clips), True)
        return clips

    def roles(self, ids: torch.Tensor, updates: int) -> torch.Tensor:
        """Allocate a contiguous suffix of the physical batch to full exams."""
        cfg = self.cfg
        if updates < cfg.exam_start:
            return torch.zeros_like(ids, dtype=torch.bool)
        if not cfg.exam_risk_ramp:
            progress = (
                min(1.0, (updates - cfg.exam_start) / cfg.exam_ramp)
                if cfg.exam_ramp
                else 1.0
            )
            share = cfg.exam_share + progress * (cfg.exam_share_max - cfg.exam_share)
            self._limit.fill_(round(len(self._assigned) * share))
        return ids >= len(self._assigned) - self._limit

    def sample(
        self,
        ids: torch.Tensor,
        frames: torch.Tensor,
        updates: int,
        practice_failure: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assign reset roles, preserving the base draw when no frontier exists."""
        cfg, m = self.cfg, self.motion
        self.exclude(ids)
        if updates < cfg.exam_start or not len(ids):
            empty = torch.zeros_like(ids, dtype=torch.bool)
            return frames, empty, empty
        exam = self.roles(ids, updates)
        clips = self._draw(exam, updates, practice_failure)
        self._assigned[ids] = torch.where(exam, clips, m.num_clips)
        # Each failing clip has equal mass, regardless of remaining duration.
        choose, pick, offset = torch.rand(
            3, len(ids), device=m.device, generator=self.generator
        )
        count = self._frontier[-1]
        review = ~exam & (choose < cfg.exam_repeat_share) & (count > 0)
        target = torch.searchsorted(
            self._frontier, (pick * count).long(), right=True
        ).clamp_max_(m.num_clips - 1)
        lo = self._lower[target]
        start = lo + (offset * (m.ends[target] - 1 - lo)).long()
        frames = torch.where(exam, m.starts[clips], torch.where(review, start, frames))
        return frames, exam, review
