# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Physical review of measured failures and risky motion segments."""

from __future__ import annotations

from typing import TYPE_CHECKING
import torch

from embodichain.data_pipeline.datasets.motion import MotionStartSampler
from ._risk import RiskStarts, _lead

if TYPE_CHECKING:
    from ._curriculum import CurriculumCfg
    from embodichain.compute.kinematics.tree import TreeKinematics

__all__: list[str] = []


class ReviewSampler:
    """Retire a difficult segment after a clean, measured traversal from frame zero.

    A fall or new risk reopens a retired bin. Concurrent falls take precedence
    over crossings.
    """

    def __init__(
        self,
        sampler: MotionStartSampler,
        rows: torch.Tensor,
        cfg: CurriculumCfg,
        generator: torch.Generator,
        *,
        kinematics: TreeKinematics | None = None,
        clearance: dict | None = None,
    ) -> None:
        self.sampler, self.cfg, self.generator = sampler, cfg, generator
        self._clips = sampler.motion.clip_ids(sampler.lower)
        self._first = sampler.base[self._clips]
        self.pool = rows.new_empty(0)
        self._last_fall = torch.zeros_like(self._clips)
        self._clean = torch.zeros_like(self._clips)
        self._local = torch.zeros_like(self._clips) if not cfg.review_start else None
        self._screen = torch.full_like(self._clips, -cfg.recent_screens)
        self._risk = torch.zeros_like(sampler.scores)
        self.starts = self.recheck_until = None
        self._counts: dict[str, torch.Tensor] = {}
        if cfg.risk_share or cfg.rare_share:
            self.starts = RiskStarts(
                sampler.motion,
                kinematics,
                clearance,
                risks=bool(cfg.risk_share),
                rare=bool(cfg.rare_share),
            )
            self.recheck_until = torch.full_like(rows, -1)
            self._counts = dict(
                risk_starts=rows.new_zeros(()),
                rare_starts=rows.new_zeros(()),
                recheck_starts=self.starts.cursor,
            )

    def statistics(self) -> dict[str, torch.Tensor]:
        """Count assigned physical starts, including once-per-clip rechecks."""
        return {k: v.clone() for k, v in self._counts.items()}

    def screen(self, risk: torch.Tensor, frame: torch.Tensor, number: int) -> None:
        high = risk > self.cfg.risk_threshold
        flagged = self.sampler.bins((frame - 1).maximum(self.sampler.motion.starts))[
            high
        ]
        self._risk[flagged] = risk[high].float()
        self._screen[flagged] = number
        self._clean[flagged] = 0

    def refresh(
        self,
        falls: torch.Tensor,
        passes: torch.Tensor,
        near: torch.Tensor,
        twins: torch.Tensor,
        number: int,
    ) -> None:
        s = self.sampler
        twin = s.base[twins[self._clips]] - self._first

        def shared(values: torch.Tensor) -> torch.Tensor:
            return values + torch.where(
                twin != 0, values[torch.arange(len(twin), device=twin.device) + twin], 0
            )

        fails = shared(falls)
        current = self._screen > number - self.cfg.recent_screens
        risk = shared(self._risk * current)
        if self.cfg.review_start:
            # In a delayed review include measured near-failures from the preceding
            # collection period, even without a world-model screening pass.
            risk = risk + shared(near)
        active = ((fails >= 0.5) | (risk > 0)) & (self._clean <= self._last_fall)
        ids = active.nonzero().flatten()
        if len(ids) and self.cfg.review_start:
            # Prefer actual failures, then targets with few clean crossings.
            rank = (fails[ids] + risk[ids]) / (1 + shared(passes)[ids])
            rank = (fails[ids] >= 0.5).float() + rank / (1 + rank)
            ids = ids[torch.topk(rank, min(512, len(ids))).indices]
        elif len(ids):
            # Immediate review samples a Beta posterior. Its draws also determine
            # later physical resets in the short-corpus recipe at zero share.
            f, p = fails[ids], shared(passes)[ids]
            prior = ((1 + f.sum()) / (2 + f.sum() + p.sum())).clamp(1e-3, 1 - 1e-3)
            a = torch._standard_gamma(f + prior, generator=self.generator)
            b = torch._standard_gamma(p + 1 - prior, generator=self.generator)
            k = min(512, (len(ids) + 1) // 2)
            ids = ids[torch.topk(a / (a + b).clamp_min(1e-30), k).indices]
        self.pool = ids

    def sample(
        self, ids: torch.Tensor, frames: torch.Tensor, updates: int
    ) -> tuple[torch.Tensor, ...]:
        c, n = self.cfg, len(ids)
        draw = None
        if self.starts is not None:
            draw = torch.rand(n, device=ids.device, generator=self.generator)
            # The review quota replaces part of the risk quota once the
            # evidence table becomes available. Rare poses remain disjoint.
            frames, risky, rare, stop = self.starts.sample(
                frames,
                draw,
                self.generator,
                risk_share=c.risk_share,
                rare_share=c.rare_share,
                occupied=c.review_share if len(self.pool) else 0,
                recheck=0 < c.review_start <= updates,
            )
            self._counts["risk_starts"] += risky.sum()
            self._counts["rare_starts"] += rare.sum()
            self.recheck_until[ids] = stop
        if not len(self.pool):
            off = torch.zeros_like(ids, dtype=torch.bool)
            return frames, torch.full_like(ids, -1), off
        target = self.pool[
            torch.randint(
                len(self.pool), (n,), device=ids.device, generator=self.generator
            )
        ]
        s = self.sampler
        if self._local is not None:
            if draw is None:
                draw, first, previous = torch.rand(
                    (3, n), device=ids.device, generator=self.generator
                )
            else:
                first, previous = torch.rand(
                    (2, n), device=ids.device, generator=self.generator
                )
            review = draw < c.review_share
            head = (self._local[target] > self._last_fall[target]) | (first < 0.5)
            run = (target - (previous < 0.5).long()).maximum(self._first[target])
            run = torch.where(head, self._first[target], run)
            return (
                torch.where(review, s.lower[run], frames),
                torch.where(review & ~head, target, -1),
                review,
            )
        if draw is None:
            draw = torch.rand(n, device=ids.device, generator=self.generator)
        review = draw < c.review_share
        event = (s.lower[target] + s.upper[target]) // 2
        advance = _lead(
            torch.rand(n, device=ids.device, generator=self.generator), s.motion.fps
        )
        run = (event - advance).maximum(s.lower[self._first[target]])
        return torch.where(review, run, frames), torch.where(review, target, -1), review

    def observe(
        self,
        bins: torch.Tensor,
        crossed: torch.Tensor,
        clean: torch.Tensor,
        fall: torch.Tensor,
        step: int,
    ) -> None:
        if self._local is not None:
            self._local.scatter_reduce_(0, bins, torch.where(crossed, step, 0), "amax")
        for times, event in ((self._last_fall, fall), (self._clean, clean)):
            times.scatter_reduce_(0, bins, torch.where(event, step, 0), "amax")

    def buffers(self) -> dict[str, torch.Tensor]:
        return dict(
            screen=self._screen,
            risk=self._risk,
            last_fall=self._last_fall,
            clean=self._clean,
            **({"local": self._local} if self._local is not None else {}),
            **self._counts,
        )
