# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Training-only review levels, sampling and adaptive reverse practice."""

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

    A local crossing promotes practice to longer run-ups. A fall or new risk
    reopens a retired bin. Concurrent falls take precedence over crossings.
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
        self._lead_limit = (
            torch.arange(len(self._clips), device=rows.device) - self._first
        ).clamp_max(8)
        self._pool = self._reverse_pool = rows.new_empty(0)
        self._lo = torch.full_like(self._clips, -1)
        self._hi = self._lead_limit + 1
        self._lead = torch.full_like(rows, -1)
        self._last_fall = torch.zeros_like(self._clips)
        self._local = torch.zeros_like(self._clips)
        self._clean = torch.zeros_like(self._clips)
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
        # One compact candidate list per refresh. Never sample a million Beta
        # distributions for a handful of resets.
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
        self._reverse_pool = ids
        if len(ids) and self.cfg.review_start:
            # Prefer actual failures over near misses, then favour targets
            # with less evidence of a clean crossing. No draws before review.
            rank = (fails[ids] + risk[ids]) / (1 + shared(passes)[ids])
            rank = (fails[ids] >= 0.5).float() + rank / (1 + rank)
            self._pool = self._reverse_pool = ids[
                torch.topk(rank, min(512, len(ids))).indices
            ]
            return
        if len(ids):
            f, p = fails[ids], shared(passes)[ids]
            if self.cfg.reverse_share:
                # Direct run-ups at recent falls first. Among predicted risks,
                # prefer near misses and targets still lacking a real crossing.
                hazard = (risk[ids] + shared(near)[ids]) / (1 + p)
                rank = torch.where(f >= 0.5, 1 + f, hazard / (1 + hazard))
                self._reverse_pool = ids[torch.topk(rank, min(512, len(ids))).indices]
            prior = ((1 + f.sum()) / (2 + f.sum() + p.sum())).clamp(1e-3, 1 - 1e-3)
            # Beta as two independent Gamma variates keeps the named reset RNG.
            a = torch._standard_gamma(f + prior, generator=self.generator)
            b = torch._standard_gamma(p + 1 - prior, generator=self.generator)
            k = min(512, (len(ids) + 1) // 2)
            ids = ids[torch.topk(a / (a + b).clamp_min(1e-30), k).indices]
        self._pool = ids

    def sample(
        self, ids: torch.Tensor, frames: torch.Tensor, updates: int
    ) -> tuple[torch.Tensor, ...]:
        c, n = self.cfg, len(ids)
        self._lead[ids] = -1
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
                occupied=c.review_share + c.reverse_share if len(self._pool) else 0,
                recheck=0 < c.review_start <= updates,
            )
            self._counts["risk_starts"] += risky.sum()
            self._counts["rare_starts"] += rare.sum()
            self.recheck_until[ids] = stop
        if not len(self._pool):
            off = torch.zeros_like(ids, dtype=torch.bool)
            return frames, torch.full_like(ids, -1), off, off

        def pick(pool: torch.Tensor) -> torch.Tensor:
            return pool[
                torch.randint(
                    len(pool), (n,), device=ids.device, generator=self.generator
                )
            ]

        target = pick(self._pool)
        if c.review_start and not c.reverse_share:
            # Run up to the measured failure bin just as for a risky moment.
            if draw is None:
                draw = torch.rand(n, device=ids.device, generator=self.generator)
            review = draw < c.review_share
            s = self.sampler
            event = (s.lower[target] + s.upper[target]) // 2
            advance = _lead(
                torch.rand(n, device=ids.device, generator=self.generator), s.motion.fps
            )
            run = (event - advance).maximum(s.lower[self._first[target]])
            return (
                torch.where(review, run, frames),
                torch.where(review, target, -1),
                review,
                torch.zeros_like(review),
            )
        if draw is None:
            draw, first, previous = torch.rand(
                (3, n), device=ids.device, generator=self.generator
            )
        else:
            first, previous = torch.rand(
                (2, n), device=ids.device, generator=self.generator
            )
        review = draw < c.review_share
        reverse = (draw >= c.review_share) & (draw < c.review_share + c.reverse_share)
        if c.reverse_share:
            target = torch.where(reverse, pick(self._reverse_pool), target)
        lo, hi = self._lo[target], self._hi[target]
        lead = (
            torch.where(hi - lo > 1, (hi + lo) // 2, hi)
            .minimum(self._lead_limit[target])
            .clamp_min(0)
        )
        self._lead[ids] = torch.where(reverse, lead, -1)
        promoted = self._local[target] > self._last_fall[target]
        head = review & (promoted | (first < 0.5))
        offset = torch.where(reverse, lead, (previous < 0.5).long())
        run = (target - offset).maximum(self._first[target])
        run = torch.where(head, self._first[target], run)
        frames = torch.where(review | reverse, self.sampler.lower[run], frames)
        return (
            frames,
            torch.where((review & ~head) | reverse, target, -1),
            review,
            reverse,
        )

    def observe(
        self,
        bins: torch.Tensor,
        target: torch.Tensor,
        reached: torch.Tensor,
        crossed: torch.Tensor,
        clean: torch.Tensor,
        fall: torch.Tensor,
        step: int,
    ) -> None:
        for times, event in (
            (self._last_fall, fall),
            (self._local, crossed),
            (self._clean, clean),
        ):
            times.scatter_reduce_(0, bins, torch.where(event, step, 0), "amax")
        if not self.cfg.reverse_share:
            return
        # A pass extends the successful lead, a fall shortens the failed bound.
        # Simultaneous outcomes at the same target are reduced on the device.
        target = target.clamp_min(0)
        lead = self._lead
        success = reached & (lead >= 0)
        failure = fall & (lead >= 0)
        self._lo.scatter_reduce_(0, target, torch.where(success, lead, -1), "amax")
        # Reopen an old failure boundary after a pass there. Concurrent
        # failures win ties and lower the successful bound if necessary.
        self._hi.scatter_reduce_(
            0,
            target,
            torch.where(
                success & (lead >= self._hi[target]), self._lead_limit[target] + 1, 0
            ),
            "amax",
        )
        self._hi.scatter_reduce_(0, target, torch.where(failure, lead, 10), "amin")
        self._lo.scatter_reduce_(0, target, torch.where(failure, lead - 1, 10), "amin")
        self._lead.masked_fill_(success | failure, -1)

    def buffers(self) -> dict[str, torch.Tensor]:
        return dict(
            screen=self._screen,
            risk=self._risk,
            lo=self._lo,
            hi=self._hi,
            last_fall=self._last_fall,
            local=self._local,
            clean=self._clean,
            **self._counts,
        )

    def pools(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._pool, self._reverse_pool

    def restore(self, pool: torch.Tensor, reverse_pool: torch.Tensor) -> None:
        self._pool, self._reverse_pool = pool, reverse_pool
