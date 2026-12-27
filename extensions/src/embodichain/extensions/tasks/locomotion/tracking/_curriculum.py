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

"""Physical practice of difficult motion segments and full-clip training exams."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import torch

from embodichain.data_pipeline.datasets.motion import MotionStartSampler
from embodichain.extensions.models.dynamics.rwm.robot_state import (
    pack_robot_state,
    unpack_robot_state,
)
from embodichain.utils import configclass

__all__: list[str] = []


@configclass
class CurriculumCfg:
    """Physical reset distribution. Progress is in completed actor updates."""

    kind: str = "none"
    train_steps: int = 500
    review_share: float = 0.6
    reverse_share: float = 0.2
    recent_screens: int = 3
    risk_threshold: float = 0.6
    refresh_steps: int = 50
    carry_slots: int = 8192
    carry_max_age: int = 2000
    exam_start: int = 0
    exam_share: float = 0.5
    exam_share_max: float = 0.9
    exam_ramp: int = 1500
    exam_repeat_share: float = 0.5

    def __post_init__(self) -> None:
        if self.kind not in ("none", "review", "exam"):
            raise ValueError("Expected curriculum kind none, review or exam")
        if (
            not 0 <= self.review_share <= 1
            or not 0 <= self.reverse_share <= 1 - self.review_share + 1e-9
            or not 0 <= self.exam_share <= self.exam_share_max <= 1
            or not 0 <= self.exam_repeat_share <= 1
            or not math.isfinite(self.risk_threshold)
            or self.risk_threshold < 0
        ):
            raise ValueError("Invalid physical curriculum mixture or risk threshold")
        for value in (
            self.train_steps,
            self.refresh_steps,
            self.recent_screens,
            self.carry_max_age,
        ):
            if type(value) is not int or value < 1:
                raise ValueError(
                    "Physical curriculum windows must be positive integers"
                )
        for value in (self.carry_slots, self.exam_start, self.exam_ramp):
            if type(value) is not int or value < 0:
                raise ValueError(
                    "Physical curriculum capacity and schedule must be nonnegative integers"
                )


class _Carry:
    """Direct-mapped, bounded cache of measured states from frame-zero lineages."""

    def __init__(
        self,
        capacity: int,
        rows: torch.Tensor,
        dof: int,
        history_shape: tuple[int, int],
    ) -> None:
        self.capacity = capacity
        self.rows = rows
        # Each losing writer has a distinct scratch row. No duplicate CUDA writes.
        self.winner = rows.new_empty(capacity)
        self.frame = rows.new_full((capacity + len(rows),), -1)
        self.age = torch.zeros_like(self.frame)
        self.widths = (18 + 2 * dof, dof, dof + 4)
        self.data = torch.zeros(len(self.frame), sum(self.widths), device=rows.device)
        self.history = torch.zeros(len(self.frame), *history_shape, device=rows.device)

    def store(
        self,
        mask: torch.Tensor,
        bins: torch.Tensor,
        frame: torch.Tensor,
        step: int,
        state: dict[str, torch.Tensor],
        action: torch.Tensor,
        context: torch.Tensor,
        history: torch.Tensor,
    ) -> None:
        slot = bins % self.capacity
        self.winner.fill_(-1).scatter_reduce_(
            0, slot, torch.where(mask, self.rows, -1), "amax"
        )
        out = torch.where(
            self.winner[slot] == self.rows, slot, self.rows + self.capacity
        )
        self.frame.index_copy_(0, out, frame)
        self.age.index_fill_(0, out, step)
        self.data.index_copy_(
            0, out, torch.cat((pack_robot_state(state), action, context), -1)
        )
        self.history.index_copy_(0, out, history)

    def lookup(
        self, bins: torch.Tensor, starts: torch.Tensor, step: int, max_age: int
    ) -> torch.Tensor:
        slot = bins % self.capacity
        hit = (self.frame[slot] == starts) & (step - self.age[slot] <= max_age)
        return torch.where(hit, slot, -1)


class MotionCurriculum:
    """Training-only physical starts with independent real and predicted evidence.

    The sampler supplies a static bin layout and cluster-balanced base measure.
    Per-step updates touch only active rows. Rebuild the practice pool periodically,
    keeping screens and simulator failures distinct even for mirror twins.
    """

    def __init__(
        self,
        sampler: MotionStartSampler,
        cfg: CurriculumCfg,
        num_envs: int,
        generator: torch.Generator,
        *,
        profile: str,
        history_shape: tuple[int, int],
    ) -> None:
        if cfg.kind == "none":
            raise ValueError("Disable the curriculum by omitting the physical sampler")
        self.sampler = sampler
        self.motion = m = sampler.motion
        self.cfg, self.generator, self.profile = cfg, generator, profile
        self.steps = self.updates = self.round = 0
        self._rows = torch.arange(num_envs, device=m.device)
        self._clips = m.clip_ids(sampler.lower)
        self._twins = torch.arange(m.num_clips, device=m.device)
        self._first = sampler.base[self._clips]
        self._lead_limit = (
            torch.arange(len(self._clips), device=m.device) - self._first
        ).clamp_max(8)
        self._base_cdf = None
        if isinstance(sampler.floor, torch.Tensor):
            if not sampler.cfg.uniform_weight:
                raise ValueError(
                    "Cluster-balanced practice requires a positive uniform weight"
                )
            self._base_cdf = sampler.floor.double().cumsum(0)
        self._pool = self._reverse_pool = self._rows.new_empty(0)
        self._exam_cdf = torch.arange(
            1, m.num_clips + 1, device=m.device, dtype=torch.float64
        )
        self._next_refresh = 0
        self.falls = torch.zeros_like(sampler.scores)
        self.passes = torch.zeros_like(self.falls)
        self.near = torch.zeros_like(self.falls)
        self._screen = self._clips.new_full(self._clips.shape, -cfg.recent_screens)
        self._risk = torch.zeros_like(self.falls)
        self._lo = torch.full_like(self._clips, -1)
        self._hi = self._lead_limit + 1
        self._attempts = torch.zeros_like(m.starts)
        self._counts = {
            name: self._rows.new_zeros(())
            for name in (
                "falls",
                "invalid",
                "timeouts",
                "complete",
                "local_pass",
                "exam_success",
                "exam_failure",
                "review",
                "reverse",
                "restored",
                "near_miss",
            )
        }
        self._collecting = False
        self._active = torch.zeros(num_envs, device=m.device, dtype=torch.bool)
        self.exam_mask = torch.zeros_like(self._active)
        self._lineage = torch.zeros_like(self._active)
        self._head = torch.zeros_like(self._active)
        self._target = torch.full_like(self._rows, -1)
        self._lead = torch.full_like(self._rows, -1)
        self._restore = torch.full_like(self._rows, -1)
        slots = min(cfg.carry_slots, len(self._clips))
        self._carry = (
            _Carry(slots, self._rows, len(m.joint_names), history_shape)
            if slots and cfg.kind == "review"
            else None
        )

    def set_mirror_pairs(self, pairs: torch.Tensor) -> None:
        """Pool only verified same-length mirror twins supplied by the corpus."""
        if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.long:
            raise ValueError("Expected a two-column mirror clip index")
        m = self.motion
        pairs = pairs.to(m.device)
        if (
            bool(((pairs < 0) | (pairs >= m.num_clips)).any())
            or len(torch.unique(pairs)) != pairs.numel()
            or not torch.equal(m.lengths[pairs[:, 0]], m.lengths[pairs[:, 1]])
        ):
            raise ValueError("Motion mirror twins must be disjoint and aligned")
        self._twins = torch.arange(m.num_clips, device=m.device)
        self._twins[pairs.flatten()] = pairs.flip(1).flatten()
        self._next_refresh = self.steps

    def set_progress(self, policy_updates: int) -> None:
        """Change the share of full-clip exams on future resets only."""
        if type(policy_updates) is not int or policy_updates < 0:
            raise ValueError("Expected a nonnegative actor update count")
        self.updates = policy_updates

    def active_clips(self) -> torch.Tensor:
        """Count clips with live physical evidence, excluding predicted risks."""
        activity = torch.zeros_like(self._attempts, dtype=torch.float32)
        evidence = (self.falls + self.near) / (1.0 + self.falls + self.passes)
        activity.scatter_add_(0, self._clips, evidence)
        return (activity > 1e-3).sum()

    def statistics(self) -> dict[str, torch.Tensor]:
        """Return cumulative physical outcomes independently of decayed evidence."""
        return {key: value.clone() for key, value in self._counts.items()}

    @torch.no_grad()
    def observe_screen(self, risk: torch.Tensor, practice_frame: torch.Tensor) -> None:
        """Register a training-library screen without inventing physical trials."""
        m = self.motion
        if (
            risk.shape != m.starts.shape
            or practice_frame.shape != m.starts.shape
            or practice_frame.dtype != torch.long
            or risk.device != m.device
            or practice_frame.device != m.device
            or not bool(
                (
                    torch.isfinite(risk)
                    & (risk >= 0)
                    & (practice_frame >= m.starts)
                    & (practice_frame < m.ends)
                ).all()
            )
        ):
            raise ValueError(
                "Expected one finite risk and a valid global practice frame per training clip"
            )
        self.round += 1
        high = risk > self.cfg.risk_threshold
        # Practice frames identify successors. Both evidence streams belong to the
        # transition's origin bin, including the last step before a boundary.
        flagged = self.sampler.bins((practice_frame - 1).maximum(m.starts))[high]
        self._risk[flagged] = risk[high].float()
        self._screen[flagged] = self.round
        self._next_refresh = self.steps

    def _refresh(self) -> None:
        # One compact candidate list per refresh. Never sample a million Beta
        # distributions for a handful of resets.
        s = self.sampler
        twin = s.base[self._twins[self._clips]] - self._first

        def shared(values: torch.Tensor) -> torch.Tensor:
            return values + torch.where(
                twin != 0, values[torch.arange(len(twin), device=twin.device) + twin], 0
            )

        fails = shared(self.falls)
        current = self._screen > self.round - self.cfg.recent_screens
        risk = shared(self._risk * current)
        ids = ((fails >= 0.5) | (risk > 0)).nonzero().flatten()
        self._reverse_pool = ids
        if len(ids):
            f, p = fails[ids], shared(self.passes)[ids]
            if self.cfg.kind == "review" and self.cfg.reverse_share:
                # Direct run-ups at recent falls first. Among predicted risks,
                # prefer near misses and targets still lacking a real crossing.
                hazard = (risk[ids] + shared(self.near)[ids]) / (1 + p)
                rank = torch.where(f >= 0.5, 1 + f, hazard / (1 + hazard))
                self._reverse_pool = ids[torch.topk(rank, min(512, len(ids))).indices]
            prior = ((1 + f.sum()) / (2 + f.sum() + p.sum())).clamp(1e-3, 1 - 1e-3)
            # Beta as two independent Gamma variates keeps the named reset RNG.
            a = torch._standard_gamma(f + prior, generator=self.generator)
            b = torch._standard_gamma(p + 1 - prior, generator=self.generator)
            k = min(512, (len(ids) + 1) // 2)
            ids = ids[torch.topk(a / (a + b).clamp_min(1e-30), k).indices]
        self._pool = ids
        if self.cfg.kind == "exam":
            danger = (fails + risk + shared(self.near)) / (1 + shared(self.passes))
            score = torch.zeros_like(self._exam_cdf)
            score.scatter_reduce_(0, self._clips, danger.double(), "amax")
            self._exam_cdf = (score + 1 / (1 + self._attempts)).cumsum(0)
        self._next_refresh = self.steps + self.cfg.refresh_steps

    def _uniform(self, count: int) -> torch.Tensor:
        return torch.rand(count, device=self.motion.device, generator=self.generator)

    def _draw(self, cdf: torch.Tensor, count: int) -> torch.Tensor:
        return torch.searchsorted(
            cdf, self._uniform(count).double() * cdf[-1]
        ).clamp_max(len(cdf) - 1)

    def exclude(self, ids: torch.Tensor) -> None:
        """Keep explicitly requested trajectories out of training evidence."""
        if len(ids) == len(self._rows):
            self._collecting = False
        self._active[ids] = False
        self.exam_mask[ids] = False
        self._restore[ids] = -1

    @torch.no_grad()
    def sample(self, ids: torch.Tensor) -> torch.Tensor:
        """Assign practice or exam roles for newly reset environments."""
        if self.steps >= self._next_refresh:
            self._refresh()
        c, m, s, n = self.cfg, self.motion, self.sampler, len(ids)
        bins = (
            torch.randint(len(s.lower), (n,), device=m.device, generator=self.generator)
            if self._base_cdf is None
            else self._draw(self._base_cdf, n)
        )
        frames = (
            s.lower[bins] + (self._uniform(n) * (s.upper[bins] - s.lower[bins])).long()
        )
        self._collecting = True
        self._active[ids] = True
        self._target[ids] = self._lead[ids] = self._restore[ids] = -1
        if c.kind == "exam" and self.updates >= c.exam_start:
            phase = (
                min(1.0, (self.updates - c.exam_start) / c.exam_ramp)
                if c.exam_ramp
                else 1.0
            )
            share = c.exam_share + phase * (c.exam_share_max - c.exam_share)
            self.exam_mask[ids] = ids < round(len(self._rows) * share)
        else:
            self.exam_mask[ids] = False
        exam = self.exam_mask[ids]
        if len(self._pool):
            target = self._pool[
                torch.randint(
                    len(self._pool), (n,), device=m.device, generator=self.generator
                )
            ]
            draw = self._uniform(n)
            if c.kind == "review":
                review = draw < c.review_share
                reverse = (draw >= c.review_share) & (
                    draw < c.review_share + c.reverse_share
                )
                if c.reverse_share:
                    runs = self._reverse_pool
                    run = torch.randint(
                        len(runs), (n,), device=m.device, generator=self.generator
                    )
                    target = torch.where(reverse, runs[run], target)
                lo, hi = self._lo[target], self._hi[target]
                lead = (
                    torch.where(hi - lo > 1, (hi + lo) // 2, hi)
                    .minimum(self._lead_limit[target])
                    .clamp_min(0)
                )
                self._lead[ids] = torch.where(reverse, lead, -1)
                self._counts["reverse"] += reverse.sum()
                head = review & (self._uniform(n) < 0.5)
                offset = torch.where(reverse, lead, (self._uniform(n) < 0.5).long())
                pick = (target - offset).maximum(self._first[target])
                pick = torch.where(head, self._first[target], pick)
                self._target[ids] = torch.where((review & ~head) | reverse, target, -1)
                frames = torch.where(review | reverse, s.lower[pick], frames)
            else:
                review = (
                    ~exam
                    & (draw < c.exam_repeat_share)
                    & (self.updates >= c.exam_start)
                )
                start = s.lower[target] - (s.width * self._uniform(n)).long()
                frames = torch.where(
                    review, start.maximum(s.lower[self._first[target]]), frames
                )
                self._target[ids] = torch.where(review, target, -1)
            self._counts["review"] += review.sum()
        if c.kind == "exam":
            priority = self._draw(self._exam_cdf, n)
            uniform = torch.randint(
                m.num_clips, (n,), device=m.device, generator=self.generator
            )
            clips = torch.where(self._uniform(n) < 0.2, uniform, priority)
            frames = torch.where(exam, m.starts[clips], frames)
        head = frames == m.starts[m.clip_ids(frames)]
        self._head[ids] = head
        self._lineage[ids] = head
        if self._carry is not None:
            bins = s.bins(frames)
            slot = self._carry.lookup(bins, s.lower[bins], self.steps, c.carry_max_age)
            hit = (slot >= 0) & ~head
            self._restore[ids] = torch.where(hit, slot, -1)
            self._lineage[ids] = head | hit
            frames = torch.where(hit, self._carry.frame[slot], frames)
            self._counts["restored"] += hit.sum()
        return frames

    def timeout(self, frames: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        """Limit ordinary runs and local practice without truncating exams."""
        target = self._target
        due = (target >= 0) & (
            frames >= self.sampler.upper[target] + self.sampler.width
        )
        return self._active & ~self.exam_mask & ((steps >= self.cfg.train_steps) | due)

    @torch.no_grad()
    def observe(
        self,
        frame: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        valid: torch.Tensor,
        margin: torch.Tensor,
        *,
        state: dict[str, torch.Tensor],
        action: torch.Tensor,
        context: torch.Tensor,
        history: torch.Tensor,
    ) -> None:
        """Record measured successors before Gym resets the finished rows.

        Each step belongs to the segment of its departing frame. A successful
        crossing requires the final transition, including in a short last bin.
        Only paths descending from frame zero certify a segment as passed.
        """
        if not self._collecting:
            return
        self.steps += 1
        s = self.sampler
        previous = (frame - 1).clamp_min(0)
        bins = s.bins(previous)
        clips = self._clips[bins]
        usable = self._active & valid
        fall = usable & terminated
        alive = usable & ~terminated
        end = frame == self.motion.ends[clips] - 1
        crossed = alive & (frame == s.upper[bins])
        close = alive & (margin > 0.8)
        if self.steps % self.cfg.refresh_steps == 0:
            for buf in (self.falls, self.passes, self.near):
                buf.mul_(0.999**self.cfg.refresh_steps)
        self.falls.scatter_add_(0, bins, fall.float())
        self.passes.scatter_add_(0, bins, (crossed & self._lineage).float())
        fraction = ((margin - 0.8) / 0.2).clamp(0, 1)
        self.near.scatter_add_(0, bins, torch.where(close, fraction / s.width, 0))
        complete = alive & end & self._head
        reached = crossed & (bins == self._target)
        for name, mask in (
            ("falls", fall),
            ("invalid", self._active & ~valid),
            ("timeouts", alive & truncated & ~end),
            ("complete", complete),
            ("local_pass", reached),
            ("exam_success", complete & self.exam_mask),
            ("exam_failure", fall & self.exam_mask),
            ("near_miss", close),
        ):
            self._counts[name] += mask.sum()
        if self.cfg.kind == "exam":
            self._attempts.scatter_add_(
                0, clips, (self.exam_mask & (fall | complete)).long()
            )
            return
        # A pass extends the successful lead, a fall shortens the failed bound.
        # Simultaneous outcomes at the same target are reduced on the device.
        target = self._target.clamp_min(0)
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
        if self._carry is not None:
            self._carry.store(
                crossed & self._lineage & ~end,
                bins + 1,
                frame,
                self.steps,
                state,
                action,
                context,
                history,
            )

    def restore_rows(self, ids: torch.Tensor) -> (
        tuple[
            torch.Tensor,
            dict[str, torch.Tensor],
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
        | None
    ):
        """Return selected reset indices and their measured state, last action, context and history."""
        bank = self._carry
        if bank is None:
            return None
        slots = self._restore[ids]
        selected = (slots >= 0).nonzero().flatten()
        if not len(selected):
            return None
        slots = slots[selected]
        packed, action, context = bank.data[slots].split(bank.widths, -1)
        return (
            selected,
            unpack_robot_state(packed),
            action,
            context,
            bank.history[slots],
        )

    def _buffers(self) -> dict[str, torch.Tensor]:
        # The caller resets all physical worlds on resume, so in-flight
        # episode roles are assigned afresh from the restored distribution.
        values = dict(
            twins=self._twins,
            falls=self.falls,
            passes=self.passes,
            near=self.near,
            screen=self._screen,
            risk=self._risk,
            lo=self._lo,
            hi=self._hi,
            attempts=self._attempts,
            exam_cdf=self._exam_cdf,
            **{"count_" + k: v for k, v in self._counts.items()},
        )
        bank = self._carry
        if bank is not None:
            for key in ("frame", "age", "data", "history"):
                values["carry_" + key] = getattr(bank, key)[: bank.capacity]
        return values

    def _identity(self) -> tuple:
        return (
            self.cfg.to_dict(),
            self.profile,
            self.motion.content_digest,
            self.sampler.width,
            self.sampler.cfg.clusters,
            len(self._rows),
        )

    def state_dict(self) -> dict[str, Any]:
        """Own a copy of the practice posterior, current draws and bounded cache."""
        return dict(
            identity=self._identity(),
            steps=self.steps,
            updates=self.updates,
            round=self.round,
            next_refresh=self._next_refresh,
            pool=self._pool.clone(),
            reverse_pool=self._reverse_pool.clone(),
            rng=self.generator.get_state(),
            buffers={k: v.clone() for k, v in self._buffers().items()},
        )

    def validate_state_dict(self, state: Mapping[str, Any]) -> None:
        """Reject cross-robot, cross-library and malformed state before any writes."""
        if state.get("identity") != self._identity():
            raise ValueError(
                "Physical curriculum configuration, robot or motion identity differs"
            )
        if any(
            type(state.get(n)) is not int or state[n] < 0
            for n in ("steps", "updates", "round", "next_refresh")
        ):
            raise ValueError("Invalid physical curriculum counters")
        for key in ("pool", "reverse_pool"):
            pool = state.get(key)
            if (
                not isinstance(pool, torch.Tensor)
                or pool.ndim != 1
                or pool.dtype != torch.long
                or bool(((pool < 0) | (pool >= len(self._clips))).any())
            ):
                raise ValueError("Invalid practice pool")
        if bool(len(state["pool"])) != bool(len(state["reverse_pool"])):
            raise ValueError("Inconsistent practice pools")
        saved = state.get("buffers", {})
        for name, current in self._buffers().items():
            value = saved.get(name)
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != current.shape
                or value.dtype != current.dtype
                or not bool(torch.isfinite(value).all())
            ):
                raise ValueError(f"Invalid physical curriculum field {name}")
        if not torch.equal(saved["twins"].to(self.motion.device), self._twins):
            raise ValueError("Physical curriculum mirror pairing differs")
        if any(
            bool((saved[k] < 0).any())
            for k in ("falls", "near", "passes", "attempts", "risk")
        ):
            raise ValueError("Physical evidence cannot be negative")
        torch.Generator(device=self.motion.device).set_state(state["rng"].cpu())

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore before assigning fresh reset roles."""
        self.validate_state_dict(state)
        self.steps, self.updates = state["steps"], state["updates"]
        self.round, self._next_refresh = state["round"], state["next_refresh"]
        self._pool = state["pool"].to(self.motion.device, copy=True)
        self._reverse_pool = state["reverse_pool"].to(self.motion.device, copy=True)
        self.generator.set_state(state["rng"].cpu())
        for name, target in self._buffers().items():
            target.copy_(state["buffers"][name])
        self.exclude(self._rows)
