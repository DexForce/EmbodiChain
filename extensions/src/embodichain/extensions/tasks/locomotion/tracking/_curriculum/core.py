# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Physical practice of difficult motion segments and full-clip training exams."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any, TYPE_CHECKING

import torch

from embodichain.data_pipeline.datasets.motion import MotionStartSampler
from .exam import ExamSampler
from .review import ReviewSampler
from .._storage.schema import curriculum_identity
from embodichain.utils import configclass

if TYPE_CHECKING:
    from embodichain.compute.kinematics.tree import TreeKinematics

__all__: list[str] = []


@configclass
class CurriculumCfg:
    """Physical reset distribution. Progress is in completed actor updates."""

    kind: str = "none"
    actor: str = "live"
    train_steps: int = 500
    review_share: float = 0.6
    review_start: int = 0
    risk_share: float = 0.0
    rare_share: float = 0.0
    velocity_share: float = 0.0
    recent_screens: int = 3
    risk_threshold: float = 0.6
    refresh_steps: int = 50
    exam_start: int = 0
    exam_share: float = 0.5
    exam_share_max: float = 0.9
    exam_risk_ramp: bool = False
    refill_on_exam: bool = False
    reset_previous_setpoint: bool = False
    exam_ramp: int = 1500
    exam_repeat_share: float = 0.5

    def __post_init__(self) -> None:
        if self.kind not in ("none", "review", "exam"):
            raise ValueError("Expected curriculum kind none, review or exam")
        if (
            self.risk_share
            or self.rare_share
            or self.review_start
            or self.velocity_share
        ) and self.kind != "review":
            raise ValueError(
                "Risk starts, delayed review and velocity disturbances require review"
            )
        if (
            type(self.exam_risk_ramp) is not bool
            or type(self.refill_on_exam) is not bool
            or type(self.reset_previous_setpoint) is not bool
            or (
                (self.refill_on_exam or self.reset_previous_setpoint)
                and self.kind != "exam"
            )
            or not 0 <= self.review_share <= 1
            or not 0 <= self.velocity_share <= 1
            or not 0 <= self.risk_share <= 1
            or not 0
            <= self.rare_share
            <= 1 - max(self.risk_share, self.review_share) + 1e-9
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
        ):
            if type(value) is not int or value < 1:
                raise ValueError(
                    "Physical curriculum windows must be positive integers"
                )
        for value in (
            self.exam_start,
            self.exam_ramp,
            self.review_start,
        ):
            if type(value) is not int or value < 0:
                raise ValueError(
                    "Physical curriculum milestones must be nonnegative integers"
                )


def mirror_pairs(split: Any) -> torch.Tensor:
    """Use only matching original and mirror IDs in the same source and recording."""
    keys = {
        key: i
        for i, key in enumerate(
            zip(split.sources, split.groups, split.names, strict=True)
        )
    }
    pairs = []
    for (source, group, name), i in keys.items():
        if not name.endswith("_M"):
            continue
        j = keys.get((source, group, name[:-2]))
        if (
            j is not None
            and not name[:-2].endswith("_M")
            and split.frames[j] == split.frames[i]
        ):
            pairs.append((j, i))
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)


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
        adaptive_sampling: bool = False,
        kinematics: TreeKinematics | None = None,
        clearance: dict | None = None,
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
        self._base_cdf = None
        if isinstance(sampler.floor, torch.Tensor):
            if not sampler.cfg.uniform_weight:
                raise ValueError(
                    "Cluster-balanced practice requires a positive uniform weight"
                )
            self._base_cdf = sampler.floor.double().cumsum(0)
        self._review = (
            ReviewSampler(
                sampler,
                self._clips,
                self._rows,
                cfg,
                generator,
                kinematics=kinematics,
                clearance=clearance,
            )
            if cfg.kind == "review"
            else None
        )
        self._exam = (
            ExamSampler(m, self._clips, self._rows, cfg, generator)
            if cfg.kind == "exam"
            else None
        )
        self._adaptive_sampling = adaptive_sampling
        self._practice_feedback = self._exam is not None and (
            adaptive_sampling or bool(sampler.cfg.failure_fraction)
        )
        if self._practice_feedback:
            self._base_cdf = torch.zeros_like(sampler.scores, dtype=torch.float64)
        self._next_refresh = 0
        self.falls = torch.zeros_like(sampler.scores)
        self.passes = torch.zeros_like(self.falls)
        self.near = torch.zeros_like(self.falls)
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
                "near_miss",
            )
        }
        self._collecting = False
        self.exam_mask = torch.zeros(num_envs, device=m.device, dtype=torch.bool)
        # Zero denotes explicit, non-training starts.
        self.planned_steps = torch.zeros_like(self._rows)
        self._head = torch.zeros_like(self.exam_mask)
        self._target = torch.full_like(self._rows, -1)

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
        """Advance exam allocation and open delayed reviews on future resets only."""
        if type(policy_updates) is not int or policy_updates < 0:
            raise ValueError("Expected a nonnegative actor update count")
        if self.updates < self.cfg.review_start <= policy_updates:
            self._next_refresh = self.steps
        self.updates = policy_updates

    def changed_exam_rows(self, updates: int) -> torch.Tensor:
        """Find live training worlds whose full-clip role changes at a phase edge."""
        self.set_progress(updates)
        if self._exam is None:
            return self._rows[:0]
        desired = self._exam.roles(self._rows, updates)
        return (
            ((self.planned_steps > 0) & (desired != self.exam_mask)).nonzero().flatten()
        )

    def statistics(self) -> dict[str, torch.Tensor]:
        """Return cumulative physical outcomes independently of decayed evidence."""
        values = {key: value.clone() for key, value in self._counts.items()}
        if self._review is not None:
            values.update(self._review.statistics())
        return values

    def screen_selection(
        self, updates: int, threshold: float, rotation: int
    ) -> torch.Tensor | None:
        """Return a clip mask for the next pre-exam, or None for a full screen."""
        if self._exam is None:
            return None
        return self._exam.selection(updates, self.round, threshold, rotation)

    @torch.no_grad()
    def observe_screen(
        self,
        risk: torch.Tensor,
        practice_frame: torch.Tensor,
        selected: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Register scored training clips and return the complete risk table."""
        m = self.motion
        starts, ends = m.starts, m.ends
        if selected is not None:
            if (
                self._exam is None
                or not self.round
                or selected.shape != starts.shape
                or selected.dtype != torch.bool
                or selected.device != m.device
            ):
                raise ValueError(
                    "Partial screens require a previous full exam and a clip mask"
                )
            starts, ends = starts[selected], ends[selected]
        if (
            risk.shape != starts.shape
            or practice_frame.shape != starts.shape
            or practice_frame.dtype != torch.long
            or risk.device != m.device
            or practice_frame.device != m.device
            or not bool(
                (
                    torch.isfinite(risk)
                    & (risk >= 0)
                    & (practice_frame >= starts)
                    & (practice_frame < ends)
                ).all()
            )
        ):
            raise ValueError(
                "Expected one finite risk and a valid global practice frame per scored clip"
            )
        self.round += 1
        if self._exam is not None:
            risk = self._exam.screen(risk, practice_frame, self.updates, selected)
        else:
            self._review.screen(risk, practice_frame, self.round)
        self._next_refresh = self.steps
        return risk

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
        if self._exam is not None:
            self._exam.exclude(ids)
        if self._review is not None and self._review.recheck_until is not None:
            self._review.recheck_until[ids] = -1
        self.exam_mask[ids] = False
        self.planned_steps[ids] = 0

    @torch.no_grad()
    def sample(self, ids: torch.Tensor) -> torch.Tensor:
        """Assign practice or exam roles for newly reset environments."""
        if self.steps >= self._next_refresh:
            if self._exam is not None:
                if self._practice_feedback:
                    # Reuse the dataset's clip-local failure and return mixture.
                    # Build once per table refresh, outside the per-reset draws.
                    mixture = self.sampler.probabilities(
                        include_returns=self._adaptive_sampling
                    )
                    self._base_cdf.copy_(mixture.double().cumsum(0))
                self._exam.refresh()
            elif self.updates >= self.cfg.review_start:
                self._review.refresh(
                    self.falls, self.passes, self.near, self._twins, self.round
                )
            self._next_refresh = self.steps + self.cfg.refresh_steps
        m, s, n = self.motion, self.sampler, len(ids)
        bins = (
            torch.randint(len(s.lower), (n,), device=m.device, generator=self.generator)
            if self._base_cdf is None
            else self._draw(self._base_cdf, n)
        )
        frames = (
            s.lower[bins] + (self._uniform(n) * (s.upper[bins] - s.lower[bins])).long()
        )
        self._collecting = True
        if self._exam is not None:
            failure_rate = (
                s.failures
                if s.cfg.failure_fraction
                else self.falls / (1 + self.falls + self.passes)
            )
            frames, exam, review = self._exam.sample(
                ids, frames, self.updates, failure_rate
            )
            self.exam_mask[ids] = exam
        else:
            frames, target, review = self._review.sample(ids, frames, self.updates)
            self._target[ids] = target
        self._counts["review"] += review.sum()
        clips = m.clip_ids(frames)
        self._head[ids] = frames == m.starts[clips]
        remaining = m.ends[clips] - 1 - frames
        # Bind the deadline to the same reset as the role. Early failures
        # still owe the unplayed part of the assigned practice interval.
        planned = remaining.clamp_max(self.cfg.train_steps)
        if self._exam is not None:
            planned = torch.where(exam, remaining, planned)
        else:
            if self._review.recheck_until is not None:
                stop = self._review.recheck_until[ids]
                planned = torch.where(stop >= 0, stop - frames, planned)
            local = s.upper[target] + s.width - frames
            planned = torch.where(target >= 0, planned.minimum(local), planned)
        self.planned_steps[ids] = planned
        return frames

    def timeout(self, steps: torch.Tensor) -> torch.Tensor:
        """Limit ordinary runs and local practice without truncating exams."""
        return (
            (self.planned_steps > 0) & ~self.exam_mask & (steps >= self.planned_steps)
        )

    @property
    def clean_mask(self) -> torch.Tensor | None:
        """Suppress physical exploration only for rolling first-frame rechecks."""
        if self._review is not None and self._review.recheck_until is not None:
            return self._review.recheck_until >= 0
        return None

    def perturb(self, ids: torch.Tensor, state: dict[str, torch.Tensor]) -> None:
        """Apply a bounded push to a shared random subset of physical starts."""
        share = self.cfg.velocity_share
        if not share:
            return
        n = len(state["v"])
        draw = torch.rand(
            (n, 7 + state["qd"].shape[1]),
            device=self.motion.device,
            generator=self.generator,
        )
        selected = draw[:, :1] < share
        clean = self.clean_mask
        if clean is not None:
            selected &= ~clean[ids, None]
        impact = (draw[:, 1:] * 2 - 1) * selected
        for key, scale, change in zip(
            ("v", "w", "qd"),
            (0.96, 1.92, 2.4),
            impact.split((3, 3, state["qd"].shape[1]), dim=1),
            strict=True,
        ):
            state[key].add_(change, alpha=scale)

    @torch.no_grad()
    def observe(
        self,
        frame: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        valid: torch.Tensor,
        margin: torch.Tensor,
    ) -> torch.Tensor | None:
        """Record measured successors and return eligible adaptive practice ends.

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
        active = self.planned_steps > 0
        usable = active & valid
        fall = usable & terminated
        alive = usable & ~terminated
        end = frame == self.motion.ends[clips] - 1
        crossed = alive & (frame == s.upper[bins])
        close = alive & (margin > 0.8)
        if self.steps % self.cfg.refresh_steps == 0:
            for buf in (self.falls, self.passes, self.near):
                buf.mul_(0.999**self.cfg.refresh_steps)
        # Exams supply one full-clip result. Mixing them into the practice
        # prior would feed the same physical trial back into both sources.
        practice_fall, passed, near = fall, crossed & self._head, close
        if self._exam is not None:
            practice = ~self.exam_mask
            practice_fall, passed, near = (
                fall & practice,
                passed & practice,
                close & practice,
            )
        self.falls.scatter_add_(0, bins, practice_fall.float())
        self.passes.scatter_add_(0, bins, passed.float())
        fraction = ((margin - 0.8) / 0.2).clamp(0, 1)
        self.near.scatter_add_(0, bins, torch.where(near, fraction / s.width, 0))
        complete = alive & end & self._head
        reached = crossed & (bins == self._target)
        for name, mask in (
            ("falls", fall),
            ("invalid", active & ~valid),
            ("timeouts", alive & truncated & ~end),
            ("complete", complete),
            ("local_pass", reached),
            ("exam_success", complete & self.exam_mask),
            ("exam_failure", fall & self.exam_mask),
            ("near_miss", close),
        ):
            self._counts[name] += mask.sum()
        if self._exam is not None:
            self._exam.observe(
                clips, self.exam_mask, margin, fall, complete, previous, self.updates
            )
            if self._practice_feedback:
                return practice & usable & (terminated | truncated | end)
            return None
        self._review.observe(
            bins,
            crossed,
            crossed & self._head & ~close,
            fall | close if self.cfg.review_start else fall,
            self.steps,
        )

    def _buffers(self) -> dict[str, torch.Tensor]:
        # The caller resets all physical worlds on resume, so in-flight
        # episode roles are assigned afresh from the restored distribution.
        values = dict(
            twins=self._twins,
            falls=self.falls,
            passes=self.passes,
            near=self.near,
            **(self._exam if self._exam is not None else self._review).buffers(),
            **{"count_" + k: v for k, v in self._counts.items()},
        )
        if self._practice_feedback:
            values["practice_cdf"] = self._base_cdf
        return values

    def _identity(self) -> tuple:
        return (
            curriculum_identity(self.cfg.to_dict()),
            self.profile,
            self.motion.content_digest,
            self.sampler.width,
            self.sampler.cfg.clusters,
            len(self._rows),
        )

    def state_dict(self) -> dict[str, Any]:
        """Own the practice posterior and sampling state."""
        pools = (self._review.pool.clone(),) if self._review is not None else ()
        return dict(
            identity=self._identity(),
            steps=self.steps,
            updates=self.updates,
            round=self.round,
            next_refresh=self._next_refresh,
            pools=pools,
            rng=self.generator.get_state(),
            buffers={k: v.clone() for k, v in self._buffers().items()},
        )

    def validate_state_dict(self, state: Mapping[str, Any]) -> None:
        """Reject cross-robot, cross-library and malformed state before any writes."""
        identity = state.get("identity")
        if (
            not isinstance(identity, tuple)
            or not identity
            or not isinstance(identity[0], Mapping)
            or (curriculum_identity(identity[0]), *identity[1:]) != self._identity()
        ):
            raise ValueError(
                "Physical curriculum configuration, robot or motion identity differs"
            )
        if any(
            type(state.get(n)) is not int or state[n] < 0
            for n in ("steps", "updates", "round", "next_refresh")
        ):
            raise ValueError("Invalid physical curriculum counters")
        pools = state["pools"]
        if bool(pools) != (self._review is not None) or len(pools) > 2:
            raise ValueError("Invalid practice pools")
        for pool in pools:
            if (
                not isinstance(pool, torch.Tensor)
                or pool.ndim != 1
                or pool.dtype != torch.long
                or bool(((pool < 0) | (pool >= len(self._clips))).any())
            ):
                raise ValueError("Invalid practice pool")
        # Earlier schema 9 writers saved the same delayed review pool twice.
        if len(pools) == 2 and self.cfg.review_start and not torch.equal(*pools):
            raise ValueError("Inconsistent practice pools")
        saved = state.get("buffers", {})
        for name, current in self._buffers().items():
            # Early schema 9 only cached this distribution with a failure quota.
            if (
                name == "practice_cdf"
                and not self.sampler.cfg.failure_fraction
                and name not in saved
            ):
                continue
            value = saved.get(name)
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != current.shape
                or value.dtype != current.dtype
                or not bool(torch.isfinite(value).all())
            ):
                raise ValueError(f"Invalid physical curriculum field {name}")
        if self._review is not None and self._review.starts is not None:
            if not 0 <= int(saved["recheck_starts"]) <= len(self._review.starts.clips):
                raise ValueError("Invalid physical recheck progress")
        if not torch.equal(saved["twins"].to(self.motion.device), self._twins):
            raise ValueError("Physical curriculum mirror pairing differs")
        if any(
            bool((saved[k] < 0).any())
            for k in ("falls", "near", "passes", "risk")
            if k in saved
        ):
            raise ValueError("Physical evidence cannot be negative")
        torch.Generator(device=self.motion.device).set_state(state["rng"].cpu())

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore before assigning fresh reset roles."""
        self.validate_state_dict(state)
        self.steps, self.updates = state["steps"], state["updates"]
        self.round, self._next_refresh = state["round"], state["next_refresh"]
        if self._review is not None:
            self._review.pool = state["pools"][0].to(self.motion.device, copy=True)
        self.generator.set_state(state["rng"].cpu())
        for name, target in self._buffers().items():
            if name in state["buffers"]:
                target.copy_(state["buffers"][name])
            else:
                self._next_refresh = self.steps
        if (
            self._practice_feedback
            and not self._adaptive_sampling
            and self.sampler.visits.any()
        ):
            # Legacy writers mixed returns even when they were disabled.
            self._next_refresh = self.steps
        self.exclude(self._rows)
