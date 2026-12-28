# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Owned actor starts. Only measured transitions can enter dynamics replay."""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

import torch

from ..._start_cache import StartCache
from ...motion_model import MotionModelStart

__all__: list[str] = []


class _Bank(StartCache):
    """Keep a random start per clip, preferring a complete rollout over tails."""

    def __init__(
        self, capacity: int, env: Any, horizon: int, rng: torch.Generator
    ) -> None:
        task = env.task
        super().__init__(
            min(env.motion.num_clips, capacity),
            env.motion,
            (task.cfg.history_steps, task.observation_dim),
            dof=task.dof,
            context_dim=env.context_dim,
            rank_dtype=torch.float32,
        )
        self.horizon = horizon
        self.rng = rng

    def validate_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self._validate_rows(state)
        remaining = self.motion.remaining(state["frames"].to(self.frame.device))
        rank = state["rank"].to(self.frame.device)
        if (
            (rank < 0) | (rank > 2) | ((rank >= 1) != (remaining >= self.horizon))
        ).any():
            raise ValueError("Invalid actor memory rank")

    def insert(
        self, sample: MotionModelStart, mask: torch.Tensor | None = None
    ) -> None:
        m = self.motion
        frame = sample.frame
        clips = m.clip_ids(frame.clamp(0, m.num_frames - 1))
        remaining = m.ends[clips] - frame - 1
        valid = sample.valid & (frame >= 0) & (frame < m.num_frames) & (remaining > 0)
        if mask is not None:
            valid &= mask
        for value in (
            sample.state,
            sample.history,
            sample.context,
            sample.previous_action,
        ):
            valid &= torch.isfinite(value).flatten(1).all(1)
        slot = clips % self.capacity
        # Independent keys sample uniformly across all insertions. Full starts
        # outrank short ones even if the final frame is inserted much later.
        key = torch.rand(frame.shape, device=frame.device, generator=self.rng)
        key = torch.where(valid, key + (remaining >= self.horizon).float(), -1)
        self.rank.scatter_reduce_(0, slot, key, "amax")
        row = torch.arange(len(frame), device=frame.device)
        chosen = valid & (self.rank[slot] == key)
        self.winner.scatter_reduce_(
            0, slot, torch.where(chosen, row, -1), "amax", include_self=False
        )
        idx = (self.winner[slot] == row).nonzero().flatten()
        if not len(idx):
            return
        dst = slot[idx]
        self.frame[dst] = frame[idx]
        self.allocate()[dst] = torch.cat(
            (
                sample.state[idx],
                sample.previous_action[idx],
                sample.context[idx],
                sample.history[idx].flatten(1),
            ),
            -1,
        )

    def replace(
        self,
        dest: MotionModelStart,
        offset: int,
        count: int,
        weights: torch.Tensor | None = None,
        source_ids: torch.Tensor | None = None,
        *,
        reserved: int = 0,
    ) -> None:
        """Empty banks leave the replay draw intact, including at startup."""
        if count + reserved <= 0 or self.data is None:
            return
        filled = self.frame >= 0
        mass = filled.float()
        if weights is not None:
            mass *= weights[self.motion.clip_ids(self.frame.clamp_min(0))]
        if source_ids is not None:
            # Give each represented source equal probability, even in a
            # partially filled bank or after direct-mapped slot collisions.
            sources = source_ids[self.motion.clip_ids(self.frame.clamp_min(0))]
            sizes = torch.zeros_like(source_ids, dtype=mass.dtype)
            sizes.scatter_add_(0, sources, mass)
            mass /= sizes[sources].clamp_min(1)
        cdf = mass.cumsum(0)
        # Paired runs draw the full practice quota even if a directional
        # intervention owns its tail, preserving the next bank draw.
        u = torch.rand(count + reserved, device=self.frame.device, generator=self.rng)
        ids = torch.searchsorted(cdf, u[:count] * cdf[-1], right=True).clamp_max(
            len(cdf) - 1
        )
        valid = filled[ids]
        dst = slice(offset, offset + count)
        state, action, context, history = self.data[ids].split(self.widths, -1)
        dest.frame[dst] = torch.where(valid, self.frame[ids], dest.frame[dst])
        dest.state[dst] = torch.where(valid[:, None], state, dest.state[dst])
        dest.context[dst] = torch.where(valid[:, None], context, dest.context[dst])
        dest.history[dst] = torch.where(
            valid[:, None, None], history.reshape(count, *self.shape), dest.history[dst]
        )
        dest.previous_action[dst] = torch.where(
            valid[:, None], action, dest.previous_action[dst]
        )
        dest.valid[dst] |= valid


class ActorStarts:
    """Mix long-term clip memory, risk priorities and distinct exam/practice origins."""

    def __init__(
        self,
        env: Any,
        cfg: dict,
        seed: int,
        *,
        horizon: int,
        source_ids: torch.Tensor | None = None,
        paired_ablation: bool = False,
    ) -> None:
        self.cfg = cfg
        self.motion = env.motion
        self.horizon = horizon
        self.rng = torch.Generator(device=env.device).manual_seed(seed + 41)
        self.rounding = random.Random(seed + 42)
        self.direction_rng = (
            torch.Generator(device=env.device).manual_seed(seed + 43)
            if paired_ablation and (cfg["backward_share"] or cfg["lateral_share"])
            else None
        )
        self.risk = torch.zeros_like(env.motion.starts, dtype=torch.float32)
        self.source_ids = None
        if source_ids is not None:
            if (
                source_ids.shape != self.risk.shape
                or source_ids.dtype != torch.long
                or ((source_ids < 0) | (source_ids >= len(source_ids))).any()
            ):
                raise ValueError("Expected one source index per motion clip")
            self.source_ids = source_ids.to(env.device)
        self.banks = {}
        for name, enabled in (
            ("memory", cfg["memory_share"] or cfg["priority_share"]),
            ("exam", cfg["exam_share"]),
            ("practice", cfg["exam_share"]),
            ("deployment", cfg["deployment_share"]),
        ):
            if enabled:
                self.banks[name] = _Bank(cfg["capacity"], env, horizon, self.rng)

    def begin_screen(self) -> Callable[[MotionModelStart], None] | None:
        """Rebuild only the prediction reservoir for the current policy."""
        bank = self.banks.get("deployment")
        if bank is None:
            return None
        bank.frame.fill_(-1)
        bank.rank.fill_(-1)
        return bank.insert

    @torch.no_grad()
    def record(
        self, sample: MotionModelStart, exam: torch.Tensor, updates: int
    ) -> None:
        """Record measured pre-action states only when the exam mixture is active."""
        if updates >= self.cfg["exam_start"] and "exam" in self.banks:
            self.banks["exam"].insert(sample, exam)
            self.banks["practice"].insert(sample, ~exam)

    def _counts(self, size: int, *shares: float) -> list[int]:
        # Systematic rounding avoids starving small batches without drawing
        # CUDA scalars to the host. A shared offset keeps quotas disjoint.
        offset = self.rounding.random()
        counts = []
        for share in shares:
            offset += size * share
            count = int(offset)
            counts.append(count)
            offset -= count
        return counts

    def _directions(
        self,
        start: MotionModelStart,
        offset: int,
        backward: int,
        lateral: int,
        uniforms: torch.Tensor | None,
    ) -> None:
        """Draw whole measured rows by reference travel in the initial heading.

        Select both sets before replacing any rows. A short tail, an almost
        vertical heading or an absent direction never fabricates a start.
        """
        motion = self.motion
        frame = start.frame.clamp(0, motion.num_frames - 1)
        remaining = motion.remaining(frame)
        ref = motion.frame(frame)
        delta = (
            motion.frame(frame + remaining.clamp_max(self.horizon))["pos"][:, :2]
            - ref["pos"][:, :2]
        )
        forward = ref["rot"][:, :2, 0]
        norm = forward.norm(dim=-1)
        length = delta.norm(dim=-1)
        projection = (delta * forward).sum(-1)
        threshold = 0.5**0.5 * length * norm
        valid = (
            start.valid
            & (frame == start.frame)
            & (remaining >= self.horizon)
            & (norm > 1e-4)
            & (length >= self.cfg["direction_min_speed"] * self.horizon * motion.dt)
        )
        draws = []
        for i, (count, mask) in enumerate(
            (
                (backward, projection < -threshold),
                (lateral, projection.abs() <= threshold),
            )
        ):
            if count:
                cdf = (valid & mask).float().cumsum(0)
                u = (
                    uniforms[i, :count]
                    if uniforms is not None
                    else torch.rand(count, device=frame.device, generator=self.rng)
                )
                ids = torch.searchsorted(cdf, u * cdf[-1], right=True)
                original = torch.arange(offset, offset + count, device=frame.device)
                draws.append(torch.where(ids < len(frame), ids, original))
                offset += count
        rows = torch.cat(draws)
        for value in (
            start.frame,
            start.history,
            start.context,
            start.state,
            start.previous_action,
            start.valid,
        ):
            value[offset - len(rows) : offset] = value[rows]

    @torch.no_grad()
    def mix(self, start: MotionModelStart, updates: int) -> MotionModelStart:
        cfg, banks = self.cfg, self.banks
        n = len(start.frame)
        if "memory" in banks:
            banks["memory"].insert(start)
        deployment = (
            self._counts(n, cfg["deployment_share"])[0]
            if updates >= cfg["deployment_start"]
            else 0
        )
        real = n - deployment
        use_exam = cfg["exam_share"] and updates >= cfg["exam_start"]
        memory, priority, exam, backward, lateral = self._counts(
            real,
            cfg["memory_share"],
            cfg["priority_share"],
            cfg["exam_share"] if use_exam else 0,
            cfg["backward_share"],
            cfg["lateral_share"],
        )
        # Give each direction a fixed draw budget in paired runs, even if a
        # small quota rounds to zero or the batch has no matching windows.
        uniforms = None
        if self.direction_rng is not None:
            uniforms = torch.rand(
                (2, n), device=start.frame.device, generator=self.direction_rng
            )
        if backward + lateral:
            self._directions(
                start, real - backward - lateral, backward, lateral, uniforms
            )
        if deployment:
            banks["deployment"].replace(start, real, deployment)
        if memory + priority:
            banks["memory"].replace(start, 0, memory, source_ids=self.source_ids)
            if priority:
                banks["memory"].replace(
                    start, memory, priority, 1e-3 + self.risk.square()
                )
        offset = memory + priority
        if use_exam:
            banks["exam"].replace(start, offset, exam)
            banks["practice"].replace(
                start,
                offset + exam,
                real - offset - exam - backward - lateral,
                reserved=backward + lateral if self.direction_rng is not None else 0,
            )
        return start

    def state_dict(self) -> dict:
        """Persist actual populated rows and the sampling streams."""
        state = dict(
            rng=self.rng.get_state(),
            rounding=self.rounding.getstate(),
            risk=self.risk.clone(),
            banks={k: v.state_dict() for k, v in self.banks.items()},
        )
        if self.direction_rng is not None:
            state["direction_rng"] = self.direction_rng.get_state()
        return state

    def validate_state_dict(self, state: dict) -> None:
        if (
            state["banks"].keys() != self.banks.keys()
            or state["risk"].shape != self.risk.shape
            or not torch.isfinite(state["risk"]).all()
            or (state["risk"] < 0).any()
        ):
            raise ValueError("Invalid actor memory identity or risk")
        torch.Generator(device=self.rng.device).set_state(state["rng"].cpu())
        if ("direction_rng" in state) != (self.direction_rng is not None):
            raise ValueError("Incompatible directional sampling stream")
        if self.direction_rng is not None:
            torch.Generator(device=self.rng.device).set_state(
                state["direction_rng"].cpu()
            )
        random.Random(0).setstate(state["rounding"])
        for name, bank in self.banks.items():
            bank.validate_state_dict(state["banks"][name])

    def load_state_dict(self, state: dict) -> None:
        self.validate_state_dict(state)
        self.rng.set_state(state["rng"].cpu())
        if self.direction_rng is not None:
            self.direction_rng.set_state(state["direction_rng"].cpu())
        self.rounding.setstate(state["rounding"])
        self.risk.copy_(state["risk"])
        for name, bank in self.banks.items():
            bank.load_state_dict(state["banks"][name])
