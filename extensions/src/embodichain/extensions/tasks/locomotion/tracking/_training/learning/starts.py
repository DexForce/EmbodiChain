# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Owned actor starts. Only measured transitions can enter dynamics replay."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ...motion_model import MotionModelStart

__all__: list[str] = []


class _Bank:
    """Keep a single measured or model-generated start per motion in bounded storage."""

    def __init__(self, capacity: int, env: Any) -> None:
        task = env.task
        self.motion = m = env.motion
        cap = min(m.num_clips, capacity)
        self.frames = m.starts.new_full((cap,), -1)
        self.shape = task.cfg.history_steps, task.observation_dim
        self.widths = (
            18 + 2 * task.dof,
            env.context_dim,
            self.shape[0] * self.shape[1],
            task.dof,
        )
        self.rows = torch.zeros(cap, sum(self.widths), device=m.device)
        self.winner = torch.empty_like(self.frames)

    def insert(
        self,
        sample: MotionModelStart,
        *,
        priority: torch.Tensor | None = None,
        best: torch.Tensor | None = None,
    ) -> None:
        # One write per slot. The greatest valid row ID wins collisions deterministically.
        valid = (
            sample.valid & (sample.frame >= 0) & (sample.frame < self.motion.num_frames)
        )
        valid &= (
            self.motion.remaining(sample.frame.clamp(0, self.motion.num_frames - 1)) > 0
        )
        for value in (
            sample.state,
            sample.history,
            sample.context,
            sample.previous_action,
        ):
            valid &= torch.isfinite(value).flatten(1).all(1)
        idx = valid.nonzero().flatten()
        clips = self.motion.clip_ids(sample.frame[idx])
        slot = clips % len(self.frames)
        if priority is not None and best is not None:
            # One independent random key per candidate implements a uniform
            # reservoir across all windows and chunks, regardless of arrival order.
            keys = priority[idx]
            best.scatter_reduce_(0, slot, keys, "amax")
            take = keys == best[slot]
            slot, idx = slot[take], idx[take]
        self.winner[slot] = -1
        self.winner.scatter_reduce_(0, slot, idx, "amax")
        keep = self.winner[slot] == idx
        slot, idx = slot[keep], idx[keep]
        self.frames[slot] = sample.frame[idx]
        self.rows[slot] = torch.cat(
            (
                sample.state[idx],
                sample.context[idx],
                sample.history[idx].flatten(1),
                sample.previous_action[idx],
            ),
            -1,
        )

    def replace(
        self,
        dest: MotionModelStart,
        offset: int,
        count: int,
        rng: torch.Generator,
        weights: torch.Tensor | None = None,
    ) -> None:
        """Empty banks leave the replay draw intact, including at startup."""
        if count <= 0:
            return
        filled = self.frames >= 0
        mass = filled.float()
        if weights is not None:
            mass *= weights[self.motion.clip_ids(self.frames.clamp_min(0))]
        cdf = mass.cumsum(0)
        ids = torch.searchsorted(
            cdf,
            torch.rand(count, device=self.frames.device, generator=rng) * cdf[-1],
            right=True,
        ).clamp_max(len(cdf) - 1)
        valid = filled[ids]
        dst = torch.arange(offset, offset + count, device=self.frames.device)[valid]
        src = ids[valid]
        state, context, history, action = self.rows[src].split(self.widths, -1)
        dest.frame[dst] = self.frames[src]
        dest.state[dst] = state
        dest.context[dst] = context
        dest.history[dst] = history.reshape(len(dst), *self.shape)
        dest.previous_action[dst] = action


class ActorStarts:
    """Mix long-term clip memory, risk priorities and distinct exam/practice origins."""

    def __init__(self, env: Any, cfg: dict, seed: int) -> None:
        self.cfg = cfg
        self.rng = torch.Generator(device=env.device).manual_seed(seed + 41)
        self.risk = torch.zeros_like(env.motion.starts, dtype=torch.float32)
        self.banks = {}
        for name, enabled in (
            ("memory", cfg["memory_share"] or cfg["priority_share"]),
            ("exam", cfg["exam_share"]),
            ("practice", cfg["exam_share"]),
            ("deployment", cfg["deployment_share"]),
        ):
            if enabled:
                self.banks[name] = _Bank(cfg["capacity"], env)

    def begin_screen(self, horizon: int) -> Callable[[MotionModelStart], None] | None:
        """Prefer starts that can sustain a full rollout and keep short clips eligible."""
        bank = self.banks.get("deployment")
        if bank is None:
            return None
        bank.frames.fill_(-1)
        best = bank.rows.new_full(bank.frames.shape, -1.0)

        def store(sample: MotionModelStart) -> None:
            full = bank.motion.remaining(sample.frame) >= horizon
            priority = torch.rand(
                sample.frame.shape, device=bank.frames.device, generator=self.rng
            )
            bank.insert(sample, priority=priority + full.float(), best=best)

        return store

    @torch.no_grad()
    def mix(self, start: MotionModelStart, updates: int) -> MotionModelStart:
        cfg, banks = self.cfg, self.banks
        n = len(start.frame)
        if "memory" in banks:
            banks["memory"].insert(start)
        deployment = (
            int(n * cfg["deployment_share"])
            if updates >= cfg["deployment_start"]
            else 0
        )
        real = n - deployment
        if deployment:
            banks["deployment"].replace(start, real, deployment, self.rng)
        exam = int(real * cfg["exam_share"]) if updates >= cfg["exam_start"] else 0
        memory = int(real * cfg["memory_share"])
        priority = int(real * cfg["priority_share"])
        if memory + priority:
            banks["memory"].replace(start, 0, memory, self.rng)
            banks["memory"].replace(
                start, memory, priority, self.rng, 1e-3 + self.risk.square()
            )
        offset = memory + priority
        if exam:
            banks["exam"].replace(start, offset, exam, self.rng)
            banks["practice"].replace(
                start, offset + exam, real - offset - exam, self.rng
            )
        return start

    def state_dict(self) -> dict:
        """Persist actual populated rows and the sampling stream."""
        return dict(
            rng=self.rng.get_state(),
            risk=self.risk,
            banks={k: (v.frames, v.rows) for k, v in self.banks.items()},
        )

    def validate_state_dict(self, state: dict) -> None:
        if (
            state["banks"].keys() != self.banks.keys()
            or state["risk"].shape != self.risk.shape
            or not torch.isfinite(state["risk"]).all()
            or (state["risk"] < 0).any()
        ):
            raise ValueError("Invalid actor memory identity or risk")
        torch.Generator(device=self.rng.device).set_state(state["rng"].cpu())
        for name, bank in self.banks.items():
            frames, rows = state["banks"][name]
            if (
                frames.dtype != torch.long
                or rows.dtype != bank.rows.dtype
                or frames.shape != bank.frames.shape
                or rows.shape != bank.rows.shape
                or (frames < -1).any()
                or (frames >= bank.motion.num_frames).any()
                or not torch.isfinite(rows).all()
            ):
                raise ValueError("Invalid actor memory rows")
            frame = frames.to(bank.frames.device)
            idx = (frame >= 0).nonzero().flatten()
            if (bank.motion.remaining(frame[idx]) < 1).any() or not torch.equal(
                bank.motion.clip_ids(frame[idx]) % len(frame), idx
            ):
                raise ValueError("Invalid actor memory frame ownership")

    def load_state_dict(self, state: dict) -> None:
        self.validate_state_dict(state)
        self.rng.set_state(state["rng"].cpu())
        self.risk.copy_(state["risk"])
        for name, bank in self.banks.items():
            frames, rows = state["banks"][name]
            bank.frames.copy_(frames)
            bank.rows.copy_(rows)
