# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Train-only scheduling of evidence, policy starts and deployment snapshots."""

from __future__ import annotations

import math
import time
from typing import Any

import torch

from .._components import ScreenCfg
from .._screen import MotionScreen
from .learning.starts import ActorStarts

__all__: list[str] = []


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


class Practice:
    """Apply an optional lesson only between completed optimizer updates."""

    def __init__(self, session: Any) -> None:
        flow = session.workflow
        method = flow["method"]
        self.screen_cfg = ScreenCfg(**method["screen"])
        self.screen = None
        self.snapshots: list[dict[str, torch.Tensor]] = []
        self.window = method["snapshots"]
        self.peak = 0
        self.t0 = self.t1 = None
        self.last_screen = 0
        self.adaptive = method["lr_schedule"]["adaptive"]
        self.wall_fallback = math.inf
        self.deadline = math.inf
        self.fallback = max(
            1, math.ceil(flow["collections"] * flow["updates_per_collect"] * 0.8)
        )
        self.starts = None
        if any(v for k, v in method["starts"].items() if k.endswith("_share")):
            self.starts = ActorStarts(session.env, method["starts"], flow["seed"])
        self.cost = method["actor_cost"]
        self.device = session.env.device

    def before(self, session: Any) -> None:
        updates = session.schedule.policy_updates
        if self.cost["failure_weight"]:
            session.imagined.actor_cost.failure_weight = (
                self.cost["failure_weight"]
                if updates >= self.cost["failure_start"]
                else 0.0
            )
        if self.adaptive:
            session.learning.boost = self.rate(updates)

    def rate(self, updates: int) -> float:
        """State-triggered boost, cosine taper, then inverse-time tail."""
        if not self.t1:
            return 3.0
        u = min(1.0, max(0.0, (updates - self.t1) / (0.2 * self.t1)))
        return (2.0 + math.cos(math.pi * u)) * min(1.0, 1.2 * self.t1 / max(updates, 1))

    @torch.no_grad()
    def after(self, session: Any, stats: dict) -> None:
        updates = session.schedule.policy_updates
        course = session.env.curriculum
        if (
            self.window["count"]
            and updates % self.window["interval"] == 0
            and not stats.get("apg/skipped_update", 0)
        ):
            self.snapshots.append(
                {
                    k: v.detach().clone()
                    for k, v in session.policy.actor.state_dict().items()
                }
            )
            del self.snapshots[: -self.window["count"]]
        cfg = self.screen_cfg
        fallback = updates >= self.fallback or time.perf_counter() >= self.wall_fallback
        if self.adaptive and not self.t1 and (updates % 50 == 0 or fallback):
            active = int(course.active_clips())
            self.peak = max(self.peak, active)
            if updates >= cfg.first and active < 0.95 * self.peak and not self.t0:
                self.t0 = updates
            if (self.t0 and active < 0.82 * self.peak) or fallback:
                self.t1 = updates
                self.t0 = self.t0 or updates
        if (
            not cfg.every
            or (updates < cfg.first and not (self.adaptive and self.t1))
            or time.perf_counter() >= self.deadline
            or (self.adaptive and not self.t0)
            or (self.last_screen and updates - self.last_screen < cfg.every)
        ):
            return
        start = time.perf_counter()
        ema = session.learning.ema
        if self.screen is None:
            actor = ema.module if ema is not None else session.policy.actor
            self.screen = MotionScreen(session.env, session.model, actor, cfg)
        bank = self.starts.banks.get("deployment") if self.starts else None
        if bank is not None:
            bank.frames.fill_(-1)
        outcome = self.screen.run(bank.insert if bank else None)
        if course is not None:
            course.observe_screen(outcome.risk, outcome.peak_frame)
        if self.starts:
            self.starts.risk.copy_(outcome.risk)
        failures = int((outcome.risk > 1).sum())
        elapsed = time.perf_counter() - start
        session.phase_times["screen"] += elapsed
        self.last_screen = updates
        session.record(
            "screen",
            dict(
                predicted_failures=failures,
                seconds=elapsed,
                policy_updates=updates,
                t0=self.t0,
                t1=self.t1,
            ),
        )

    def state_dict(self) -> dict:
        return dict(
            peak=self.peak,
            t0=self.t0,
            t1=self.t1,
            last_screen=self.last_screen,
            snapshots=self.snapshots,
        )

    def validate_state_dict(self, state: dict) -> None:
        if not (
            type(state["last_screen"]) is int
            and state["last_screen"] >= 0
            and type(state["peak"]) is int
            and state["peak"] >= 0
            and all(
                t is None or (type(t) is int and t > 0)
                for t in (state["t0"], state["t1"])
            )
            and (not state["t1"] or (state["t0"] and state["t1"] >= state["t0"]))
            and len(state["snapshots"]) <= self.window["count"]
        ):
            raise ValueError("Invalid practice clock or actor snapshot count")

    def load_state_dict(self, state: dict) -> None:
        self.validate_state_dict(state)
        self.t0, self.t1 = state["t0"], state["t1"]
        self.last_screen, self.peak = state["last_screen"], state["peak"]
        self.snapshots = [
            {k: v.to(self.device) for k, v in s.items()} for s in state["snapshots"]
        ]
