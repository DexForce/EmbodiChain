# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Train-only scheduling of evidence, policy starts and deployment snapshots."""

from __future__ import annotations

from collections.abc import Callable
import math
import time
from typing import Any

import torch

from .._components import ScreenCfg
from .._screen import MotionScreen
from ..motion_model import MotionModelStart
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


ActorSelector = Callable[[str], torch.nn.Module]


def actor_for(
    live: torch.nn.Module, ema: torch.optim.swa_utils.AveragedModel | None, source: str
) -> torch.nn.Module:
    """Use an explicit policy for exams, model predictions or snapshot capture."""
    if source == "live":
        return live
    if source == "ema" and ema is not None:
        return ema.module
    raise ValueError(f"Unavailable actor source {source!r}")


class ActorSnapshots:
    """Keep a bounded trailing window of successful actor updates."""

    def __init__(self, cfg: dict, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self._window: list[dict[str, torch.Tensor]] = []

    def update(self, updates: int, select: ActorSelector, *, skipped: bool) -> None:
        count = self.cfg["count"]
        if not count or skipped or updates % self.cfg["interval"]:
            return
        actor = select(self.cfg["source"])
        self._window.append({k: v.clone() for k, v in actor.state_dict().items()})
        del self._window[:-count]

    def state_dict(self) -> list[dict[str, torch.Tensor]]:
        return self._window

    def validate_state_dict(self, state: list[dict[str, torch.Tensor]]) -> None:
        if not isinstance(state, list) or len(state) > self.cfg["count"]:
            raise ValueError("Invalid actor snapshot window")

    def load_state_dict(self, state: list[dict[str, torch.Tensor]]) -> None:
        self.validate_state_dict(state)
        self._window = [{k: v.to(self.device) for k, v in s.items()} for s in state]


class ProgressClock:
    """Track measured difficulty independently of the consumers of its milestones."""

    def __init__(self, flow: dict) -> None:
        self.peak = 0
        self.t0 = self.t1 = None
        self.fallback = max(
            1,
            math.ceil(
                (
                    flow["collections"] * flow["updates_per_collect"]
                    - flow.get("wm_only_cycles", 0)
                )
                * 0.8
            ),
        )

    def fallback_due(self, updates: int, wall_limit: float) -> bool:
        return updates >= self.fallback or time.perf_counter() >= wall_limit

    def observe(self, course: Any, updates: int, first: int, fallback: bool) -> None:
        active = int(course.active_clips())
        self.peak = max(self.peak, active)
        if updates >= first and active < 0.95 * self.peak and not self.t0:
            self.t0 = updates
        if (self.t0 and active < 0.82 * self.peak) or fallback:
            self.t1 = updates
            self.t0 = self.t0 or updates

    def rate(self, updates: int) -> float:
        """State-triggered boost, cosine taper, then inverse-time tail."""
        if not self.t1:
            return 3.0
        u = min(1.0, max(0.0, (updates - self.t1) / (0.2 * self.t1)))
        return (2.0 + math.cos(math.pi * u)) * min(1.0, 1.2 * self.t1 / max(updates, 1))

    def state_dict(self) -> dict:
        return dict(peak=self.peak, t0=self.t0, t1=self.t1, fallback=self.fallback)

    def validate_state_dict(self, state: dict) -> None:
        if not (
            type(state["fallback"]) is int
            and state["fallback"] > 0
            and type(state["peak"]) is int
            and state["peak"] >= 0
            and all(
                t is None or (type(t) is int and t > 0)
                for t in (state["t0"], state["t1"])
            )
            and (not state["t1"] or (state["t0"] and state["t1"] >= state["t0"]))
        ):
            raise ValueError("Invalid practice clock")

    def load_state_dict(self, state: dict) -> None:
        self.validate_state_dict(state)
        self.peak, self.t0, self.t1 = state["peak"], state["t0"], state["t1"]
        self.fallback = state["fallback"]


class PhysicalCollection:
    """Select exam actions and preserve pre-reset origins for measured starts."""

    def __init__(self, env: Any, starts: ActorStarts | None) -> None:
        self.env = env
        self.starts = starts if starts is not None and "exam" in starts.banks else None
        self.origins = None

    def actions(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        updates: int,
        select: ActorSelector,
    ) -> torch.Tensor:
        course = self.env.curriculum
        if course is None:
            return action
        course.set_progress(updates)
        cfg = course.cfg
        if cfg.kind == "review":
            if (
                cfg.actor == "ema"
                and cfg.risk_share
                and 0 < cfg.review_start <= updates
            ):
                # Recheck only the training rows assigned to risky clips.
                rows = course.clean_mask.nonzero().flatten()
                if len(rows):
                    return action.index_copy(0, rows, select(cfg.actor)(obs[rows]))
            return action
        if updates < cfg.exam_start:
            return action
        if self.starts is not None and updates >= self.starts.cfg["exam_start"]:
            self.origins = course.exam_mask.clone(), self.env.clean_history.clone()
        if cfg.actor == "live" or not updates:
            return action
        return torch.where(course.exam_mask[:, None], select(cfg.actor)(obs), action)

    def record(self, before: dict, step: Any, updates: int) -> None:
        if self.origins is None:
            return
        exam, history = self.origins
        self.origins = None
        start = MotionModelStart(
            step.state,
            before["context"],
            before["frame"],
            history,
            before["previous_action"],
            step.extras["usable"],
        )
        self.starts.record(start, exam, updates)


class Practice:
    """Coordinate independent components only at the specified update boundaries."""

    def __init__(self, flow: dict, env: Any, sources: tuple[str, ...] = ()) -> None:
        self.env = env
        method = flow["method"]
        self.screen_cfg = ScreenCfg(**method["screen"])
        self.screen = None
        self.snapshots = ActorSnapshots(method["snapshots"], env.device)
        self.clock = ProgressClock(flow)
        self.last_screen = 0
        self.adaptive = method["lr_schedule"]["adaptive"]
        self.wall_fallback = math.inf
        self.deadline = math.inf
        self.screen_estimate = 30.0
        self.starts = None
        if any(v for k, v in method["starts"].items() if k.endswith("_share")):
            source_ids = None
            if sources and method["starts"]["balance_sources"]:
                groups = {source: i for i, source in enumerate(sorted(set(sources)))}
                source_ids = torch.tensor(
                    [groups[s] for s in sources], device=env.device
                )
            self.starts = ActorStarts(
                env,
                method["starts"],
                flow["seed"],
                horizon=flow["horizon"],
                source_ids=source_ids,
                paired_ablation=flow["paired_ablation"],
            )
        self.collection = PhysicalCollection(env, self.starts)
        self.cost = method["actor_cost"]

    def failure_weight(self, updates: int) -> float:
        """Enable the failure penalty at its own configured milestone."""
        return (
            self.cost["failure_weight"]
            if updates >= self.cost["failure_start"]
            else 0.0
        )

    def learning_rate_multiplier(self, updates: int) -> float:
        """Apply the physical clock only to recipes that opt into it."""
        return self.clock.rate(updates) if self.adaptive else 1.0

    def _screen_due(self, updates: int) -> bool:
        cfg = self.screen_cfg
        if not cfg.every or (
            self.last_screen and updates - self.last_screen < cfg.every
        ):
            return False
        return (
            bool(self.clock.t0) if cfg.trigger == "physical" else updates >= cfg.first
        )

    def needs_current_evidence(self, updates: int) -> bool:
        """Keep simulator counters and curriculum changes at the publication boundary."""
        cfg = self.screen_cfg
        clock_active = self.adaptive or (cfg.every and cfg.trigger == "physical")
        return self._screen_due(updates) or bool(
            clock_active
            and not self.clock.t1
            and (
                updates % 50 == 0
                or self.clock.fallback_due(updates, self.wall_fallback)
            )
        )

    @torch.no_grad()
    def after(
        self,
        updates: int,
        *,
        skipped: bool,
        pending: int,
        select: ActorSelector,
        model: torch.nn.Module,
    ) -> dict | None:
        """Record published evidence and return diagnostics only after a screen."""
        course = self.env.curriculum
        self.snapshots.update(updates, select, skipped=skipped)
        cfg = self.screen_cfg
        triggered = cfg.every and cfg.trigger == "physical"
        # A deadline crossed during concurrent learning is handled at the
        # next publication boundary, never against speculative evidence.
        if pending:
            return
        if (self.adaptive or triggered) and not self.clock.t1:
            fallback = self.clock.fallback_due(updates, self.wall_fallback)
            if updates % 50 == 0 or fallback:
                self.clock.observe(
                    course, updates, cfg.first if triggered else 0, fallback
                )
        if (
            not self._screen_due(updates)
            or time.perf_counter() + self.screen_estimate + 12.0 >= self.deadline
        ):
            return
        start = time.perf_counter()
        if self.screen is None:
            actor = select(cfg.actor)
            self.screen = MotionScreen(self.env, model, actor, cfg, measure_body=False)
        store = self.starts.begin_screen() if self.starts else None
        outcome = self.screen.run(store)
        if course is not None:
            course.set_progress(updates)
            course.observe_screen(outcome.risk, outcome.practice_frame)
        if self.starts:
            self.starts.risk.copy_(outcome.risk)
        failures = int((outcome.risk > 1).sum())
        elapsed = time.perf_counter() - start
        self.screen_estimate = elapsed
        self.last_screen = updates
        return dict(
            predicted_failures=failures,
            seconds=elapsed,
            policy_updates=updates,
            t0=self.clock.t0,
            t1=self.clock.t1,
        )

    def state_dict(self) -> dict:
        return dict(
            **self.clock.state_dict(),
            last_screen=self.last_screen,
            snapshots=self.snapshots.state_dict(),
        )

    def validate_state_dict(self, state: dict) -> None:
        if type(state["last_screen"]) is not int or state["last_screen"] < 0:
            raise ValueError("Invalid screening progress")
        self.clock.validate_state_dict(state)
        self.snapshots.validate_state_dict(state["snapshots"])

    def load_state_dict(self, state: dict) -> None:
        self.validate_state_dict(state)
        self.clock.load_state_dict(state)
        self.last_screen = state["last_screen"]
        self.snapshots.load_state_dict(state["snapshots"])
