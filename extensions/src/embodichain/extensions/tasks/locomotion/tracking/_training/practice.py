# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Train-only scheduling of evidence, policy starts and deployment snapshots."""

from __future__ import annotations

from collections.abc import Callable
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


class PhysicalCollection:
    """Select actions for the current physical roles."""

    def __init__(self, env: Any) -> None:
        self.env = env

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
                clean = course.clean_mask
                if clean is None:
                    return action
                rows = clean.nonzero().flatten()
                if len(rows):
                    return action.index_copy(0, rows, select(cfg.actor)(obs[rows]))
            return action
        if updates < cfg.exam_start:
            return action
        if cfg.actor == "live" or not updates:
            return action
        return torch.where(course.exam_mask[:, None], select(cfg.actor)(obs), action)


class Practice:
    """Coordinate independent components only at the specified update boundaries."""

    def __init__(self, flow: dict, env: Any) -> None:
        self.env = env
        method = flow["method"]
        self.screen_cfg = ScreenCfg(**method["screen"])
        self.screen = None
        self.snapshots = ActorSnapshots(method["snapshots"], env.device)
        self.last_screen = 0
        starts = method["starts"]
        self.starts = (
            ActorStarts(env, starts, flow["seed"], horizon=flow["horizon"])
            if starts["exam_share"] or starts["deployment_share"]
            else None
        )
        self.collection = PhysicalCollection(env)
        self.cost = method["actor_cost"]

    def failure_weight(self, updates: int) -> float:
        """Enable the failure penalty at its own configured milestone."""
        return (
            self.cost["failure_weight"]
            if updates >= self.cost["failure_start"]
            else 0.0
        )

    @torch.no_grad()
    def after(
        self,
        updates: int,
        *,
        skipped: bool,
        select: ActorSelector,
        model: torch.nn.Module,
    ) -> dict | None:
        """Record published evidence and return diagnostics only after a screen."""
        course = self.env.curriculum
        self.snapshots.update(updates, select, skipped=skipped)
        cfg = self.screen_cfg
        if (
            not cfg.every
            or updates < cfg.first
            or (self.last_screen and updates - self.last_screen < cfg.every)
        ):
            return None
        start = time.perf_counter()
        if self.screen is None:
            actor = select(cfg.actor)
            self.screen = MotionScreen(self.env, model, actor, cfg, measure_body=False)
        selected = (
            course.screen_selection(updates, cfg.near_threshold, cfg.rotation)
            if course is not None and cfg.near_threshold
            else None
        )
        outcome = self.screen.run(selected)
        risk = outcome.risk
        if course is not None:
            course.set_progress(updates)
            risk = course.observe_screen(risk, outcome.practice_frame, selected)
        failures = int((risk >= 1 if cfg.prefix_steps else risk > 1).sum())
        elapsed = time.perf_counter() - start
        self.last_screen = updates
        return dict(
            predicted_failures=failures,
            screened_clips=outcome.risk.numel(),
            seconds=elapsed,
            policy_updates=updates,
        )

    def state_dict(self) -> dict:
        return dict(
            last_screen=self.last_screen,
            snapshots=self.snapshots.state_dict(),
        )

    def validate_state_dict(self, state: dict) -> None:
        if type(state["last_screen"]) is not int or state["last_screen"] < 0:
            raise ValueError("Invalid screening progress")
        self.snapshots.validate_state_dict(state["snapshots"])

    def load_state_dict(self, state: dict) -> None:
        self.validate_state_dict(state)
        self.last_screen = state["last_screen"]
        self.snapshots.load_state_dict(state["snapshots"])
