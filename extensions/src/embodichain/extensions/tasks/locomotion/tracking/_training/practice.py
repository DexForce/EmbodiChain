# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Publish training evidence and evaluation snapshots after accepted updates."""

from __future__ import annotations

import time
from typing import Any

import torch

from .._components import ScreenCfg
from .._screen import MotionScreen
from .._storage.checkpoint import ActorSelector, ActorSnapshots

__all__: list[str] = []


def actor_for(
    live: torch.nn.Module, ema: torch.optim.swa_utils.AveragedModel | None, source: str
) -> torch.nn.Module:
    """Use an explicit policy for exams, model predictions or snapshot capture."""
    if source == "live":
        return live
    if source == "ema" and ema is not None:
        return ema.module
    raise ValueError(f"Unavailable actor source {source!r}")


class Practice:
    """Coordinate independent components only at the specified update boundaries."""

    def __init__(self, flow: dict, env: Any) -> None:
        self.env = env
        method = flow["method"]
        self.screen_cfg = ScreenCfg(**method["screen"])
        self.screen = None
        self.snapshots = ActorSnapshots(method["snapshots"], env.device)
        self.last_screen = 0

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
