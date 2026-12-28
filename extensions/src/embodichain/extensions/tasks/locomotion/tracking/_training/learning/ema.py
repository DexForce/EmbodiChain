# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Update the projected actor's running average and capture policy snapshots."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

__all__: list[str] = []


def _averager(decay: float) -> Callable:
    blend = torch.optim.swa_utils.get_ema_multi_avg_fn(decay)

    def average(
        target: list[torch.Tensor], source: list[torch.Tensor], step: torch.Tensor
    ) -> None:
        # AveragedModel groups buffers by dtype. Reflection permutations are
        # discrete indices. Floating-point interpolation can change even identical IDs.
        if decay and target[0].is_floating_point():
            blend(target, source, step)
        else:
            torch._foreach_copy_(target, source)

    return average


def build_ema(
    actor: torch.nn.Module, cfg: dict
) -> torch.optim.swa_utils.AveragedModel | None:
    """Copy the actor only after the initial weight projection."""
    if not cfg["enabled"]:
        return None
    return torch.optim.swa_utils.AveragedModel(
        actor,
        use_buffers=cfg["use_buffers"],
        multi_avg_fn=_averager(cfg["decay"]),
    )


def update_ema(
    ema: torch.optim.swa_utils.AveragedModel | None,
    actor: torch.nn.Module,
    *,
    skipped: bool,
    cfg: dict,
    elapsed: float = 0.0,
    previous: float = 0.0,
) -> None:
    """Copy live until the delay expires, then blend only successful updates."""
    if ema is None or skipped:
        return
    start = cfg.get("start_seconds", 0.0)
    half_life = cfg.get("half_life_seconds", 0.0)
    if start or half_life:
        decay = cfg["decay"]
        if elapsed < start:
            decay = 0.0
        elif half_life:
            # A step crossing the boundary contributes only its post-delay time.
            decay = 0.5 ** ((elapsed - max(previous, start)) / half_life)
        ema.multi_avg_fn = _averager(decay)
    ema.update_parameters(actor)


def actor_for(session: Any, source: str) -> torch.nn.Module:
    """Use an explicit policy for exams, model predictions or snapshot capture."""
    if source == "live":
        return session.policy.actor
    if source == "ema" and session.learning.ema is not None:
        return session.learning.ema.module
    raise ValueError(f"Unavailable actor source {source!r}")


class ActorSnapshots:
    """Keep a bounded trailing window of successful actor updates."""

    def __init__(self, cfg: dict, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self._window: list[dict[str, torch.Tensor]] = []

    def update(self, session: Any, *, skipped: bool) -> None:
        count = self.cfg["count"]
        if (
            not count
            or skipped
            or session.schedule.policy_updates % self.cfg["interval"]
        ):
            return
        actor = actor_for(session, self.cfg["source"])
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
