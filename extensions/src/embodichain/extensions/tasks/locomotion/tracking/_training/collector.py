# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Measure detached transitions with live or EMA actors and preserve terminal rows."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from .._world import measure

if TYPE_CHECKING:
    from embodichain.extensions.models.dynamics.rwm import TransitionReplay
    from embodichain.extensions.models.policy.motion_tracking import (
        MotionTrackingPolicy,
    )
    from .._curriculum import MotionCurriculum
    from ..motion_tracking import MotionTrackingEnv

__all__: list[str] = []


def role_actions(
    course: MotionCurriculum | None,
    obs: torch.Tensor,
    action: torch.Tensor,
    updates: int,
    select: Callable[[str], torch.nn.Module],
) -> torch.Tensor:
    """Apply the configured actor only to rows assigned a physical role."""
    if course is None:
        return action
    course.set_progress(updates)
    cfg = course.cfg
    if cfg.kind == "review":
        if cfg.actor == "ema" and cfg.risk_share and 0 < cfg.review_start <= updates:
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


class TrackingCollector:
    """Own exploration, normalization and physical transition accounting."""

    def __init__(
        self,
        env: MotionTrackingEnv,
        policy: MotionTrackingPolicy,
        replay: TransitionReplay,
        workflow: dict,
        generator: torch.Generator | None,
        tied: Any | None,
        *,
        actions: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.env = env
        self.policy = policy
        self.replay = replay
        self.exploration = {
            key: workflow[key] for key in ("action_noise", "deterministic_fraction")
        }
        self.compile_mode = workflow["execution"]["compile_mode"]
        self.generator = generator
        self.tied = tied
        self.actions = actions
        self.invalid_transitions = 0
        self.latest_collection: dict[str, torch.Tensor | int] = {}

    @torch.no_grad()
    def collect(self) -> int:
        """Append one vector step and return its physical transition count."""
        # Physical data are copied into replay before the next learning phase.
        if self.compile_mode is not None:
            torch.compiler.cudagraph_mark_step_begin()
        before = self.env.capture_transition_start()
        obs = self.env.policy_observation()
        self.policy.update_actor_normalization(obs)
        if self.tied is not None:
            self.tied.normalize(self.policy.actor)
        action = self.policy.actor(obs)
        if self.actions is not None:
            action = self.actions(obs, action)
        step = measure(
            self.env,
            self.replay,
            before,
            action,
            self.exploration,
            self.generator,
        )
        self.invalid_transitions += int((~step.extras["usable"]).sum())
        self.latest_collection = {
            "step_reward": step.reward.mean(),
            "terminated_fraction": step.terminated.float().mean(),
            "invalid_transitions": self.invalid_transitions,
        }
        return self.env.num_envs
