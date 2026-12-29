# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Measure detached transitions with live or frozen actors and preserve terminal rows."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from .._world import measure, publish, sample_transition

if TYPE_CHECKING:
    from embodichain.extensions.models.dynamics.rwm import TransitionReplay
    from embodichain.extensions.models.policy.motion_tracking import (
        MotionTrackingPolicy,
    )
    from ..motion_tracking import MeasuredStep, MotionTrackingEnv
    from .learning.execution import CyclePipeline

__all__: list[str] = []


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
        record: Callable[[dict, MeasuredStep], None] | None = None,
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
        self.record = record
        self.cycles: CyclePipeline | None = None
        self.invalid_transitions = 0
        self.latest_collection: dict[str, torch.Tensor | int] = {}

    @torch.no_grad()
    def collect(self, *, before_publish: Callable[[], None] | None = None) -> int:
        """Append one vector step and return its physical transition count."""
        # Physical data are copied into replay before the next learning phase.
        if self.compile_mode is not None:
            torch.compiler.cudagraph_mark_step_begin()
        cycles = self.cycles
        if cycles and cycles.pending:
            obs, before, step = cycles.pending[0]
        else:
            before = self.env.capture_transition_start()
            obs = self.env.policy_observation()
            step = None
        self.policy.update_actor_normalization(obs)
        if self.tied is not None:
            self.tied.normalize(self.policy.actor)
        if step is None:
            # Keep the same actor even when a durable boundary blocked prefetch.
            deferred = cycles is not None and cycles.deferred > 0
            actor = cycles.actor if deferred else self.policy.actor
            action = actor(obs)
            if self.actions is not None:
                action = self.actions(obs, action)
            step = measure(
                self.env,
                self.replay,
                before,
                action,
                self.exploration,
                self.generator,
                before_publish=before_publish,
            )
            if deferred:
                cycles.deferred -= 1
        else:
            if before_publish is not None:
                before_publish()
            publish(self.replay, before, step)
            cycles.pending.popleft()
        if self.record is not None:
            self.record(before, step)
        self.invalid_transitions += int((~step.extras["usable"]).sum())
        self.latest_collection = {
            "step_reward": step.reward.mean(),
            "terminated_fraction": step.terminated.float().mean(),
            "invalid_transitions": self.invalid_transitions,
        }
        return self.env.num_envs

    @torch.no_grad()
    def prefetch(self, cycles: CyclePipeline, count: int) -> None:
        """Advance only the physical environment. No replay or learner writes."""
        for _ in range(count):
            before = self.env.capture_transition_start()
            obs = self.env.policy_observation()
            step = sample_transition(
                self.env,
                before,
                cycles.actor(obs),
                self.exploration,
                self.generator,
            )
            # Gym and action managers can reuse buffers on the next step.
            # Keep the packed states and copy all borrowed output vectors.
            step = step._replace(
                control=step.control.clone(),
                policy_action=step.policy_action.clone(),
                reward=step.reward.clone(),
                terminated=step.terminated.clone(),
                truncated=step.truncated.clone(),
            )
            cycles.pending.append((obs, before, step))
