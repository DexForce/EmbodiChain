# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------


"""Bounded policy improvement from physical states after a PPO update."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .tasks.gradient_study import StudyLift, StudyPin

__all__ = ["PhysicalUpdate"]


class PhysicalUpdate:
    """Propose a mean-policy step, then replay it before accepting.

    Only the training environment is used. All simulator state, including the
    controller integrator and reset stream, is restored before collection resumes.
    """

    def __init__(
        self, env: StudyLift | StudyPin, directory: Path, *, force_grad: bool
    ) -> None:
        self.env = env
        self.env.force_grad = force_grad
        self.path = directory / "updates.jsonl"
        self.updates = self.attempts = self.accepted = 0
        self.extra = self.invalid = self.checked = 0
        self.eligible = self.episodes = 0
        self.horizon = 8

    def metrics(self) -> dict[str, int]:
        """Cumulative counts including rejected and invalid proposals."""
        return dict(
            proposals=self.attempts,
            accepted=self.accepted,
            extra_steps=self.extra,
            invalid=self.invalid,
            checked=self.checked,
            eligible=self.eligible,
            windows=self.episodes,
        )

    def _segment(self, policy, obs):
        env = self.env
        rewards = []
        grip = []
        observations = []
        for k in range(self.horizon):
            observations.append(obs.detach())
            u = policy.actor(policy.actor_obs_normalizer(obs))
            obs, r, _, _, info = env.step(u)
            rewards.append((0.99**k) * r)
            if isinstance(env, StudyLift):
                grip.append(info["left_loaded"] & info["right_loaded"])
            else:
                grip.append(info["near"])
        self.extra += self.horizon * env.num_envs
        return (
            torch.stack(rewards).sum(0),
            torch.stack(grip).any(0),
            torch.cat(observations),
        )

    def update(self, policy: nn.Module, normalizer: Any) -> None:
        """Apply at most one accepted step per four complete PPO batches."""
        self.updates += 1
        env = self.env
        if self.updates % 4 or bool(
            (env._step_count + self.horizon >= env.max_episode_steps).any()
        ):
            return
        state = env.capture_checkpoint_state()
        count = env.interactions
        trace = []
        train = policy.training
        policy.eval()
        try:
            env.validity_trace = trace
            value, active, observations = self._segment(
                policy, env.restore_checkpoint_state(*state)
            )
            env.validity_trace = None
            valid = torch.stack(trace)
            mask = active & valid.all(0) & torch.isfinite(value)
            n = int(mask.sum())
            self.invalid += int((~valid).sum())
            self.checked += valid.numel()
            self.eligible += n
            self.episodes += env.num_envs
            self.attempts += 1
            entry = dict(update=self.updates, eligible=n, accepted=False)
            if n:
                params = list(policy.actor.parameters())
                grads = torch.autograd.grad(value[mask].mean(), params)
                flat = nn.utils.parameters_to_vector(grads)
                norm = flat.norm()
                if bool(torch.isfinite(norm) & (norm > 1e-8)):
                    entry["grad_norm"] = float(norm)
                    with torch.no_grad():
                        obs = policy.actor_obs_normalizer(observations)
                        original = policy.actor(obs)
                        before = [p.detach().clone() for p in params]
                        try:
                            for p, g in zip(params, grads, strict=True):
                                p.add_(0.002 * g / norm)
                            kl = (
                                0.5
                                * ((policy.actor(obs) - original) / policy.action_std)
                                .square()
                                .sum(1)
                                .mean()
                            )
                            env.interactions = count
                            trial, trial_active, _ = self._segment(
                                policy, env.restore_checkpoint_state(*state)
                            )
                            gain = (trial[mask] - value.detach()[mask]).mean()
                            kept = (trial_active & mask).sum()
                            if bool(torch.isfinite(trial).all() & torch.isfinite(kl)):
                                entry.update(
                                    kl=float(kl), gain=float(gain), retained=int(kept)
                                )
                                if (
                                    float(gain) > 0
                                    and float(kl) < 0.001
                                    and int(kept) >= 0.98 * n
                                ):
                                    entry["accepted"] = True
                                    self.accepted += 1
                        finally:
                            if not entry["accepted"]:
                                for p, v in zip(params, before, strict=True):
                                    p.copy_(v)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, allow_nan=False) + "\n")
        finally:
            env.validity_trace = None
            env.restore_checkpoint_state(*state)
            env.interactions = count
            policy.train(train)
