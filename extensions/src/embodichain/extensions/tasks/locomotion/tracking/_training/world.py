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

"""Shared measured collection, world-model fitting and differentiable policy updates."""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
import math
import time
from typing import Any

import torch

from embodichain.extensions.models.dynamics.rwm import (
    RobotWorldModelObjective,
    TransitionReplay,
    replay_supervised_batch,
)
from embodichain.extensions.models.dynamics.rwm.model import frozen_world_model
from embodichain.learning.dynamics import (
    OnlineModelBasedSchedule,
    OnlineModelBasedScheduleCfg,
)
from embodichain.learning.rl.algo import build_algo
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.sl import SupervisedLearner

__all__: list[str] = []


def build_algorithm(block: dict, policy: Any, device: torch.device) -> Any:
    """Build the registered APG actor-critic from either tracking recipe."""
    cfg = deepcopy(block["cfg"])
    for name in ("optimizer", "critic_optimizer"):
        kwargs = cfg[name].get("kwargs", {})
        if "betas" in kwargs:
            kwargs["betas"] = tuple(kwargs["betas"])
        if device.type != "cuda":
            kwargs.pop("fused", None)
    return build_algo(block["name"], cfg, policy, device)


class OnlineWorld(ABC):
    """Shared online RWM cycle. Each robot supplies measured transitions and imagination."""

    def setup_world(
        self,
        flow: dict,
        *,
        seed: int,
        context_dim: int,
        extras: dict,
        error_weights: tuple[float, ...] | None = None,
    ) -> None:
        """Bind the supervised learner, replay and fractional collection schedule."""
        self.world_config = flow
        self.compile_mode = flow.get("compile_mode")
        self.phase_times = dict.fromkeys(
            (
                "collect",
                "wm",
                "apg",
                "policy_rollout_actor",
                "critic",
                "checkpoint",
                "evaluation",
            ),
            0.0,
        )
        self.first_call_seconds: dict[str, float] = {}
        device = self.env.device
        self.learner = SupervisedLearner(
            self.model,
            RobotWorldModelObjective(
                None,
                temporal_reduction="sum",
                error_weights=error_weights,
                compile_mode=self.compile_mode,
            ),
            torch.optim.Adam(
                self.model.parameters(),
                lr=flow["wm_learning_rate"],
                fused=device.type == "cuda",
            ),
            max_grad_norm=1.0,
        )
        self.replay = TransitionReplay(
            flow["buffer_steps"],
            self.env.num_envs,
            self.model.state_dim,
            self.model.cfg.action_dim,
            context_dim=context_dim,
            device=device,
            seed=seed + 1,
            extra_fields=extras,
        )
        self.schedule = OnlineModelBasedSchedule(
            OnlineModelBasedScheduleCfg(
                warmup_updates=flow.get("warmup_updates", 0),
                updates_per_collect=flow["updates_per_collect"],
                model_updates_per_cycle=flow["wm_batches"],
            )
        )

    def bind_imagination(
        self, cfg: DifferentiableTrainerCfg, imagined: Any, policy: Any, algorithm: Any
    ) -> None:
        self.imagined, self.policy, self.algorithm = imagined, policy, algorithm
        self.trainer = DifferentiableTrainer(cfg, imagined, policy, algorithm)
        self._rates = [
            (opt, [group["lr"] for group in opt.param_groups])
            for opt in (
                self.learner.optimizer,
                algorithm.optimizer,
                algorithm.critic_optimizer,
            )
        ]

    @abstractmethod
    def collect(self) -> int:
        """Append one batch of measured transitions and return the batch size."""
        ...

    def initialize_world(self) -> None:
        """Refill once on G1 resume and skip prefill when H1 restores its replay."""
        while self.replay.size < self.world_config["prefill_steps"]:
            self.schedule.collect(self.collect, prefill=True)

    def update_model(self) -> dict[str, float]:
        """Fit only intact replay windows. Never cross a clip or a reset."""
        start = time.perf_counter()
        cfg = self.world_config
        if self.compile_mode is not None:
            torch.compiler.cudagraph_mark_step_begin()
        batch = cfg["wm_batch"]
        for _ in range(4):
            windows = self.replay.sample_windows(4 * batch, cfg["wm_horizon"])
            valid = windows["valid"].all(1)
            if "usable" in windows:
                valid &= windows["usable"].all(1)
            else:
                valid &= (windows["frame"].diff(dim=1) == 1).all(1)
            indices = torch.where(valid)[0][:batch]
            if len(indices) == batch:
                break
        else:
            raise RuntimeError("Insufficient intact model replay windows")
        windows = {k: v[indices] for k, v in windows.items()}
        warmup = self.schedule.cfg.warmup_updates
        if self.schedule.warmup_updates < warmup:
            refresh = self.learner.num_updates % cfg["norm_update_every"] == 0
        else:
            refresh = (
                self.schedule.policy_updates % cfg["norm_update_every"] == 0
                and (self.schedule.model_updates - warmup) % cfg["wm_batches"] == 0
            )
        if refresh:
            fields = ["state", "action", "next_state"]
            if self.model.cfg.context_dim:
                fields.append("context")
            self.model.update_normalization(*(windows[k].flatten(0, 1) for k in fields))
        metrics = self.learner.update(
            replay_supervised_batch(windows, complete_windows=True)
        )
        elapsed = time.perf_counter() - start
        self.first_call_seconds.setdefault("wm", elapsed)
        self.phase_times["wm"] += elapsed
        return metrics

    def update_policy(self) -> dict[str, float]:
        """Keep model parameters fixed through the complete policy backward pass."""
        start = time.perf_counter()
        if self.compile_mode is not None:
            torch.compiler.cudagraph_mark_step_begin()
        with frozen_world_model(self.model):
            metrics = self.trainer.update_once()
        elapsed = time.perf_counter() - start
        self.first_call_seconds.setdefault("apg", elapsed)
        self.phase_times["apg"] += elapsed
        self.phase_times["critic"] += metrics["critic_seconds"]
        self.phase_times["policy_rollout_actor"] += elapsed - metrics["critic_seconds"]
        return metrics

    def advance(self, *, policy_boundary: bool) -> dict:
        """Run one collection step or advance to the next policy update."""
        cfg = self.world_config
        frac = cfg["lr_final_fraction"]
        ratio = min(1.0, self.schedule.iterations / cfg["lr_decay_steps"])
        scale = frac + (1 - frac) * 0.5 * (1 + math.cos(math.pi * ratio))
        for optimizer, rates in self._rates:
            for group, lr in zip(optimizer.param_groups, rates, strict=True):
                group["lr"] = lr * scale
        previous = self.schedule.policy_updates
        while True:
            result = self.schedule.step(
                self.collect, self.update_model, self.update_policy
            )
            if not policy_boundary or previous != self.schedule.policy_updates:
                return result
