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

"""Tracking update rules, independent of physical collection and run lifecycle."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from copy import deepcopy
import time
from typing import Any
import torch

from embodichain.extensions.models.dynamics.rwm import RWMFitter, frozen_world_model
from embodichain.learning.dynamics import OnlineModelBasedSchedule
from embodichain.learning.rl.algo import build_algo
from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainer
from embodichain.learning.rl.utils.optimizer import build_optimizer
from embodichain.learning.optim import update_ema
from .method import TrackingMethod
from .execution import stage_path, compile_path

__all__: list[str] = []


def _optimizer_config(block: dict, device: torch.device) -> dict:
    """Convert YAML sequences without changing the saved portable recipe."""
    cfg = deepcopy(block)
    kwargs = cfg["kwargs"]
    kwargs["betas"] = tuple(kwargs["betas"])
    if device.type != "cuda":
        kwargs.pop("fused", None)
    return cfg


def build_algorithm(block: dict, policy: Any, device: torch.device) -> Any:
    """Build the registered APG actor-critic from either tracking recipe."""
    cfg = deepcopy(block["cfg"])
    for name in ("optimizer", "critic_optimizer"):
        cfg[name] = _optimizer_config(cfg[name], device)
    return build_algo(block["name"], cfg, policy, device)


def build_fitter(
    model: torch.nn.Module,
    flow: dict,
    weights: tuple[float, ...] | None,
    device: torch.device,
) -> RWMFitter:
    """Select the fitting backend and initial optimizer from the task recipe."""
    cfg = flow["method"]["world_model"]
    optimizer = build_optimizer(
        model.parameters(), _optimizer_config(cfg["optimizer"], device)
    )
    return RWMFitter.create(
        model,
        optimizer,
        error_weights=weights,
        compile_mode=flow["execution"]["compile_mode"],
        cuda_graph=flow["execution"]["fit_cuda_graph"],
    )


def policy_step(
    trainer: DifferentiableTrainer,
    freeze: AbstractContextManager,
    average: Callable[[], None],
) -> dict[str, float]:
    """Keep gradients through states and average only committed actor steps."""
    with freeze:
        metrics = trainer.update_once()
    if not metrics.get("skipped_update", 0):
        average()
    return metrics


class TrackingUpdates:
    """Bind task-selected windows, normalization cadence and actor updates."""

    def __init__(
        self,
        trainer: DifferentiableTrainer,
        fitter: RWMFitter,
        learning: TrackingMethod,
        schedule: OnlineModelBasedSchedule,
        norm_update_every: int,
        phase_times: dict[str, float],
        first_call_seconds: dict[str, float],
    ) -> None:
        self.trainer = trainer
        self.fitter = fitter
        self.learning = learning
        self.schedule = schedule
        self.norm_update_every = norm_update_every
        self.phase_times = phase_times
        self.first_call_seconds = first_call_seconds
        self.compile_mode = learning.execution["compile_mode"]
        self._actor_stepped = False
        self._rates = [
            (opt, [group["lr"] for group in opt.param_groups])
            for opt in (
                fitter.learner.optimizer,
                trainer.algorithm.optimizer,
                trainer.algorithm.critic_optimizer,
            )
        ]

    def update_rates(self) -> None:
        self.learning.update_rates(
            self.schedule, self._rates, self.trainer.algorithm.optimizer
        )

    def average(self) -> None:
        self._actor_stepped = True
        update_ema(self.learning.ema, self.trainer.policy.actor, skipped=False)

    def update_model(self) -> dict[str, float]:
        """Fit only intact replay windows. Never cross a clip or a reset."""
        start = time.perf_counter()
        if self.compile_mode is not None:
            torch.compiler.cudagraph_mark_step_begin()
        windows = self.learning.windows()
        warmup = self.schedule.cfg.warmup_updates
        if self.schedule.warmup_updates < warmup:
            refresh = self.fitter.learner.num_updates % self.norm_update_every == 0
        else:
            refresh = (
                self.schedule.policy_updates % self.norm_update_every == 0
                and (self.schedule.model_updates - warmup)
                % self.schedule.cfg.model_updates_per_cycle
                == 0
            )
        metrics = self.fitter.update(windows, update_normalization=refresh)
        elapsed = time.perf_counter() - start
        self.first_call_seconds.setdefault("wm", elapsed)
        self.phase_times["wm"] += elapsed
        return metrics

    def update_policy(self) -> dict[str, float]:
        """Keep model parameters fixed through the complete policy backward pass."""
        start = time.perf_counter()
        if self.compile_mode is not None:
            torch.compiler.cudagraph_mark_step_begin()
        metrics = policy_step(
            self.trainer, frozen_world_model(self.fitter.learner.model), self.average
        )
        elapsed = time.perf_counter() - start
        self.first_call_seconds.setdefault("apg", elapsed)
        self.phase_times["apg"] += elapsed
        self.phase_times["critic"] += metrics["critic_seconds"]
        self.phase_times["policy_rollout_actor"] += elapsed - metrics["critic_seconds"]
        return metrics

    def execution_report(
        self, device: torch.device, collection_compile_mode: str | None
    ) -> dict:
        """Report observed capture status, including short runs that only warmed up."""
        execution = self.learning.execution

        fitted = "wm" in self.first_call_seconds

        def optimizer_path(optimizer: torch.optim.Optimizer, ran: bool) -> str:
            if not ran:
                return "not_run"
            return stage_path(
                execution["optimizer_cuda_graph"],
                device,
                getattr(optimizer, "graph_status", "eager (no Muon group)"),
            )

        return dict(
            compile_mode=self.compile_mode,
            collection_compile_mode=collection_compile_mode,
            fit=(
                stage_path(
                    execution["fit_cuda_graph"],
                    device,
                    getattr(self.fitter.learner, "graph_status", "eager"),
                    fallback=compile_path(self.compile_mode),
                )
                if fitted
                else "not_run"
            ),
            replay=(
                stage_path(
                    execution["replay_cuda_graph"], device, self.learning.replay_status
                )
                if fitted
                else "not_run"
            ),
            actor_optimizer=optimizer_path(
                self.trainer.algorithm.optimizer, self._actor_stepped
            ),
            world_model_optimizer=optimizer_path(self.fitter.learner.optimizer, fitted),
        )
