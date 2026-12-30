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
        huber_delta=cfg.get("huber_delta", 0.0),
        loss_decay=cfg.get("loss_decay", 1.0),
        compile_mode=flow["execution"]["compile_mode"],
        cuda_graph=flow["execution"]["fit_cuda_graph"],
        compile_fit=flow["execution"]["compile_fit"],
    )


def update_decay(cfg: dict, completed: int) -> float:
    """Weight the previous actor average by successful updates before this one."""
    value = cfg["decay"]
    if cfg["ramp_updates"]:
        progress = min(1.0, completed / cfg["ramp_updates"])
        value += (cfg["final_decay"] - value) * progress
    if cfg["warmup"]:
        value = min(value, (1 + completed) / (cfg["warmup"] + completed))
    return value


class TrainingClock:
    """Accumulate invocation wall seconds without charging stopped time on resume."""

    def __init__(self, started: float) -> None:
        self.started = started
        self.carried = 0.0
        self.last_ema = 0.0

    def elapsed(self, now: float) -> float:
        return self.carried + (now - self.started)

    def decay(self, cfg: dict, now: float) -> float:
        """Record a successful actor step and weight only time beyond the delay."""
        elapsed = self.elapsed(now)
        previous, self.last_ema = self.last_ema, elapsed
        start = cfg["start_seconds"]
        if elapsed < start:
            return 0.0
        if cfg["half_life_seconds"]:
            return 0.5 ** ((elapsed - max(previous, start)) / cfg["half_life_seconds"])
        return cfg["decay"]

    def state_dict(self) -> dict:
        return dict(elapsed=self.elapsed(time.perf_counter()), last_ema=self.last_ema)

    def validate_state_dict(self, state: dict) -> None:
        if (
            state.keys() != {"elapsed", "last_ema"}
            or any(type(v) not in (int, float) for v in state.values())
            or not 0 <= state["last_ema"] <= state["elapsed"] < float("inf")
        ):
            raise ValueError("Invalid training wall clock")

    def load_state_dict(self, state: dict) -> None:
        self.validate_state_dict(state)
        self.carried, self.last_ema = state["elapsed"], state["last_ema"]


def policy_step(
    trainer: DifferentiableTrainer,
    freeze: AbstractContextManager,
    after_step: Callable[[bool], None],
) -> dict[str, float]:
    """Keep gradients through states and average only committed actor steps."""
    with freeze:
        metrics = trainer.update_once()
    after_step(bool(metrics.get("skipped_update", 0)))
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
        *,
        wall_clock: TrainingClock | None = None,
    ) -> None:
        self.wall_clock = wall_clock
        self.trainer = trainer
        self.fitter = fitter
        self.learning = learning
        self.schedule = schedule
        self.norm_update_every = norm_update_every
        self.phase_times = phase_times
        self.first_call_seconds = first_call_seconds
        self.compile_mode = learning.execution["compile_mode"]
        self._actor_stepped = False

    def after_step(self, skipped: bool, *, started: float) -> None:
        if skipped:
            return
        self._actor_stepped = True
        if self.learning.ema is not None:
            decay = (
                self.wall_clock.decay(self.learning.cfg["ema"], started)
                if self.wall_clock
                else None
            )
            cfg = self.learning.cfg["ema"]
            if cfg.get("warmup") or cfg.get("ramp_updates"):
                # n_averaged counts accepted updates only. The trainer owns
                # the same count on the host, including after a restore.
                n = self.trainer.num_updates - self.trainer.num_skipped_updates - 1
                decay = update_decay(cfg, n)
            update_ema(
                self.learning.ema, self.trainer.policy.actor, skipped=False, decay=decay
            )

    def update_model(self, *, batch_index: int | None = None) -> dict[str, float]:
        """Fit only intact replay windows. Never cross a clip or a reset."""
        start = time.perf_counter()
        if self.compile_mode is not None:
            torch.compiler.cudagraph_mark_step_begin()
        windows = self.learning.windows()
        warmup = self.schedule.cfg.warmup_updates
        if self.schedule.warmup_updates < warmup:
            refresh = self.fitter.learner.num_updates % self.norm_update_every == 0
        else:
            # Staged batches can finish before their cycle is committed.
            index = self.schedule.batch_index if batch_index is None else batch_index
            refresh = index == 0 and self.schedule.cycles % self.norm_update_every == 0
        if (
            self.learning.execution.get("device_fit_gate")
            and self.schedule.cycles
            and self.schedule.batch_count
        ):
            flush = self.schedule.batch_index + 1 == self.schedule.batch_count
            try:
                metrics = self.fitter.update(
                    windows, update_normalization=refresh, flush=flush
                )
            except (FloatingPointError, RuntimeError):
                # The scheduler may already have counted a deferred failure.
                self.schedule.model_updates = self.fitter.learner.num_updates
                raise
        else:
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
            self.trainer,
            frozen_world_model(self.fitter.learner.model),
            lambda skipped: self.after_step(skipped, started=start),
        )
        elapsed = time.perf_counter() - start
        self.first_call_seconds.setdefault("apg", elapsed)
        self.phase_times["apg"] += elapsed
        critic = metrics.get("critic_seconds", 0.0)
        self.phase_times["critic"] += critic
        self.phase_times["policy_rollout_actor"] += elapsed - critic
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
                getattr(optimizer, "graph_status", "eager (native optimizer)"),
            )

        def policy_path(owner: Any, attribute: str) -> str:
            if not self._actor_stepped:
                return "not_run"
            return stage_path(
                execution["policy_cuda_graph"],
                device,
                getattr(owner, attribute, "eager"),
            )

        return dict(
            actor_geometry=execution.get("actor_geometry", "step"),
            actor_backward=policy_path(
                self.trainer.bptt_strategy if self._actor_stepped else None,
                "actor_graph_status",
            ),
            critic=policy_path(
                self.trainer.algorithm if self._actor_stepped else None,
                "critic_graph_status",
            ),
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
                self.learning.optimizers["actor"], self._actor_stepped
            ),
            world_model_optimizer=optimizer_path(self.fitter.learner.optimizer, fitted),
        )

    def ready_to_overlap(self) -> bool:
        """Keep global CUDA capture out of the concurrent region."""
        execution = self.learning.execution
        return (
            (
                not execution["fit_cuda_graph"]
                or self.fitter.learner.graph_status.startswith("cuda_graph")
            )
            and (
                not execution["replay_cuda_graph"]
                or self.learning.replay_status == "cuda_graph"
            )
            and getattr(self.fitter.learner.optimizer, "graph_status", "cuda_graph")
            == "cuda_graph"
        )
