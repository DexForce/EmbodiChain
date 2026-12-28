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
from collections.abc import Callable, Mapping
from copy import deepcopy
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
from embodichain.learning.rl.utils.optimizer import build_optimizer
from embodichain.learning.sl import LossResult, SupervisedBatch, SupervisedLearner
from embodichain.utils.cuda_graph import CUDAGraphCallable
from ..._storage.checkpoint import evaluation_weights
from .ema import update_ema
from .execution import FitPipeline, stage_path, compile_path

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


class _GraphWorldLearner(SupervisedLearner):
    """Replay complete RWM windows with optional device-gated fused Adam."""

    _graph: CUDAGraphCallable | None = None
    compile_fit: bool = False

    graph_status: str = "not_run"
    _pending: list[torch.Tensor] | None = None

    def __getstate__(self) -> dict[str, Any]:
        # Managed scenes validate checkpoints on a deep copy. Streams and graphs belong
        # to the live model and must never follow a copy or a checkpoint.
        return {**vars(self), "_graph": None, "_pending": None}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Rebuild static buffers lazily after restoring the model and optimizer."""
        super().load_state_dict(state)
        self._graph = None
        self._pending = None
        self.graph_status = "not_run"

    def _make_graph(self, device: torch.device) -> CUDAGraphCallable:
        model, objective = self.model, self.objective
        parameters = tuple(model.parameters())
        weights = (
            torch.tensor(objective.error_weights, dtype=torch.float32, device=device)
            if objective.error_weights
            else None
        )

        predict, score = objective._predict_window, objective._window_loss
        if self.compile_fit:
            # The outer graph owns input storage and captures both backward
            # regions. Keep Inductor's nested CUDA Graphs disabled.
            options = {"triton.cudagraphs": False}
            predict = torch.compile(
                predict, fullgraph=True, dynamic=False, options=options
            )
            score = torch.compile(score, fullgraph=True, dynamic=False, options=options)

        def gradients(
            state: torch.Tensor,
            actions: torch.Tensor,
            contexts: torch.Tensor,
            targets: torch.Tensor,
        ) -> tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            tuple[torch.Tensor, ...],
        ]:
            if self.compile_fit:
                # Replay starts are strided views (windows[:, 0]). Warm up
                # with the same layout as the graph's cloned inputs so
                # Dynamo never has to recompile during capture.
                state = state.contiguous()
                actions = actions.contiguous()
                contexts = contexts.contiguous()
                targets = targets.contiguous()
            predicted, positions = predict(model, state, actions, contexts)
            loss, first, last, position = score(
                model, predicted, positions, targets, weights
            )
            # Return the gradients as graph outputs. The learner clears .grad
            # before each update, including on replay when Python does not run.
            return (
                loss.detach(),
                first.detach(),
                last.detach(),
                position.detach(),
                torch.autograd.grad(loss, parameters),
            )

        return CUDAGraphCallable(
            gradients, device=device, use_capture_guards=False, isolated_workspace=True
        )

    def _loss_and_backward(self, batch: SupervisedBatch) -> LossResult:
        if not bool(batch.masks["valid"].all()):
            self.graph_status = "eager (incomplete window)"
            return super()._loss_and_backward(batch)
        return self._fit_complete(batch)

    def _fit_complete(self, batch: SupervisedBatch) -> LossResult:
        state = batch.inputs["initial_state"]
        if self._graph is None:
            self._graph = self._make_graph(state.device)
        loss, first, last, position, grads = self._graph(
            state,
            batch.inputs["actions"],
            batch.inputs["contexts"],
            batch.targets,
        )
        self.graph_status = (
            "cuda_graph" if self._graph.is_captured else "eager (warming up)"
        )
        if self.compile_fit:
            self.graph_status += f" + {compile_path('default')}"
        for parameter, grad in zip(self.model.parameters(), grads, strict=True):
            parameter.grad = grad
        return LossResult(
            loss,
            metrics=dict(
                first_step_mse=first, last_step_mse=last, position_error_m=position
            ),
            weight=float(state.shape[0]),
        )

    def fit_window(self, batch: SupervisedBatch, *, flush: bool) -> dict[str, float]:
        """Commit finite Adam steps in order, reading diagnostics once per cycle.

        Only used after the first synchronous cycle initializes Adam. The
        complete-window sampler guarantees a dense batch. Treat a broken
        mask as an error and block this and every subsequent step in the
        cycle, including Adam moments and per-parameter step counters.
        """
        optimizer = self.optimizer
        if self._pending is None:
            # Loading an optimizer checkpoint may replace group options.
            if not isinstance(optimizer, torch.optim.Adam) or not all(
                group.get("fused") for group in optimizer.param_groups
            ):
                raise ValueError("Device-gated model fitting requires fused Adam")
            self._pending = []
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        result = self._fit_complete(batch)
        self.graph_status += " + device Adam gate"
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.max_grad_norm or float("inf")
        )
        valid = batch.masks["valid"].all()
        failed = ~(torch.isfinite(result.loss) & torch.isfinite(norm) & valid)
        flag = failed.float()
        if self._pending:
            flag = torch.maximum(flag, self._pending[-1][0])
        # Adam consumes the same scalar device flag as GradScaler. Use an
        # owned copy for each row because graph replay overwrites outputs.
        row = torch.stack(
            (flag, valid, result.loss, norm, *result.metrics.values())
        ).detach()
        self._pending.append(row)
        optimizer.found_inf = flag
        try:
            optimizer.step()
        finally:
            del optimizer.found_inf
        if not flush:
            return {}
        rows = torch.stack(self._pending).cpu().tolist()
        self._pending = None
        start = self.num_updates
        for failure, complete, *_ in rows:
            if not complete:
                raise RuntimeError(
                    "Incomplete window during device-gated model fitting"
                )
            if failure:
                raise FloatingPointError("Non-finite supervised loss or gradient norm")
            self.num_updates += 1
        # The schedule averages diagnostics over the cycle. Returning one
        # mean preserves its public metric names, including average step ID.
        names = ("loss", "grad_norm", *result.metrics)
        values = list(zip(*rows, strict=True))[2:]
        means = {
            key: sum(col) / len(rows) for key, col in zip(names, values, strict=True)
        }
        return dict(
            **means,
            weight=float(result.weight),
            num_updates=start + (len(rows) + 1) / 2,
        )


class _TrainingClock:
    """Accumulate invocation wall seconds without charging stopped time on resume."""

    def __init__(self, started: float) -> None:
        self.started = started
        self.carried = 0.0
        self.last_ema = 0.0

    def elapsed(self, now: float) -> float:
        return self.carried + (now - self.started)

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


class OnlineWorld(ABC):
    """Shared online RWM cycle over measured transitions and imagined rollouts."""

    wall_clock: _TrainingClock | None = None
    _pipeline: FitPipeline | None = None

    def setup_world(
        self,
        *,
        replay: TransitionReplay,
        error_weights: tuple[float, ...] | None = None,
    ) -> None:
        """Bind the supervised learner, replay and fractional collection schedule."""
        flow = self.workflow
        ema = flow["method"]["ema"]
        if flow.get("wm_switch_seconds") or (
            ema["enabled"] and (ema["start_seconds"] or ema["half_life_seconds"])
        ):
            self.wall_clock = _TrainingClock(self.invocation_started)
        device = self.env.device
        execution = flow["execution"]
        if (
            execution["overlap_collection"]
            and not flow.get("lagged_actor")
            and device.type == "cuda"
        ):
            self._pipeline = FitPipeline(device)
        use_graph = execution["fit_cuda_graph"] and device.type == "cuda"
        self.device_fit_gate = use_graph and execution["device_fit_gate"]
        self.compile_mode = execution["compile_mode"]
        wm = flow["method"]["world_model"]
        self.norm_update_every = wm["norm_update_every"]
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
        self._actor_stepped = False
        learner = _GraphWorldLearner if use_graph else SupervisedLearner
        self.learner = learner(
            self.model,
            RobotWorldModelObjective(
                None,
                temporal_reduction="sum",
                error_weights=error_weights,
                compile_mode=None if use_graph else self.compile_mode,
            ),
            build_optimizer(
                self.model.parameters(), _optimizer_config(wm["optimizer"], device)
            ),
            max_grad_norm=1.0,
        )
        if use_graph:
            self.learner.compile_fit = execution["compile_fit"]
        self.replay = replay
        self.schedule = OnlineModelBasedSchedule(
            OnlineModelBasedScheduleCfg(
                warmup_updates=flow.get("warmup_updates", 0),
                updates_per_collect=flow["updates_per_collect"],
                model_updates_per_cycle=flow["wm_batches"],
                model_only_cycles=flow.get("wm_only_cycles", 0),
                switch_cycle=flow.get("wm_switch_cycle", 0),
                switch_seconds=flow.get("wm_switch_seconds", 0.0),
                later_model_updates=flow.get("wm_batches_after_switch", 0),
            )
        )

    def execution_report(self) -> dict:
        """Report observed capture status, including short runs that only warmed up."""
        execution = self.workflow["execution"]

        device = self.env.device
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
            compile_mode=self.compile_mode,
            overlapped_collections=(
                self._pipeline.steps
                if self._pipeline
                else getattr(getattr(self, "_cycles", None), "overlapped", 0)
            ),
            actor_step=getattr(
                getattr(self, "imagined", None), "actor_step_status", "not_run"
            ),
            actor_geometry=execution["actor_geometry"],
            collection_compile_mode=self.env.motion_cfg.compile_mode,
            fit=(
                stage_path(
                    execution["fit_cuda_graph"],
                    device,
                    getattr(self.learner, "graph_status", "eager"),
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
                self.algorithm.optimizer, self._actor_stepped
            ),
            world_model_optimizer=optimizer_path(self.learner.optimizer, fitted),
            actor_backward=policy_path(
                self.trainer.bptt_strategy if self._actor_stepped else None,
                "actor_graph_status",
            ),
            critic=policy_path(self.algorithm, "critic_graph_status"),
        )

    def evaluation_weights(self) -> dict[str, Any]:
        """Export the evaluation actor and buffers without mutating the live policy."""
        ema = self.learning.ema
        return evaluation_weights(
            self.policy.state_dict(),
            self.workflow["method"],
            ema.state_dict() if ema is not None else None,
            self.trainer.num_updates,
            self.trainer.num_skipped_updates,
            self.practice.snapshots.state_dict(),
        )

    def bind_imagination(self, cfg: DifferentiableTrainerCfg, imagined: Any) -> None:
        self.imagined = imagined
        self.trainer = DifferentiableTrainer(cfg, imagined, self.policy, self.algorithm)
        self._rates = [
            (opt, [group["lr"] for group in opt.param_groups])
            for opt in (
                self.learner.optimizer,
                self.algorithm.optimizer,
                self.algorithm.critic_optimizer,
            )
        ]

    @abstractmethod
    def collect(self, *, before_publish: Callable[[], None] | None = None) -> int:
        """Append one batch of measured transitions and return the batch size."""
        ...

    def initialize_world(self) -> None:
        """Refill only if the restored checkpoint did not include a full prefill."""
        while self.replay.size < self.workflow["prefill_steps"]:
            self.schedule.collect(self.collect, prefill=True)

    def update_model(self, *, batch_index: int | None = None) -> dict[str, float]:
        """Fit only intact replay windows. Never cross a clip or a reset."""
        start = time.perf_counter()
        if self.compile_mode is not None:
            torch.compiler.cudagraph_mark_step_begin()
        windows = self.learning.windows()
        warmup = self.schedule.cfg.warmup_updates
        if self.schedule.warmup_updates < warmup:
            refresh = self.learner.num_updates % self.norm_update_every == 0
        else:
            refresh = (
                self.schedule.cycles % self.norm_update_every == 0
                and (self.schedule.batch_index if batch_index is None else batch_index)
                == 0
            )
        if refresh:
            fields = ["state", "action", "next_state"]
            if self.model.cfg.context_dim:
                fields.append("context")
            self.model.update_normalization(*(windows[k].flatten(0, 1) for k in fields))
        batch = replay_supervised_batch(windows)
        if self.device_fit_gate and self.schedule.cycles and self.schedule.batch_count:
            # A multi-cycle collection can cross a schedule switch. Flush
            # every row there so the schedule retains per-batch weighting.
            flush = (
                self.schedule.batch_index + 1 == self.schedule.batch_count
                or self.schedule.cfg.updates_per_collect > 1
            )
            try:
                metrics = self.learner.fit_window(batch, flush=flush)
            except (FloatingPointError, RuntimeError):
                # The deferred check may reject an earlier step already
                # counted by the schedule. Count only the committed prefix.
                self.schedule.model_updates = self.learner.num_updates
                raise
        else:
            metrics = self.learner.update(batch)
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
        skipped = bool(metrics.get("skipped_update", 0))
        if not skipped:
            self._actor_stepped = True
        clock = self.wall_clock
        update_ema(
            self.learning.ema,
            self.policy.actor,
            skipped=skipped,
            cfg=self.workflow["method"]["ema"],
            elapsed=clock.elapsed(start) if clock else 0.0,
            previous=clock.last_ema if clock else 0.0,
        )
        if clock and self.learning.ema is not None and not skipped:
            clock.last_ema = clock.elapsed(start)
        elapsed = time.perf_counter() - start
        self.first_call_seconds.setdefault("apg", elapsed)
        self.phase_times["apg"] += elapsed
        self.phase_times["critic"] += metrics["critic_seconds"]
        self.phase_times["policy_rollout_actor"] += elapsed - metrics["critic_seconds"]
        return metrics

    def advance(self, *, collected_count: int | None = None) -> dict:
        """Perform one physical collection and the scheduled learning updates."""
        self.learning.update_rates(self.schedule, self._rates, self.algorithm.optimizer)
        elapsed = (
            self.wall_clock.elapsed(time.perf_counter()) if self.wall_clock else None
        )
        staged = self.workflow.get("wm_staged_batches", 0)
        schedule = self.schedule
        collect, update = self.collect, self.update_model
        if collected_count is not None:

            def collect() -> int:
                return collected_count

        if staged and schedule.credit + schedule.cfg.updates_per_collect >= 1.0 - 1e-12:
            # The staged batches always sample the last committed ring, even
            # during warmup or on CPU. Concurrency does not change the draw order.
            def fit() -> list[dict]:
                return [self.update_model(batch_index=i) for i in range(staged)]

            if self._pipeline is not None and self._ready_to_overlap():
                count, metrics = self._pipeline.run(self.collect, fit)
            else:
                metrics, count = fit(), self.collect()

            def collected() -> int:
                return count

            def fitted() -> dict:
                i = schedule.batch_index
                return metrics[i] if i < staged else self.update_model()

            collect, update = collected, fitted
        return schedule.step(
            collect, update, self.update_policy, elapsed_seconds=elapsed
        )

    def _ready_to_overlap(self) -> bool:
        """Keep global CUDA capture out of the concurrent region."""
        execution = self.workflow["execution"]
        return (
            (
                not execution["fit_cuda_graph"]
                or self.learner.graph_status.startswith("cuda_graph")
            )
            and (
                not execution["replay_cuda_graph"]
                or self.learning.replay_status == "cuda_graph"
            )
            and getattr(self.learner.optimizer, "graph_status", "cuda_graph")
            == "cuda_graph"
        )
