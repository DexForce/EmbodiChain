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
from collections.abc import Mapping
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
from embodichain.learning.sl import LossResult, SupervisedBatch, SupervisedLearner
from embodichain.utils.cuda_graph import CUDAGraphCallable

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


class _GraphWorldLearner(SupervisedLearner):
    """Replay only complete RWM windows. Adam and all update checks stay eager."""

    _graph: CUDAGraphCallable | None = None

    def __getstate__(self) -> dict[str, Any]:
        # G1 validates checkpoints on a deep copy. Streams and graphs belong
        # to the live model and must never follow a copy or a checkpoint.
        return {**vars(self), "_graph": None}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Rebuild static buffers lazily after restoring the model and optimizer."""
        super().load_state_dict(state)
        self._graph = None

    def _make_graph(self, device: torch.device) -> CUDAGraphCallable:
        model, objective = self.model, self.objective
        parameters = tuple(model.parameters())
        weights = (
            torch.tensor(objective.error_weights, dtype=torch.float32, device=device)
            if objective.error_weights
            else None
        )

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
            loss, first, last, position = objective._complete_loss(
                model, state, actions, contexts, targets, weights=weights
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

        return CUDAGraphCallable(gradients, device=device, use_capture_guards=False)

    def _loss_and_backward(self, batch: SupervisedBatch) -> LossResult:
        state = batch.inputs["initial_state"]
        if not bool(batch.masks["valid"].all()):
            return super()._loss_and_backward(batch)
        if self._graph is None:
            self._graph = self._make_graph(state.device)
        graph = self._graph
        inputs = state, batch.inputs["actions"], batch.inputs["contexts"], batch.targets
        if not graph.is_captured and graph.call_count == graph.warmup_steps:
            # Inductor clears cuBLAS workspaces when it records the policy.
            # Capture with a fresh workspace in the model graph's own pool,
            # so releasing the warmup allocation cannot invalidate replay.
            torch.cuda.synchronize(state.device)
            torch._C._cuda_clearCublasWorkspaces()
            try:
                outputs = graph(*inputs)
            finally:
                torch._C._cuda_clearCublasWorkspaces()
        else:
            outputs = graph(*inputs)
        loss, first, last, position, grads = outputs
        for parameter, grad in zip(self.model.parameters(), grads, strict=True):
            parameter.grad = grad
        return LossResult(
            loss,
            metrics=dict(
                first_step_mse=first, last_step_mse=last, position_error_m=position
            ),
            weight=float(state.shape[0]),
        )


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
        device = self.env.device
        use_graph = flow.get("wm_cuda_graph", False) and device.type == "cuda"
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
        learner = _GraphWorldLearner if use_graph else SupervisedLearner
        self.learner = learner(
            self.model,
            RobotWorldModelObjective(
                None,
                temporal_reduction="sum",
                error_weights=error_weights,
                compile_mode=None if use_graph else self.compile_mode,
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

    def _fit_windows(self, batch: int, horizon: int) -> dict[str, torch.Tensor]:
        """Select intact rows before updating measured-data statistics."""
        for _ in range(4):
            windows = self.replay.sample_windows(4 * batch, horizon)
            valid = windows["valid"].all(1)
            if "usable" in windows:
                valid &= windows["usable"].all(1)
            else:
                valid &= (windows["frame"].diff(dim=1) == 1).all(1)
            indices = torch.where(valid)[0][:batch]
            if len(indices) == batch:
                return {k: v[indices] for k, v in windows.items()}
        raise RuntimeError("Insufficient intact model replay windows")

    def update_model(self) -> dict[str, float]:
        """Fit only intact replay windows. Never cross a clip or a reset."""
        start = time.perf_counter()
        cfg = self.world_config
        if self.compile_mode is not None:
            torch.compiler.cudagraph_mark_step_begin()
        batch = cfg["wm_batch"]
        windows = self._fit_windows(batch, cfg["wm_horizon"])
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
        metrics = self.learner.update(replay_supervised_batch(windows))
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
        mimic = cfg.get("mimic")
        index = self.schedule.policy_updates if mimic else self.schedule.iterations
        ratio = min(1.0, index / cfg["lr_decay_steps"])
        scale = frac + (1 - frac) * 0.5 * (1 + math.cos(math.pi * ratio))
        for optimizer, rates in self._rates:
            multiplier = scale
            if mimic and optimizer is self.algorithm.optimizer:
                progress = (index - mimic["actor_decay_start"]) / mimic[
                    "actor_decay_length"
                ]
                multiplier *= 1.0 - (1.0 - mimic["actor_final_fraction"]) * min(
                    max(progress, 0.0), 1.0
                )
            for group, lr in zip(optimizer.param_groups, rates, strict=True):
                group["lr"] = lr * multiplier
        previous = self.schedule.policy_updates
        while True:
            result = self.schedule.step(
                self.collect, self.update_model, self.update_policy
            )
            if not policy_boundary or previous != self.schedule.policy_updates:
                return result
