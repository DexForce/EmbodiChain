# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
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

"""Graph-backed, complete-window supervised updates for robot dynamics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
import torch

from embodichain.learning.sl import LossResult, SupervisedBatch, SupervisedLearner
from embodichain.utils.cuda_graph import CUDAGraphCallable

__all__: list[str] = []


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
            self.graph_status += (
                " + eager (torch.compile disabled)"
                if torch._dynamo.config.disable
                else " + torch.compile requested"
            )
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
