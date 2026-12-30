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
    """Replay only complete RWM windows. Adam and all update checks stay eager."""

    _graph: CUDAGraphCallable | None = None

    graph_status: str = "not_run"

    def __getstate__(self) -> dict[str, Any]:
        # Managed scenes validate checkpoints on a deep copy. Streams and graphs belong
        # to the live model and must never follow a copy or a checkpoint.
        return {**vars(self), "_graph": None}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Rebuild static buffers lazily after restoring the model and optimizer."""
        super().load_state_dict(state)
        self._graph = None
        self.graph_status = "not_run"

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

        return CUDAGraphCallable(
            gradients, device=device, use_capture_guards=False, isolated_workspace=True
        )

    def _loss_and_backward(self, batch: SupervisedBatch) -> LossResult:
        state = batch.inputs["initial_state"]
        if not bool(batch.masks["valid"].all()):
            self.graph_status = "eager (incomplete window)"
            return super()._loss_and_backward(batch)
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
        for parameter, grad in zip(self.model.parameters(), grads, strict=True):
            parameter.grad = grad
        return LossResult(
            loss,
            metrics=dict(
                first_step_mse=first, last_step_mse=last, position_error_m=position
            ),
            weight=float(state.shape[0]),
        )
