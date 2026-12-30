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

"""Fit robot dynamics independently of the source of the trajectory windows."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import torch

from embodichain.learning.sl import SupervisedLearner

from ._graph_learner import _GraphWorldLearner
from .supervised import RobotWorldModelObjective, replay_supervised_batch

__all__ = ["RWMFitter"]


class RWMFitter:
    """Adapt measured windows to a supervised dynamics learner.

    Args:
        learner: Owner of the model, optimizer, finite checks and update count.
    """

    def __init__(self, learner: SupervisedLearner) -> None:
        self.learner = learner
        self.project_statistics: Callable[[torch.nn.Module], None] | None = None

    @classmethod
    def create(
        cls,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        error_weights: tuple[float, ...] | None = None,
        huber_delta: float = 0.0,
        loss_decay: float = 1.0,
        compile_mode: str | None = None,
        cuda_graph: bool = False,
        compile_fit: bool = False,
    ) -> RWMFitter:
        """Construct the standard multi-step objective and its update backend.

        Args:
            model: Robot world model.
            optimizer: Optimizer owning the model parameters.
            error_weights: Optional coordinate weights for the prediction error.
            huber_delta: Positive pseudo-Huber threshold, or zero for squared error.
            loss_decay: Geometric discount within each measured window.
            compile_mode: Compiler mode for the eager learner.
            cuda_graph: Capture only complete CUDA batches.
            compile_fit: Compile prediction and scoring separately inside capture.

        Returns:
            A fitter with eagerly validated updates and optional graph replay.
        """
        capture = cuda_graph and next(model.parameters()).is_cuda
        backend = _GraphWorldLearner if capture else SupervisedLearner
        objective = RobotWorldModelObjective(
            None,
            temporal_reduction="sum",
            error_weights=error_weights,
            huber_delta=huber_delta,
            loss_decay=loss_decay,
            compile_mode=None if capture else compile_mode,
        )
        learner = backend(model, objective, optimizer, max_grad_norm=1.0)
        if capture:
            learner.compile_fit = compile_fit
        return cls(learner)

    def update(
        self,
        windows: Mapping[str, torch.Tensor],
        *,
        update_normalization: bool,
        flush: bool | None = None,
    ) -> dict[str, float | int]:
        """Consume one batch after task-specific sampling and augmentation.

        Args:
            windows: Consecutive state, control, successor and optional context rows.
            update_normalization: Refresh input statistics before the forward pass.
            flush: For complete captured windows with fused Adam, defer diagnostics
                until the last update of a group (True). Leave unset for ordinary
                per-update validation. Eager fitting always validates immediately.

        Returns:
            Per-update metrics, or a single group mean at the flush boundary.
            Deferred updates return an empty mapping until that boundary.
        """
        if update_normalization:
            model = self.learner.model
            fields = ["state", "action", "next_state"]
            if model.cfg.context_dim:
                fields.append("context")
            model.update_normalization(*(windows[k].flatten(0, 1) for k in fields))
            if self.project_statistics is not None:
                self.project_statistics(model)
        batch = replay_supervised_batch(windows)
        if flush is not None and isinstance(self.learner, _GraphWorldLearner):
            return self.learner.fit_window(batch, flush=flush)
        return self.learner.update(batch)
