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

"""Bind physical collection and learning callbacks to an online schedule."""

from __future__ import annotations

from collections.abc import Callable

from .schedule import OnlineModelBasedSchedule

__all__ = ["OnlineModelBasedLoop"]

_Update = Callable[[], dict[str, float]]


class OnlineModelBasedLoop:
    """Run collection and complete updates at the schedule's commit boundary.

    Callbacks finish their writes before returning. The schedule alone owns
    progress, including fractional credit. A measured transition must be
    published before counting it. No tensors or callbacks are checkpointed here.

    Args:
        schedule: Mutable schedule shared with the workflow.
        collect: Commit one vector step and return the transition count.
        update_model: Commit one supervised update.
        update_policy: Finish a differentiable policy update, including backward.
    """

    def __init__(
        self,
        schedule: OnlineModelBasedSchedule,
        *,
        collect: Callable[[], int],
        update_model: _Update,
        update_policy: _Update,
    ) -> None:
        self.schedule = schedule
        self.collect = collect
        self.update_model = update_model
        self.update_policy = update_policy

    def prepare(
        self,
        missing_prefill_steps: int,
        *,
        on_prefill: Callable[[], None] | None = None,
        on_warmup: Callable[[dict[str, float]], None] | None = None,
    ) -> None:
        """Refill replay then finish only the model warmup still outstanding.

        Args:
            missing_prefill_steps: Number of physical vector rows to collect.
            on_prefill: Optional notification between refill and warmup.
            on_warmup: Receive metrics after each completed warmup update.
        """
        if missing_prefill_steps < 0:
            raise ValueError("Missing prefill steps must be nonnegative")
        for _ in range(missing_prefill_steps):
            self.schedule.collect(self.collect, prefill=True)
        if on_prefill is not None:
            on_prefill()
        while self.schedule.warmup_updates < self.schedule.cfg.warmup_updates:
            metrics = self.schedule.warmup(self.update_model)
            if on_warmup is not None:
                on_warmup(metrics)

    def step(
        self,
        *,
        collect: Callable[[], int] | None = None,
        update_model: _Update | None = None,
        elapsed_seconds: float | None = None,
    ) -> dict[str, float]:
        """Commit one collection and the updates earned by that collection.

        Args:
            collect: Optional one-step publisher for prefetched transitions.
            update_model: Optional one-step consumer of already staged model batches.
            elapsed_seconds: Cumulative training time for a timed update budget.

        Returns:
            Merged learning metrics for this collection.
        """
        return self.schedule.step(
            self.collect if collect is None else collect,
            self.update_model if update_model is None else update_model,
            self.update_policy,
            elapsed_seconds=elapsed_seconds,
        )
