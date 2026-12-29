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

"""Order physical publication and learner updates at a tracking cycle boundary."""

from __future__ import annotations

from collections.abc import Mapping
import math
import time
from typing import TYPE_CHECKING, Any

import torch

from .learning.execution import CyclePipeline, FitPipeline

if TYPE_CHECKING:
    from embodichain.learning.dynamics import OnlineModelBasedLoop
    from .collector import TrackingCollector
    from .learning.online import TrackingUpdates
    from .practice import Practice

__all__: list[str] = []


class TrackingPipeline:
    """Coordinate staged fits or a frozen collection group without owning progress."""

    def __init__(
        self,
        workflow: dict,
        collector: TrackingCollector,
        online: OnlineModelBasedLoop,
        updates: TrackingUpdates,
        practice: Practice,
        phase_times: dict[str, float],
    ) -> None:
        self.workflow = workflow
        self.target = workflow["collections"]
        self.collector = collector
        self.online = online
        self.schedule = online.schedule
        self.updates = updates
        self.practice = practice
        self.phase_times = phase_times
        self.staged = workflow.get("wm_staged_batches", 0)
        self.cycles: CyclePipeline | None = None
        self.fits: FitPipeline | None = None
        device = collector.env.device
        overlap = workflow["execution"]["overlap_collection"]
        if workflow.get("lagged_actor"):
            self.cycles = CyclePipeline(collector.policy.actor, device, overlap)
        elif self.staged and overlap and device.type == "cuda":
            self.fits = FitPipeline(device)

    @property
    def pending_collections(self) -> int:
        """Count measured rows whose learner publication is still pending."""
        return len(self.cycles.pending) if self.cycles else 0

    @property
    def overlapped(self) -> int:
        """Count physical collections actually launched alongside learning."""
        if self.fits:
            return self.fits.steps
        return self.cycles.overlapped if self.cycles else 0

    def step(self, *, elapsed_seconds: float | None = None) -> dict[str, float]:
        """Commit one physical row and the updates earned by that row."""
        if self.cycles:
            if self.collector.cycles is None:
                # Refill uses the live actor and consumes no frozen rows. Reset
                # capture warmup only after any saved counters have been loaded.
                self.collector.cycles = self.cycles
                self._pipeline_start = self.schedule.policy_updates + 16
            count, deferred = self._lookahead()
            if count or deferred:
                return self._cycle(self.cycles, count, deferred, elapsed_seconds)
        elif (
            self.staged
            and self.schedule.credit + self.schedule.cfg.updates_per_collect
            >= 1.0 - 1e-12
        ):
            return self._stage(elapsed_seconds)
        return self.online.step(elapsed_seconds=elapsed_seconds)

    def _stage(self, elapsed_seconds: float | None) -> dict[str, float]:
        # The prefix always sees the old replay, even in serial execution.
        def fit() -> list[dict]:
            return [
                self.updates.update_model(batch_index=i) for i in range(self.staged)
            ]

        if self.fits and self.updates.ready_to_overlap():
            count, metrics = self.fits.run(self.online.collect, fit)
        else:
            metrics, count = fit(), self.online.collect()

        def fitted() -> dict:
            i = self.schedule.batch_index
            return metrics[i] if i < self.staged else self.online.update_model()

        return self.online.step(
            collect=lambda: count, update_model=fitted, elapsed_seconds=elapsed_seconds
        )

    def _lookahead(self) -> tuple[int, int]:
        """Return prefetch and deferred counts for one frozen actor version."""
        rate = self.schedule.cfg.updates_per_collect
        credit = self.schedule.credit + rate
        if credit < 1.0 - 1e-12 or self.schedule.policy_updates < self._pipeline_start:
            return 0, 0
        index = self.schedule.iterations + 1
        # Mirror the scheduler's addition order, including its tolerance.
        credit = max(0.0, credit - 1.0)
        group = 0
        while credit < 1.0 - 1e-12:
            group += 1
            credit += rate
        if (
            time.perf_counter() + 15 >= self.practice.deadline
            or self.practice.needs_current_evidence(self.schedule.policy_updates + 1)
        ):
            return 0, group
        # Only durable boundaries limit prefetch. A policy-only snapshot does
        # not contain simulator state. Preserve the frozen tail across resume.
        count = min(group, max(0, self.target - index))
        for key in ("checkpoint_every", "eval_every"):
            period = self.workflow[key]
            if period:
                count = min(count, (-index) % period)
        first = self.workflow.get("first_eval")
        if first and first >= index:
            count = min(count, first - index)
        return count, group - count

    def _cycle(
        self,
        cycles: CyclePipeline,
        count: int,
        deferred: int,
        elapsed_seconds: float | None,
    ) -> dict[str, float]:
        # Consume the current row before the worker starts reading the ring.
        committed = self.online.collect()
        cycles.snapshot(self.collector.policy.actor)
        cycles.deferred = deferred

        def learn() -> dict[str, float]:
            return self.online.step(
                collect=lambda: committed, elapsed_seconds=elapsed_seconds
            )

        if not count:
            return learn()
        course = self.collector.env.curriculum
        if course is not None:
            course.set_progress(self.schedule.policy_updates + 1)

        def prefetch() -> None:
            start = time.perf_counter()
            self.collector.prefetch(cycles, count)
            self.phase_times["collect"] += time.perf_counter() - start

        return cycles.run(learn, prefetch)

    def state_dict(self) -> dict[str, Any]:
        """Save only the actor still needed for unmeasured rows."""
        if self.pending_collections:
            raise RuntimeError("Cannot checkpoint unpublished physical transitions")
        deferred = self.cycles.deferred if self.cycles else 0
        return dict(
            deferred=deferred,
            actor=self.cycles.actor.state_dict() if deferred else None,
        )

    def validate_state_dict(self, state: Mapping[str, Any]) -> None:
        """Check frozen parameters and normalization before modifying either."""
        if not isinstance(state, Mapping) or state.keys() != {"deferred", "actor"}:
            raise ValueError("Invalid frozen collection state")
        deferred, actor = state["deferred"], state["actor"]
        limit = (
            math.ceil(1.0 / self.schedule.cfg.updates_per_collect) if self.cycles else 0
        )
        if type(deferred) is not int or not 0 <= deferred <= limit:
            raise ValueError("Invalid deferred collection count")
        if not deferred:
            if actor is not None:
                raise ValueError("Unexpected frozen actor")
            return
        expected = self.cycles.actor.state_dict()
        if (
            not isinstance(actor, Mapping)
            or actor.keys() != expected.keys()
            or any(
                not isinstance(actor[key], torch.Tensor)
                or actor[key].shape != value.shape
                or actor[key].dtype != value.dtype
                for key, value in expected.items()
            )
        ):
            raise ValueError("Invalid frozen actor layout")

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a frozen tail without consuming it during replay refill."""
        self.validate_state_dict(state)
        if self.cycles:
            if state["deferred"]:
                self.cycles.actor.load_state_dict(state["actor"])
            self.cycles.deferred = state["deferred"]

    def close(self) -> None:
        """Join any learner worker before releasing the simulator and policies."""
        if self.cycles:
            self.cycles.close()
        if self.fits:
            self.fits.close()
