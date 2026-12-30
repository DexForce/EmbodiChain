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

"""Count and order measured collection, model warmup and online update cycles."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any
import math

from embodichain.utils import configclass

__all__ = ["OnlineModelBasedScheduleCfg", "OnlineModelBasedSchedule"]


@configclass
class OnlineModelBasedScheduleCfg:
    """Vector-step update ratio and budgets for complete learning cycles.

    The initial warmup consumes a fixed replay. Within the online schedule,
    the first ``model_only_cycles`` still collect fresh transitions. From
    ``switch_cycle`` (zero-based), an optional second model budget applies.
    A wall-time switch uses the caller's cumulative elapsed seconds. The
    first threshold reached wins. Leave both at zero for a constant budget.
    """

    warmup_updates: int = 500
    updates_per_collect: float = 0.4
    model_updates_per_cycle: int = 10
    model_only_cycles: int = 0
    switch_cycle: int = 0
    later_model_updates: int = 0
    switch_seconds: float = 0.0


class OnlineModelBasedSchedule:
    """Drive supplied update operations synchronously at graph-safe boundaries.

    Collection commits detached physical data. Model updates finish before each
    policy update starts; the policy callback completes its full backward pass
    before returning. Callbacks own tensors, optimizers and their checkpoints.
    This schedule owns progress and fractional update credit, independently of
    environment count and network architecture.
    """

    def __init__(
        self,
        cfg: OnlineModelBasedScheduleCfg,
        *,
        metric_names: tuple[str, str] = ("model", "policy"),
    ) -> None:
        """Bind the update budget and independent model/policy metric namespaces."""
        if (
            len(metric_names) != 2
            or not all(isinstance(n, str) and n and "/" not in n for n in metric_names)
            or metric_names[0] == metric_names[1]
        ):
            raise ValueError("Expected two distinct metric names")
        self._model_prefix, self._policy_prefix = (name + "/" for name in metric_names)
        if (
            any(
                type(v) is not int or v < 0
                for v in (
                    cfg.warmup_updates,
                    cfg.model_updates_per_cycle,
                    cfg.model_only_cycles,
                    cfg.switch_cycle,
                    cfg.later_model_updates,
                )
            )
            or type(cfg.switch_seconds) not in (int, float)
            or not 0 <= cfg.switch_seconds < math.inf
            or bool(cfg.switch_cycle or cfg.switch_seconds)
            != bool(cfg.later_model_updates)
            or (
                cfg.model_updates_per_cycle == 0
                and (cfg.model_only_cycles or cfg.later_model_updates)
            )
            or not math.isfinite(cfg.updates_per_collect)
            or cfg.updates_per_collect <= 0
        ):
            raise ValueError("Invalid online learning update budget.")
        self.cfg = cfg
        self.iterations = self.prefill_steps = self.physical_transitions = 0
        self.warmup_updates = self.model_updates = self.policy_updates = 0
        self.credit = 0.0
        self.cycles = 0
        self.late_cycles = 0
        # Transient batch coordinates let a learner flush device diagnostics
        # before the policy sees the final model, including timed switches.
        self.batch_index = self.batch_count = 0

    def collect(self, callback: Callable[[], int], *, prefill: bool = False) -> None:
        """Commit one vector collection and record its physical transition count."""
        self.physical_transitions += callback()
        self.prefill_steps += int(prefill)

    def warmup(self, update_model: Callable[[], dict[str, float]]) -> dict[str, float]:
        """Perform one pending model-only update without consuming online credit."""
        if self.warmup_updates >= self.cfg.warmup_updates:
            raise RuntimeError("Model warmup is already complete.")
        metrics = update_model()
        self.warmup_updates += 1
        self.model_updates += 1
        return metrics

    def step(
        self,
        collect: Callable[[], int],
        update_model: Callable[[], dict[str, float]],
        update_policy: Callable[[], dict[str, float]],
        *,
        elapsed_seconds: float | None = None,
    ) -> dict[str, float]:
        """Collect once, then execute each earned cycle in dependency order.

        For a timed budget, pass total elapsed training seconds including prior
        invocations. The caller owns this clock. Model callbacks can read
        zero-based ``batch_index`` and ``batch_count`` during a cycle.
        """
        if self.warmup_updates != self.cfg.warmup_updates:
            raise RuntimeError("Complete model warmup before online learning.")
        cfg = self.cfg
        timed_due = False
        if cfg.switch_seconds:
            if (
                type(elapsed_seconds) not in (int, float)
                or not 0 <= elapsed_seconds < math.inf
            ):
                raise ValueError(
                    "A timed schedule requires nonnegative elapsed seconds."
                )
            timed_due = elapsed_seconds >= cfg.switch_seconds
        self.collect(collect)
        self.credit += self.cfg.updates_per_collect
        metrics: dict[str, float] = {}
        samples: dict[str, int] = {}

        def merge(prefix: str, values: Mapping[str, float]) -> None:
            for key, value in values.items():
                name = prefix + key
                metrics[name] = metrics.get(name, 0.0) + float(value)
                samples[name] = samples.get(name, 0) + 1

        while self.credit >= 1.0 - 1e-12:
            late = (
                self.late_cycles > 0
                or (cfg.switch_cycle > 0 and self.cycles >= cfg.switch_cycle)
                or timed_due
            )
            batches = cfg.later_model_updates if late else cfg.model_updates_per_cycle
            self.batch_count = batches
            for self.batch_index in range(batches):
                merge(self._model_prefix, update_model())
                self.model_updates += 1
            self.batch_index = self.batch_count = 0
            if self.cycles >= cfg.model_only_cycles:
                merge(self._policy_prefix, update_policy())
                self.policy_updates += 1
            self.cycles += 1
            self.late_cycles += int(late)
            self.credit = max(0.0, self.credit - 1.0)
        self.iterations += 1
        return {key: value / samples[key] for key, value in metrics.items()}

    def state_dict(self) -> dict[str, Any]:
        """Serialize update progress; replay contents are independently owned."""
        config = self.cfg.to_dict()
        # A constant schedule needs only its policy count. Record the extra
        # progress and settings only when at least one phase is enabled.
        phases = self.cfg.model_only_cycles or self.cfg.later_model_updates
        if not self.cfg.switch_seconds:
            del config["switch_seconds"]
        if not phases:
            for name in ("model_only_cycles", "switch_cycle", "later_model_updates"):
                del config[name]
        state = dict(
            config=config,
            iterations=self.iterations,
            prefill_steps=self.prefill_steps,
            physical_transitions=self.physical_transitions,
            warmup_updates=self.warmup_updates,
            model_updates=self.model_updates,
            policy_updates=self.policy_updates,
            credit=self.credit,
        )
        if phases:
            state["cycles"] = self.cycles
        if self.cfg.switch_seconds:
            # Unlike an iteration threshold, this boundary cannot be reconstructed
            # from the number of completed collections.
            state["late_cycles"] = self.late_cycles
        return state

    def validate_state_dict(self, state: Mapping[str, Any]) -> None:
        """Check schedule identity and counters before replacing live progress."""
        expected = self.state_dict()
        if state.keys() != expected.keys() or state["config"] != expected["config"]:
            raise ValueError("Online schedule checkpoint configuration differs.")
        for key in expected.keys() - {"config", "credit"}:
            if type(state[key]) is not int or state[key] < 0:
                raise ValueError(
                    "Online schedule counters must be nonnegative integers."
                )
        cycles = state.get("cycles", state["policy_updates"])
        cfg = self.cfg
        required = max(0, cycles - cfg.switch_cycle) if cfg.switch_cycle else 0
        late = state.get("late_cycles", required)
        expected_fits = (
            state["warmup_updates"]
            + (cycles - late) * cfg.model_updates_per_cycle
            + late * cfg.later_model_updates
        )
        if (
            not required <= late <= cycles
            or state["model_updates"] != expected_fits
            or state["policy_updates"] != max(0, cycles - cfg.model_only_cycles)
            or type(state["credit"]) not in (int, float)
            or not 0 <= state["credit"] < 1
            or (state["iterations"] and state["warmup_updates"] != cfg.warmup_updates)
            or not math.isclose(
                cycles + state["credit"],
                state["iterations"] * cfg.updates_per_collect,
                rel_tol=1e-10,
                abs_tol=1e-9,
            )
            or state["warmup_updates"] > self.cfg.warmup_updates
        ):
            raise ValueError("Invalid online schedule credit or warmup progress.")

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore completed update counters and fractional scheduling credit."""
        self.validate_state_dict(state)
        self.cycles = state.get("cycles", state["policy_updates"])
        self.late_cycles = state.get(
            "late_cycles",
            max(0, self.cycles - self.cfg.switch_cycle) if self.cfg.switch_cycle else 0,
        )
        for key, value in state.items():
            if key not in {"config", "cycles", "late_cycles"}:
                setattr(self, key, value)
