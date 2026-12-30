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

"""Measure steady-state CUDA stages of an online motion tracking recipe.

Run separately from time-limited training. The window starts after a requested
number of policy updates, including any earlier model-only cycles in warmup.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any
from unittest.mock import patch

import torch

from embodichain.extensions.tasks.locomotion.tracking._training.collector import (
    TrackingCollector,
)
from embodichain.extensions.tasks.locomotion.tracking._training.learning.online import (
    TrackingUpdates,
)
from embodichain.extensions.tasks.locomotion.tracking._training.session import (
    TrackingSession,
)
from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
    MotionTrackingEnv,
)
from embodichain.extensions.tasks.locomotion.tracking._start_state import LegSeparator
from embodichain.extensions.tasks.locomotion.tracking.workflow import train
from embodichain.learning.rl.algo.apg import APG
from embodichain.learning.rl.algo.apg_actor_critic import APGActorCritic
from embodichain.utils.utility import load_config

__all__: list[str] = []


class _Window:
    """Time the outer calls on the caller stream, outside captured functions."""

    def __init__(self, warmup: int, repeats: int) -> None:
        self.first, self.last = warmup, warmup + repeats
        self.events = defaultdict(list)
        self.start = None
        self.wall = None
        self.origin = torch.cuda.Event(enable_timing=True)

    def watch(self, stack: ExitStack, owner: type, name: str, stage: str) -> None:
        call = getattr(owner, name)

        def timed(instance: Any, *args: Any, **kwargs: Any) -> Any:
            # A nested transition may be the body of a compiled full graph.
            # Exclude Python timing and the mutable window state from its guards.
            if (
                torch.compiler.is_compiling()
                or self.start is None
                or self.wall is not None
            ):
                return call(instance, *args, **kwargs)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            result = call(instance, *args, **kwargs)
            end.record()
            self.events[stage].append((begin, end))
            return result

        stack.enter_context(patch.object(owner, name, timed))

    def attach(self, stack: ExitStack) -> None:
        step = TrackingSession.update

        def iteration(session: TrackingSession) -> dict:
            if self.wall is not None:
                return step(session)
            if self.start is None and session.schedule.policy_updates == self.first:
                torch.cuda.synchronize()
                self.origin.record()
                self.start = time.perf_counter()
            stats = step(session)
            if session.schedule.policy_updates == self.last:
                torch.cuda.synchronize()
                self.wall = time.perf_counter() - self.start
            return stats

        stack.enter_context(patch.object(TrackingSession, "update", iteration))
        self.watch(stack, TrackingSession, "collect", "collection")
        # Nested events explain collection cost, including sparse resets.
        # Their samples are per call and must not be added to collection.
        for method, label in (
            ("_advance_physics", "physics"),
            ("_initialize_episode", "reset"),
            ("policy_observation", "policy_observation"),
            ("_compute_transition", "transition"),
        ):
            self.watch(stack, MotionTrackingEnv, method, label)
        self.watch(stack, LegSeparator, "project", "leg_project")
        self.watch(stack, TrackingCollector, "prefetch", "prefetch")
        self.watch(stack, TrackingUpdates, "update_model", "fit")
        self.watch(stack, TrackingUpdates, "update_policy", "policy")
        self.watch(stack, APGActorCritic, "finish_update", "finish")
        self.watch(stack, APG, "finish_update", "actor_step")

    def report(self) -> dict:
        if self.wall is None:
            raise RuntimeError("The requested profile window did not finish")
        samples = {
            key: [begin.elapsed_time(end) for begin, end in events]
            for key, events in self.events.items()
        }
        # APGActorCritic.finish_update runs the APG optimizer before the critic.
        for name, whole, part in (
            ("imagination_backward", "policy", "finish"),
            ("critic", "finish", "actor_step"),
        ):
            samples[name] = [
                total - child
                for total, child in zip(samples[whole], samples[part], strict=True)
            ]
        del samples["finish"]

        # A collection can wait for its concurrent fit before appending.
        # Intersect the disjoint intervals within each stage. This is elapsed
        # event overlap (including waits), not the amount of time saved.
        def intervals(key: str) -> list[tuple[float, float]]:
            return [
                (self.origin.elapsed_time(a), self.origin.elapsed_time(b))
                for a, b in self.events[key]
            ]

        collection = sorted(intervals("collection") + intervals("prefetch"))

        def intersection(key: str) -> float:
            events = intervals(key)
            overlap = 0.0
            i = 0
            for begin, end in collection:
                while i < len(events) and events[i][1] <= begin:
                    i += 1
                j = i
                while j < len(events) and events[j][0] < end:
                    a, b = events[j]
                    overlap += max(0.0, min(end, b) - max(begin, a))
                    j += 1
            return overlap

        return dict(
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            threads=torch.get_num_threads(),
            warmup_updates=self.first,
            policy_updates=self.last - self.first,
            wall_s=self.wall,
            collection_fit_overlap_ms=intersection("fit"),
            collection_policy_overlap_ms=intersection("policy"),
            stage_ms={
                key: dict(
                    mean=statistics.fmean(v), median=statistics.median(v), samples=v
                )
                for key, v in samples.items()
            },
        )


class _TimedPolicy:
    """Snapshot once at the first completed policy update crossing the training budget."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.last_update = 0
        self.result: dict[str, float | int] | None = None

    def attach(self, stack: ExitStack) -> None:
        record = TrackingSession.record_step

        def observe(
            session: TrackingSession, row: dict, *args: Any, **kwargs: Any
        ) -> None:
            record(session, row, *args, **kwargs)
            if self.result is not None or row["update"] == self.last_update:
                return
            self.last_update = row["update"]
            # Recording the scalar loss already synchronizes the learner.
            now = time.perf_counter()
            elapsed = now - session.log.run_start
            if elapsed >= self.seconds:
                session.save_policy(session.output / "timed.pt")
                self.result = dict(
                    budget_s=self.seconds,
                    elapsed_s=elapsed,
                    export_s=time.perf_counter() - now,
                    update=row["update"],
                    physical_steps=row["physical_steps"],
                    imagined_steps=row["imagined_steps"],
                    wm_updates=row["wm_updates"],
                )

        stack.enter_context(patch.object(TrackingSession, "record_step", observe))


def main() -> None:
    """Profile a throwaway online run using the production training entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=70)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--updates",
        type=int,
        help="Optional full training budget including the measured window.",
    )
    parser.add_argument(
        "--snapshot-seconds",
        type=float,
        help="Export timed.pt after this many seconds from prefill, keeping the update budget.",
    )
    parser.add_argument(
        "--fixed-fit-schedule",
        action="store_true",
        help="Ignore the timed fit switch during profiling and retain the cycle schedule.",
    )
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1 or not torch.cuda.is_available():
        parser.error("Expected CUDA and positive warmup and repeat counts")
    recipe = load_config(args.config)
    if args.fixed_fit_schedule:
        flow = recipe["workflow"]
        flow.pop("wm_switch_seconds", None)
        if not flow.get("wm_switch_cycle"):
            flow.pop("wm_batches_after_switch", None)
    window = _Window(args.warmup, args.repeats)
    minimum = window.last + int(recipe["workflow"].get("lagged_actor", False))
    if args.updates is not None and args.updates < minimum:
        parser.error(
            f"At least {minimum} updates are needed to complete the requested window"
        )
    timed = None
    if args.snapshot_seconds is not None:
        if not math.isfinite(args.snapshot_seconds) or args.snapshot_seconds <= 0:
            parser.error("Expected a positive, finite snapshot budget")
        timed = _TimedPolicy(args.snapshot_seconds)
    with ExitStack() as stack:
        window.attach(stack)
        if timed:
            timed.attach(stack)
        result = train(
            recipe,
            config_path=args.config,
            output=args.output,
            corpus=args.corpus,
            # Keep the final measured cycle in steady state. The drain
            # cycle is outside both the wall timer and the CUDA events.
            updates=args.updates or minimum,
            seed=args.seed,
            evaluate_final=False,
        )
    report = window.report()
    report["execution"] = result["execution"]
    if timed:
        report["timed_policy"] = timed.result
    (args.output / "profile.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
