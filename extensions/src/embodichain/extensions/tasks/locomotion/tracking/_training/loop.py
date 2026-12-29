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

"""Shared run lifecycle for online motion tracking."""

from __future__ import annotations

from collections.abc import Callable
import json
import math
from pathlib import Path
import time
from typing import Any, Protocol, TextIO

from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainer

import torch

from embodichain.learning.checkpoint import atomic_write
from embodichain.learning.rl.policy_evaluation.manifest import write_run_manifest

from .._storage.checkpoint import save_weights
from ..evaluation.protocol import checkpoint_rank

__all__: list[str] = []


class TrackingRun(Protocol):
    """A native tracking iteration and its simulator-specific persistence hooks."""

    method: str
    trainer: DifferentiableTrainer
    best: tuple | None
    training_s: float

    @property
    def pending_collections(self) -> int: ...
    @property
    def index(self) -> int: ...
    def update(self) -> dict: ...
    def record_step(self, record: dict, stream: TextIO, *, final: bool) -> None: ...
    def snapshot(self) -> dict: ...
    def checkpoint(self, path: Path) -> None: ...
    def evaluate(self, label: str, cap: int | None) -> dict: ...


def save_json(path: Path, value: dict) -> None:
    data = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    atomic_write(path, lambda stream: stream.write(data))


def _trim_metrics(path: Path, iteration: int) -> None:
    """Recover a committed prefix after interruption between log and checkpoint."""
    if not path.exists():
        return

    def copy_prefix(stream: Any) -> None:
        previous = None
        with path.open("rb") as src:
            for line in src:
                try:
                    entry = json.loads(line)
                except ValueError:
                    if src.read(1):
                        raise
                    break  # Partial final line.
                i = entry["iteration"]
                if i > iteration:
                    break
                if entry["phase"] == "online":
                    if (
                        previous is not None
                        and i != previous + entry["collections_this_step"]
                    ):
                        raise ValueError(
                            "Metrics do not match the saved iteration prefix"
                        )
                    previous = i
                stream.write(line if line.endswith(b"\n") else line + b"\n")
        if previous is not None and previous != iteration:
            raise ValueError("Metrics stop before the saved iteration")

    atomic_write(path, copy_prefix)


def run_loop(
    session: TrackingRun,
    output: Path,
    recipe: dict,
    *,
    target: int,
    save_every: int,
    eval_every: int,
    evaluate_final: bool,
    cap: int | None,
    initial_eval: bool = False,
    first_eval: int | None = None,
    prepare_online: Callable[[], None] | None = None,
    started_at: float | None = None,
    max_wall_seconds: float | None = None,
) -> dict[str, Any]:
    """Count physical collections independently of the policy update rate."""
    started_at = time.perf_counter() if started_at is None else started_at
    deadline = (
        started_at + max_wall_seconds if max_wall_seconds is not None else math.inf
    )
    export_seconds = 0.0
    # Timed hand-ins need one more complete collection and a durable policy.
    # Track the recent slowest step, excluding occasional full-library screens.
    step_reserve = 0.0
    export_reserve = 3.0
    config = output / "configs" / "train.json"
    config.parent.mkdir(exist_ok=True)
    latest = output / "latest.pt"
    best = output / "best.pt"
    log = output / "metrics.jsonl"
    if session.index >= target:
        raise ValueError(
            f"Target {target} must exceed the restored iteration {session.index}"
        )
    if session.index:
        _trim_metrics(log, session.index)
    # Log construction and replay refill before the first online update.
    if prepare_online is not None:
        prepare_online()
    save_json(config, recipe)

    def save_progress() -> None:
        session.checkpoint(latest)
        write_run_manifest(
            output,
            train_config=config,
            latest_checkpoint=latest,
            best_checkpoint=best if best.is_file() else None,
        )

    def budget_spent() -> bool:
        return (
            max_wall_seconds is not None
            and time.perf_counter() + max(5.0, 1.5 * step_reserve) + export_reserve
            >= deadline
        )

    review = None
    if initial_eval and session.index == 0:
        session.evaluate("initial", cap)
    with log.open("a", encoding="utf-8") as stream:
        while session.index < target:
            start = time.perf_counter()
            previous = session.index
            metrics = session.update()
            elapsed = time.perf_counter() - start
            session.training_s += elapsed
            i = session.index
            update = session.trainer.num_updates
            record = {
                k: (
                    int(v)
                    if k in ("physical_steps", "imagined_steps", "wm_updates")
                    else float(v)
                )
                for k, v in metrics.items()
            }
            if not all(math.isfinite(v) for v in record.values()) or any(
                value
                for k, value in record.items()
                if k.endswith(
                    (
                        "skipped_update",
                        "critic_skipped_updates",
                        "action_adjoint_nonfinite_fraction",
                    )
                )
            ):
                raise FloatingPointError(f"Unhealthy tracking step: {record}")
            record.update(
                method=session.method,
                phase="online",
                iteration=i,
                collections_this_step=i - previous,
                update=update,
                seconds=elapsed,
                training_s=session.training_s,
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
            if max_wall_seconds is not None:
                step_reserve = max(step_reserve * 0.99, min(elapsed, 5.0))
            final = i == target or (not session.pending_collections and budget_spent())
            session.record_step(record, stream, final=final)
            due = (
                i == first_eval
                or (eval_every and i % eval_every == 0)
                or (evaluate_final and final)
            )
            saved = due or final or (save_every and i % save_every == 0)
            if saved:
                # The evaluator can fail independently of the completed update.
                stream.flush()
                export_start = time.perf_counter()
                save_weights(output / "last.pt", session.snapshot())
                committed = time.perf_counter()
                export_seconds = committed - started_at
                export_reserve = max(export_reserve, 1.5 * (committed - export_start))
                # A full training checkpoint can take many seconds to write. It
                # remains available for resume but is not the policy hand-in.
                save_progress()
                if not final and budget_spent():
                    final = True
                    due = due or evaluate_final
            if due:
                report = session.evaluate(str(i), cap)
                review = report["metrics"]
                report.update(method=session.method, iteration=i, update=update)
                save_json(output / f"eval_{i:06d}.json", report)
                eligible = (
                    report.get("evaluation_role", "validation") == "validation"
                    and "generalization" not in report
                    and not review["invalid"]
                )
                score = checkpoint_rank(review) if eligible else None
                if score is not None and (session.best is None or score > session.best):
                    session.best = score
                    save_weights(best, session.snapshot())
                    # Persist the new best score for subsequent resumes.
                    save_progress()
            # Scoring or writing a periodic checkpoint may have consumed
            # the remaining budget. Keep the committed policy in that case.
            if final or (due and budget_spent()):
                break
    result = {
        k: record[k]
        for k in (
            "method",
            "iteration",
            "update",
            "physical_steps",
            "imagined_steps",
            "wm_updates",
            "training_s",
        )
    }
    result.update(
        evaluation=review,
        wall_seconds_to_export=export_seconds,
        wall_budget_seconds=max_wall_seconds,
        budget_overrun_seconds=(
            max(0.0, export_seconds - max_wall_seconds)
            if max_wall_seconds is not None
            else None
        ),
        run_dir=str(output),
        latest_checkpoint_path=str(latest),
        best_checkpoint_path=str(best) if best.is_file() else None,
    )
    return result
