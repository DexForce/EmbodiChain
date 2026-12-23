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

from embodichain.learning.rl.checkpoint import _atomic_write
from embodichain.learning.rl.policy_evaluation.manifest import write_run_manifest

__all__: list[str] = []


class TrackingRun(Protocol):
    """A native tracking iteration and its simulator-specific persistence hooks."""

    method: str
    trainer: DifferentiableTrainer
    best: tuple | None
    training_s: float

    @property
    def index(self) -> int: ...
    def update(self) -> dict: ...
    def record_step(self, record: dict, stream: TextIO, *, final: bool) -> None: ...
    def snapshot(self) -> dict: ...
    def checkpoint(self, path: Path) -> None: ...
    def evaluate(self, label: str, cap: int | None) -> dict: ...


def save_json(path: Path, value: dict) -> None:
    data = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    _atomic_write(path, lambda stream: stream.write(data))


def save_weights(path: Path, state: dict) -> None:
    _atomic_write(path, lambda stream: torch.save(state, stream))


def _score(metrics: dict) -> tuple:
    if "qualified" in metrics:
        # Rank qualification ahead of returns for deployments with contact checks.
        return tuple(
            metrics[k]
            for k in ("qualified", "complete", "coverage", "passed", "solved")
        ) + (
            -metrics["head"],
            metrics["reward"],
        )
    return metrics["complete"], metrics["coverage"], metrics["reward"]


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

    _atomic_write(path, copy_prefix)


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
) -> dict[str, Any]:
    """Count physical collections even when a backend groups multiple steps."""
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
            session.record_step(record, stream, final=i == target)
            due = (
                i == first_eval
                or (eval_every and i % eval_every == 0)
                or (evaluate_final and i == target)
            )
            if due or i == target or (save_every and i % save_every == 0):
                # The evaluator can fail independently of the completed update.
                stream.flush()
                save_progress()
                save_weights(output / "last.pt", session.snapshot())
            if due:
                report = session.evaluate(str(i), cap)
                review = report["metrics"]
                report.update(method=session.method, iteration=i, update=update)
                save_json(output / f"eval_{update:06d}.json", report)
                score = _score(review)
                if session.best is None or score > session.best:
                    session.best = score
                    save_weights(best, session.snapshot())
                    # Persist the new best score for subsequent resumes.
                    save_progress()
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
        run_dir=str(output),
        latest_checkpoint_path=str(latest),
        best_checkpoint_path=str(best) if best.is_file() else None,
    )
    return result
