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

"""Summarize the trainer's TensorBoard log of training runs.

Per run: the steps per second of the training phase (steps between the first
and the last log line divided by the wall time between them, so start-up and
compilation are left out), the number of skipped updates, the largest share of
non-finite action gradients, and the size of the action gradient before
clipping (the range that holds 80% of the updates and the largest value).
``collect_run`` stores the result of :func:`summarize_files` in the run record
as ``trainer_log``.

Run: python -m scripts.benchmark.rl.training_runs.tb_summary <log dir> [<log dir> ...]
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
import json
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["main", "summarize_files"]

_SPS = "charts/SPS"
_SKIPPED = "train/num_skipped_updates"
_NONFINITE = "train/action_adjoint_nonfinite_fraction"
_CLIPPED = "train/action_adjoint_clipped_fraction"
_MEAN_NORM = "train/action_adjoint_preclip_mean_norm"
_MAX_NORM = "train/action_adjoint_preclip_max_norm"
_TRAINER_EVAL = "eval/success_rate"


def _read_scalars(
    events: Path, upto_step: int | None
) -> dict[str, list[tuple[float, int, float]]]:
    """Return ``{tag: [(wall_time, step, value), ...]}`` of one event file."""
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    accumulator = EventAccumulator(str(events), size_guidance={"scalars": 0})
    accumulator.Reload()
    return {
        tag: [
            (event.wall_time, int(event.step), float(event.value))
            for event in accumulator.Scalars(tag)
            if upto_step is None or event.step <= upto_step
        ]
        for tag in accumulator.Tags()["scalars"]
    }


def _summarize_process(
    scalars: dict[str, list[tuple[float, int, float]]],
) -> dict[str, Any] | None:
    """Summarize the log of one training process, or ``None`` if it is too short."""
    sps = scalars.get(_SPS) or []
    if len(sps) < 2:
        return None

    def reduce(tag: str, how: Callable[[list[float]], float]) -> float | None:
        values = [value for _, _, value in scalars.get(tag) or []]
        return float(how(values)) if values else None

    return {
        "first_time": sps[0][0],
        "first_step": sps[0][1],
        "last_step": sps[-1][1],
        "log_seconds": sps[-1][0] - sps[0][0],
        "skipped": reduce(_SKIPPED, lambda values: values[-1]),
        "nonfinite": reduce(_NONFINITE, max),
        "clipped": reduce(_CLIPPED, max),
        "grad_p10": reduce(_MEAN_NORM, lambda values: np.percentile(values, 10)),
        "grad_p90": reduce(_MEAN_NORM, lambda values: np.percentile(values, 90)),
        "grad_max": reduce(_MAX_NORM, max),
        "trainer_tests": len(scalars.get(_TRAINER_EVAL) or []),
    }


def summarize_files(
    files: Iterable[str | Path], upto_step: int | None = None
) -> dict[str, Any]:
    """Summarize one training run from its TensorBoard event files.

    A resumed run has one event file per training process; they are merged.

    Args:
        files: Event files of the run.
        upto_step: Leave out log lines after this step. A run that is stopped
            after passing trains a little further while its last checkpoints
            are being evaluated; those updates are not part of the run.

    Returns:
        ``segments`` (processes with a usable log), ``steps`` and ``seconds``
        between the first and last log line of every process, ``sps``,
        ``trainer_tests`` (in-trainer evaluations), ``skipped`` updates,
        the largest ``nonfinite`` and ``clipped`` gradient fractions and the
        pre-clip gradient norm ``grad_p10`` / ``grad_p90`` / ``grad_max``.
        Empty when no process logged at least two updates.
    """
    parts = [
        part
        for events in files
        if (part := _summarize_process(_read_scalars(Path(events), upto_step)))
        is not None
    ]
    if not parts:
        return {}
    # In the order the processes ran, whatever their directories are called.
    parts.sort(key=lambda part: part["first_time"])
    steps = sum(part["last_step"] - part["first_step"] for part in parts)
    seconds = sum(part["log_seconds"] for part in parts)
    merged: dict[str, Any] = {
        "segments": len(parts),
        "steps": steps,
        "seconds": seconds,
        "sps": steps / seconds if seconds > 0 else None,
        "trainer_tests": sum(part["trainer_tests"] for part in parts),
    }
    # The skipped-update counter is cumulative and restored on resume, so the
    # last process holds the total of the run.
    reducers: dict[str, Callable[[list[float]], float]] = {
        "skipped": lambda values: values[-1],
        "nonfinite": max,
        "clipped": max,
        "grad_p10": min,
        "grad_p90": max,
        "grad_max": max,
    }
    for key, how in reducers.items():
        values = [part[key] for part in parts]
        merged[key] = None if any(v is None for v in values) else how(values)
    return merged


def main(argv: Sequence[str] | None = None) -> int:
    """Print the summary of every given log directory as one JSON object."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("log_dirs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    result = {
        str(directory): summarize_files(directory.rglob("events.out.tfevents*"))
        for directory in args.log_dirs
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
