# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Opt-in CUDA timing and fixed-input probes for the five actor-fit controls."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ..algorithms.targets import ActionTargets

__all__ = ["FitProbe", "fit_quality", "sampling_seed"]


def sampling_seed(seed: int, update: int) -> int:
    """Derive the row-selection seed independently of the policy RNG.

    Args:
        seed: Training seed.
        update: One-based rollout index.

    Returns:
        The seed shared by the matching minibatch experiments.
    """
    return 1_000_000 + 10_000 * seed + update


@torch.no_grad()
def fit_quality(
    targets: ActionTargets, after: Tensor, indices: list[Tensor]
) -> dict[str, float]:
    """Sum weighted errors on the complete window and its two row partitions.

    Args:
        targets: Fixed means, targets and validity mask.
        after: Actor means on the same inputs after fitting.
        indices: All sampled row indices. An empty list means full-batch fits.

    Returns:
        Unique row count and weighted sums before and after the update.
    """
    weights = targets.weights
    seen = torch.ones_like(weights)
    if indices:
        seen.zero_().index_fill_(0, torch.cat(indices), 1.0)
    before = (targets.base - targets.actions).square().mean(-1)
    post = (after - targets.actions).square().mean(-1)
    move = (after - targets.base).square().mean(-1)
    totals = {"unique": seen.sum()}
    for name, mask in (
        ("seen", seen),
        ("unseen", 1.0 - seen),
        ("all", torch.ones_like(seen)),
    ):
        w = weights * mask
        totals.update(
            {
                f"{name}_n": w.sum(),
                f"{name}_before": (w * before).sum(),
                f"{name}_after": (w * post).sum(),
                f"{name}_move": (w * move).sum(),
            }
        )
    return dict(zip(totals, torch.stack(list(totals.values())).tolist(), strict=True))


class FitProbe:
    """Measure one run without sharing CUDA events or sampling state across runs.

    Args:
        path: Fresh JSONL destination under the current run.
        steps: Number of actor fit attempts per window.
        device: Actor CUDA device.
    """

    def __init__(self, path: Path, steps: int, device: torch.device) -> None:
        self.path = path
        self._rng = torch.cuda.default_generators[
            torch.cuda.current_device() if device.index is None else device.index
        ]
        self._events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        self._detail = [
            [torch.cuda.Event(enable_timing=True) for _ in range(6)]
            for _ in range(steps)
        ]
        self._rows: list[Tensor] = []

    def begin(self, update: int) -> None:
        """Start a window and choose whether it needs a full-batch probe.

        Args:
            update: One-based rollout index.
        """
        self._start = time.perf_counter()
        self._update = update
        self.inspect = update == 1 or update % 30 == 0
        self._rows.clear()
        self._events[0].record()

    def mark(self, index: int) -> None:
        """Record a stage boundary on the current stream.

        Args:
            index: One after replay, two before fitting, three after fitting.
        """
        if index == 2:
            self._offset = self._rng.get_offset()
        self._events[index].record()
        if index == 3 and self._rng.get_offset() != self._offset:
            raise RuntimeError("Actor fitting consumed the default CUDA random stream.")

    def measure(self, step: int, boundary: int, indices: Tensor | None) -> None:
        """Record a regression phase and retain sampled rows until evaluation.

        Args:
            step: Zero-based regression attempt.
            boundary: Index of the start or one of the five phase ends.
            indices: Row addresses at the end of sampling.
        """
        if indices is not None:
            self._rows.append(indices)
        self._detail[step][boundary].record()

    @torch.no_grad()
    def finish(
        self,
        metrics: dict[str, float],
        targets: ActionTargets,
        predict: Callable[[], Tensor],
    ) -> None:
        """Write window costs, update counters and optional target errors.

        Args:
            metrics: Actor and critic measurements for this window.
            targets: States of the target batch before fitting.
            predict: Re-evaluate means on the original normalized inputs.
        """
        self._events[-1].record()
        self._events[-1].synchronize()
        keys = ("graph_ms", "target_ms", "fit_ms", "rest_ms")
        costs = [a.elapsed_time(b) for a, b in zip(self._events, self._events[1:])]
        record: dict[str, Any] = dict(zip(keys, costs, strict=True))
        record.update(
            step=self._update,
            steps=int(metrics["actual_fit_steps"]),
            offset=self._offset,
            host_ms=(time.perf_counter() - self._start) * 1000,
        )
        for key in (
            "loss",
            "grad_norm",
            "target_mse_loss",
            "target_grad_rms",
            "target_step_rms",
            "target_live_fraction",
            "skipped_update",
            "learning_rate",
            "action_adjoint_clipped_fraction",
            "critic_updates",
            "critic_skipped_updates",
        ):
            value = metrics.get(key, 0.0)
            record[key] = value if math.isfinite(value) else None
        start = time.perf_counter()
        if self.inspect and record["steps"] == len(self._detail):
            labels = ("index_ms", "gather_ms", "backward_ms", "norm_wait_ms", "adam_ms")
            record["costs"] = [
                {
                    k: a.elapsed_time(b)
                    for k, a, b in zip(labels, row[:-1], row[1:], strict=True)
                }
                for row in self._detail
            ]
            record["quality"] = fit_quality(targets, predict(), self._rows)
        record["probe_ms"] = (time.perf_counter() - start) * 1000
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
