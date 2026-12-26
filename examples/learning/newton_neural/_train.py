# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Fit an upstream FlashNeRD checkpoint from recorded trajectory shards."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from itertools import islice
import math
from pathlib import Path
import time
from typing import Any

import torch
from newton_neural.data import TrajectoryDataset, TrajectoryWindows
from newton_neural.evaluation import rollout_error
from newton_neural.models import NeRDBase
from newton_neural.training import LossOneStep, create_optimizer

from ._artifacts import runtime_info, split_worlds, write_report

__all__ = ["fit_flash_nerd", "train"]


def fit_flash_nerd(
    output: Path,
    *,
    device: str,
    updates: int,
    batch_size: int,
    seed: int,
    window_length: int = 16,
    noise: float = 0.1,
    learning_rate: float = 2e-3,
    compile_loss: bool = False,
    eval_every: int = 500,
    val_horizons: Sequence[int] = (16,),
    val_rollout_count: int = 256,
    test_horizons: Sequence[int] = (),
    test_rollout_count: int = 512,
    split_group_size: int = 1,
    log_prefix: str = "",
) -> dict[str, Any]:
    """Train a state-increment FlashNeRD checkpoint with LossOneStep + cosine LR."""
    if updates <= 0:
        raise ValueError("updates must be positive")
    dataset = TrajectoryDataset(output / "data")
    if not dataset.generation.get("complete"):
        raise ValueError("Training requires a complete TrajectoryDataset recording")
    train_end, test_start = split_worlds(
        dataset.world_count, group_size=split_group_size
    )
    model = NeRDBase.load(output / "untrained.pt", device=device).train()
    model.metadata["test_world_start"] = test_start

    train_windows = TrajectoryWindows(
        dataset, length=window_length, device=device, worlds=slice(train_end)
    )
    val_windows = TrajectoryWindows(
        dataset,
        length=window_length,
        device=device,
        worlds=slice(train_end, test_start),
    )
    if not len(train_windows):
        raise ValueError(
            f"The training worlds have no valid {window_length}-step windows"
        )
    eff_batch = min(batch_size, len(train_windows))
    torch.manual_seed(seed)
    model.fit_normalization(islice(train_windows.loader(eff_batch), 128))

    loss_func = LossOneStep(noise=noise)
    if compile_loss and torch.device(device).type == "cuda":
        loss_func.compile()
    optimizer = create_optimizer(model, lr=learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates)

    horizons = tuple(val_horizons)
    select_horizon = max(horizons)
    best_nrmse = math.inf
    checkpoint = output / "model.pt"
    pending = output / "model.pending.pt"
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for update, batch in enumerate(
        islice(train_windows.loader(eff_batch, epochs=None), updates),
        start=1,
    ):
        optimizer.zero_grad()
        loss = loss_func(model, batch)
        loss.backward()
        optimizer.step()
        schedule.step()
        if update % eval_every and update != updates:
            continue
        train_loss = float(loss.detach())
        model.eval()
        val_metrics = rollout_error(
            model,
            val_windows,
            horizons=horizons,
            rollout_count=val_rollout_count,
            compile=False,
        )
        select_nrmse = float(val_metrics[select_horizon].nrmse)
        if not math.isfinite(train_loss) or not math.isfinite(select_nrmse):
            raise RuntimeError(f"Newton Neural training diverged at update {update}")
        entry: dict[str, Any] = {
            "update": update,
            "train_loss": train_loss,
            "validation": asdict(val_metrics[select_horizon]),
            "val_by_horizon": {str(h): asdict(m) for h, m in val_metrics.items()},
        }
        history.append(entry)
        if select_nrmse < best_nrmse:
            model.save(pending)
            best_nrmse = select_nrmse
        model.train()
        prefix = f"[{log_prefix}] " if log_prefix else ""
        horizon_summary = " ".join(
            f"val_nrmse@{h}={float(val_metrics[h].nrmse):.4f}" for h in horizons
        )
        print(
            f"{prefix}update={update}/{updates} loss={train_loss:.5f} {horizon_summary}",
            flush=True,
        )

    pending.replace(checkpoint)
    wall_s = time.perf_counter() - t0
    summary: dict[str, Any] = {
        "seed": seed,
        "updates": updates,
        "batch_size": eff_batch,
        "window_length": window_length,
        "noise": noise,
        "learning_rate": learning_rate,
        "train_worlds": [0, train_end],
        "validation_worlds": [train_end, test_start],
        "test_world_start": test_start,
        "split_group_size": split_group_size,
        "train_windows": len(train_windows),
        "val_windows": len(val_windows),
        "best_val_nrmse": best_nrmse,
        "train_wall_s": round(wall_s, 2),
        "checkpoint": str(checkpoint.resolve()),
        "history": history,
        "runtime": runtime_info(device),
    }
    if test_horizons:
        test_len = max(test_horizons)
        test_windows = TrajectoryWindows(
            dataset,
            length=test_len,
            device=device,
            worlds=slice(test_start, dataset.world_count),
        )
        best_model = NeRDBase.load(checkpoint, device=device).eval()
        test_metrics = rollout_error(
            best_model,
            test_windows,
            horizons=tuple(test_horizons),
            rollout_count=test_rollout_count,
            compile=False,
        )
        summary["test_windows"] = len(test_windows)
        summary["test_open_loop"] = {str(h): asdict(m) for h, m in test_metrics.items()}
    return summary


def train(
    output: Path,
    *,
    device: str,
    updates: int,
    batch_size: int,
    seed: int,
    noise: float = 0.1,
    learning_rate: float = 2e-3,
    compile_loss: bool = False,
) -> None:
    """Train a Cartpole/Ant reference checkpoint and save ``train.json``."""
    report = fit_flash_nerd(
        output,
        device=device,
        updates=updates,
        batch_size=batch_size,
        seed=seed,
        noise=noise,
        learning_rate=learning_rate,
        compile_loss=compile_loss,
        eval_every=500,
        val_horizons=(16,),
        val_rollout_count=256,
    )
    write_report(output / "train.json", report)
