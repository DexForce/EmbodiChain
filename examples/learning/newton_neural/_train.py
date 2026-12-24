# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Fit an upstream state-increment checkpoint from recorded worlds."""

from __future__ import annotations

from dataclasses import asdict
from itertools import islice
import math
from pathlib import Path

import torch
from newton_neural.data import TrajectoryDataset, TrajectoryWindows
from newton_neural.evaluation import rollout_error
from newton_neural.models import NeRDBase
from newton_neural.training import LossOneStep, create_optimizer

from ._artifacts import runtime_info, split_worlds, write_report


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
    """Train a state-increment checkpoint with upstream LossOneStep + cosine LR."""
    dataset = TrajectoryDataset(output / "data")
    if not dataset.generation["complete"]:
        raise ValueError("Training requires a complete recording")
    train_end, test_start = split_worlds(dataset.world_count)
    model = NeRDBase.load(output / "untrained.pt", device=device).train()
    model.metadata["test_world_start"] = test_start
    train_windows = TrajectoryWindows(
        dataset, length=16, device=device, worlds=slice(train_end)
    )
    validation = TrajectoryWindows(
        dataset, length=16, device=device, worlds=slice(train_end, test_start)
    )
    if not len(train_windows):
        raise ValueError("The training worlds have no valid 16-step windows")
    batch_size = min(batch_size, len(train_windows))
    torch.manual_seed(seed)
    model.fit_normalization(islice(train_windows.loader(batch_size), 128))

    loss_func = LossOneStep(noise=noise)
    if compile_loss and torch.device(device).type == "cuda":
        loss_func.compile()
    optimizer = create_optimizer(model, lr=learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates)

    best = math.inf
    checkpoint = output / "model.pt"
    temporary = output / "model.pending.pt"
    stats = []
    for update, batch in enumerate(
        islice(train_windows.loader(batch_size, epochs=None), updates),
        start=1,
    ):
        optimizer.zero_grad()
        loss = loss_func(model, batch)
        loss.backward()
        optimizer.step()
        schedule.step()
        if update % 500 and update != updates:
            continue
        train_loss = float(loss.detach())
        model.eval()
        metrics = rollout_error(
            model, validation, horizons=(16,), rollout_count=256, compile=False
        )[16]
        if not math.isfinite(train_loss) or not math.isfinite(metrics.nrmse):
            raise RuntimeError(f"Newton Neural training diverged at update {update}")
        stats.append(
            {
                "update": update,
                "training_loss": train_loss,
                "validation": asdict(metrics),
            }
        )
        if metrics.nrmse < best:
            model.save(temporary)
            best = metrics.nrmse
        model.train()
        print(
            f"update={update} loss={train_loss:.5f} validation_nrmse={metrics.nrmse:.5f}",
            flush=True,
        )
    temporary.replace(checkpoint)
    write_report(
        output / "train.json",
        {
            "seed": seed,
            "updates": updates,
            "batch_size": batch_size,
            "noise": noise,
            "learning_rate": learning_rate,
            "train_worlds": [0, train_end],
            "validation_worlds": [train_end, test_start],
            "test_world_start": test_start,
            "history": stats,
            "runtime": runtime_info(device),
        },
    )
