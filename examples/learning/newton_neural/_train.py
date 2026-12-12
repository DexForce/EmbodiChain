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

"""Fit a state-increment checkpoint from independent recorded worlds."""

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


def _episode_start_weights(windows: TrajectoryWindows, fraction: float) -> torch.Tensor:
    starts = windows.episode_start
    count = int(starts.sum())
    if not 0 < count < len(windows):
        raise ValueError(
            "Weighted training requires both initial and continuing windows"
        )
    return torch.where(
        starts, fraction / count, (1 - fraction) / (len(windows) - count)
    )


def train(
    output: Path,
    *,
    device: str,
    updates: int,
    batch_size: int,
    seed: int,
    episode_start_fraction: float = 0.0,
) -> None:
    if not 0 <= episode_start_fraction < 1:
        raise ValueError("episode_start_fraction must be in [0, 1)")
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
    weights = None
    if episode_start_fraction:
        weights = _episode_start_weights(train_windows, episode_start_fraction)
    loss_func = LossOneStep(noise=0.05)
    optimizer = create_optimizer(model)
    best = math.inf
    checkpoint = output / "model.pt"
    temporary = output / "model.pending.pt"
    stats = []
    for update, batch in enumerate(
        islice(train_windows.loader(batch_size, epochs=None, weights=weights), updates),
        start=1,
    ):
        optimizer.zero_grad()
        loss = loss_func(model, batch)
        loss.backward()
        optimizer.step()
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
            "train_worlds": [0, train_end],
            "validation_worlds": [train_end, test_start],
            "test_world_start": test_start,
            "episode_start_fraction": episode_start_fraction,
            "history": stats,
            "runtime": runtime_info(device),
        },
    )
