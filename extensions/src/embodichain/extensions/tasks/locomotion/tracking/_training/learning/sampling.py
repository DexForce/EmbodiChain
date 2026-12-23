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

from __future__ import annotations

from typing import Any

import torch

from embodichain.extensions.models.dynamics.rwm import TransitionReplay
from embodichain.utils.cuda_graph import CUDAGraphCallable
from .symmetry import Mirror

__all__: list[str] = []


def tilted_frames(motion: Any, lead: int = 50) -> torch.Tensor:
    """Prefer a reference with Rzz < 0.3 up to one second ahead, within clip."""
    frame = torch.arange(motion.num_frames, device=motion.device)
    tilted = motion.frame(frame)["rot"][:, 2, 2] < 0.3
    end = torch.minimum(frame + lead + 1, motion.ends[motion.clip_ids(frame)])
    cumulative = torch.nn.functional.pad(tilted.long().cumsum(0), (1, 0))
    return cumulative[end] > cumulative[:-1]


class WindowGraph:
    """Capture fixed-size filtering and reflection without changing the replay draws."""

    def __init__(
        self,
        replay: TransitionReplay,
        batch: int,
        horizon: int,
        *,
        mirror: Mirror,
        priority: torch.Tensor | None,
        hard: int,
        flip: int,
    ) -> None:
        self.buf = r = replay
        self.batch = batch
        self.steps = torch.arange(horizon, device=r.device)
        self.hard = hard
        self.priority = priority
        self.flip = flip
        self.mirror = mirror
        self.horizon = horizon
        self.count = batch * (8 if self.hard else 4)
        self.filter = CUDAGraphCallable(
            self._filter, device=r.device, use_capture_guards=False, clone_outputs=False
        )
        self.fetch = CUDAGraphCallable(
            self._fetch, device=r.device, use_capture_guards=False, clone_outputs=False
        )

    def _filter(
        self, rows: torch.Tensor, envs: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        rows = (rows[:, None] + self.steps) % self.buf.capacity
        good = self.buf._intact_windows(
            rows, envs, consecutive_frames="usable" not in self.buf.extra_fields
        )
        if self.hard:
            # Stable partitions: uniform prefix, preferred remainder, ordinary remainder, invalid.
            first = good.cumsum(0, dtype=torch.int32) <= self.batch - self.hard
            tilted = self.priority[self.buf._data["frame"][rows[:, 0], envs]]
            rank = torch.where(good, (~first).int() * (2 - tilted.int()), 3)
            index = rank.argsort(stable=True)[: self.batch]
            enough = good[index[-1:]].all()
        else:
            index = torch.nonzero_static(good, size=self.batch).flatten()
            enough = index[-1] >= 0
        return rows[index], envs[index], enough

    def _fetch(
        self, rows: torch.Tensor, envs: torch.Tensor, order: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if self.hard:
            rows, envs = rows[order], envs[order]
        data = self.buf._gather_complete(rows, envs)
        self.mirror.augment(data, self.flip)
        return data

    def __call__(self, batch: int, horizon: int) -> dict[str, torch.Tensor]:
        r = self.buf
        if (batch, horizon) != (self.batch, self.horizon) or r.size < horizon:
            raise ValueError("Expected fixed complete replay windows")
        for _ in range(4):
            starts = r._draw(self.count, r.size - horizon + 1, None)
            envs = r._draw(self.count, r.num_envs, None)
            rows, columns, ok = self.filter(starts.add_(r.cursor - r.size), envs)
            if bool(ok):
                order = (
                    torch.randperm(batch, generator=r.generator, device=r.device)
                    if self.hard
                    else self.steps
                )
                return self.fetch(rows, columns, order)
        raise RuntimeError("Insufficient intact model replay windows")
