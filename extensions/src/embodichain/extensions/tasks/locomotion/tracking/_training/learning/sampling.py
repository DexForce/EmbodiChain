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
        consecutive_frames: bool,
    ) -> None:
        self.sampler = replay.window_sampler(
            batch,
            horizon,
            preferred_frames=priority,
            preferred_count=hard,
            consecutive_frames=consecutive_frames,
        )
        self.flip = flip
        self.mirror = mirror
        self.filter = CUDAGraphCallable(
            self.sampler.select,
            device=replay.device,
            use_capture_guards=False,
            clone_outputs=False,
        )
        self.fetch = CUDAGraphCallable(
            self._fetch,
            device=replay.device,
            use_capture_guards=False,
            clone_outputs=False,
        )

    def _fetch(
        self, rows: torch.Tensor, envs: torch.Tensor, order: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        data = self.sampler.fetch(rows, envs, order)
        self.mirror.augment(data, self.flip)
        return data

    def __call__(self, batch: int, horizon: int) -> dict[str, torch.Tensor]:
        if (batch, horizon) != (self.sampler.batch, self.sampler.horizon):
            raise ValueError("Expected fixed complete replay windows")
        return self.sampler.sample(self.filter, self.fetch)
