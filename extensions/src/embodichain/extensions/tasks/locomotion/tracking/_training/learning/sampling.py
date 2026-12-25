# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import torch

from embodichain.extensions.models.dynamics.rwm import TransitionReplay
from embodichain.utils.cuda_graph import CUDAGraphCallable
from .symmetry import Mirror

__all__: list[str] = []


def tilted_frames(motion: Any, lookahead: int, threshold: float) -> torch.Tensor:
    """Mark frames whose within-clip lookahead contains a tilted reference."""
    frame = torch.arange(motion.num_frames, device=motion.device)
    tilted = motion.frame(frame)["rot"][:, 2, 2] < threshold
    end = torch.minimum(frame + lookahead + 1, motion.ends[motion.clip_ids(frame)])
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
        mirror: Mirror | None,
        priority: torch.Tensor | None,
        hard: int,
        flip: int,
    ) -> None:
        self.sampler = replay.window_sampler(
            batch,
            horizon,
            preferred_frames=priority,
            preferred_count=hard,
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

    @property
    def graph_status(self) -> str:
        """Require capture of both selection and data gathering."""
        if self.filter.is_captured and self.fetch.is_captured:
            return "cuda_graph"
        return "eager (warming up)"

    def _fetch(
        self, rows: torch.Tensor, envs: torch.Tensor, order: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        data = self.sampler.fetch(rows, envs, order)
        if self.flip:
            self.mirror.augment(data, self.flip)
        return data

    def __call__(self, batch: int, horizon: int) -> dict[str, torch.Tensor]:
        if (batch, horizon) != (self.sampler.batch, self.sampler.horizon):
            raise ValueError("Expected fixed complete replay windows")
        return self.sampler.sample(self.filter, self.fetch)
