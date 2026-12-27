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
    # Include the lookahead halo in each block, then clamp at clip boundaries.
    # Gathering every reference state at once would duplicate the whole library.
    result = torch.empty(motion.num_frames, dtype=torch.bool, device=motion.device)
    block = 65536
    for start in range(0, motion.num_frames, block):
        stop = min(start + block, motion.num_frames)
        frame = torch.arange(
            start, min(stop + lookahead, motion.num_frames), device=motion.device
        )
        tilted = motion.frame(frame)["rot"][:, 2, 2] < threshold
        here = frame[: stop - start]
        end = torch.minimum(here + lookahead + 1, motion.ends[motion.clip_ids(here)])
        cumulative = torch.nn.functional.pad(tilted.long().cumsum(0), (1, 0))
        result[start:stop] = cumulative[end - start] > cumulative[: stop - start]
    return result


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
        capture: bool = True,
        reserve: bool = False,
    ) -> None:
        self.sampler = replay.window_sampler(
            batch,
            horizon,
            preferred_frames=priority,
            preferred_count=hard,
        )
        self.flip = flip
        self.mirror = mirror
        self.uniform = batch - hard if reserve and hard else 0
        self.capture = capture
        if not capture:
            self.filter = self.sampler.select
            self.fetch = self._fetch
            return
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
        if not self.capture:
            return "eager"
        if self.filter.is_captured and self.fetch.is_captured:
            return "cuda_graph"
        return "eager (warming up)"

    def _fetch(
        self, rows: torch.Tensor, envs: torch.Tensor, order: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        data = self.sampler.fetch(rows, envs, order)
        if self.uniform:
            # Selection places uniform windows first. Track those destinations
            # through the replay shuffle so the archive cannot replace hard rows.
            data["uniform_rows"] = torch.nonzero_static(
                order < self.uniform, size=self.uniform
            ).flatten()
        if self.flip:
            self.mirror.augment(data, self.flip)
        return data

    def __call__(self) -> dict[str, torch.Tensor]:
        return self.sampler.sample(self.filter, self.fetch)
