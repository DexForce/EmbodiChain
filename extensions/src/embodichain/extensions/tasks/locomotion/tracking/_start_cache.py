# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Bounded state snapshots for physical recovery and actor imagination."""

from __future__ import annotations

import torch

from embodichain.data_pipeline.datasets.motion import MotionLibrary, MotionStartSampler
from embodichain.extensions.models.dynamics.rwm.robot_state import (
    pack_robot_state,
    unpack_robot_state,
)

__all__: list[str] = []


class StartCache:
    """Store complete starts in one aligned payload. Only occupied slots persist."""

    def __init__(
        self,
        capacity: int,
        motion: MotionLibrary,
        history_shape: tuple[int, int],
        *,
        dof: int,
        context_dim: int,
        rank_dtype: torch.dtype,
        scratch: int = 0,
    ) -> None:
        self.motion, self.capacity = motion, capacity
        self.shape = history_shape
        self.widths = (
            18 + 2 * dof,
            dof,
            context_dim,
            history_shape[0] * history_shape[1],
        )
        self.winner = motion.starts.new_empty(capacity)
        self.frame = motion.starts.new_full((capacity + scratch,), -1)
        self.rank = torch.full_like(self.frame, -1, dtype=rank_dtype)
        self.data: torch.Tensor | None = None

    def allocate(self) -> torch.Tensor:
        """Defer the wide payload until the source actually contributes starts."""
        if self.data is None:
            self.data = torch.empty(
                len(self.frame),
                sum(self.widths),
                device=self.frame.device,
                dtype=torch.float32,
            )
        return self.data

    def state_dict(self) -> dict[str, torch.Tensor]:
        ids = (self.frame[: self.capacity] >= 0).nonzero().flatten()
        rows = (
            self.data.index_select(0, ids)
            if self.data is not None
            else self.frame.new_empty((0, sum(self.widths)), dtype=torch.float32)
        )
        return dict(ids=ids, frames=self.frame[ids], rows=rows, rank=self.rank[ids])

    def slots(self, frames: torch.Tensor) -> torch.Tensor:
        return self.motion.clip_ids(frames) % self.capacity

    def _validate_rows(self, state: dict[str, torch.Tensor]) -> None:
        ids, frames, rows, rank = (state[k] for k in ("ids", "frames", "rows", "rank"))
        if (
            ids.ndim != 1
            or len(ids) > self.capacity
            or ids.dtype != torch.long
            or frames.shape != ids.shape
            or frames.dtype != torch.long
            or rank.shape != ids.shape
            or rank.dtype != self.rank.dtype
            or rows.shape != (len(ids), sum(self.widths))
            or rows.dtype != torch.float32
            or (ids < 0).any()
            or (ids >= self.capacity).any()
            or (ids.diff() <= 0).any()
            or (frames < 0).any()
            or (frames >= self.motion.num_frames).any()
            or not torch.isfinite(rows).all()
            or not torch.isfinite(rank).all()
        ):
            raise ValueError("Invalid start cache rows")
        frames = frames.to(self.frame.device)
        if (self.motion.remaining(frames) < 1).any() or not torch.equal(
            self.slots(frames), ids.to(self.frame.device)
        ):
            raise ValueError("Invalid start cache frame ownership")

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Copy prevalidated rows after all components have passed validation."""
        self.frame.fill_(-1)
        self.rank.fill_(-1)
        ids = state["ids"].to(self.frame.device)
        if len(ids):
            self.frame[ids] = state["frames"].to(self.frame.device)
            self.rank[ids] = state["rank"].to(self.frame.device)
            self.allocate()[ids] = state["rows"].to(self.frame.device)


class Carry(StartCache):
    """Direct-mapped, bounded cache of measured states from frame-zero lineages."""

    def __init__(
        self,
        capacity: int,
        rows: torch.Tensor,
        sampler: MotionStartSampler,
        history_shape: tuple[int, int],
    ) -> None:
        dof = len(sampler.motion.joint_names)
        super().__init__(
            capacity,
            sampler.motion,
            history_shape,
            dof=dof,
            context_dim=dof + 4,
            rank_dtype=torch.long,
            scratch=len(rows),
        )
        self.sampler = sampler
        self.rows = rows
        self.allocate()

    def slots(self, frames: torch.Tensor) -> torch.Tensor:
        bins = self.sampler.bins(frames)
        return torch.where(self.sampler.lower[bins] == frames, bins % self.capacity, -1)

    def validate_state_dict(self, state: dict[str, torch.Tensor], step: int) -> None:
        self._validate_rows(state)
        if ((state["rank"] < 0) | (state["rank"] > step)).any():
            raise ValueError("Invalid carry age")

    def store(
        self,
        mask: torch.Tensor,
        bins: torch.Tensor,
        frame: torch.Tensor,
        step: int,
        state: dict[str, torch.Tensor],
        action: torch.Tensor,
        context: torch.Tensor,
        history: torch.Tensor,
    ) -> None:
        slot = bins % self.capacity
        self.winner.fill_(-1).scatter_reduce_(
            0, slot, torch.where(mask, self.rows, -1), "amax"
        )
        # Each losing writer has a distinct scratch row. No duplicate CUDA writes.
        out = torch.where(
            self.winner[slot] == self.rows, slot, self.rows + self.capacity
        )
        self.frame.index_copy_(0, out, frame)
        self.rank.index_fill_(0, out, step)
        self.allocate().index_copy_(
            0,
            out,
            torch.cat(
                (pack_robot_state(state), action, context, history.flatten(1)), -1
            ),
        )

    def read(
        self, slots: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        state, action, context, history = self.allocate()[slots].split(self.widths, -1)
        return (
            unpack_robot_state(state),
            action,
            context,
            history.reshape(len(slots), *self.shape),
        )

    def lookup(
        self, bins: torch.Tensor, starts: torch.Tensor, step: int, max_age: int
    ) -> torch.Tensor:
        slot = bins % self.capacity
        hit = (self.frame[slot] == starts) & (step - self.rank[slot] <= max_age)
        return torch.where(hit, slot, -1)
