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

"""Bounded long-term memory for the world's measured, complete training windows."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from embodichain.extensions.models.dynamics.rwm import TransitionReplay

__all__: list[str] = []


class WindowArchive:
    """Keep an exponentially thinned sample of intact, unaugmented FIFO draws.

    Sampling after the replay's validity and episode checks avoids copying entire
    vector steps or retaining references into an overwritten ring. The sampler
    already shuffles its hard examples, so a prefix is an unbiased sub-batch.
    The first level receives each prefix. Every other evicted block propagates
    one level further. Levels fill in order, giving a contiguous sampling range.
    """

    def __init__(
        self,
        replay: TransitionReplay,
        batch: int,
        horizon: int,
        *,
        capacity: int,
        share: float,
    ) -> None:
        self._batch = batch
        self._count = max(1, int(batch * share))
        self._block = min(batch, 8, max(1, capacity // 24))
        levels = min(6, capacity // self._block)
        self._slots = capacity // (levels * self._block)
        self._writes = [0] * levels
        self._widths = dict(
            state=replay.state_dim,
            next_state=replay.state_dim,
            action=replay.action_dim,
            context=replay.context_dim,
        )
        self._data = torch.empty(
            levels * self._slots * self._block,
            horizon,
            sum(self._widths.values()),
            dtype=torch.float32,
            device=replay.device,
        )
        self._generator = torch.Generator(device=replay.device).manual_seed(
            replay.generator.initial_seed() ^ 0xAC41
        )
        self._identity = (capacity, batch, horizon, tuple(self._widths.values()), share)

    @property
    def size(self) -> int:
        """Return the number of available windows, independent of FIFO wrap."""
        return self._block * sum(min(w, self._slots) for w in self._writes)

    def _insert(self, level: int, block: torch.Tensor) -> None:
        write = self._writes[level]
        index = (level * self._slots + write % self._slots) * self._block
        slot = self._data[index : index + self._block]
        evicted = write - self._slots
        if evicted >= 0 and evicted % 2 == 0 and level + 1 < len(self._writes):
            self._insert(level + 1, slot)
        slot.copy_(block)
        self._writes[level] += 1

    @torch.no_grad()
    def mix(self, windows: dict[str, torch.Tensor]) -> None:
        """Inject older rows once, before mirroring. All inputs must be intact."""
        fresh = torch.cat([windows[k][: self._block] for k in self._widths], -1)
        size = self.size
        if size:
            count = min(self._count, size)
            kw = dict(generator=self._generator, device=self._data.device)
            src = torch.randint(size, (count,), **kw)
            dst = torch.randperm(self._batch, **kw)[:count]
            old = self._data.index_select(0, src).split(list(self._widths.values()), -1)
            for name, payload in zip(self._widths, old, strict=True):
                windows[name].index_copy_(0, dst, payload)
        self._insert(0, fresh)

    def state_dict(self) -> dict[str, Any]:
        """Serialize occupied rows only, including promotion and draw progress."""
        return dict(
            identity=self._identity,
            inserted=self._writes[0],
            data=self._data[: self.size].clone(),
            rng=self._generator.get_state(),
        )

    def _validate(self, state: Mapping[str, Any]) -> list[int]:
        n = state["inserted"]
        if state["identity"] != self._identity or type(n) is not int or n < 0:
            raise ValueError("Incompatible historical replay configuration")
        writes = []
        for _ in self._writes:
            writes.append(n)
            n = max(0, n - self._slots + 1) // 2
        size = self._block * sum(min(w, self._slots) for w in writes)
        data = state["data"]
        if (
            not torch.is_tensor(data)
            or data.shape != self._data[:size].shape
            or data.dtype != self._data.dtype
            or not torch.isfinite(data).all()
        ):
            raise ValueError("Invalid historical replay data")
        torch.Generator(device=self._data.device).set_state(state["rng"].cpu())
        return writes

    def validate_state_dict(self, state: Mapping[str, Any]) -> None:
        """Reject incompatible replay data without changing the archive."""
        self._validate(state)

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore occupied rows, promotion progress and independent draws."""
        writes = self._validate(state)
        data = state["data"]
        size = len(data)
        self._generator.set_state(state["rng"].cpu())
        self._data[:size].copy_(data)
        self._writes = writes
