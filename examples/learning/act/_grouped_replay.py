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

"""Single-producer ACT sampler with optional in-memory replay and a commit journal."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import random
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from embodichain.data_pipeline.datasets import TensorCacheCfg

if TYPE_CHECKING:
    from embodichain.data_pipeline.engine.data import OnlineDataEngine

MAX_EPISODES = 96
ANCHORS_PER_EPISODE = 32
MAX_HISTORY_DRAWS = 8


class GroupReplay:
    """Select live/history samples and record successfully committed optimizer steps."""

    def __init__(
        self,
        engine: OnlineDataEngine,
        seed: int,
        enabled: bool,
        batch_size: int,
        horizon: int,
        fields: Sequence[str | tuple[str, ...]],
        generator: torch.Generator,
        cache_bytes: int = 1 << 30,
    ) -> None:
        self.engine = engine
        self.enabled = enabled
        self.batch_size = batch_size
        self.horizon = horizon
        self.fields = fields
        self.generator = generator
        self.frame_rng = torch.Generator(device=generator.device).manual_seed(
            seed + 3_100_000
        )
        self.history_rng = random.Random(seed + 3_200_000)
        self.cache = (
            engine.configure_l2_cache(
                TensorCacheCfg(max_bytes=cache_bytes, max_entries=MAX_EPISODES),
                anchors_per_episode=ANCHORS_PER_EPISODE,
                horizon=horizon,
                anchor_fields=fields,
                generator=self.frame_rng,
            )
            if enabled
            else None
        )
        self.steps: list[tuple[list[int], list[int]]] = []
        self.release_before_step: list[int] = []
        self.release_monotonic: list[float] = []

    def refill(self) -> int | None:
        """Keep bounded, owned samples only when an occupied group is released."""
        return self.engine.try_refill_group()

    @contextmanager
    def draw(self) -> Iterator[TensorDict]:
        """Mix live and distinct retired episodes, accounting after a successful update."""
        entries = self.cache.entries() if self.cache is not None else ()
        count = min(MAX_HISTORY_DRAWS, self.batch_size - 1, len(entries))
        with self.engine.group_batch(
            self.batch_size - count,
            self.horizon,
            anchor_fields=self.fields,
            generator=self.generator,
        ) as live:
            selected = self.history_rng.sample(entries, count) if count else []
            ids = []
            parts = [live]
            for entry in selected:
                offset = self.history_rng.randrange(entry.rows)
                retained = TensorDict(
                    self.cache.read(entry.key, torch.tensor([offset], device="cpu")),
                    batch_size=[1],
                )
                ids.append(int(retained["ods_episode_id"][0]))
                parts.append(retained.select(*live.keys()))
            yield torch.cat(parts) if ids else live
        self.steps.append((live["ods_episode_id"].tolist(), ids))

    def evidence(self) -> dict:
        """Return per-step episode IDs, release boundaries and retained tensor bytes."""
        byte_count = self.cache.resident_bytes if self.cache is not None else 0
        return dict(
            steps=self.steps,
            release_before_step=self.release_before_step,
            release_monotonic=self.release_monotonic,
            history_bytes=byte_count,
        )
