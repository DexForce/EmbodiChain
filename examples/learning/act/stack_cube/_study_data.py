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
"""Lossless episode archives and owned, episode-balanced resident replay."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import io
from pathlib import Path
import random
import time
from typing import Any, Iterator

import torch
from tensordict import TensorDict

from ._producer import RGB, STATE
from ._study_protocol import HORIZON, digest, read, write

__all__ = ["write_group", "read_group", "training_digest", "ResidentReplay"]

Key = str | tuple[str, ...]
Episode = tuple[dict[str, Any], dict[Key, torch.Tensor]]
TRAINING_FIELDS = (*RGB, STATE, "actions", "phase", "ods_frame_index")
MAX_ARCHIVE_BYTES = 2 * 2**30


def training_digest(data: dict[Key, torch.Tensor]) -> str:
    """Hash the exact valid policy inputs, labels, phases and original ticks."""
    result = hashlib.sha256()
    for key in TRAINING_FIELDS:
        value = data[key].detach().cpu().contiguous()
        result.update(repr((key, str(value.dtype), tuple(value.shape))).encode())
        result.update(memoryview(value.numpy()).cast("B"))
    return result.hexdigest()


def write_group(
    directory: Path, generation: int, episodes: list[Episode]
) -> dict[str, Any]:
    """Write a complete Zstandard archive before making its group available."""
    import zstandard

    output = directory / "archive" / f"group_{generation:04d}.pt.zst"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    start = time.perf_counter()
    tensor_bytes = 0
    records = []
    for meta, data in episodes:
        assert torch.equal(data["actions"], data["queried_actions"])
        length = meta["end"] - meta["begin"]
        assert 0 < length <= 300
        assert data["label_valid"].all()
        assert data["actions"].shape == (length, 7) and data[STATE].shape == (length, 8)
        assert torch.equal(
            data["ods_frame_index"], torch.arange(meta["begin"], meta["end"])
        )
        assert bool(((data["phase"] >= 0) & (data["phase"] < 3)).all())
        for key in RGB:
            assert data[key].dtype == torch.uint8 and data[key].shape == (
                length,
                256,
                256,
                3,
            )
            assert bool((data[key].flatten(1).amax(1) > 0).all())
        tensor_bytes += sum(
            value.numel() * value.element_size() for value in data.values()
        )
        records.append({**meta, "training_digest": training_digest(data)})
    temporary = output.with_suffix(".tmp")
    with temporary.open("wb") as file:
        with zstandard.ZstdCompressor(level=1, threads=0).stream_writer(
            file, closefd=False
        ) as stream:
            torch.save(
                {
                    "episodes": [
                        (meta, data)
                        for meta, (_, data) in zip(records, episodes, strict=True)
                    ]
                },
                stream,
            )
    temporary.replace(output)
    receipt = {
        "generation": generation,
        "path": str(output),
        "file_sha256": digest(output),
        "tensor_bytes": tensor_bytes,
        "compressed_bytes": output.stat().st_size,
        "archive_seconds": time.perf_counter() - start,
        "codec": "zstandard-level1",
        "records": records,
    }
    write(directory / f"group_{generation}.json", records)
    write(directory / f"archive_receipt_{generation}.json", receipt)
    return receipt


def read_group(directory: Path, generation: int) -> list[Episode]:
    """Decode an authenticated group in a bounded temporary buffer."""
    import zstandard

    receipt = read(directory / f"archive_receipt_{generation}.json")
    path = Path(receipt["path"])
    assert digest(path) == receipt["file_sha256"]
    with path.open("rb") as file:
        with zstandard.ZstdDecompressor().stream_reader(file) as stream:
            raw = stream.read(MAX_ARCHIVE_BYTES + 1)
    if len(raw) > MAX_ARCHIVE_BYTES:
        raise MemoryError("One ten-episode archive exceeded the 2 GiB decoding bound")
    result = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)[
        "episodes"
    ]
    assert [meta for meta, _ in result] == receipt["records"]
    for meta, data in result:
        assert training_digest(data) == meta["training_digest"]
        assert torch.equal(data["actions"], data["queried_actions"])
    return result


class ResidentReplay:
    """Own complete valid episodes; offline draws never manufacture ODS credits."""

    def __init__(self, directory: Path, seed: int, *, offline: bool = False) -> None:
        self.directory = directory
        self.offline = offline
        self.data: dict[int, dict[Key, torch.Tensor]] = {}
        self.metadata: dict[int, dict[str, Any]] = {}
        self.ids: list[int] = []
        self.rng = random.Random(seed + 3200000)
        self.tensor_bytes = 0
        self.byte_limit = 64 * 2**30
        self.updates = 0
        self.recent_draws = 0
        self.history_draws = 0
        self.wait_seconds = 0.0
        self.generations = 0
        self.steps: list[tuple[list[int], list[int]]] = []

    def ingest(self, episodes: list[Episode]) -> None:
        """Retain immutable training fields after validating archive identity."""
        for meta, values in episodes:
            episode = meta["episode_id"]
            if episode in self.data:
                raise ValueError("An episode cannot be ingested twice")
            assert training_digest(values) == meta["training_digest"]
            data = {key: values[key] for key in TRAINING_FIELDS}
            self.tensor_bytes += sum(
                value.numel() * value.element_size() for value in data.values()
            )
            if self.tensor_bytes > self.byte_limit:
                raise MemoryError(
                    "Owned replay tensors exceeded the fixed 64 GiB budget"
                )
            self.data[episode] = data
            self.metadata[episode] = meta
            self.ids.append(episode)

    def load_generation(self, generation: int, source: Path | None = None) -> None:
        """Load a complete disk group for batch DAgger or frozen-corpus BC."""
        self.ingest(read_group(source or self.directory, generation))
        self.generations = generation

    def anchor(self, episode: int) -> TensorDict:
        """Draw a causal window, preserving H1/H20 and the original control index."""
        data, meta = self.data[episode], self.metadata[episode]
        frame = self.rng.randrange(len(data["phase"]))
        future = frame + torch.arange(HORIZON)
        valid = future < len(data["phase"])
        ticks = future.clamp_max(len(data["phase"]) - 1)
        sample = TensorDict(
            {
                key: data[key][frame : frame + 1].clone()
                for key in (*RGB, STATE, "ods_frame_index")
            },
            batch_size=[1],
        )
        sample["actions"] = data["actions"][ticks][None]
        sample["future_phase"] = data["phase"][ticks][None]
        sample["action_is_pad"] = (~valid)[None]
        sample["ods_episode_id"] = torch.tensor([episode])
        sample["supervision_horizon"] = torch.tensor([meta["supervision_horizon"]])
        return sample

    def annotate(self, live: TensorDict) -> None:
        """Attach supervision-only phases to an owned ODS live batch."""
        phases = []
        horizons = []
        for episode, frame in zip(
            live["ods_episode_id"].tolist(),
            live["ods_frame_index"].tolist(),
            strict=True,
        ):
            meta, data = self.metadata[episode], self.data[episode]
            indices = (frame - meta["begin"] + torch.arange(HORIZON)).clamp_max(
                len(data["phase"]) - 1
            )
            phases.append(data["phase"][indices])
            horizons.append(meta["supervision_horizon"])
        live["future_phase"] = torch.stack(phases)
        live["supervision_horizon"] = torch.tensor(horizons)

    @contextmanager
    def draw(self) -> Iterator[TensorDict]:
        """Sample the matched recent/history mixture or uniform frozen corpus."""
        recent = (
            [] if self.offline else [self.rng.choice(self.ids[-20:]) for _ in range(8)]
        )
        history = [self.rng.choice(self.ids) for _ in range(32 - len(recent))]
        batch = torch.cat([self.anchor(episode) for episode in [*recent, *history]])
        yield batch
        self.steps.append((recent, history))
        self.updates += 1
        self.recent_draws += len(recent)
        self.history_draws += len(history)

    def save_progress(self) -> None:
        """Report actual ownership, counts and acquisition waits separately."""
        write(
            self.directory / "replay_progress.json",
            {
                "updates": self.updates,
                "owned_episodes": len(self.ids),
                "nominal_episodes": sum(
                    meta["source"] == "nominal" for meta in self.metadata.values()
                ),
                "owned_tensor_bytes": self.tensor_bytes,
                "tensor_byte_limit": self.byte_limit,
                "recent_draws": self.recent_draws,
                "history_draws": self.history_draws,
                "pacing_wait_seconds": self.wait_seconds,
                "offline_all_available": self.offline,
            },
        )
