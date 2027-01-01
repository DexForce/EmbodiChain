# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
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

"""Owned, bounded device-resident transitions for world-model fitting.

Storage is time-major ``[capacity, num_envs, ...]``. Sampling gathers independent
tensors on the storage device. Append and sampling are single-owner operations.
Concurrent writers or readers require synchronization supplied by the caller.
Physical next states must be captured before environment auto-reset.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

__all__ = ["TransitionReplay", "ReplayWindowSampler"]


class TransitionReplay:
    """Keep graph-free physical transitions in a fixed-size device ring.

    Args:
        capacity: Maximum vector steps retained, per environment.
        num_envs: Number of transitions supplied on each append.
        state_dim: Flat state width, independently of a particular robot model.
        action_dim: Flat control width.
        context_dim: Optional recorded physical-context width.
        device: Storage and sampling device.
        max_bytes: Optional storage ceiling, including the lazy stratified
            index when requested. Checked before allocating either buffer.
        seed: Replay-owned sampling RNG seed.
        extra_fields: Named scalar/vector fields as ``(width, dtype)`` pairs.
            ``width=None`` denotes a scalar. Values travel with their transition.

    Float payloads are FP32. Terminal and truncated transitions are retained.
    Their following episode is excluded from a sampled window using a validity
    mask and repeated final valid transition. Caller-owned simulator views are
    never retained, and previously returned samples survive ring replacement.
    """

    def __init__(
        self,
        capacity: int,
        num_envs: int,
        state_dim: int,
        action_dim: int,
        *,
        context_dim: int = 0,
        device: str | torch.device = "cpu",
        max_bytes: int | None = None,
        seed: int = 0,
        extra_fields: Mapping[str, tuple[int | None, torch.dtype]] | None = None,
    ) -> None:
        if any(
            type(value) is not int or value < 1
            for value in (capacity, num_envs, state_dim, action_dim)
        ):
            raise ValueError(
                "Replay capacity, environment count and state/action widths must be positive integers"
            )
        if type(context_dim) is not int or context_dim < 0:
            raise ValueError("context_dim must be a nonnegative integer")
        self.capacity, self.num_envs = capacity, num_envs
        self.state_dim, self.action_dim, self.context_dim = (
            state_dim,
            action_dim,
            context_dim,
        )
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._fields = {
            "state": (state_dim, torch.float32),
            "next_state": (state_dim, torch.float32),
            "action": (action_dim, torch.float32),
            "context": (context_dim, torch.float32),
            "terminated": (None, torch.bool),
            "truncated": (None, torch.bool),
            "episode_id": (None, torch.int64),
            "episode_step": (None, torch.int64),
        }
        self.extra_fields = dict(extra_fields or {})
        for name, (width, dtype) in self.extra_fields.items():
            if (
                not isinstance(name, str)
                or not name
                or name in self._fields
                or name in {"valid", "history_valid", "history_complete"}
                or (width is not None and (type(width) is not int or width < 1))
                or dtype not in (torch.float32, torch.int64, torch.bool)
            ):
                raise ValueError(f"Invalid replay extra field: {name}")
        self._fields.update(self.extra_fields)
        scalar_bytes = 4 * (2 * state_dim + action_dim + context_dim) + 2 + 16
        scalar_bytes += sum(
            (1 if width is None else width)
            * torch.empty((), dtype=dtype).element_size()
            for width, dtype in self.extra_fields.values()
        )
        self.allocated_bytes = capacity * num_envs * scalar_bytes + 2 * num_envs * 8
        if max_bytes is not None and (
            type(max_bytes) is not int or max_bytes < self.allocated_bytes
        ):
            raise ValueError(
                f"Replay needs {self.allocated_bytes} bytes, exceeding max_bytes"
            )
        self._data = {
            name: torch.zeros(
                (capacity, num_envs) + (() if width is None else (width,)),
                dtype=dtype,
                device=self.device,
            )
            for name, (width, dtype) in self._fields.items()
        }
        self._episode_id = torch.zeros(num_envs, dtype=torch.int64, device=self.device)
        self._episode_step = torch.zeros_like(self._episode_id)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.size, self.cursor = 0, 0
        self._max_bytes = max_bytes
        self._start_index: _StartIndex | None = None

    def _check(self, name: str, value: torch.Tensor) -> None:
        width, dtype = self._fields[name]
        shape = (self.num_envs,) + (() if width is None else (width,))
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != shape
            or value.dtype != dtype
            or value.device != self.device
        ):
            raise ValueError(
                f"{name} must have shape {shape}, dtype {dtype} and device {self.device}"
            )

    @torch.no_grad()
    def append(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
        *,
        context: torch.Tensor | None = None,
        terminated: torch.Tensor | None = None,
        truncated: torch.Tensor | None = None,
        extras: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        """Copy one vector step. Flags end episodes after the stored transition.

        Args:
            state: Current FP32 states, ``[num_envs, state_dim]``.
            action: Executed FP32 controls.
            next_state: Physical next states captured before any reset.
            context: Recorded FP32 physical context, required for nonzero width.
            terminated: Hard terminal flags, default false.
            truncated: Time-limit flags, default false, retained separately.
            extras: All fields declared by ``extra_fields``, aligned with this step.
        """
        if context is None:
            if self.context_dim:
                raise ValueError("Configured replay context must be supplied")
            context = state.new_empty((self.num_envs, 0))
        flags = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        terminated = flags if terminated is None else terminated
        truncated = flags if truncated is None else truncated
        payload = dict(
            state=state,
            action=action,
            next_state=next_state,
            context=context,
            terminated=terminated,
            truncated=truncated,
        )
        extras = {} if extras is None else extras
        if extras.keys() != self.extra_fields.keys():
            raise ValueError("Replay extras must match the declared fields")
        payload.update(extras)
        for name, value in payload.items():
            self._check(name, value)
        # Validate all fields before mutating a row. copy_ under no_grad owns
        # storage even when inputs are views or require gradients.
        for name, value in payload.items():
            self._data[name][self.cursor].copy_(value)
        self._data["episode_id"][self.cursor].copy_(self._episode_id)
        self._data["episode_step"][self.cursor].copy_(self._episode_step)
        done = terminated | truncated
        self._episode_id.add_(done.to(torch.int64))
        self._episode_step.copy_(torch.where(done, 0, self._episode_step + 1))
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        if self._start_index is not None:
            self._start_index.pending += 1

    @torch.no_grad()
    def truncate_episodes(self, env_ids: torch.Tensor) -> None:
        """Close open histories for environments reset between collection steps.

        Args:
            env_ids: One-dimensional replay-device indices of reset environments.
                Already terminated or truncated rows are left unchanged.
        """
        if (
            env_ids.ndim != 1
            or env_ids.dtype != torch.long
            or env_ids.device != self._episode_id.device
        ):
            raise ValueError("Expected a vector of replay-device environment indices")
        if not self.size or not len(env_ids):
            return
        if ((env_ids < 0) | (env_ids >= self.num_envs)).any():
            raise ValueError("Invalid environment index")
        ids = env_ids[self._episode_step[env_ids] > 0]
        self._data["truncated"][(self.cursor - 1) % self.capacity, ids] = True
        self._episode_id[ids] += 1
        self._episode_step[ids] = 0
        if self._start_index is not None:
            # The truncated flag itself can be the requested label.
            self._start_index.pending = max(1, self._start_index.pending)

    def _row(self, ages: torch.Tensor) -> torch.Tensor:
        return (self.cursor - self.size + ages) % self.capacity

    def _draw(
        self, count: int, high: int, generator: torch.Generator | None
    ) -> torch.Tensor:
        return torch.randint(
            high,
            (count,),
            device=self.device,
            generator=self.generator if generator is None else generator,
        )

    def sample_windows(
        self,
        batch_size: int,
        horizon: int,
        *,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Gather horizon transitions without carrying data across episodes.

        Args:
            batch_size: Number of sampled environment/window pairs.
            horizon: Requested transition count, no greater than retained steps.
            generator: Optional sampling RNG on the replay device.

        Returns:
            Owned field tensors with ``[batch, horizon]`` leading axes and a
            Boolean ``valid`` mask. The terminal transition itself is valid.
            Positions after it repeat its data with ``valid=False``.
        """
        if (
            type(batch_size) is not int
            or batch_size < 1
            or type(horizon) is not int
            or not 1 <= horizon <= self.size
        ):
            raise ValueError(
                "Need a positive batch and a horizon within retained steps"
            )
        starts = self._draw(batch_size, self.size - horizon + 1, generator)
        envs = self._draw(batch_size, self.num_envs, generator)
        ages = starts[:, None] + torch.arange(horizon, device=self.device)
        rows = self._row(ages)
        episode = self._data["episode_id"][rows, envs[:, None]]
        valid = episode == episode[:, :1]
        # Preserve only the prefix in the starting episode, even if malformed
        # externally restored episode labels later repeat.
        valid = valid.to(torch.int64).cumprod(1).bool()
        positions = torch.arange(horizon, device=self.device).expand(batch_size, -1)
        final = valid.sum(1, keepdim=True) - 1
        safe_rows = self._row(starts[:, None] + torch.minimum(positions, final))
        result = {
            name: value[safe_rows, envs[:, None]] for name, value in self._data.items()
        }
        result["valid"] = valid
        return result

    def _select_fields(self, fields: Sequence[str] | None) -> dict[str, torch.Tensor]:
        """Resolve a projection without copying or reordering the backing storage."""
        if fields is None:
            return self._data
        names = set(fields)
        if not names.issubset(self._data):
            raise ValueError("Unknown replay sample fields")
        return {name: value for name, value in self._data.items() if name in names}

    def sample_starts(
        self,
        batch_size: int,
        history_length: int,
        *,
        generator: torch.Generator | None = None,
        fields: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Gather sampled starts and oldest-first boundary-padded history.

        Args:
            batch_size: Number of starts.
            history_length: Number of states including the selected current one.
            generator: Optional sampling RNG on the replay device.
            fields: Optional field names for both start and history. Names are
                deduplicated and returned in declared schema order. None includes
                all fields. An empty sequence returns only validity metadata.

        Returns:
            ``start`` fields, ``history`` fields and Boolean ``history_valid``.
            Missing history repeats the earliest available state in that same
            episode. ``history_complete`` distinguishes padding at a real reset
            from history lost to ring overwrite. Callers requiring exact history
            select this mask. Requests never retry or wait for more data.
        """
        if (
            self.size == 0
            or type(batch_size) is not int
            or batch_size < 1
            or type(history_length) is not int
            or history_length < 1
        ):
            raise ValueError("Need nonempty replay and positive start/history sizes")
        selected = self._select_fields(fields)
        ages = self._draw(batch_size, self.size, generator)
        envs = self._draw(batch_size, self.num_envs, generator)
        return self._gather_starts(ages, envs, history_length, selected)

    def sample_stratified_starts(
        self,
        batch_size: int,
        history_length: int,
        *,
        label_field: str,
        positive_fraction: float,
        valid_field: str,
        generator: torch.Generator | None = None,
        fields: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Draw complete histories with replacement from two recorded classes.

        Args:
            batch_size: Number of starts.
            history_length: Number of states including the selected current one.
            label_field: Scalar boolean field on the selected transition.
            positive_fraction: Probability of choosing the true class. When
                either class has no eligible history, draw from the other.
            valid_field: Scalar boolean required throughout each history.
            generator: Optional sampling RNG on the replay device.
            fields: Optional projection as in :meth:`sample_starts`.

        Returns:
            The same fields as :meth:`sample_starts`. Each eligible start has
            equal probability within its class. Real reset padding is allowed,
            but missing history from overwritten transitions is excluded.

        Raises:
            RuntimeError: Neither class has a usable start.
        """
        if (
            type(batch_size) is not int
            or batch_size < 1
            or type(history_length) is not int
            or history_length < 1
            or not self.size
            or not 0 <= positive_fraction <= 1
        ):
            raise ValueError(
                "Need nonempty replay, positive sizes and a valid fraction"
            )
        if any(
            self._fields.get(key) != (None, torch.bool)
            for key in (label_field, valid_field)
        ):
            raise ValueError("Start labels and validity must be scalar boolean fields")
        selected = self._select_fields(fields)
        if self._start_index is None:
            size = self.capacity * (4 * self.num_envs + 16)
            if (
                self._max_bytes is not None
                and self.allocated_bytes + size > self._max_bytes
            ):
                raise ValueError("Stratified replay index would exceed max_bytes")
            self._start_index = _StartIndex(self)
            self.allocated_bytes += size
        index = self._start_index
        index.refresh(self, history_length, label_field, valid_field)
        rows, envs = index.draw(
            batch_size,
            positive_fraction,
            self.generator if generator is None else generator,
        )
        ages = (rows - self.cursor + self.size) % self.capacity
        return self._gather_starts(ages, envs, history_length, selected)

    def _gather_starts(
        self,
        ages: torch.Tensor,
        envs: torch.Tensor,
        history_length: int,
        selected: dict[str, torch.Tensor],
    ) -> dict[str, Any]:
        rows = self._row(ages)
        steps = self._data["episode_step"][rows, envs]
        back = torch.arange(history_length - 1, -1, -1, device=self.device)
        available = torch.minimum(steps, ages)[:, None]
        valid = back <= available
        history_rows = self._row(ages[:, None] - torch.minimum(back, available))
        return {
            "start": {name: value[rows, envs] for name, value in selected.items()},
            "history": {
                name: value[history_rows, envs[:, None]]
                for name, value in selected.items()
            },
            "history_valid": valid,
            "history_complete": (ages >= history_length - 1) | (steps <= ages),
        }

    def state_dict(self) -> dict[str, Any]:
        """Snapshot owned replay content, boundaries and the sampling RNG.

        Returns:
            Independent tensors suitable for optional exact replay restoration.
            Full snapshots cost another replay-sized allocation. Routine
            recovery may instead rebuild and refill replay explicitly.
        """
        return {
            "format": "transition-replay-v2",
            "extra_fields": self.extra_fields.copy(),
            "layout": (
                self.capacity,
                self.num_envs,
                self.state_dim,
                self.action_dim,
                self.context_dim,
            ),
            "data": {name: value.clone() for name, value in self._data.items()},
            "episode_id": self._episode_id.clone(),
            "episode_step": self._episode_step.clone(),
            "size": self.size,
            "cursor": self.cursor,
            "rng": self.generator.get_state().clone(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a matching replay after validating the complete layout.

        Args:
            state: Snapshot produced by :meth:`state_dict`. Payloads may reside
                on another device and are copied to this replay's device.
        """
        layout = (
            self.capacity,
            self.num_envs,
            self.state_dim,
            self.action_dim,
            self.context_dim,
        )
        if (
            state.get("format") not in ("transition-replay-v1", "transition-replay-v2")
            or tuple(state.get("layout", ())) != layout
            or state.get("extra_fields", {}) != self.extra_fields
        ):
            raise ValueError("Replay snapshot layout differs")
        if state["data"].keys() != self._data.keys():
            raise ValueError("Replay snapshot fields differ")
        size, cursor = state["size"], state["cursor"]
        if (
            type(size) is not int
            or not 0 <= size <= self.capacity
            or type(cursor) is not int
            or not 0 <= cursor < self.capacity
            or (size < self.capacity and cursor != size)
        ):
            raise ValueError("Invalid replay snapshot cursor")
        pairs = [(value, state["data"][name]) for name, value in self._data.items()]
        pairs.extend(
            (
                (self._episode_id, state["episode_id"]),
                (self._episode_step, state["episode_step"]),
            )
        )
        for current, saved in pairs:
            if (
                not isinstance(saved, torch.Tensor)
                or current.shape != saved.shape
                or current.dtype != saved.dtype
            ):
                raise ValueError("Replay snapshot tensor layout differs")
        candidate_rng = torch.Generator(device=self.device)
        candidate_rng.set_state(state["rng"].cpu())
        for current, saved in pairs:
            current.copy_(saved)
        self.generator.set_state(candidate_rng.get_state())
        self.size, self.cursor = size, cursor
        if self._start_index is not None:
            self._start_index.key = None


class _StartIndex:
    """Index only usable starts. Each row groups false, invalid and true columns.

    Appends affect new rows and up to history_length - 1 oldest rows.
    Draws search two row-count prefixes, independent of class rarity. The
    index is derived entirely from retained metadata, never checkpointed.
    """

    def __init__(self, replay: TransitionReplay) -> None:
        self.columns = torch.empty(
            (replay.capacity, replay.num_envs), dtype=torch.int32, device=replay.device
        )
        self.counts = torch.empty(
            (2, replay.capacity), dtype=torch.long, device=replay.device
        )
        self.key = None
        self.pending = 0

    def refresh(
        self, replay: TransitionReplay, history: int, label: str, valid: str
    ) -> None:
        key = (history, label, valid)
        if self.key != key:
            self.counts.zero_()
            self.pending = replay.size
            self.key = key
        if not self.pending:
            return
        # Existing histories can lose a predecessor only at the oldest edge.
        # Recompute that prefix and the new suffix using validity prefix sums.
        first_new = max(0, replay.size - self.pending)
        if first_new and replay.size == replay.capacity and history > 1:
            self._update(replay, 0, min(history - 1, first_new))
        self._update(replay, first_new, replay.size)
        self.pending = 0

    def _update(self, replay: TransitionReplay, start: int, stop: int) -> None:
        history, label, valid = self.key
        begin = max(0, start - history + 1)
        rows = replay._row(torch.arange(begin, stop, device=replay.device))
        # Prefix i counts invalid samples strictly before row i.
        invalid = (~replay._data[valid][rows]).cumsum(0, dtype=torch.int32)
        prefix = torch.nn.functional.pad(invalid, (0, 0, 1, 0))
        rows = rows[start - begin :]
        back = replay._data["episode_step"][rows].clamp_max(history - 1)
        first = (
            torch.arange(start - begin, stop - begin, device=replay.device)[:, None]
            - back
        )
        good = (first >= 0) & (
            invalid[start - begin :] == prefix.gather(0, first.clamp_min(0))
        )
        labels = replay._data[label][rows]
        group = torch.where(good, labels.to(torch.int8) * 2 - 1, 0)
        self.columns[rows] = group.argsort(dim=1, stable=True).int()
        self.counts[0, rows] = (group < 0).sum(1)
        self.counts[1, rows] = (group > 0).sum(1)

    def draw(
        self, size: int, fraction: float, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        capacity = self.columns.shape[0]
        cdf = self.counts.flatten().cumsum(0)
        if not bool(cdf[-1]):
            raise RuntimeError("Replay has no usable starts with complete history")
        negatives = cdf[capacity - 1]
        positives = cdf[-1] - negatives
        choose, offset = torch.rand(
            (2, size), device=cdf.device, generator=generator, dtype=torch.float64
        )
        positive = (negatives == 0) | ((positives > 0) & (choose < fraction))
        rank = (offset * torch.where(positive, positives, negatives)).long()
        rank += torch.where(positive, negatives, 0)
        index = torch.searchsorted(cdf, rank, right=True)
        rows = index % capacity
        # Negative columns occupy the left edge and positive ones the right.
        distance = cdf[index] - rank
        columns = self.columns[rows, torch.where(positive, -distance, distance - 1)]
        return rows, columns.long()


class ReplayWindowSampler:
    """Select complete windows within episodes before gathering transition data.

    The sampler owns no copy of the ring or the preference lookup. Set up one
    sampler per fixed shape and reuse it across appends. Each draw keeps the
    first uniform slots in draw order, then favors preferred starts if available.
    Priority sampling shuffles the resulting batch with the replay generator.

    Args:
        replay: Device-resident transition storage and sampling RNG.
        batch_size: Number of complete windows per sample.
        horizon: Consecutive steps per window, at most the ring capacity.
        valid_field: Optional scalar boolean field required true at every step.
        index_field: Scalar int64 field for checking continuity or indexing a mask.
        consecutive: Require each recorded index to increment by one.
        preferred_mask: Optional boolean vector on the replay device, indexed
            by each valid start's recorded index. Callers own its values and
            must ensure the lookup covers all valid indices.
        preferred_count: Maximum slots reserved for preferred starts.
        fields: Fields to gather in schema order. Defaults to all fields.
    """

    def __init__(
        self,
        replay: TransitionReplay,
        batch_size: int,
        horizon: int,
        *,
        valid_field: str | None = None,
        index_field: str | None = None,
        consecutive: bool = False,
        preferred_mask: torch.Tensor | None = None,
        preferred_count: int = 0,
        fields: Sequence[str] | None = None,
    ) -> None:
        if (
            type(horizon) is not int
            or not 1 <= horizon <= replay.capacity
            or type(batch_size) is not int
            or batch_size < 1
        ):
            raise ValueError("Expected positive batch and retained window length")
        if (consecutive or preferred_count) and (
            index_field is None
            or replay._fields.get(index_field) != (None, torch.int64)
        ):
            raise ValueError("Window selection requires a scalar int64 index field")
        if valid_field is not None and replay._fields.get(valid_field) != (
            None,
            torch.bool,
        ):
            raise ValueError(
                "Window selection requires a scalar boolean validity field"
            )
        if (
            type(preferred_count) is not int
            or not 0 <= preferred_count <= batch_size
            or (
                preferred_count
                and (
                    not isinstance(preferred_mask, torch.Tensor)
                    or preferred_mask.dtype != torch.bool
                    or preferred_mask.ndim != 1
                    or preferred_mask.numel() == 0
                    or preferred_mask.device != replay.device
                )
            )
        ):
            raise ValueError("Invalid preferred window count or index lookup")
        self.replay = replay
        self.batch = batch_size
        self.horizon = horizon
        self._payload = replay._select_fields(fields)
        self._valid = replay._data[valid_field] if valid_field is not None else None
        self._indices = (
            replay._data[index_field] if consecutive or preferred_count else None
        )
        self.steps = torch.arange(horizon, device=replay.device)
        self.priority = preferred_mask
        self.hard = preferred_count
        self.consecutive = consecutive
        self.count = batch_size * (8 if preferred_count else 4)

    def _intact_windows(self, rows: torch.Tensor, envs: torch.Tensor) -> torch.Tensor:
        """Release candidate metadata before ranking and gathering windows."""
        episodes = self.replay._data["episode_id"][rows, envs[:, None]]
        good = (episodes == episodes[:, :1]).all(1)
        if self._valid is not None:
            good &= self._valid[rows, envs[:, None]].all(1)
        if self.consecutive:
            indices = self._indices[rows, envs[:, None]]
            good &= (indices.diff(dim=1) == 1).all(1)
        return good

    def select(
        self, starts: torch.Tensor, envs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Filter candidate windows without reading their large payloads.

        Args:
            starts: Candidate physical row offsets relative to the ring.
            envs: Environment indices paired with the candidate rows.

        Returns:
            Selected row matrix, environment indices and a scalar boolean
            indicating whether the batch contains enough valid candidates.
        """
        r = self.replay
        rows = (starts[:, None] + self.steps) % r.capacity
        good = self._intact_windows(rows, envs)
        if self.hard:
            first = good.cumsum(0, dtype=torch.int32) <= self.batch - self.hard
            indices = self._indices[rows[:, 0], envs]
            preferred = self.priority[torch.where(good, indices, 0)]
            rank = torch.where(good, (~first).int() * (2 - preferred.int()), 3)
            index = rank.argsort(stable=True)[: self.batch]
            enough = good[index[-1:]].all()
        else:
            index = torch.nonzero_static(good, size=self.batch).flatten()
            enough = index[-1] >= 0
        return rows[index], envs[index], enough

    def fetch(
        self, rows: torch.Tensor, envs: torch.Tensor, order: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Gather owned fields after selection and any priority shuffle.

        Args:
            rows: Selected ring rows for each window.
            envs: Paired environment indices.
            order: Batch permutation for priority sampling, unused otherwise.

        Returns:
            Selected fields with leading batch and time dimensions, plus a
            boolean ``valid`` mask that is true throughout every window.
        """
        if self.hard:
            rows, envs = rows[order], envs[order]
        result = {
            name: data[rows, envs[:, None]] for name, data in self._payload.items()
        }
        result["valid"] = torch.ones_like(rows, dtype=torch.bool)
        return result

    def sample(
        self,
        select: Callable | None = None,
        fetch: Callable | None = None,
    ) -> dict[str, torch.Tensor]:
        """Draw complete windows with RNG and retries outside graph capture.

        Args:
            select: Optional captured replacement for :meth:`select`.
            fetch: Optional captured replacement for :meth:`fetch`.

        Returns:
            A batch of complete windows from the first successful draw.

        Raises:
            RuntimeError: Four bounded draws yielded too few intact windows.
        """
        if select is None:
            select = self.select
        if fetch is None:
            fetch = self.fetch
        r = self.replay
        if r.size < self.horizon:
            raise ValueError("Expected positive batch and retained window length")
        for _ in range(4):
            starts = r._draw(self.count, r.size - self.horizon + 1, None)
            envs = r._draw(self.count, r.num_envs, None)
            rows, columns, ok = select(starts.add_(r.cursor - r.size), envs)
            if bool(ok):
                order = (
                    torch.randperm(self.batch, generator=r.generator, device=r.device)
                    if self.hard
                    else self.steps
                )
                return fetch(rows, columns, order)
        raise RuntimeError("Insufficient intact replay windows")
