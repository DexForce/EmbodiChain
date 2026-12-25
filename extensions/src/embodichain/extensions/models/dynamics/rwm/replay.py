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
tensors on the storage device. Append and sampling are single-owner operations;
concurrent writers or readers require synchronization supplied by the caller.
Physical next states must be captured before environment auto-reset.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

__all__ = ["TransitionReplay"]


class TransitionReplay:
    """Keep graph-free physical transitions in a fixed-size device ring.

    Args:
        capacity: Maximum vector steps retained, per environment.
        num_envs: Number of transitions supplied on each append.
        state_dim: Flat state width, independently of a particular robot model.
        action_dim: Flat control width.
        context_dim: Optional recorded physical-context width.
        device: Storage and sampling device.
        max_bytes: Optional allocation ceiling, checked before allocating.
        seed: Replay-owned sampling RNG seed.
        extra_fields: Named scalar/vector fields as ``(width, dtype)`` pairs;
            ``width=None`` denotes a scalar. Values travel with their transition.

    Float payloads are FP32. Terminal and truncated transitions are retained;
    their following episode is excluded from a sampled window using a validity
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
        """Copy one vector step; flags end episodes after the stored transition.

        Args:
            state: Current FP32 states, ``[num_envs, state_dim]``.
            action: Executed FP32 controls.
            next_state: Physical next states captured before any reset.
            context: Recorded FP32 physical context; required for nonzero width.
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

    def _intact_windows(
        self, rows: torch.Tensor, envs: torch.Tensor, *, consecutive_frames: bool
    ) -> torch.Tensor:
        """Filter candidate indices before gathering the larger state tensors."""
        episodes = self._data["episode_id"][rows, envs[:, None]]
        intact = (episodes == episodes[:, :1]).all(1)
        if "usable" in self._data:
            intact &= self._data["usable"][rows, envs[:, None]].all(1)
        if consecutive_frames:
            frames = self._data["frame"][rows, envs[:, None]]
            intact &= (frames.diff(dim=1) == 1).all(1)
        return intact

    def _gather_complete(
        self, rows: torch.Tensor, envs: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Gather the supervised payload of already selected complete windows."""
        result = {
            key: self._data[key][rows, envs[:, None]]
            for key in ("state", "next_state", "action", "context")
        }
        result["valid"] = torch.ones_like(rows, dtype=torch.bool)
        return result

    def sample_complete_windows(
        self,
        batch_size: int,
        horizon: int,
        *,
        preferred_frames: torch.Tensor | None = None,
        preferred_count: int = 0,
        consecutive_frames: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Gather only intact supervised windows, respecting ring and reset boundaries.

        Args:
            batch_size: Number of complete windows required.
            horizon: Number of consecutive transitions.
            preferred_frames: Optional Boolean lookup by recorded frame index.
            preferred_count: Slots reserved for preferred starts when available.
            consecutive_frames: Reject jumps in the recorded reference frame.
                Frame lookup requires a scalar int64 field. Optional usable flags
                must be scalar booleans.

        Returns:
            Owned state, successor, action, context and validity tensors. The
            uniform path uses the same draws and order as filtering fourfold
            oversampled windows. A terminal transition may end a window.
        """
        sampler = self.window_sampler(
            batch_size,
            horizon,
            preferred_frames=preferred_frames,
            preferred_count=preferred_count,
            consecutive_frames=consecutive_frames,
        )
        return sampler.sample(sampler.select, sampler.fetch)

    def window_sampler(
        self,
        batch_size: int,
        horizon: int,
        *,
        preferred_frames: torch.Tensor | None = None,
        preferred_count: int = 0,
        consecutive_frames: bool = False,
    ) -> _CompleteWindows:
        """Bind fixed window dimensions and lookup tables for repeated sampling.

        Args:
            batch_size: Number of intact windows to gather.
            horizon: Number of transitions per window.
            preferred_frames: Boolean preference lookup indexed by frame.
            preferred_count: Maximum number of priority slots.
            consecutive_frames: Reject discontinuities in reference indices.

        Returns:
            A reusable sampler whose selection and gather can be captured independently.
        """
        return _CompleteWindows(
            self,
            batch_size,
            horizon,
            preferred_frames,
            preferred_count,
            consecutive_frames,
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
            Boolean ``valid`` mask. The terminal transition itself is valid;
            positions after it repeat its data with ``valid=False``.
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

    def sample_starts(
        self,
        batch_size: int,
        history_length: int,
        *,
        generator: torch.Generator | None = None,
        fields: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Gather imagination starts and oldest-first boundary-padded history.

        Args:
            batch_size: Number of starts.
            history_length: Number of states including the selected current one.
            generator: Optional sampling RNG on the replay device.
            fields: Optional field names for both start and history. Names are
                deduplicated and returned in declared schema order. None includes
                all fields; an empty sequence returns only validity metadata.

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
        selected = self._data
        if fields is not None:
            names = set(fields)
            if not names.issubset(self._data):
                raise ValueError("Unknown replay sample fields")
            selected = {
                name: value for name, value in self._data.items() if name in names
            }
        ages = self._draw(batch_size, self.size, generator)
        envs = self._draw(batch_size, self.num_envs, generator)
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
            Full snapshots cost another replay-sized allocation; routine RWM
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


class _CompleteWindows:
    """Separate dynamic RNG and retry boundaries from fixed-shape replay reads."""

    def __init__(
        self,
        replay: TransitionReplay,
        batch_size: int,
        horizon: int,
        preferred_frames: torch.Tensor | None,
        preferred_count: int,
        consecutive_frames: bool,
    ) -> None:
        if not 1 <= horizon <= replay.capacity or batch_size < 1:
            raise ValueError("Expected positive batch and retained window length")
        # Reject ambiguous shapes before advancing the replay-owned RNG.
        if (consecutive_frames or preferred_count) and replay.extra_fields.get(
            "frame"
        ) != (None, torch.int64):
            raise ValueError(
                "Window selection requires recorded frames as scalar int64 indices"
            )
        if "usable" in replay.extra_fields and replay.extra_fields["usable"] != (
            None,
            torch.bool,
        ):
            raise ValueError("Window selection requires a scalar boolean usable flag")
        if not 0 <= preferred_count <= batch_size or (
            preferred_count
            and (
                preferred_frames is None
                or preferred_frames.dtype != torch.bool
                or preferred_frames.ndim != 1
            )
        ):
            raise ValueError("Invalid preferred window count or frame lookup")
        self.replay = replay
        self.batch = batch_size
        self.horizon = horizon
        self.steps = torch.arange(horizon, device=replay.device)
        self.priority = preferred_frames
        self.hard = preferred_count
        self.consecutive = consecutive_frames
        self.count = batch_size * (8 if preferred_count else 4)

    def select(
        self, starts: torch.Tensor, envs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Preserve the uniform prefix, then prefer valid hard starts in draw order."""
        r = self.replay
        rows = (starts[:, None] + self.steps) % r.capacity
        good = r._intact_windows(rows, envs, consecutive_frames=self.consecutive)
        if self.hard:
            first = good.cumsum(0, dtype=torch.int32) <= self.batch - self.hard
            frames = r._data["frame"][rows[:, 0], envs]
            preferred = self.priority[torch.where(good, frames, 0)]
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
        """Shuffle before any caller-side augmentation."""
        if self.hard:
            rows, envs = rows[order], envs[order]
        return self.replay._gather_complete(rows, envs)

    def sample(self, select: Callable, fetch: Callable) -> dict[str, torch.Tensor]:
        """Draw with the replay's generator, outside either captured region."""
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
        raise RuntimeError("Insufficient intact model replay windows")
