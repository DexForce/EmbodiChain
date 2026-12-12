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

"""Context-local record of dynamic obstacles a plan was computed without.

A planner that falls back to planning without its dynamic obstacles notes them
here. The caller that opened the scope treats them like obstacles it left out
itself: their later motion does not change the plan's collision world. No
active scope records nothing.

A skill that plans several candidates and keeps only some of them plans each
candidate in its own scope. What a candidate's plans left out then travels with
the rows of its trajectory, and reaches the enclosing scope only for the rows
whose plan is kept.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar

import torch

__all__ = []


# A plan's scope keeps obstacle names. A candidate's scope also keeps the rows
# each obstacle was left out for, or ``None`` for every row its plans planned.
_Collected = set[str] | dict[str, torch.Tensor | None]

_LEFT_OUT: ContextVar[_Collected | None] = ContextVar(
    "embodichain_left_out_obstacles", default=None
)


def _note_into(
    collected: _Collected,
    entity_ids: Iterable[str],
    rows: torch.Tensor | None,
) -> None:
    if isinstance(collected, set):
        # The plan has a single ignore list for the entire batch. A partial
        # fallback must not suppress revisions on rows that used this obstacle.
        if rows is None or bool(rows.all()):
            collected.update(entity_ids)
        return
    for name in entity_ids:
        if name not in collected:
            collected[name] = None if rows is None else rows.clone()
        elif collected[name] is not None:
            previous = collected[name]
            collected[name] = None if rows is None else previous | rows


@contextmanager
def _collect_left_out_obstacles() -> Iterator[set[str]]:
    """Collect obstacles that plans made inside this scope were computed without.

    An enclosing scope also receives what a nested scope collected.
    """
    outer = _LEFT_OUT.get()
    collected: set[str] = set()
    token = _LEFT_OUT.set(collected)
    try:
        yield collected
    finally:
        _LEFT_OUT.reset(token)
        if outer is not None:
            _note_into(outer, collected, None)


@contextmanager
def _collect_candidate_left_out_obstacles() -> Iterator[dict[str, torch.Tensor | None]]:
    """Collect what the plans of a candidate leave out, without passing it on.

    The candidate may still be discarded, so the enclosing scope receives
    nothing from here. A caller that keeps rows of the candidate's plan notes
    them with :func:`_note_kept_left_out_obstacles`. Each obstacle maps to the
    rows it was left out for, or to ``None`` for every row the plans planned.
    """
    collected: dict[str, torch.Tensor | None] = {}
    token = _LEFT_OUT.set(collected)
    try:
        yield collected
    finally:
        _LEFT_OUT.reset(token)


def _note_left_out_obstacles(
    entity_ids: Iterable[str], rows: torch.Tensor | None = None
) -> None:
    """Record dynamic obstacles a successful plan was computed without.

    Args:
        entity_ids: The obstacles the plan was computed without.
        rows: The batch rows whose plans left them out. ``None`` stands for
            every row the plan succeeded on.
    """
    collected = _LEFT_OUT.get()
    if collected is not None:
        _note_into(collected, entity_ids, rows)


def _left_out_rows(
    collected: Mapping[str, torch.Tensor | None], planned: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Resolve a candidate's record to the rows in ``planned``."""
    return {
        name: planned.clone() if rows is None else rows & planned
        for name, rows in collected.items()
    }


def _merge_left_out_rows(
    primary: Mapping[str, torch.Tensor],
    retried: Mapping[str, torch.Tensor],
    restored: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Take the record of ``retried`` for the restored rows, and of ``primary`` elsewhere.

    The rows follow the trajectories they belong to when those are merged.
    """
    neither = torch.zeros_like(restored)
    return {
        name: torch.where(
            restored, retried.get(name, neither), primary.get(name, neither)
        )
        for name in primary.keys() | retried.keys()
    }


def _note_kept_left_out_obstacles(
    collected: Mapping[str, torch.Tensor | None], kept: torch.Tensor
) -> None:
    """Note what the plans kept for the ``kept`` rows were computed without."""
    for name, rows in _left_out_rows(collected, kept).items():
        if bool(rows.any()):
            _note_left_out_obstacles((name,), rows)
