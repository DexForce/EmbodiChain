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
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

__all__ = []


_LEFT_OUT: ContextVar[set[str] | None] = ContextVar(
    "embodichain_left_out_obstacles", default=None
)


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
            outer.update(collected)


def _note_left_out_obstacles(entity_ids: Iterable[str]) -> None:
    """Record dynamic obstacles a successful plan was computed without."""
    collected = _LEFT_OUT.get()
    if collected is not None:
        collected.update(entity_ids)
