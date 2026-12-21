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

"""Lifetime helpers shared by simulator owners and legacy script hosts."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
import queue
import threading
import traceback

__all__: list[str] = []


def _clear_failure_frames(error: BaseException) -> None:
    """Drop native views held by unwound frames, preserving traceback locations."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        # clear_frames skips executing frames, including the caller of close().
        traceback.clear_frames(current.__traceback__)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)


class _CleanupQueue:
    """FIFO for legacy destroy requests, cancellable by the owning manager.

    Bound methods identify the actual owner even after an instance ID is reused.
    Never hold the queue lock across a native call.
    """

    def __init__(self) -> None:
        self._pending: OrderedDict[Callable[[], None], None] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, task: Callable[[], None]) -> None:
        with self._lock:
            self._pending[task] = None

    def discard(self, task: Callable[[], None]) -> None:
        with self._lock:
            self._pending.pop(task, None)

    def get_nowait(self) -> Callable[[], None]:
        with self._lock:
            if not self._pending:
                raise queue.Empty
            return self._pending.popitem(last=False)[0]

    def qsize(self) -> int:
        with self._lock:
            return len(self._pending)

    def empty(self) -> bool:
        return self.qsize() == 0
