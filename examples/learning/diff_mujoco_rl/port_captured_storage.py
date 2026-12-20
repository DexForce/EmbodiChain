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
"""Hold the full two-hand dense tape in reusable, page-locked RAM.

A fixed pool persists through CUDA graph replay. The step sequence and shape
are determined by the unmodified 16-step rollout. Calls are ordered on one
CUDA stream, including copies. No compression or numerical conversion.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch

__all__ = ["pooled_tape"]


@contextmanager
def pooled_tape(nworld: int) -> Iterator[None]:
    """Use the first warmup pass to size the buffers available during capture."""
    buffers: list[torch.Tensor] = []
    cursor = 0
    backward = False
    last_stream = None

    def pack(value: torch.Tensor) -> torch.Tensor | tuple[torch.device, torch.Tensor]:
        nonlocal cursor, backward, last_stream
        if not (
            value.is_cuda
            and value.ndim == 2
            and value.size(0) == nworld
            and value.size(1) in (1485, 2897)
        ):
            return value.detach()
        capturing = torch.cuda.is_current_stream_capturing()
        stream = torch.cuda.current_stream()
        if backward:
            # Each window has exactly one reverse pass, then the next
            # forward is enqueued on the same stream or after its completion.
            backward = False
            cursor = 0
        if last_stream is None:
            last_stream = stream
        if stream != last_stream:
            if not capturing:
                last_stream.synchronize()
            last_stream = stream
        if cursor == len(buffers):
            assert not capturing, "capture requires a complete staging pass"
            buffers.append(torch.empty_like(value, device="cpu", pin_memory=True))
        host = buffers[cursor]
        assert (
            host.size() == value.size()
            and host.stride() == value.stride()
            and host.dtype == value.dtype
        )
        host.copy_(value, non_blocking=True)
        cursor += 1
        # Bound transient workspace on the eager path while staging long
        # physical windows. CUDA graph replay handles its own memory reuse.
        if not capturing and cursor % 24 == 0:
            stream.synchronize()
        return value.device, host

    def unpack(saved: torch.Tensor | tuple[torch.device, torch.Tensor]) -> torch.Tensor:
        nonlocal backward
        if isinstance(saved, tuple):
            backward = True
            device, host = saved
            return host.to(device, non_blocking=True)
        return saved

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield
    torch.cuda.synchronize()
