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
"""Lossless temporary storage for full-size double-Hand adjoint tapes.

Only use on a tight device, outside graph capture. The autograd function
receives the original device, dtype and values again at backward time.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch

__all__ = ["host_tape"]


@contextmanager
def host_tape(nworld: int) -> Iterator[None]:
    """Save large per-substep dense solver matrices in pinned host memory."""

    def pack(value: torch.Tensor) -> torch.Tensor | tuple[torch.device, torch.Tensor]:
        if (
            value.is_cuda
            and value.ndim == 2
            and value.size(0) == nworld
            and value.size(1) in (1485, 2897)
        ):
            host = torch.empty_like(value, device="cpu", pin_memory=True)
            assert value.stride() == host.stride()
            host.copy_(value, non_blocking=True)
            return value.device, host
        return value.detach()

    def unpack(saved: torch.Tensor | tuple[torch.device, torch.Tensor]) -> torch.Tensor:
        if isinstance(saved, tuple):
            device, host = saved
            return host.to(device, non_blocking=True)
        return saved

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield
