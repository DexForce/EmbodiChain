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

"""Select the shared DexSim geometry adjoint for Newton contact snapshots."""

from __future__ import annotations

from functools import cache
import os
from types import ModuleType

import torch
import warp as wp

__all__: list[str] = []


@cache
def _native_module() -> ModuleType | None:
    # Source builds can provide the same bindings as a standalone module.
    try:
        import _newton_adjoint_native as native
    except ModuleNotFoundError as error:
        if error.name != "_newton_adjoint_native":
            raise
        from dexsim.cuda import pybind

        native = getattr(pybind, "_newton_adjoint_native", None)
    return native


def _backend(device: torch.device, operation: str) -> ModuleType | None:
    """Resolve the implementation once per forward, including retained graphs."""
    choice = os.environ.get("EMBODICHAIN_CONTACT_VJP", "auto")
    if choice not in ("auto", "cuda", "warp"):
        raise ValueError("EMBODICHAIN_CONTACT_VJP must be auto, cuda or warp")
    if device.type != "cuda" or choice == "warp":
        return None
    module = _native_module()
    if hasattr(module, operation):
        return module
    if choice == "cuda":
        raise RuntimeError(f"DexSim lacks the requested CUDA operation {operation}")
    return None


def _array(value: wp.array) -> torch.Tensor:
    return wp.to_torch(value, requires_grad=False)


def _seed(value: torch.Tensor | None) -> torch.Tensor | None:
    return None if value is None else value.float().contiguous()
