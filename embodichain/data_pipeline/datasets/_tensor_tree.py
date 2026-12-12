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

"""Private CPU tensor-tree traversal shared by caches and shards."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any
import torch


def _map(tree: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if isinstance(tree, torch.Tensor):
        return fn(tree)
    if isinstance(tree, Mapping):
        keys = tree.keys()
        # TensorDict forbids truth conversion and iterates over batch rows.
        # Mapping traversal must explicitly use its key view instead.
        if len(keys) and all(isinstance(key, str) for key in keys):
            return {key: _map(tree[key], fn) for key in sorted(keys)}
    raise TypeError("Expected tensors and nonempty string-key mappings")


def _leaves(tree: Any) -> list[torch.Tensor]:
    result = []
    _map(tree, lambda t: result.append(t) or t)
    return result


def _bytes(tree: Any) -> int:
    return sum(t.numel() * t.element_size() for t in _leaves(tree))
