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

"""Restore module modes through their lifecycle hooks."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

from torch import nn

__all__: list[str] = []


def _restore_module_modes(modes: Sequence[tuple[nn.Module, bool]]) -> None:
    """Restore a root-first snapshot, including custom train/eval side effects."""
    if not modes:
        return
    saved_modes = dict(modes)
    children = {
        module: tuple(child for child in module.children() if child in saved_modes)
        for module in saved_modes
    }
    parents = dict.fromkeys(saved_modes, 0)
    for descendants in children.values():
        for child in descendants:
            parents[child] += 1
    pending = deque(module for module, count in parents.items() if count == 0)
    while pending:
        module = pending.popleft()
        training = saved_modes[module]
        # Root restoration runs custom hooks (for example, weight unmerging).
        # Restore shared descendants after every parent: modules() is depth-first
        # and can list a shared child before a later parent's mixed-mode subtree.
        if module is modes[0][0] or module.training != training:
            module.train(training)
        for child in children[module]:
            parents[child] -= 1
            if parents[child] == 0:
                pending.append(child)
