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

"""Bounded bidirectional search for joint-space transitions."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ._budget import _planning_call

__all__: list[str] = []


class _Tree:
    """Dense nodes and parent indices, in allocation order."""

    def __init__(self, root: np.ndarray, capacity: int) -> None:
        self.nodes = np.empty((capacity + 1, root.size), dtype=np.float64)
        self.nodes[0] = root
        self.parents = np.empty(capacity + 1, dtype=np.intp)
        self.size = 1

    def nearest(self, q: np.ndarray) -> int:
        delta = self.nodes[: self.size] - q
        return int(np.einsum("ij,ij->i", delta, delta).argmin())

    def append(self, q: np.ndarray, parent: int) -> int:
        i = self.size
        self.nodes[i] = q
        self.parents[i] = parent
        self.size += 1
        return i

    def branch(self, i: int) -> list[np.ndarray]:
        path = []
        while i:
            path.append(self.nodes[i].copy())
            i = self.parents[i]
        path.append(self.nodes[0].copy())
        return path


def _connect(
    start: np.ndarray,
    goal: np.ndarray,
    bounds: np.ndarray,
    clear: Callable[[np.ndarray, np.ndarray], bool],
    *,
    rng: np.random.Generator,
    max_extensions: int,
    step: float,
) -> list[np.ndarray] | None:
    """Return an ordered path including endpoints, or fail within a fixed budget.

    The caller checks endpoints. Every extension, including a blocked one
    or a greedy connection step, consumes one unit. Shortcutting is linear
    in the resulting branch length and never skips a caller-owned waypoint.
    """
    if clear(start, goal):
        return [start, goal]
    trees = (_Tree(start, max_extensions), _Tree(goal, max_extensions))
    remaining = max_extensions
    reverse = False
    while remaining:
        a, b = trees[::-1] if reverse else trees
        sample = rng.uniform(bounds[:, 0], bounds[:, 1])
        # Bias alternate samples locally. Wide joint limits would otherwise
        # spend most extensions far from short workcell transits.
        if rng.random() < 0.5:
            center = start + (goal - start) * rng.random()
            sample = np.clip(center + rng.normal(0, step, start.size), *bounds.T)
        parent = a.nearest(sample)
        q = a.nodes[parent]
        delta = sample - q
        proposal = q + delta * min(1.0, step / max(float(np.linalg.norm(delta)), 1e-12))
        remaining -= 1
        if clear(q, proposal):
            tip = a.append(proposal, parent)
            j = b.nearest(proposal)
            while remaining:
                q = b.nodes[j]
                delta = proposal - q
                distance = float(np.linalg.norm(delta))
                reached = distance <= step
                next_q = proposal if reached else q + delta * (step / distance)
                remaining -= 1
                if not clear(q, next_q):
                    break
                if reached:
                    path = a.branch(tip)[::-1] + b.branch(j)
                    if reverse:
                        path.reverse()
                    simple = [path[0]]
                    for i in range(1, len(path) - 1):
                        if not clear(simple[-1], path[i + 1]):
                            simple.append(path[i])
                    simple.append(path[-1])
                    return simple
                j = b.append(next_q, j)
        reverse = not reverse
    return None


@_planning_call("check")
def _edge_clear(
    a: np.ndarray, b: np.ndarray, valid: Callable[[np.ndarray], bool], resolution: float
) -> bool:
    """Sample a closed segment, including zero-length holds."""
    delta = b - a
    intervals = max(1, int(np.ceil(np.abs(delta).max() / resolution)))
    if intervals > 4096:
        return False
    return (
        valid(a)
        and valid(b)
        and all(valid(a + delta * (k / intervals)) for k in range(1, intervals))
    )
