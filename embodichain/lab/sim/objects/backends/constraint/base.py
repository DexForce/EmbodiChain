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
"""Internal native read/write contract for one replicated constraint."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from ....cfg import RigidConstraintCfg
    from ...articulation import Articulation
    from ...rigid_object import RigidObject
    from ...constraint import RigidConstraint

__all__: list[str] = []


class ConstraintView(ABC):
    """Map logical arena rows to one backend. The facade owns frames and activation."""

    def __init__(
        self,
        cfg: RigidConstraintCfg,
        first: RigidObject | Articulation,
        second: RigidObject | Articulation,
    ) -> None:
        self.cfg = cfg
        self.first = first
        self.second = second

    @property
    def is_ready(self) -> bool:
        """Whether this view can address the current backend resources."""
        return True

    def poses(
        self, ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read selected body transforms in the same reference frame."""

        def pose(obj: RigidObject | Articulation, link: str | None) -> torch.Tensor:
            if link is None:
                poses = obj.get_local_pose(to_matrix=True)
                return poses if ids is None else poses[ids]
            return obj.get_link_pose(link, env_ids=ids, to_matrix=True)

        return pose(self.first, self.cfg.link_name_a), pose(
            self.second, self.cfg.link_name_b
        )

    @abstractmethod
    def write(
        self, ids: torch.Tensor, enabled: torch.Tensor, frames: torch.Tensor
    ) -> None:
        """Apply selected rows with local frames shaped (K, 2, 4, 4)."""

    def validity(self, ids: list[int]) -> list[bool]:
        """Bound equality rows remain valid for the lifetime of their model."""
        return [True] * len(ids)

    @abstractmethod
    def handles(self, constraint: RigidConstraint) -> list[Any]:
        """Expose legacy per-arena handles only on request."""

    @abstractmethod
    def close(self) -> None:
        """Release the scene binding before either endpoint is destroyed."""
