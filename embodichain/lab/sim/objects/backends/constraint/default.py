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
"""PhysX fixed joints owned by individual DexSim arenas."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any

import numpy as np

import torch

from .base import ConstraintView

if TYPE_CHECKING:
    from ....cfg import RigidConstraintCfg
    from ...articulation import Articulation
    from ...rigid_object import RigidObject
    from ...constraint import RigidConstraint
    from ....sim_manager import SimulationManager

__all__: list[str] = []


class DefaultConstraintView(ConstraintView):
    """Perform the host transfer once per update, then edit native joints."""

    def __init__(
        self,
        manager: SimulationManager,
        cfg: RigidConstraintCfg,
        first: RigidObject | Articulation,
        second: RigidObject | Articulation,
    ) -> None:
        super().__init__(cfg, first, second)
        self._manager = weakref.proxy(manager)
        self._handles = [None] * manager.num_envs

    def handles(self, constraint: RigidConstraint) -> list[Any]:
        return self._handles

    def validity(self, ids: list[int]) -> list[bool]:
        return [self._handles[i].is_valid() for i in ids]

    def _name(self, i: int) -> str:
        return self.cfg.name if len(self._handles) == 1 else f"{self.cfg.name}_{i}"

    def _create(self, i: int, frames: np.ndarray) -> None:
        arena = self._manager.get_env(i)

        def actor(obj: RigidObject) -> Any:
            entity = obj._entities[i]
            return entity.native() if obj.is_spawn_bound is True else entity

        def body(obj: RigidObject | Articulation, link: str | None) -> Any:
            if link is None:
                return actor(obj).get_rigid_body()
            return obj._entities[i].render_articulation.get_physical_body(link)

        if self.cfg.link_name_a is not None or self.cfg.link_name_b is not None:
            create = arena.create_fixed_constraint_bodies
            first = body(self.first, self.cfg.link_name_a)
            second = body(self.second, self.cfg.link_name_b)
        else:
            create = arena.create_fixed_constraint
            first, second = actor(self.first), actor(self.second)
        if first is None or second is None:
            raise RuntimeError(
                f"Missing fixed constraint endpoint for {self._name(i)!r}."
            )
        handle = create(self._name(i), first, second, frames[0], frames[1])
        if handle is None:
            raise RuntimeError(f"Failed to create constraint {self._name(i)!r}.")
        self._handles[i] = handle

    def _remove(self, i: int) -> None:
        if self._handles[i] is not None:
            self._manager.get_env(i).remove_constraint(self._name(i))
            self._handles[i] = None

    def write(
        self, ids: torch.Tensor, enabled: torch.Tensor, frames: torch.Tensor
    ) -> None:
        selection = ids.tolist()
        mask = enabled.tolist()
        poses = frames.detach().cpu().numpy()
        created = []
        # All additions must succeed before any existing joint is touched.
        try:
            for i, active, pair in zip(selection, mask, poses, strict=True):
                if active and self._handles[i] is None:
                    self._create(i, pair)
                    created.append(i)
        except Exception:
            for i in created:
                self._remove(i)
            raise
        new = set(created)
        for i, active, pair in zip(selection, mask, poses, strict=True):
            if not active:
                self._remove(i)
            elif i not in new:
                for side, frame in enumerate(pair):
                    if self._handles[i].set_local_pose(side, frame) < 0:
                        raise RuntimeError(f"Could not update {self._name(i)!r}.")

    def close(self) -> None:
        for i in range(len(self._handles)):
            self._remove(i)
