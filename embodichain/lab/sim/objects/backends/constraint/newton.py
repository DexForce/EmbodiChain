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
"""Device-side MuJoCo equality rows in composed DexUni."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import warp as wp

from embodichain.utils.device_utils import current_warp_stream
from embodichain.utils.math import quat_from_matrix, xyz_quat_to_4x4_matrix

from .base import ConstraintView

if TYPE_CHECKING:
    from ....cfg import RigidConstraintCfg
    from ...articulation import Articulation
    from ...rigid_object import RigidObject
    from ...constraint import RigidConstraint
    from ....spawn.constraints import _WeldAdapter

__all__: list[str] = []


@dataclass
class _WeldHandle:
    """Compatibility view, constructed only when handles are requested."""

    constraint: RigidConstraint
    index: int

    def is_valid(self) -> bool:
        return self.constraint.is_bound and bool(
            self.constraint.data.active[self.index]
        )

    def get_local_pose(self, actor_index: int) -> np.ndarray:
        return self.constraint.get_local_pose(actor_index, [self.index])[0]

    def get_relative_transform(self) -> np.ndarray:
        return self.constraint.get_relative_transform([self.index])[0]


class NewtonConstraintView(ConstraintView):
    """Use the model and row mapping for the current topology revision."""

    def __init__(
        self,
        owner: _WeldAdapter,
        cfg: RigidConstraintCfg,
        first: RigidObject | Articulation,
        second: RigidObject | Articulation,
    ) -> None:
        super().__init__(cfg, first, second)
        self.owner = owner

    @property
    def is_ready(self) -> bool:
        return self.cfg.name in self.owner.rows

    def handles(self, constraint: RigidConstraint) -> list[Any]:
        return [
            _WeldHandle(constraint, i) if active else None
            for i, active in enumerate(constraint.data.active.tolist())
        ]

    def poses(
        self, ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        context = self.owner.context
        rows = self.owner.rows[self.cfg.name]
        if ids is not None:
            rows = rows[ids]
        with wp.ScopedStream(current_warp_stream(rows.device)):
            data = context.model.mujoco
            poses = wp.to_torch(context.current_state.body_q)
            a = wp.to_torch(data.equality_constraint_body1)[rows]
            b = wp.to_torch(data.equality_constraint_body2)[rows]
            return xyz_quat_to_4x4_matrix(poses[a]), xyz_quat_to_4x4_matrix(poses[b])

    def write(
        self, ids: torch.Tensor, enabled: torch.Tensor, frames: torch.Tensor
    ) -> None:
        rows = self.owner.rows[self.cfg.name][ids]
        data = self.owner.context.model.mujoco
        a, b = frames.unbind(1)
        # Compiled MuJoCo welds store the B and A anchors independently.
        quat = quat_from_matrix(a[:, :3, :3] @ b[:, :3, :3].mT)
        pose = torch.cat((a[:, :3, 3], quat), dim=-1)
        with wp.ScopedStream(current_warp_stream(ids.device)):
            wp.to_torch(data.equality_constraint_anchor)[rows] = b[:, :3, 3]
            wp.to_torch(data.equality_constraint_relpose)[rows] = pose
            wp.to_torch(data.equality_constraint_enabled)[rows] = enabled
        self.owner.dirty = True

    def close(self) -> None:
        # The immutable native row stays disabled until the next topology build.
        self.owner.pairs.pop(self.cfg.name, None)
        self.owner.rows.pop(self.cfg.name, None)
