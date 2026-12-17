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

"""Shared configuration for standalone native USD articulation selections."""

from __future__ import annotations

from typing import Any, ClassVar

from embodichain.data import get_data_path
from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    RigidBodyPhysicsCfg,
    RobotCfg,
    UsdSourceCfg,
)
from embodichain.lab.sim.utility.cfg_utils import merge_robot_cfg


class _NativeUsdCfg(RobotCfg):
    _catalog_id: ClassVar[str]
    _asset_path: ClassVar[str]
    _prim_path: ClassVar[str]
    _groups: ClassVar[dict[str, tuple[str, ...]]]
    _spawn_height: ClassVar[float] = 0.3

    @classmethod
    def from_dict(cls, init_dict: dict[str, Any]) -> _NativeUsdCfg:
        """Select the published articulation and apply caller overrides."""
        cfg = cls()
        cfg._build_defaults(init_dict)
        return merge_robot_cfg(cfg, init_dict)

    def _build_defaults(self, options: dict[str, Any]) -> None:
        self.uid = self._catalog_id
        if "source" not in options:
            self.source = UsdSourceCfg(
                file_path=get_data_path(self._asset_path),
                source_prim_path=self._prim_path,
            )
        self.source_pose_mode = "config"
        self.init_pos = [0.0, 0.0, self._spawn_height]
        self.control_parts = {
            part: list(joints) for part, joints in self._groups.items()
        }
        self.solver_cfg = {}
        self.root_props = ArticulationRootPropertiesCfg(
            fixed_base=True, self_collision_enabled=False
        )
        self.attrs = RigidBodyPhysicsCfg()
