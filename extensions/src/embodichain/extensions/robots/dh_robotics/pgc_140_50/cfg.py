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

"""Standalone joint-space gripper presets."""

from __future__ import annotations

from embodichain.utils import configclass

from ..._native_urdf import _NativeJointSpaceGripperCfg
from ._gripper_defaults import get_gripper_defaults, get_pgc_140_50_m_defaults

__all__ = ["DHPGC14050Cfg", "DHPGC14050MCfg"]


@configclass
class DHPGC14050Cfg(_NativeJointSpaceGripperCfg):
    """Configure the DH-Robotics PGC-140-50 using native joint-space commands."""

    @classmethod
    def get_gripper_defaults(cls, variant: str | None = None) -> dict[str, object]:
        """Return the authored joint-space defaults without asset access."""
        return get_gripper_defaults(variant)


@configclass
class DHPGC14050MCfg(_NativeJointSpaceGripperCfg):
    """Configure the DH-Robotics PGC-140-50-M using native joint-space commands."""

    @classmethod
    def get_gripper_defaults(cls, variant: str | None = None) -> dict[str, object]:
        """Return the authored joint-space defaults without asset access."""
        return get_pgc_140_50_m_defaults(variant)
