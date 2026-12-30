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

"""Compatibility imports for the shared manipulation fixtures."""

from __future__ import annotations

from embodichain.extensions.robots._manipulation.gripper_geometry import (
    geometry_from_asset as geometry_from_asset,
    mounted_gripper_geometry as mounted_gripper_geometry,
)

__all__ = ["geometry_from_asset", "mounted_gripper_geometry"]
