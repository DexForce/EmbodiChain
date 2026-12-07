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

"""Local ROS 2 source archive for the Tianyi 2.0 Pro."""

from __future__ import annotations

from .._assets import _XHumanoidSourceAsset

__all__ = ["XHumanoidTianyi2Pro"]


class XHumanoidTianyi2Pro(_XHumanoidSourceAsset):
    """Prepare the Tianyi 2.0 Pro URDF in the standard asset cache.

    Args:
        data_root: Asset root containing ``source/robot_description-TY2_Pro_ROS2.zip``.
    """

    cache_prefix = "XHumanoidTianyi2Pro"
    archive_name = "robot_description-TY2_Pro_ROS2.zip"
    archive_md5 = "a42ef6adafe5545806a93353d4eb0704"
    source_directory = "robot_description-TY2_Pro_ROS2/tianyi_description"
    ros_package = "tianyi_description"
    urdf_name = "tianyi_urdf.urdf"
