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

from embodichain.extensions.robots._manipulation.tcp_presets import (
    UR5_PGI_TCP as UR5_PGI_TCP,
    UR5_PGI_GRASP_TCP as UR5_PGI_GRASP_TCP,
    FRANKA_PGI_TCP as FRANKA_PGI_TCP,
    FRANKA_PGI_HANDOVER_TCP as FRANKA_PGI_HANDOVER_TCP,
    UR10_ROBOTIQ_2F_140_TCP as UR10_ROBOTIQ_2F_140_TCP,
    UR5_ROBOTIQ_2F_140_HANDOVER_TCP as UR5_ROBOTIQ_2F_140_HANDOVER_TCP,
    FRANKA_ROBOTIQ_2F_140_HANDOVER_TCP as FRANKA_ROBOTIQ_2F_140_HANDOVER_TCP,
    UR5_PGC_140_50_HANDOVER_TCP as UR5_PGC_140_50_HANDOVER_TCP,
    FRANKA_PGC_140_50_HANDOVER_TCP as FRANKA_PGC_140_50_HANDOVER_TCP,
    UR10_PGC_140_50_HANDOVER_TCP as UR10_PGC_140_50_HANDOVER_TCP,
    sample_tool_tcp as sample_tool_tcp,
    RobotPreset as RobotPreset,
    ToolPoint as ToolPoint,
)

__all__ = [
    "UR5_PGI_TCP",
    "UR5_PGI_GRASP_TCP",
    "FRANKA_PGI_TCP",
    "FRANKA_PGI_HANDOVER_TCP",
    "UR10_ROBOTIQ_2F_140_TCP",
    "UR5_ROBOTIQ_2F_140_HANDOVER_TCP",
    "FRANKA_ROBOTIQ_2F_140_HANDOVER_TCP",
    "UR5_PGC_140_50_HANDOVER_TCP",
    "FRANKA_PGC_140_50_HANDOVER_TCP",
    "UR10_PGC_140_50_HANDOVER_TCP",
    "sample_tool_tcp",
]
