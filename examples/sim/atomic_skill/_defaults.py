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

"""Shared dimensions, calibration constants and display defaults."""

from __future__ import annotations

from embodichain.extensions.robots._manipulation._defaults import (
    GRIPPER_URDF_PATH as GRIPPER_URDF_PATH,
    GRIPPER_HAND_JOINT_PATTERN as GRIPPER_HAND_JOINT_PATTERN,
    ROBOTIQ_2F_140_URDF_PATH as ROBOTIQ_2F_140_URDF_PATH,
    ROBOTIQ_HAND_JOINT_PATTERN as ROBOTIQ_HAND_JOINT_PATTERN,
    _UR_TUTORIAL_QPOS_LIMITS as _UR_TUTORIAL_QPOS_LIMITS,
    DEFAULT_GRIPPER_CLOSE_QPOS as DEFAULT_GRIPPER_CLOSE_QPOS,
    DEXUNI_CUBE_CLOSE_QPOS as DEXUNI_CUBE_CLOSE_QPOS,
    NEWTON_GRASP_CONTACT_STIFFNESS as NEWTON_GRASP_CONTACT_STIFFNESS,
    NEWTON_GRASP_CONTACT_DAMPING as NEWTON_GRASP_CONTACT_DAMPING,
    NEWTON_GRASP_TORSIONAL_FRICTION as NEWTON_GRASP_TORSIONAL_FRICTION,
    NEWTON_GRASP_ROLLING_FRICTION as NEWTON_GRASP_ROLLING_FRICTION,
    NEWTON_NATIVE_CONTACT_DIMENSION as NEWTON_NATIVE_CONTACT_DIMENSION,
    NEWTON_NATIVE_CONTACT_SETTLE_DURATION as NEWTON_NATIVE_CONTACT_SETTLE_DURATION,
    _FRANKA_TUTORIAL_BASE_ROTATION as _FRANKA_TUTORIAL_BASE_ROTATION,
    _GRIPPER_CONTACT_LINK_PATTERN as _GRIPPER_CONTACT_LINK_PATTERN,
)

from .defaults import DEFAULT_RECORD_SIZE

RECORD_WIDTH, RECORD_HEIGHT = DEFAULT_RECORD_SIZE
VIEWER_WIDTH = 1600
VIEWER_HEIGHT = 900
AUTO_PLAY_RECORD_FPS = 20
AUTO_PLAY_RECORD_MAX_MEMORY = 2048
DEFAULT_AUTO_PLAY_LOOK_AT = (
    (-1.25, -1.15, 0.95),
    (-0.25, -0.02, 0.25),
    (0.0, 0.0, 1.0),
)
DEFAULT_AXIS_LEN = 0.06
DEFAULT_AXIS_SIZE = 0.003

DEFAULT_TUTORIAL_LIGHT_POS = (1.0, 0.0, 3.0)
DEFAULT_TUTORIAL_SUN_DIRECTION = (0.0, 0.0, -1.0)
DEFAULT_TUTORIAL_SUN_INTENSITY = 5.0
TOP_DOWN_EEF_ROTATION = (
    (-0.0539, -0.9985, -0.0022),
    (-0.9977, 0.0540, -0.0401),
    (0.0401, 0.0000, -0.9992),
)
