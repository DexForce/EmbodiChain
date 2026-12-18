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

import math

RECORD_WIDTH = 640
RECORD_HEIGHT = 480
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

GRIPPER_URDF_PATH = "DH_PGI_140_80/DH_PGI_140_80.urdf"
GRIPPER_HAND_JOINT_PATTERN = "gripper_finger1_joint_1"
ROBOTIQ_2F_140_URDF_PATH = "Robotiq/robotiq_arg2f_140/robotiq_arg2f_140.urdf"
ROBOTIQ_HAND_JOINT_PATTERN = r".*(?:finger|knuckle)_joint"
# DexSim canonicalizes the UR source URDF's rounded +/-6.2832 limits to +/-2*pi.
# Configure the solver with that physical range up front to avoid a no-op limit-sync
# warning during tutorial robot construction.
_UR_TUTORIAL_QPOS_LIMITS: tuple[tuple[float, float], ...] = tuple(
    (-2.0 * math.pi, 2.0 * math.pi) for _ in range(6)
)
DEFAULT_GRIPPER_CLOSE_QPOS = 0.036
# UR5/DH-PGI calibration for the 5 cm cube with one-way DexUni contacts.
DEXUNI_CUBE_CLOSE_QPOS = 0.013
NEWTON_GRASP_CONTACT_STIFFNESS = 4.0e4
NEWTON_GRASP_CONTACT_DAMPING = 4.0e2
# MuJoCo-Warp's default contact dimension (3) has no torsional friction.  A
# parallel-jaw grasp needs spin resistance as well as normal stiffness. Values
# were selected from Newton's native-contact examples and a fixed-seed
# Default-backend cube pick/place comparison. ``rolling_friction`` is retained
# for solvers/condim=6 that consume it; MuJoCo-Warp condim=4 activates
# torsional friction only. Keep this tutorial-local candidate profile on
# manipulation contact surfaces rather than using it as a world-wide Newton
# material.
NEWTON_GRASP_TORSIONAL_FRICTION = 0.1
NEWTON_GRASP_ROLLING_FRICTION = 0.01
# The official Newton native-contact grasp example uses condim=4 to retain
# torsional friction. The tutorial profile applies it just before replay.
NEWTON_NATIVE_CONTACT_DIMENSION = 4
# Native MuJoCo contacts need a short hold after the gripper first reaches its
# commanded grasp position. Keep this as a duration rather than a raw number of
# updates so the helper remains correct if a tutorial changes its control rate.
NEWTON_NATIVE_CONTACT_SETTLE_DURATION = 0.24
DEFAULT_TUTORIAL_LIGHT_POS = (1.0, 0.0, 3.0)
DEFAULT_TUTORIAL_SUN_DIRECTION = (0.0, 0.0, -1.0)
DEFAULT_TUTORIAL_SUN_INTENSITY = 5.0
_FRANKA_TUTORIAL_BASE_ROTATION = (0.0, 0.0, 180.0)
_GRIPPER_CONTACT_LINK_PATTERN = (
    r"(?:.*_)?(?:gripper_finger[12]_link_1|finger[12]_link|"
    r"(?:left|right)_(?:outer|inner)_(?:finger(?:_pad)?|knuckle))"
)
TOP_DOWN_EEF_ROTATION = (
    (-0.0539, -0.9985, -0.0022),
    (-0.9977, 0.0540, -0.0401),
    (0.0401, 0.0000, -0.9992),
)
