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

"""Run forward with the 21-joint humanoid, following the Isaac Lab humanoid task."""

# Model adapted from IsaacGymEnvs nv_humanoid.xml (BSD-3-Clause).
from __future__ import annotations

from embodichain.extensions.tasks.locomotion._walk import DiffWalkEnv
from embodichain.lab.gym.utils.registration import register_env

__all__ = ["DiffHumanoidEnv"]


@register_env("DiffHumanoid-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffHumanoidEnv(DiffWalkEnv):
    """Twenty-one spring-loaded joints driven by a torque offset per unit action.

    Each joint is a position drive whose stiffness is the joint spring, so a unit
    action moves the spring rest angle by the motor torque over that stiffness.
    """

    URDF = "locomotion/diff_humanoid/humanoid.urdf"
    JOINTS = (
        "abdomen_z",
        "abdomen_y",
        "abdomen_x",
        "right_hip_x",
        "right_hip_z",
        "right_hip_y",
        "right_knee",
        "right_ankle_y",
        "right_ankle_x",
        "left_hip_x",
        "left_hip_z",
        "left_hip_y",
        "left_knee",
        "left_ankle_y",
        "left_ankle_x",
        "right_shoulder1",
        "right_shoulder2",
        "right_elbow",
        "left_shoulder1",
        "left_shoulder2",
        "left_elbow",
    )
    COMMAND = (
        3.375,
        3.375,
        6.75,
        4.5,
        4.5,
        6.75,
        18.0,
        11.25,
        11.25,
        4.5,
        4.5,
        6.75,
        18.0,
        11.25,
        11.25,
        6.75,
        6.75,
        22.5,
        6.75,
        6.75,
        22.5,
    )
    GEAR = (
        0.5,
        0.5,
        0.5,
        0.3333333333,
        0.3333333333,
        1.0,
        0.6666666667,
        0.1666666667,
        0.1666666667,
        0.3333333333,
        0.3333333333,
        1.0,
        0.6666666667,
        0.1666666667,
        0.1666666667,
        0.5,
        0.5,
        0.3333333333,
        0.5,
        0.5,
        0.3333333333,
    )
    REST = (0.0,) * 21
    FEET = ("left_foot", "right_foot")
    FOOT_FRAMES = ((0.16245985, 0.688191, 0.68819094, 0.16245985),) * 2
    FLOOR = 0.8
    ALIVE = 2.0
    FALL_PENALTY = 1.0
    EFFORT_COST = 0.01
    POWER_COST = 0.005
    LIMIT_COST = 0.25
    LIMIT_START = 0.98
    TURN_RATE_SCALE = 0.25
    JOINT_RATE_SCALE = 0.1
    WRENCH_SCALE = 0.01
