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

"""Run forward with the eight-joint ant, following the Isaac Lab ant task."""

# Model adapted from IsaacGymEnvs nv_ant.xml (BSD-3-Clause).
from __future__ import annotations

from embodichain.extensions.tasks.locomotion._walk import DiffWalkEnv
from embodichain.lab.gym.utils.registration import register_env

__all__ = ["DiffAntEnv"]


@register_env("DiffAnt-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffAntEnv(DiffWalkEnv):
    """Eight torque-controlled joints, 7.5 N m per unit action.

    Each motor and its 0.1 N m s/rad joint damping are one velocity drive of
    gain 0.1, so a unit action is a velocity target of 75 rad/s.
    """

    URDF = "locomotion/diff_ant/ant.urdf"
    JOINTS = (
        "hip_1",
        "ankle_1",
        "hip_2",
        "ankle_2",
        "hip_3",
        "ankle_3",
        "hip_4",
        "ankle_4",
    )
    COMMAND = (75.0,) * 8
    GEAR = (1.0,) * 8
    REST = (0.0, 0.785398, 0.0, -0.785398, 0.0, -0.785398, 0.0, 0.785398)
    FEET = ("front_left_foot", "front_right_foot", "left_back_foot", "right_back_foot")
    FOOT_FRAMES = (
        (0.38268343, 0.0, 0.0, 0.92387953),
        (0.92387953, 0.0, 0.0, 0.38268343),
    ) * 2
    FLOOR = 0.31
    ALIVE = 0.5
    FALL_PENALTY = 2.0
    EFFORT_COST = 0.005
    POWER_COST = 0.05
    LIMIT_COST = 0.1
    LIMIT_START = 0.99
    TURN_RATE_SCALE = 1.0
    JOINT_RATE_SCALE = 0.2
    WRENCH_SCALE = 0.1
