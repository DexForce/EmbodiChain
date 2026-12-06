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

"""Owned fields shared by the catch fixture, motion adapter and evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from embodichain.lab.gs_world import JointFeedback


@dataclass(frozen=True)
class ArmState:
    """Owned joint positions and world rigid-body poses, ordered as in the FR3 fixture."""

    joints: np.ndarray
    bodies: np.ndarray


def feedback(state: ArmState) -> JointFeedback:
    wrist = state.bodies[6]
    rot = Rotation.from_quat(wrist[3:])
    tcp = wrist[:3] + rot.apply([0, 0, 0.307]) - [-0.5, -0.5, -0.1]
    quat = (rot * Rotation.from_euler("z", np.pi / 2)).as_quat(canonical=True)
    return JointFeedback(
        torch.tensor(state.joints[:7])[None],
        torch.tensor(np.r_[tcp, quat], dtype=torch.float32)[None],
    )


def cup_local(state: ArmState) -> np.ndarray:
    wrist = state.bodies[6]
    rot = Rotation.from_quat(wrist[3:])
    floor = wrist[:3] + rot.apply([0.16, 0, 0.15])
    return rot.inv().apply(state.bodies[9, :3] - floor) * [1, -1, -1]
