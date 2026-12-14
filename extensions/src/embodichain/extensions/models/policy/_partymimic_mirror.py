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

"""Sagittal mirroring between RP1 frames and the PartyMimic policy frame."""

from __future__ import annotations

import mujoco
import numpy as np

from embodichain.extensions.models.policy.partymimic import PartyMimicState

__all__ = ["CONTROL_DT", "PHYSICS_DT", "SagittalMirror", "mirror_sparse_poses"]

CONTROL_DT = 0.02
PHYSICS_DT = 0.005


def mirror_sparse_poses(poses: np.ndarray) -> np.ndarray:
    """Reflect sagittally and exchange the left and right wrists and ankles."""
    mirrored = poses[..., [0, 1, 3, 2, 5, 4], :].copy()
    mirrored[..., [1, 3, 5]] *= -1
    return mirrored


class SagittalMirror:
    """Transform RP1 state and joint targets between sagittally reflected frames."""

    def __init__(self, model: mujoco.MjModel, joint_names: tuple[str, ...]) -> None:
        indices = {name: index for index, name in enumerate(joint_names)}
        self._partners = np.asarray(
            [
                indices[
                    name.replace("left_", "@")
                    .replace("right_", "left_")
                    .replace("@", "right_")
                ]
                for name in joint_names
            ]
        )
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        axes = np.asarray([data.xaxis[model.joint(name).id] for name in joint_names])
        # Angular vectors reflect as -M w, with M = diag(1, -1, 1).
        reflected_axes = axes * [-1, 1, -1]
        alignment = np.sum(axes[self._partners] * reflected_axes, axis=1)
        if not np.allclose(np.abs(alignment), 1, atol=1e-6):
            raise ValueError("Expected bilateral RP1 joint axes.")
        self._signs = np.sign(alignment).astype(np.float32)

    def joints(self, values: np.ndarray) -> np.ndarray:
        """Reflect positions, velocities or position targets in policy joint order."""
        return values[self._partners] * self._signs

    def state(self, state: PartyMimicState) -> PartyMimicState:
        """Reflect an observed RP1 sample before inference."""
        return PartyMimicState(
            self.joints(np.asarray(state.joint_position)),
            self.joints(np.asarray(state.joint_velocity)),
            np.asarray(state.root_quaternion) * [-1, 1, -1, 1],
            np.asarray(state.root_angular_velocity) * [-1, 1, -1],
        )
