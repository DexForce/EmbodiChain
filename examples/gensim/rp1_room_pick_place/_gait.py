# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
"""Build sparse5 stepping references from the measured stance."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ._scene_inputs import CONTROL_DT, smooth


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def yaw_of(matrices):
    base = matrices.reshape(3, 3)
    return float(np.arctan2(base[1, 0], base[0, 0]))


def segment(
    initial: np.ndarray,
    final_xy: np.ndarray,
    final_yaw: float,
    *,
    stride: float = 0.24,
    yaw_stride: float = 0.195,
    period: float = 0.55,
):
    """Rigid upper-body reference and planted-foot poses with bounded swing steps."""
    root0 = initial[0, :3].astype(float)
    yaw0 = yaw_of(Rotation.from_quat(initial[0, 3:]).as_matrix())
    dx = np.asarray(final_xy) - root0[:2]
    angle = float(wrap(final_yaw - yaw0))
    move_steps = max(
        1, int(np.ceil(max(np.linalg.norm(dx) / stride, abs(angle) / yaw_stride)))
    )
    count = move_steps + 2
    first = 0.33
    ts = (
        np.arange(int(np.ceil((first + count * period + 0.35) / CONTROL_DT)) + 1)
        * CONTROL_DT
    )
    active = np.clip((ts - first) / period, 0, count)
    progress = np.clip((active - 0.46) / move_steps, 0.0, 1.0)
    yaw = Rotation.from_euler("z", (yaw0 + angle * progress)[:, None])
    local = Rotation.from_euler("z", -yaw0).apply(initial[:, :3] - root0)
    local_rot = Rotation.from_euler("z", -yaw0) * Rotation.from_quat(initial[:, 3:])
    root = np.repeat(root0[None], len(ts), axis=0)
    blend = smooth(np.clip(ts / first, 0, 1)) * (
        1 - smooth(np.clip((ts - (first + (count - 1) * period)) / period, 0, 1))
    )
    root[:, :2] += progress[:, None] * dx
    lean = -0.038 * np.sin(np.pi * (active + 0.15)) * blend
    root += yaw.apply(np.c_[np.zeros(len(ts)), lean, np.zeros(len(ts))])
    root[:, 2] -= blend * (0.021 + 0.005 * np.cos(2 * np.pi * active))
    poses = np.repeat(initial[None], len(ts), axis=0)
    for k in range(4):
        poses[:, k, :3] = root + yaw.apply(np.repeat(local[k : k + 1], len(ts), axis=0))
        poses[:, k, 3:] = (yaw * local_rot[k]).as_quat()
    foot0 = initial[4:6, :3].astype(float).copy()
    prev_angle = np.zeros(2)
    arcs = np.zeros((len(ts), 2))
    for i in range(count):
        leg = i % 2
        idx = 4 + leg
        s = np.clip((ts - first - i * period) / (period - 0.075), 0, 1)
        goal_progress = min((i + 0.76) / move_steps, 1.0)
        yaw_end = Rotation.from_euler("z", yaw0 + angle * goal_progress)
        end = root0 + np.r_[goal_progress * dx, 0.0] + yaw_end.apply(local[idx])
        action = smooth(s)
        poses[:, idx, :3] += action[:, None] * (end - foot0[leg])
        poses[:, idx, 2] += (0.052 if abs(angle) > 0.6 else 0.061) * np.sin(
            np.pi * s
        ) ** 2
        arcs[:, leg] += action * (angle * goal_progress - prev_angle[leg])
        foot0[leg] = end
        prev_angle[leg] = angle * goal_progress
    for k in range(2):
        poses[:, 4 + k, 3:] = (
            Rotation.from_euler("z", (yaw0 + arcs[:, k])[:, None]) * local_rot[4 + k]
        ).as_quat()
    return poses.astype(np.float32)
