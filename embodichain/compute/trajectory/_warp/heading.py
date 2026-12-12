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

"""Batched velocity heading commands for CUDA inference."""

from __future__ import annotations

import torch
import warp as wp

from embodichain.utils.device_utils import current_warp_stream

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.kernel
def _update_heading_commands(
    command: wp.array2d(dtype=float),
    root_pose: wp.array2d(dtype=float),
    target: wp.array(dtype=float),
    heading: wp.array(dtype=wp.bool),
    standing: wp.array(dtype=wp.bool),
    bounds: wp.array2d(dtype=float),
    gain: float,
):
    row = wp.tid()
    if standing[row]:
        command[row, 0] = 0.0
        command[row, 1] = 0.0
        command[row, 2] = 0.0
    elif heading[row]:
        x = root_pose[row, 3]
        y = root_pose[row, 4]
        z = root_pose[row, 5]
        w = root_pose[row, 6]
        yaw = wp.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        error = target[row] - yaw
        angular_velocity = gain * wp.atan2(wp.sin(error), wp.cos(error))
        lower = bounds[2, 0]
        upper = bounds[2, 1]
        if wp.isnan(angular_velocity) or wp.isnan(lower) or wp.isnan(upper):
            command[row, 2] = wp.nan
        else:
            command[row, 2] = wp.min(wp.max(angular_velocity, lower), upper)


def update_heading_commands(
    command: torch.Tensor,
    root_pose: torch.Tensor,
    target: torch.Tensor,
    heading: torch.Tensor,
    standing: torch.Tensor,
    bounds: torch.Tensor,
    gain: float,
) -> None:
    """Apply the yaw controller and standing mask to the three velocity commands."""
    arrays = (command, root_pose, target, heading, standing, bounds)
    wp.launch(
        _update_heading_commands,
        dim=command.shape[0],
        inputs=[*(wp.from_torch(array, return_ctype=True) for array in arrays), gain],
        device=str(command.device),
        stream=current_warp_stream(command.device),
    )
