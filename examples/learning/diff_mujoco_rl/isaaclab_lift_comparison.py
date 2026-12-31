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
"""Evaluate transferable approach and joint costs on the unmodified lift task."""

from __future__ import annotations

from typing import Any

import torch

if __package__:
    from .tasks._lift_reward import _approach
else:
    from tasks._lift_reward import _approach

__all__ = ["install_reward"]


def _pads(sheet: bool) -> tuple[str, str]:
    return (
        ("panda_leftfinger", "panda_rightfinger")
        if sheet
        else ("openarm_left_finger", "openarm_right_finger")
    )


def install_reward(env: Any, sheet: bool) -> None:
    """Preserve all original observations, curriculum counters and success metrics."""
    from isaaclab.utils.math import combine_frame_transforms

    robot = env.scene["robot"]
    obj = env.scene["object"].data
    pad_ids = [robot.body_names.index(name) for name in _pads(sheet)]
    joint_ids = [
        robot.joint_names.index(("panda_joint" if sheet else "openarm_joint") + str(i))
        for i in range(1, 8)
    ]
    actions = env.action_manager
    official = env.reward_manager.compute
    offsets = torch.tensor(
        [0.0, 0.004, 0.0445] if sheet else [0.0, 0.0, 0.080], device=env.device
    )
    plate = torch.tensor([0.034, 0.021, 0.003], device=env.device)
    origin = env.scene.env_origins

    def compute(dt: float) -> torch.Tensor:
        official(dt=dt)
        center = obj.root_pos_w.torch - origin
        q = obj.root_quat_w.torch[:, [3, 0, 1, 2]]
        pads, _ = combine_frame_transforms(
            robot.data.body_pos_w.torch[:, pad_ids].reshape(-1, 3),
            robot.data.body_quat_w.torch[:, pad_ids].reshape(-1, 4),
            offsets.expand(2 * env.num_envs, 3),
        )
        a, b = (pads.view(-1, 2, 3) - origin[:, None]).unbind(1)
        support = None
        if sheet:
            axis = torch.nn.functional.normalize(a - b, dim=1)
            t = 2 * torch.linalg.cross(q[:, 1:], axis)
            local = axis - q[:, :1] * t + torch.linalg.cross(q[:, 1:], t)
            support = (plate * local.abs()).sum(1)
            shift = offsets.new_tensor([0.0, 0.0, 0.0135])
            a, b = a - shift, b - shift
        # The native task has no filtered pad loads. Omit the entire gated
        # transport term, including its constant. Do not synthesize a grip.
        approach, _, _ = _approach(
            (a, b, center), q, 0.004 if sheet else 0.005, support
        )
        velocity = robot.data.joint_vel.torch[:, joint_ids]
        return (
            approach
            - 0.04 * (actions.action - actions.prev_action).square().sum(1)
            - 0.0003 * velocity.square().sum(1)
        )

    env.reward_manager.compute = compute
