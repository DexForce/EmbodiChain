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

"""AutoMate stroke, upstream pose metrics and disassembly rewards."""

from __future__ import annotations

import torch

__all__ = ["automate_pose_test", "removal_reward", "stroke"]


def automate_pose_test(
    relative: torch.Tensor,
    rot: torch.Tensor,
    offset: torch.Tensor,
    travel: torch.Tensor,
    *,
    removal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the v3.0.0 insertion test or the demonstration export height filter.

    The fixed frame is axis-aligned. The carrier is offset from the plug
    origin, so simply reading carrier height or tilting about its origin
    would give incorrect keypoints. The rotation maps the carrier frame to world coordinates.
    The assembly episode metric is an OR over time. For disassembly, compare
    the final height only. The upstream script exports demonstrations.
    """
    root = relative + (offset - (rot @ offset))
    dz = rot[..., 2]
    axis = torch.cat((dz[:, :2], dz[:, 2:] - 1), dim=1)
    # Four keypoints at [-75, -25, 25, 75] mm on each local Z axis.
    error = (
        sum((root + z * axis).norm(dim=-1) for z in (-0.075, -0.025, 0.025, 0.075))
        * 0.25
    )
    height = root[:, 2]
    valid = (
        height >= travel
        if removal
        else ((height > 0) & (height < travel) & (error < 0.015))
    )
    return valid & torch.isfinite(error), height, error


def stroke(
    command: torch.Tensor, action: torch.Tensor, travel: torch.Tensor, removal: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reserve time for servo lag and the eight-frame hold on long strokes."""
    # Budget 112 of the 150 commands for full-speed transit, retaining the
    # original signed drive and braking law. Only the long parts need extra speed.
    scale = ((travel + 0.0023) / (0.00046 * 112)).clamp_min(1.0)
    end = travel + 0.002 if removal else 0.0
    # Insertion starts at the rim. The faster long-stroke drive can jam
    # the plug there before the gripper settles. Blend from a lower speed
    # through the first 8 mm, without prescribing motion or aligning the part.
    if not removal:
        u = ((travel - command[:, 0]) / 0.008).clamp(0.0, 1.0)
        ramp = u.square() * (3.0 - 2.0 * u)
        scale = 1.0 + (scale - 1.0) * (1.55 * ramp - 0.55)
    gain = 1.0 + (scale - 1.0) * torch.tanh(650 * (command[:, 0] - end)).square()
    z, yaw = command.unbind(1)
    rate = 0.00006 + 0.00040 * torch.tanh((z - end).abs() * 650)
    z = torch.minimum(
        (z - rate * (action[:, 2] * gain)).clamp_min(-0.00012), travel + 0.0023
    )
    return z, torch.lerp(yaw, 0.095 * action[:, 3], 0.1)


def removal_reward(
    old: torch.Tensor,
    pose: torch.Tensor,
    goal: torch.Tensor,
    travel: torch.Tensor,
    carry: torch.Tensor,
    force: torch.Tensor,
    turn: torch.Tensor,
    angle: torch.Tensor,
    lateral: torch.Tensor,
    tilt: torch.Tensor,
    axial: torch.Tensor,
    held: torch.Tensor,
    violation: torch.Tensor,
    peak: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reward measured extraction and the requested post-extraction XY transfer."""
    relative = pose[:, :3] - goal
    centered = torch.exp(
        -0.5 * ((lateral / 0.00065).square() + (tilt / 0.045).square())
    )
    orientation = angle / 0.05
    at_goal = centered * torch.exp(
        -0.5 * ((axial / 0.0008).square() + orientation.square())
    )
    speed = (pose[:, :3] - old[:, :3]).norm(dim=1) / 0.00016
    still = torch.exp(-speed.square() - (turn / 0.009).square())
    advance = (old[:, 2] - goal[:, 2] - (travel + 0.002)).abs() - axial
    progress = (
        4 * torch.exp(-75 * axial)
        + 2 * torch.exp(-700 * axial)
        - 1.5 * torch.tanh(orientation).square()
    )
    # A two-pad product avoids the host scalar read in ProdBackward during capture.
    normalized = force / (force + 1)
    support = normalized[:, 0] * normalized[:, 1]
    reward = (
        1.5 * centered
        + support
        * (
            1
            + progress
            + 2 * torch.tanh(advance * 2000)
            + at_goal * (4 + 3 * still)
            + 0.25 * held.clamp(max=8)
        )
        - 6 * violation / 10
        - 2 * (peak >= 0.0008).float()
    )
    e2 = (relative[:, :2] - carry).square().sum(-1)
    rise = ((relative[:, 2] - travel) / 0.001).clamp(0.0, 1.0)
    bonus = 8.0 * rise.square() * (3.0 - 2.0 * rise) / (1.0 + e2 / 0.00030**2)
    return reward, bonus, (relative[:, 2] >= travel) & (e2 < 0.00020**2)
