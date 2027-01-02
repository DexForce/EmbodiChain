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

"""Unweighted tensor terms for velocity tracking in the caller's reference frame."""

from __future__ import annotations

from torch import Tensor

from .contracts._math import joint_limit_cost

__all__ = [
    "action_rate_l2",
    "angular_tracking",
    "joint_l2",
    "joint_limit_cost",
    "joint_target",
    "linear_tracking",
    "planar_l2",
    "policy_observations",
]


def joint_target(action: Tensor, scale: float | Tensor, default: Tensor) -> Tensor:
    """Convert normalized offsets into joint targets.

    Args:
        action: Batched offsets in policy joint order.
        scale: Scalar or per-joint action scale.
        default: Reference joint positions in the same order.

    Returns:
        Joint positions before actuator saturation.
    """
    return action * scale + default


def policy_observations(
    linear_velocity: Tensor,
    angular_velocity: Tensor,
    gravity: Tensor,
    command: Tensor,
    joint_offset: Tensor,
    joint_velocity: Tensor,
    action: Tensor,
) -> dict[str, Tensor]:
    """Return the common policy inputs in order, before optional scans and noise.

    Args:
        linear_velocity: Linear velocity in the body frame.
        angular_velocity: Angular velocity in the body frame.
        gravity: Gravity direction in the body frame.
        command: Target planar velocity and yaw rate.
        joint_offset: Joint positions relative to the reference pose.
        joint_velocity: Velocities in policy joint order.
        action: Most recent policy action.

    Returns:
        Named batched tensors in policy input order.
    """
    return {
        "base_lin_vel": linear_velocity,
        "base_ang_vel": angular_velocity,
        "projected_gravity": gravity,
        "velocity_commands": command,
        "joint_pos": joint_offset,
        "joint_vel": joint_velocity,
        "actions": action,
    }


def planar_l2(vector: Tensor) -> Tensor:
    """Measure the horizontal part of a vector.

    Args:
        vector: One vector per scene with the horizontal axes first.

    Returns:
        Squared horizontal length per scene.
    """
    return vector[:, :2].square().sum(-1)


def linear_tracking(
    command: Tensor, velocity_xy: Tensor, std: float
) -> tuple[Tensor, Tensor]:
    """Return the tracking reward and its squared planar error from one computation.

    Args:
        command: Target planar velocity and yaw rate.
        velocity_xy: Measured planar velocity in the command frame.
        std: Exponential reward width in meters per second.

    Returns:
        Unweighted reward and the squared error for diagnostics or shaping.
    """
    error = (command[:, :2] - velocity_xy).square().sum(-1)
    return (-error / std**2).exp(), error


def angular_tracking(
    command: Tensor, yaw_rate: Tensor, std: float
) -> tuple[Tensor, Tensor]:
    """Return the tracking reward and its squared yaw rate error.

    Args:
        command: Target planar velocity and yaw rate.
        yaw_rate: Measured yaw rate per scene in the command frame.
        std: Exponential reward width in radians per second.

    Returns:
        Unweighted reward and the squared error for diagnostics or shaping.
    """
    error = (command[:, 2] - yaw_rate).square()
    return (-error / std**2).exp(), error


def joint_l2(values: Tensor, indices: Tensor | list[int]) -> Tensor:
    """Compute a joint penalty without a task weight.

    Args:
        values: Batched torques or accelerations in joint order.
        indices: Joints included in the penalty.

    Returns:
        Sum of squared values per scene.
    """
    return values[:, indices].square().sum(-1)


def action_rate_l2(action: Tensor, previous: Tensor) -> Tensor:
    """Measure changes between consecutive control steps.

    Args:
        action: Current policy action for each scene.
        previous: Action from the preceding step in the same joint order.

    Returns:
        Sum of squared action changes per scene.
    """
    return (action - previous).square().sum(-1)
