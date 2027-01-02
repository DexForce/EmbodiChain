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

"""Torch task terms for the Isaac Lab v3.0.0 Isaac-Lift-Cable-Franka joint preset.

Reference: IsaacLab/source/isaaclab_tasks/isaaclab_tasks/core/lift at v3.0.0,
in particular config/franka_soft/{franka_cable,franka_soft}_env_cfg.py and mdp/.
All xyz tensors use the fixed Panda base frame with the table surface at z=0.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .native_cable_arm import JOINT_LOWER, JOINT_UPPER

__all__ = ["CableReset", "CableStep", "NativeCableTask"]


class CableReset(NamedTuple):
    """Initial arm state, rod endpoints and target pose. Rod velocities start at zero."""

    arm: torch.Tensor
    points: torch.Tensor
    goal: torch.Tensor


class CableStep(NamedTuple):
    """Per-environment outputs before reset. Accumulate hit by OR over the episode."""

    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    hit: torch.Tensor
    distance: torch.Tensor
    nearest: torch.Tensor
    mean_z: torch.Tensor


class NativeCableTask:
    """Stateless policy interface for 12 physical cable segments and a 9-DOF Panda.

    Each row of arm is the seven arm and two finger joint positions, followed
    by the corresponding velocities. Segment inputs are the twelve ordered body
    origins (at the capsule centers in the Newton USD importer). Reset points
    are the thirteen endpoints used to construct the straight rod.
    """

    obs_dim = 69
    action_dim = 8
    max_episode_steps = 150
    step_dt = 4 / 120

    def __init__(
        self, device: str | torch.device, dtype: torch.dtype = torch.float32
    ) -> None:
        args = {"device": device, "dtype": dtype}
        self._default_q = torch.tensor(
            (0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741, 0.04, 0.04), **args
        )
        self._lower = torch.tensor(JOINT_LOWER, **args)
        self._upper = torch.tensor(JOINT_UPPER, **args)
        self._vel_limit = torch.tensor((2.175,) * 4 + (2.61,) * 3 + (2.0, 2.0), **args)
        self._box_min = torch.tensor((0.0, -0.5, -0.02), **args)
        self._box_max = torch.tensor((1.0, 0.5, 1.0), **args)
        self._rod = torch.tensor(
            [(0.32 + 0.03 * i, 0.0, 0.011) for i in range(13)], **args
        )
        self._goal_quat = torch.tensor((0.0, 0.0, 0.0, 1.0), **args)

    @staticmethod
    def curriculum(common_step: int) -> tuple[float, float]:
        """Return gravity z for resetting rows and the global action-rate weight.

        Call when any rows reset. The counter advances once per policy step
        across the batch. Full-gravity evaluation skips the gravity curriculum.
        """
        progress = min(max(common_step / 10_000, 0.0), 1.0)
        return -0.0001 + progress * (-9.81 + 0.0001), (
            -0.1 if common_step > 15_000 else -0.001
        )

    def sample(self, n: int, generator: torch.Generator) -> CableReset:
        """Draw reset rows with the original distributions using one explicit RNG.

        Returns:
            Arm state (n, 18), points (n, 13, 3) and xyz + xyzw pose (n, 7).
        """
        u = torch.rand(
            (n, 13),
            generator=generator,
            dtype=self._default_q.dtype,
            device=self._default_q.device,
        )
        q_arm = self._default_q[:7] * (0.9 + 0.2 * u[:, :7])
        # The two fingers share one offset from the open position.
        q_fingers = self._default_q[7:] + (0.02 * u[:, 7:8] - 0.02)
        q = torch.cat((q_arm, q_fingers), dim=1).clamp(self._lower, self._upper)
        arm = torch.cat((q, torch.zeros_like(q)), dim=1)
        offset = torch.stack(
            (0.25 * u[:, 8] - 0.15, 0.4 * u[:, 9] - 0.2, torch.zeros_like(u[:, 8])),
            dim=1,
        )
        points = self._rod + offset[:, None]
        xyz = torch.stack(
            (0.4 + 0.2 * u[:, 10], 0.5 * u[:, 11] - 0.25, 0.25 + 0.25 * u[:, 12]), dim=1
        )
        return CableReset(
            arm, points, torch.cat((xyz, self._goal_quat.expand(n, -1)), dim=1)
        )

    @staticmethod
    def targets(arm: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Map raw actions to seven relative arm targets and one active finger.

        Reapply at 120 Hz using current joint positions, holding the same
        30 Hz policy action. The second finger follows the mimic joint.
        """
        q_arm = arm[:, :7] + 0.03 * action[:, :7]
        finger = 0.02 * action[:, 7:8].clamp(-1.0, 1.0) + 0.02
        return torch.cat((q_arm, finger), dim=1)

    @staticmethod
    def ee_position(xyz: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
        """Return the EE sensor position from hand-first body poses and rotation matrices."""
        return xyz[:, 0] + 0.1034 * rot[:, 0, :, 2]

    def observe(
        self,
        arm: torch.Tensor,
        segments: torch.Tensor,
        goal: torch.Tensor,
        previous_action: torch.Tensor,
    ) -> torch.Tensor:
        """Concatenate q relative to nominal, qdot, centers, pose and last raw action."""
        return torch.cat(
            (
                arm[:, :9] - self._default_q,
                arm[:, 9:],
                segments.flatten(1),
                goal,
                previous_action,
            ),
            dim=1,
        )

    def evaluate(
        self,
        arm: torch.Tensor,
        segments: torch.Tensor,
        ee: torch.Tensor,
        goal: torch.Tensor,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        step_count: torch.Tensor,
        action_rate_weight: float | torch.Tensor = -0.001,
    ) -> CableStep:
        """Score one policy step using the post-step state and 1-based step counts.

        Index six of the twelve segment centers is the goal marker. Every
        sample strictly inside the goal radius earns the bonus. A hit does
        not end the episode. Both action inputs precede limit rescaling.
        """
        nearest = (
            torch.linalg.vector_norm(segments - ee[:, None], dim=2).min(dim=1).values
        )
        mean_z = segments[..., 2].mean(dim=1)
        distance = torch.linalg.vector_norm(goal[:, :3] - segments[:, 6], dim=1)
        hit = distance < 0.05
        terms = torch.stack(
            (
                1.0 - torch.tanh(nearest / 0.1),
                5.0 * torch.tanh(mean_z.clamp_min(0.0) / 0.05),
                5.0 * (1.0 - torch.tanh(distance / 0.3)),
                20.0 * hit.to(distance.dtype),
                action_rate_weight * (action - previous_action).square().sum(dim=1),
            ),
            dim=1,
        )
        reward = terms.sum(dim=1) * self.step_dt
        outside = ((segments < self._box_min) | (segments > self._box_max)).any(
            dim=(1, 2)
        )
        too_fast = (arm[:, 9:].abs() > self._vel_limit).any(dim=1)
        terminated = outside | (ee[:, 2] < 0.0) | too_fast
        return CableStep(
            reward,
            terminated,
            step_count >= self.max_episode_steps,
            hit,
            distance,
            nearest,
            mean_z,
        )
