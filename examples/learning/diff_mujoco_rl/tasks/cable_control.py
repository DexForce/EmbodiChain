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

"""Differential position servo for the table-lift Panda with bounded actuators."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    import mujoco

__all__ = ["CableServo"]


def _bounded_ik(
    jac: torch.Tensor,
    displacement: torch.Tensor,
    preferred: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    damping: torch.Tensor,
) -> torch.Tensor:
    """Solve a damped translation with a bounded active-set approximation.

    Freeze the most violated joint and redistribute the remaining displacement.
    Seven passes bound the work without a device-to-host convergence check.
    The fixed-set map differentiates through the linear solves and the limits.
    """
    locked = torch.zeros_like(preferred, dtype=torch.bool)
    fixed = preferred
    for _ in range(7):
        free_jac = jac.masked_fill(locked[:, None], 0.0)
        error = displacement - (jac @ fixed.unsqueeze(2)).squeeze(2)
        gram = free_jac @ free_jac.transpose(1, 2) + damping
        # SPD 3x3 system. solve_ex avoids synchronizing to check status.
        x = torch.linalg.solve_ex(gram, error.unsqueeze(2))[0]
        candidate = fixed + (free_jac.transpose(1, 2) @ x).squeeze(2)
        feasible = candidate.clamp(min=low, max=high)
        violation = (candidate - feasible).abs()
        largest = violation.amax(dim=1, keepdim=True)
        new = (violation == largest) & (largest > 0)
        fixed = torch.where(new, feasible, fixed)
        locked = locked | new
    return feasible


class CableServo:
    """Use Cartesian increments and four posture-free null-space inputs."""

    def __init__(
        self, model: mujoco.MjModel, center: torch.Tensor, scale: torch.Tensor
    ) -> None:
        m = model
        if list(m.jnt_bodyid[:9]) != [1, 2, 3, 4, 5, 6, 7, 9, 10] or list(
            m.body_parentid[1:11]
        ) != [0, 1, 2, 3, 4, 5, 6, 7, 8, 8]:
            raise ValueError("Expected the serial Panda chain and two finger slides")
        self.com = center.new_tensor(m.body_ipos[1:11])
        self.axes = center.new_tensor(m.jnt_axis[:7])
        self.offset = center.new_tensor(m.jnt_pos[:7])
        self.gravity = center.new_tensor(-m.opt.gravity)
        self.mass = center.new_tensor(m.body_mass[1:11])
        self.kp = center.new_tensor(m.actuator_gainprm[:7, 0])
        self.eye = torch.eye(3, device=center.device, dtype=center.dtype) * 0.015**2
        self.low = torch.maximum(
            center - scale, center.new_tensor(m.actuator_ctrlrange[:7, 0])
        )
        self.high = torch.minimum(
            center + scale, center.new_tensor(m.actuator_ctrlrange[:7, 1])
        )
        self.step = center.new_tensor([0.008, 0.008, 0.014])
        self.descendant = center.new_tensor(
            [[float(i <= j) for j in range(10)] for i in range(7)]
        )
        self.total_mass = self.descendant @ self.mass

    def targets(
        self,
        action: torch.Tensor,
        q: torch.Tensor,
        pos: torch.Tensor,
        rot: torch.Tensor,
        pads: torch.Tensor,
    ) -> torch.Tensor:
        """Return seven joint targets with gravity support in the original action box."""
        r = rot[:, 1:8]
        axis = (r @ self.axes[..., None]).squeeze(-1)
        anchor = pos[:, 1:8] + (r @ self.offset[..., None]).squeeze(-1)
        jac = torch.linalg.cross(axis, pads[:, None] - anchor).transpose(1, 2)
        com = pos[:, 1:11] + (rot[:, 1:11] @ self.com[..., None]).squeeze(-1)
        moment = (
            self.descendant @ (com * self.mass[:, None])
            - anchor * self.total_mass[:, None]
        )
        torque = (torch.linalg.cross(axis, moment) * self.gravity).sum(2)
        neutral = q[:, :7] + torque / self.kp
        preferred = torch.cat(
            (torch.zeros_like(action[:, :3]), action[:, 3:7] * 0.008), 1
        )
        delta = _bounded_ik(
            jac,
            action[:, :3] * self.step,
            preferred,
            self.low - neutral,
            self.high - neutral,
            self.eye,
        )
        return neutral + delta
