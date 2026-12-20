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

"""Ant locomotion with joint torques and a far-field heading target."""

# Task equations adapted from Isaac Lab. See models/IsaacLab_LICENSE.
from __future__ import annotations

from typing import Any
import torch
from torch import Tensor

from ._models import _ASSETS, _ModelEnv, _rot

__all__ = ["make_env", "TASK_SPEC"]


class _Ant(_ModelEnv):
    obs_dim = 36
    action_dim = 8

    def __init__(self, n: int, precision: str, seed: int) -> None:
        self._bind(
            (_ASSETS / "ant.xml").read_text(),
            n,
            precision,
            seed,
            dt=1.0 / 120,
            repeat=2,
            limit=899,
            ground=True,
        )
        m = self.mj_model
        if (m.nq, m.nv, m.nu, m.nbody, m.ngeom) != (15, 14, 0, 10, 14):
            raise ValueError("Ant requires four pairs of hip and ankle joints.")
        self._initial[:, 7:15] = self._initial.new_tensor(
            [0, 0.785398, 0, -0.785398, 0, -0.785398, 0, 0.785398]
        )
        self._axes = self._initial.new_tensor(m.jnt_axis[2::2])
        self._lo, self._hi = self._initial.new_tensor(m.jnt_range[1:]).unbind(-1)
        self.goal = self._initial.new_tensor([1000.0, 0.0]).expand(n, -1)
        self.reset(seed=seed)

    def _action_to_ctrl(self, action: Tensor) -> None:
        self._applied = action.clamp(-1, 1)

    def _step_wrench(self, phys_state: Tensor) -> Tensor:
        # Apply equal and opposite torques to both bodies of each joint.
        rot = _rot(phys_state[:, 3:7])
        h = phys_state[:, 7:15:2]
        c, s = h.cos(), h.sin()
        i, j = self._axes[None, :, 0], self._axes[None, :, 1]
        axes = torch.stack([i * c - j * s, i * s + j * c, torch.zeros_like(h)], 2)
        hip = rot[:, None, :, 2] * (self._applied[:, 0::2] * 7.5).unsqueeze(2)
        ankle = (axes @ rot.transpose(1, 2)) * (self._applied[:, 1::2] * 7.5).unsqueeze(
            2
        )
        limbs = torch.stack([hip - ankle, ankle], 2).flatten(1, 2)
        tau = torch.cat([-hip.sum(1, keepdim=True), limbs], 1)
        return torch.cat([torch.zeros_like(tau), tau], -1)

    def _reset_task_buffers(self, reset_mask: Tensor | None) -> None:
        # The original task observes the last executed action even on auto-reset.
        if reset_mask is None:
            self._applied = torch.zeros_like(self._prev_action)
        else:
            self._applied = torch.where(
                reset_mask[:, None], self._applied.detach(), self._applied
            )

    def _extra_checkpoint_tensors(self) -> tuple[Tensor, ...]:
        return (self._applied,)

    def _restore_extra_checkpoint_tensors(self, extra: tuple[Tensor, ...]) -> None:
        (self._applied,) = extra

    def detach_state(self) -> Tensor:
        """Keep action values, dropping the previous window's graph."""
        self._applied = self._applied.detach()
        return super().detach_state()

    def _compute_obs(
        self, phys_state: Tensor, xpos: Tensor, xmat: Tensor, con_out: Tensor
    ) -> Tensor:
        x = phys_state
        r = _rot(x[:, 3:7])
        vel = (x[:, None, 15:18] @ r).squeeze(1)
        d = self.goal - x[:, :2]
        yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
        roll = torch.atan2(r[:, 2, 1], r[:, 2, 2])
        angle = torch.atan2(d[:, 1], d[:, 0]) - yaw
        heading = (torch.nn.functional.normalize(d, dim=1) * r[:, :2, 0]).sum(1)
        state = torch.stack(
            (yaw, roll, torch.atan2(angle.sin(), angle.cos()), r[:, 2, 2], heading), 1
        )
        q = (2 * x[:, 7:15] - self._hi - self._lo) / (self._hi - self._lo)
        return torch.cat(
            [x[:, 2:3], vel, x[:, 18:21], state, q, 0.2 * x[:, 21:29], self._applied], 1
        )

    def _compute_reward_and_done(
        self,
        prev_state: Tensor,
        next_state: Tensor,
        xpos: Tensor,
        xmat: Tensor,
        action: Tensor,
        prev_action: Tensor,
        con_out: Tensor,
        step_count: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
        o = self._compute_obs(next_state, xpos, xmat, con_out)
        a = self._applied
        h = o[:, 11]
        bad = next_state[:, 2] < 0.31
        progress = (
            -(self.goal - next_state[:, :2]).norm(dim=1) / self.dt
            + (self.goal - prev_state[:, :2]).norm(dim=1) / self.dt
        )
        reward = (
            progress
            + 0.5
            + 0.1 * (o[:, 10] > 0.93).float()
            + torch.where(h > 0.8, 0.5, 0.5 * h / 0.8)
        )
        reward = (
            reward
            - 0.005 * a.square().sum(1)
            - 0.05 * (a * next_state[:, 21:29] * 0.2).abs().sum(1)
            - (o[:, 12:20] > 0.98).sum(1).float()
        )
        distance = next_state[:, 0].detach()
        return (
            torch.where(bad, -2.0, reward),
            bad,
            torch.zeros_like(bad),
            {"success": (~bad) & (distance >= 15.0), "metrics": {"distance": distance}},
        )


TASK_SPEC = {"hidden": (256, 128)}


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> _Ant:
    """Build the vectorized environment with the selected suite precision."""
    return _Ant(num_envs, precision_mode, seed)
