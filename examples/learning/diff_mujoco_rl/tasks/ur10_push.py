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

"""Simplified UR10 push with a fixed hand attitude and continuous target rates."""

from __future__ import annotations

import math
from typing import Any
import gymnasium as gym
import mujoco
import numpy as np
import pytorch_kinematics as pk
import torch
from torch import Tensor

from ._models import _ASSETS, _IntervalEnv

__all__ = ["make_env", "TASK_SPEC"]


def _project(start: Tensor, increment: Tensor) -> Tensor:
    """Orthogonal projection onto the two tangent directions; re-solve shoulder at fixed TCP height."""
    shoulder = start[:, 1]
    elbow = start[:, 2]
    r = 0.612 * shoulder.cos() + 0.5723 * (shoulder + elbow).cos()
    b = 0.5723 * (shoulder + elbow).cos() / r
    yaw = 0.5 * (increment[:, 0] + increment[:, 5])
    bend = (-b * increment[:, 1] + increment[:, 2] + (b - 1) * increment[:, 3]) / (
        b.square() + 1 + (b - 1).square()
    )
    # Nominal Jacobian in radial/tangential coordinates. Also limit wrist-center travel.
    longitudinal = 0.612 * 0.5723 * elbow.sin() / r * bend + 0.163941 * yaw
    lateral = -(r + 0.1157) * yaw
    scale = (torch.stack((longitudinal, lateral), 1).norm(dim=1) / 0.0032).clamp_min(
        1.0
    )
    q0 = start[:, 0] + yaw / scale
    q2 = elbow + bend / scale
    x = 0.612 + 0.5723 * q2.cos()
    y = 0.5723 * q2.sin()
    q1 = torch.asin(
        (0.1273 - 0.2522 - 0.048) / torch.sqrt(x * x + y * y)
    ) - torch.atan2(y, x)
    return torch.stack((q0, q1, q2, -0.5 * math.pi - q1 - q2, start[:, 4], q0), 1)


class _ToolFrame:
    """Return the single tool frame used by the controller, observations and reward."""

    def __init__(self, device: torch.device) -> None:
        self._chain = pk.build_serial_chain_from_urdf(
            (_ASSETS / "ur10_tool.urdf").read_bytes(),
            end_link_name="ee_link",
            root_link_name="arm_base_link",
        ).to(device=device)
        self._tool = torch.eye(4, device=device)
        self._tool[2, 3] = 0.16

    def forward(self, qpos: Tensor) -> tuple[Tensor, Tensor]:
        """Compute table-frame position and rotation from the six arm joints."""
        end = self._chain.forward_kinematics_tensor(qpos[:, 7:13])[-1]
        pose = torch.bmm(end, self._tool.expand(qpos.shape[0], -1, -1))
        return pose[:, None, :3, 3], pose[:, None, :3, :3]


class _UR10Push(_IntervalEnv):
    obs_dim = 5
    action_dim = 6

    def __init__(self, n: int, precision: str, seed: int) -> None:
        xml = (_ASSETS / "ur10_push.xml").read_text()
        m = mujoco.MjModel.from_xml_string(xml)
        self._bind(
            xml,
            n,
            precision,
            seed,
            dt=0.001,
            repeat=20,
            limit=96,
            ncon=64,
            nj=384,
            model=m,
            iterations=m.opt.iterations,
        )
        self.single_action_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(6,), dtype=np.float32
        )
        self.fk = _ToolFrame(self.device)
        self._initial[:, 7:15] = self._initial.new_tensor(
            [
                0.38228925,
                -1.20542296,
                1.97616294,
                -2.34153634,
                -1.57079637,
                0.38228925,
                0.04,
                0.04,
            ]
        )
        self._lo, self._hi = self._initial.new_tensor(m.jnt_range[-8:-2]).unbind(-1)
        self._alpha = (
            torch.arange(1, 21, device=self.device, dtype=torch.float32)[:, None, None]
            / 20
        )
        self.reset(seed=seed)

    def _tcp(self, pos: Tensor, rot: Tensor) -> Tensor:
        return pos[:, 0]

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> Tensor:
        phi, gap, offset, dist = torch.rand(
            (4, count), device=self.device, generator=self._draw_generator(generator)
        )
        x = self._initial.clone()
        delta = (2 * phi - 1) * 0.065
        x[:, 7] += delta
        x[:, 12] += delta
        tcp = self._tcp(*self.fk.forward(x[:, : self.nq]))
        x[:, 0] = tcp[:, 0] - 0.062 - (0.002 + 0.004 * gap)
        x[:, 1] = tcp[:, 1] + (2 * offset - 1) * 0.004
        x[:, 2] = 0.05
        x[:, 3] = 1.0
        x[:, 4:7] = 0.0
        goal = x[:, :3].clone()
        goal[:, 0] -= 0.10 + 0.05 * dist
        self._fresh = (
            goal,
            x[:, 7:15].clone(),
            torch.zeros_like(x[:, 7:15]),
            torch.zeros_like(x[:, 7:13]),
        )
        return x

    def _reset_task_buffers(self, reset_mask: Tensor | None) -> None:
        values = self._fresh
        if reset_mask is not None:
            values = tuple(
                torch.where(reset_mask[:, None], new.detach(), old)
                for new, old in zip(
                    values, self._extra_checkpoint_tensors(), strict=True
                )
            )
        self._restore_extra_checkpoint_tensors(values)

    def _extra_checkpoint_tensors(self) -> tuple[Tensor, ...]:
        return self.goal, self._command, self._rate, self._filtered

    def _restore_extra_checkpoint_tensors(self, extra: tuple[Tensor, ...]) -> None:
        self.goal, self._command, self._rate, self._filtered = extra

    def detach_state(self) -> Tensor:
        """Cut history at a training boundary while retaining controller memory."""
        self._restore_extra_checkpoint_tensors(
            tuple(v.detach() for v in self._extra_checkpoint_tensors())
        )
        return super().detach_state()

    def _compute_obs(
        self, phys_state: Tensor, xpos: Tensor, xmat: Tensor, con_out: Tensor
    ) -> Tensor:
        return 10 * torch.cat(
            (
                self.goal[:, :2] - phys_state[:, :2],
                phys_state[:, :3] - self._tcp(xpos, xmat),
            ),
            1,
        )

    def _advance(self, x: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        a = 0.5 * self._filtered + 0.5 * action / action.norm(
            dim=1, keepdim=True
        ).clamp_min(1.0)
        self._change = (a - self._filtered).square().sum(1)
        self._filtered = a
        start = self._command
        dest = _project(start, 0.02 * 0.36 * a).clamp(self._lo, self._hi)
        self._command = torch.cat((dest, self._initial[:, 13:15]), 1)
        rate = (self._command - start) / 0.02
        # Integrate the linearly interpolated velocity, keeping both fingers open.
        pose = start + 0.01 * (
            rate * self._alpha.square() - self._rate * (1 - self._alpha).square()
        )
        targets = torch.stack(
            (pose, torch.lerp(self._rate, rate, self._alpha)), dim=-1
        ).flatten(2)
        self._rate = rate
        contacts = None
        for target in targets.unbind():
            x, c = self.adjoint.step(x, target)
            contacts = c if contacts is None else contacts + c
        return x, contacts / self.control_substeps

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
        distance = (self.goal - next_state[:, :3]).norm(dim=1)
        guide = (next_state[:, :3] - self._tcp(xpos, xmat)).norm(dim=1)
        reward = -distance - 0.02 * guide - 0.0001 * self._change
        self._change = None
        done = torch.zeros_like(reward, dtype=torch.bool)
        return (
            reward,
            done,
            done,
            {
                "success": distance.detach() < 0.05,
                "metrics": {"distance": distance.detach()},
            },
        )


TASK_SPEC = {"hidden": (256, 128)}


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> _UR10Push:
    """Build the vectorized environment with the selected suite precision."""
    return _UR10Push(num_envs, precision_mode, seed)
