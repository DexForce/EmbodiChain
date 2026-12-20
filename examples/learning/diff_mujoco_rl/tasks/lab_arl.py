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

"""ARL Robot 1 position tracking with four independent rotor speed controllers."""

# Task and motor equations adapted from Isaac Lab. See models/IsaacLab_v3_LICENSE.
from __future__ import annotations

import math
import gymnasium as gym
import numpy as np
import torch
from torch import Tensor

from ._lab_model import _model
from ._models import _ASSETS, _IntervalEnv, _rot

__all__ = ["make_env", "TASK_SPEC"]


class _ARL(_IntervalEnv):
    obs_dim = 17
    action_dim = 4

    def __init__(self, n: int, precision: str, seed: int) -> None:
        xml = (_ASSETS / "lab_arl.xml").read_text()
        self._bind(
            xml,
            n,
            precision,
            seed,
            dt=0.01,
            repeat=10,
            limit=50,
            ncon=4,
            nj=16,
            model=_model(xml),
            iterations=100,
        )
        self.single_action_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(4,), dtype=np.float32
        )
        self.target = self._initial.new_zeros((n, 3))
        self._mix = self._initial.new_tensor(
            [
                [-0.13, -0.13, 0.13, 0.13],
                [-0.13, 0.13, 0.13, -0.13],
                [-0.07, 0.07, -0.07, 0.07],
            ]
        )
        self.reset(seed=seed)

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> Tensor:
        rng = self._draw_generator(generator)
        u = torch.empty((count, 12), device=self.device).uniform_(
            -1.0, 1.0, generator=rng
        )
        half = u[:, 3:6] * (math.pi / 12.0)
        sr, sp, sy = half.sin().unbind(1)
        cr, cp, cy = half.cos().unbind(1)
        quat = torch.stack(
            (
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ),
            1,
        )
        omega = (u[:, None, 9:12] @ _rot(quat)).squeeze(1)
        return torch.cat((u[:, :3], quat, u[:, 6:9] * 0.2, omega * 0.2), 1)

    def _reset_task_buffers(self, reset_mask: Tensor | None) -> None:
        rng = self._draw_generator(None)
        tau = torch.empty_like(self._prev_action).uniform_(0.05, 0.08, generator=rng)
        coef = torch.empty_like(tau).uniform_(9.26312e-6, 1.826312e-5, generator=rng)
        if reset_mask is None:
            self._tau, self._coef, self._thrust = tau, coef, 40000.0 * coef
            self._issued = torch.zeros_like(self._prev_action)
        else:
            mask = reset_mask[:, None]
            self._tau = torch.where(mask, tau, self._tau)
            self._coef = torch.where(mask, coef, self._coef)
            self._thrust = torch.where(mask, 40000.0 * coef, self._thrust)
            self._issued = torch.where(mask, 0.0, self._issued)

    def _extra_checkpoint_tensors(self) -> tuple[Tensor, ...]:
        return self._tau, self._coef, self._thrust

    def _restore_extra_checkpoint_tensors(self, extra: tuple[Tensor, ...]) -> None:
        self._tau, self._coef, self._thrust = extra
        self._issued = self._prev_action

    def detach_state(self) -> Tensor:
        """Detach the motor state at rollout boundaries."""
        self._thrust = self._thrust.detach()
        self._issued = self._prev_action.detach()
        return super().detach_state()

    def _motor(self, desired: Tensor) -> Tensor:
        dt = self.dt
        tau = torch.where(desired < self._thrust, 0.005, self._tau)
        mix = 1.0 / (dt + tau)
        rpm = (self._thrust / self._coef).clamp_min(0.0).sqrt()
        error = (desired / self._coef).sqrt() - rpm
        k1 = (mix * error).clamp(-1.0e5, 1.0e5)
        k2 = (mix * (error - 0.5 * dt * k1)).clamp(-1.0e5, 1.0e5)
        k3 = (mix * (error - 0.5 * dt * k2)).clamp(-1.0e5, 1.0e5)
        k4 = (mix * (error - dt * k3)).clamp(-1.0e5, 1.0e5)
        rpm = rpm + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        self._thrust = self._coef * rpm.square()
        return self._thrust.clamp(0.1, 10.0)

    def _advance(self, x: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        self._issued = action
        desired = (3.0 * action + 3.0).clamp(0.0, 6.0).clamp(0.1, 10.0)
        for _ in range(self.control_substeps):
            u = self._motor(desired)
            rot = _rot(x[:, 3:7])
            force = rot[:, :, 2] * u.sum(1, keepdim=True)
            moment = (rot @ (u @ self._mix.T).unsqueeze(-1)).squeeze(-1)
            x, contacts = self.adjoint.step(
                x, None, torch.cat((force, moment), 1)[:, None, :]
            )
        return x, contacts

    def _compute_obs(
        self, phys_state: Tensor, xpos: Tensor, xmat: Tensor, con_out: Tensor
    ) -> Tensor:
        x = phys_state
        linear = (x[:, None, 7:10] @ _rot(x[:, 3:7])).squeeze(1)
        return torch.cat(
            (x[:, :3], x[:, 4:7], x[:, 3:4], linear, x[:, 10:13], self._issued), 1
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
    ) -> tuple[Tensor, Tensor, Tensor, dict]:
        x = next_state
        fail = x[:, 2] < -3.0
        timeout = step_count >= self.max_episode_steps
        rot = _rot(x[:, 3:7])
        yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        dist2 = (x[:, :3] - self.target).square().sum(1)
        # The upstream flat orientation term has positive weight.
        score = (
            25.0 * torch.exp(-dist2 / 2.25)
            + rot[:, 2, :2].square().sum(1)
            + 2.0 * torch.exp(-yaw.square())
        )
        score = (
            score
            + 2.5 * torch.exp(-x[:, 7:10].square().sum(1) / 4.0)
            + 10.0 * torch.exp(-x[:, 10:13].square().sum(1) / 100.0)
        )
        cost = (
            0.05 * ((action - prev_action).square() + action.square()).sum(1)
            + 5.0 * fail.float()
        )
        return (
            (score - cost) * 0.1,
            fail,
            timeout,
            {
                "success": timeout & ~fail,
                "metrics": {"distance": dist2.detach().sqrt()},
            },
        )


TASK_SPEC = {"hidden": (256, 128)}


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> _ARL:
    """Build the no-obstacles ARL environment.

    Args:
        num_envs: Number of parallel worlds.
        precision_mode: Suite adjoint precision preset.
        seed: Initial reset seed.

    Returns:
        A vectorized aerial environment.
    """
    return _ARL(num_envs, precision_mode, seed)
