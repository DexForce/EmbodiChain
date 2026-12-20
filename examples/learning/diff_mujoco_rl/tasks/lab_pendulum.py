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

"""Single-policy adapter for Isaac-Pendulum-MARL-Direct (Isaac Lab v3.0.0)."""

# Task equations adapted from Isaac Lab. See models/IsaacLab_v3_LICENSE.
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import torch
from torch import Tensor

from ._lab_model import _model
from ._lab_reward import boundary, gate
from ._models import _ASSETS, _IntervalEnv

__all__ = ["make_env", "TASK_SPEC"]
TASK_SPEC = {"hidden": (256, 128)}


def _wrap(angle: Tensor) -> Tensor:
    return (angle + math.pi) % (2 * math.pi) - math.pi


class _LabPendulum(_IntervalEnv):
    obs_dim = 7
    action_dim = 2

    def __init__(self, n: int, precision: str, seed: int) -> None:
        xml = (_ASSETS / "lab_pendulum.xml").read_text()
        # DirectMARLEnv increments before testing max_episode_length - 1.
        dt = 1 / 120
        self._control_dt = 2 * dt
        self._required = round(1 / self._control_dt)
        self._bind(
            xml,
            n,
            precision,
            seed,
            dt=dt,
            repeat=2,
            limit=math.ceil(5 / self._control_dt) - 1,
            ncon=3,
            nj=16,
            model=_model(xml),
            iterations=100,
        )
        self.single_action_space = gym.spaces.Box(-np.inf, np.inf, (2,), np.float32)
        self._scale = self._initial.new_tensor([100.0, 50.0])
        self._upright = torch.zeros_like(self._step_count)
        self.reset(seed=seed)

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> Tensor:
        state = self._initial[:count].clone()
        rng = self._draw_generator(generator)
        for column in (1, 2):
            state[:, column].uniform_(-math.pi / 4, math.pi / 4, generator=rng)
        return state

    def _advance(self, x: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        ctrl = action * self._scale
        for _ in range(self.control_substeps):
            x, contacts = self.adjoint.step(x, ctrl, None)
            # Apply the USD velocity limits after each rigid step.
            x = torch.cat(
                (x[:, :3], x[:, 3:4].clamp(-100, 100), x[:, 4:].clamp(-8, 8)), 1
            )
        return x, contacts

    def _compute_obs(
        self, phys_state: Tensor, xpos: Tensor, xmat: Tensor, con_out: Tensor
    ) -> Tensor:
        q, p, r, v, w, z = phys_state.unbind(1)
        p, r = _wrap(p), _wrap(r)
        # Cart first, then pendulum. The observed sum is not re-wrapped.
        return torch.stack((q, v, p, w, p + r, r, z), 1)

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
        q, p, r, v, w, z = next_state.unbind(1)
        term = (q.abs() > 3) | (p.abs() > math.pi / 2)
        timeout = step_count >= self.max_episode_steps
        upright = (_wrap(p).abs() <= math.pi / 12) & (
            _wrap(p + r).abs() <= math.pi / 12
        )
        self._upright = torch.where(upright, self._upright + 1, 0)
        success = timeout & ~term & (self._upright >= self._required)
        p, r = _wrap(p), _wrap(r)
        standing = gate(p.abs(), math.pi / 12, 0.0) * gate(
            _wrap(p + r).abs(), math.pi / 12, 0.0
        )
        shared = (
            (1.0 - term.float())
            - 2.0 * term.float()
            + p.cos()
            + _wrap(p + r).cos()
            - 0.01 * v.abs()
            - 0.01 * w.abs()
            - 0.01 * (w + z).abs()
            + standing
            - boundary(q.abs(), 0.0, 3.0)
            - 0.01 * action.square().sum(1)
        ) * self._control_dt
        # The default skrl PPO adapter adds the identical per-agent rewards.
        return shared + shared, term, timeout, {"success": success}

    def _reset_task_buffers(self, reset_mask: Tensor | None) -> None:
        if reset_mask is None:
            self._upright.zero_()
        else:
            self._upright = torch.where(reset_mask, 0, self._upright)

    def _extra_checkpoint_tensors(self) -> tuple[Tensor, ...]:
        return (self._upright,)

    def _restore_extra_checkpoint_tensors(self, extra: tuple[Tensor, ...]) -> None:
        (self._upright,) = extra


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> _LabPendulum:
    """Build the centralized two-action pendulum.

    Args:
        num_envs: Number of independent cart-double-pendulum worlds.
        precision_mode: Suite adjoint precision preset.
        seed: Seed used for the initial joint angles.

    Returns:
        A vectorized environment with concatenated agent observations.
    """
    return _LabPendulum(num_envs, precision_mode, seed)
