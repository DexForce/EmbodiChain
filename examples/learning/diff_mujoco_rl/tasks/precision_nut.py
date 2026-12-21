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
"""Recover a measured, seated workpiece from hidden, paired force pulses."""

from __future__ import annotations
from pathlib import Path
from typing import Any
import torch
from .cad_assembly import CADAssembly

__all__ = ["PrecisionNut", "recovery_plan"]


def recovery_plan(
    n: int, seed: int, episode: int, device: torch.device
) -> torch.Tensor:
    """Draw axis, sign, onset, duration and scale without consuming any actor RNG."""
    gen = torch.Generator(device=device).manual_seed(14000000 + seed * 1009 + episode)
    u = torch.rand((n, 4), device=device, generator=gen)
    # One quarter of training starts above the thread. Remaining worlds start
    # seated. One in seven of the latter gets a sham perturbation.
    order = torch.randperm(n, device=device, generator=gen)
    group = order % 7
    axis = torch.where(order < n // 4, -1, (group + 1) // 2)
    sign = torch.where(group % 2 == 0, 1.0, -1.0)
    return torch.stack(
        (
            axis,
            sign,
            24 + (u[:, 0] * 121).floor(),
            6 + (u[:, 1] * 6).floor(),
            0.7 + 0.6 * u[:, 2],
            u[:, 3],
        ),
        1,
    )


class PrecisionNut(CADAssembly):
    """Mix full insertions with recovery trials, using identical bank states across policies."""

    def __init__(
        self,
        num_envs: int,
        *,
        seed: int = 11,
        controller: str = "c0",
        bank: Path | None = None,
    ) -> None:
        if controller not in ("c0", "c1"):
            raise ValueError(controller)
        super().__init__("forge_nut", num_envs, seed=seed, variant="r12")
        self.controller = controller
        self.bank = None
        if bank is not None:
            self.bank = torch.load(bank, map_location=self.device, weights_only=True)
            if not (self.bank["held"] >= 8).all() or not self.bank["safe"].all():
                raise ValueError(
                    "Recovery bank includes unsettled or overloaded starts"
                )
        self.strength = self.command.new_tensor([0.0, 3.0, 3.0, 0.05])
        self.plan = self.command.new_zeros((num_envs, 6))
        self.episode = 0
        self.scene_seed = seed
        self.origin = torch.zeros_like(self.command)

    def reset(self, **kwargs: Any) -> tuple[torch.Tensor, dict]:
        """Reset all independent exogenous streams and histories."""
        self.scene_seed = int(
            kwargs.get("seed") if kwargs.get("seed") is not None else self._seed
        )
        self.episode = 0
        self.rng.manual_seed(self._seed + 100000)
        return super().reset(**kwargs)

    def _sample_initial_state(self, count, generator=None):
        x = super()._sample_initial_state(count, generator)
        self.new_plan = recovery_plan(count, self.scene_seed, self.episode, self.device)
        self.episode += 1
        self.start_xy = x[:, self.j : self.j + 2] - self.goal[:2]
        if self.bank is None:
            self.new_plan[:, 0] = -1
            return x
        starts = self.bank["state"]
        ix = (self.new_plan[:, 5] * len(starts)).long()
        self.initial = {k: v[ix] for k, v in self.bank.items()}
        seated = self.new_plan[:, 0] >= 0
        self.start_xy = torch.where(
            seated[:, None], self.initial["action"][:, :2] * 0.0012, self.start_xy
        )
        return torch.where(seated[:, None], self.initial["state"], x)

    def _reset_task_buffers(self, reset_mask):
        super()._reset_task_buffers(reset_mask)
        m = (
            torch.ones_like(self.held, dtype=torch.bool)
            if reset_mask is None
            else reset_mask
        )
        self.plan = torch.where(m[:, None], self.new_plan, self.plan)
        self.origin = torch.where(m[:, None], self.start_xy, self.origin)
        if self.bank is not None:
            init = m & (self.plan[:, 0] >= 0)
            for key in ("command", "limit", "held", "turn", "peak", "load"):
                value = self.initial[key]
                setattr(
                    self,
                    key,
                    torch.where(
                        init[:, None] if value.ndim == 2 else init,
                        value,
                        getattr(self, key),
                    ),
                )
            self.start_action = torch.where(
                (self.plan[:, 0] >= 0)[:, None], self.initial["action"], 0.0
            )
            self._prev_action = torch.where(
                init[:, None], self.start_action, self._prev_action
            )
            self._last_con_out = torch.where(
                init[:, None, None], self.initial["contacts"], self._last_con_out
            )

    def _extra_checkpoint_tensors(self):
        return (
            *super()._extra_checkpoint_tensors(),
            self.plan,
            self.origin,
            torch.tensor([self.episode, self.scene_seed]),
        )

    def _restore_extra_checkpoint_tensors(self, extra):
        super()._restore_extra_checkpoint_tensors(extra[:-3])
        self.plan, self.origin = extra[-3:-1]
        self.episode, self.scene_seed = extra[-1].tolist()

    def _grip_ramp(self):
        return torch.where((self.plan[:, 0] >= 0)[:, None], 1.0, super()._grip_ramp())

    def _retention_motion(self, dz, turn):
        # Compare the same measured workpiece rates under both actuators.
        return dz, turn

    def _action_to_ctrl(self, action):
        axis, sign, onset, width, amp, _ = self.plan.unbind(1)
        age = self._step_count + 1 - onset
        val = (
            sign
            * amp
            * ((age >= 0) & (age < width))
            * self.strength[axis.clamp_min(0).long()]
        )
        pulse = self._phys_state.new_zeros((self.num_envs, 6))
        pulse[:, 2] = val * (axis == 1)
        pulse[:, 0] = val * (axis == 2)
        pulse[:, 5] = val * (axis == 3)
        self._pulse = pulse
        if self.controller == "c1":
            return super()._action_to_ctrl(action)
        z = (self.command[:, 0] - 0.000016 * action[:, 2]).clamp(-0.0006, 0.077)
        angle = (self.command[:, 1] + 0.025 * action[:, 3]).clamp(-0.25, 7.8)
        return self._joint_targets(action, z, angle, self.origin)

    def _step_wrench(self, phys_state):
        wrench = super()._step_wrench(phys_state)
        wrench[:, -1, :] += self._pulse
        return wrench

    def step(self, action: torch.Tensor) -> tuple:
        """Restore bank history after automatic resets as well as explicit resets."""
        obs, r, t, tr, info = super().step(action)
        if self.bank is not None and bool(tr.any()):
            m = tr & (self.plan[:, 0] >= 0)
            self._prev_action = torch.where(
                m[:, None], self.start_action, self._prev_action
            )
            self._last_con_out = torch.where(
                m[:, None, None], self.initial["contacts"], self._last_con_out
            )
            obs = self._compute_obs(self._phys_state, None, None, None)
        return obs, r, t, tr, info
