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

"""Surface contacts and a separate post-extraction test for AutoMate."""

from __future__ import annotations

from pathlib import Path
import torch

from .p0_automate import P0AutoMate

__all__ = ["RefinedAutoMate"]


def _carry_terms(
    relative: torch.Tensor, travel: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Measure tracking after the plug clears the socket, in carrier coordinates."""
    e2 = (relative[:, :2] - target).square().sum(-1)
    rise = ((relative[:, 2] - travel) / 0.001).clamp(0.0, 1.0)
    enabled = rise.square() * (3.0 - 2.0 * rise)
    bonus = 8.0 * enabled / (1.0 + e2 / 0.00030**2)
    return bonus, (relative[:, 2] >= travel) & (e2 < 0.00020**2)


class RefinedAutoMate(P0AutoMate):
    """Keep the height filter and the historical grip/pose test intact.

    Isaac Lab's disassembly demonstration moves to a random end-effector
    pose after extraction. Here the pregrasp wrist has only a small lateral
    stroke. Request a random lateral transfer within that stroke instead of
    using the upstream 50 mm translation and arbitrary wrist rotations.
    The policy sees the goal. The controller receives only policy actions.
    The additional eight-frame result is reported separately.
    """

    def __init__(
        self,
        task: str,
        num_envs: int,
        seed: int = 11,
        device: str = "cuda:0",
        *,
        curriculum_steps: int = 0,
        surface_pack: str | Path | None = None,
    ) -> None:
        from .p1_surface import P1Surface

        super().__init__(
            task, num_envs, seed, device, curriculum_steps=curriculum_steps
        )
        self.parts = P1Surface(self.parts, surface_pack)
        if self.removal:
            self.obs_dim += 2
            self.carry = self.command.new_zeros((num_envs, 2))
            self.carry_steps = torch.zeros_like(self.held)

    def _endpoint_depth(self, pose: torch.Tensor) -> torch.Tensor:
        return self.parts.peak_depth(pose, self.goal)

    def _sample_initial_state(self, count, generator=None):
        x = super()._sample_initial_state(count, generator)
        if self.removal:
            phase = (
                2
                * torch.pi
                * torch.rand(count, device=x.device, generator=generator or self.rng)
            )
            self.next_carry = 0.00045 * torch.stack((phase.cos(), phase.sin()), dim=1)
        return x

    def _reset_task_buffers(self, reset_mask):
        super()._reset_task_buffers(reset_mask)
        if self.removal:
            mask = (
                torch.ones_like(self.held, dtype=torch.bool)
                if reset_mask is None
                else reset_mask
            )
            self.carry = torch.where(mask[:, None], self.next_carry, self.carry)
            self.carry_steps = torch.where(mask, 0, self.carry_steps)

    def _extra_checkpoint_tensors(self) -> tuple:
        state = super()._extra_checkpoint_tensors()
        return (*state, self.carry, self.carry_steps) if self.removal else state

    def _restore_extra_checkpoint_tensors(self, extra: tuple) -> None:
        if self.removal:
            self.carry, self.carry_steps = extra[-2:]
            extra = extra[:-2]
        super()._restore_extra_checkpoint_tensors(extra)

    def _features(self, phys_state, previous, clock):
        obs = super()._features(phys_state, previous, clock)
        return torch.cat((obs, self.carry / 0.00045), dim=1) if self.removal else obs

    def _compute_reward_and_done(
        self,
        prev_state,
        next_state,
        xpos,
        xmat,
        action,
        prev_action,
        con_out,
        step_count,
    ):
        r, terminated, truncated, info = super()._compute_reward_and_done(
            prev_state, next_state, xpos, xmat, action, prev_action, con_out, step_count
        )
        if self.removal:
            rel = next_state[:, self.j : self.j + 3] - self.goal
            bonus, on_target = _carry_terms(rel, self.parts.travel, self.carry)
            self.carry_steps = torch.where(on_target, self.carry_steps + 1, 0)
            info.update(
                carry_target=self.carry,
                carry_bonus=bonus.detach(),
                carry_success=info["success"] & (self.carry_steps >= 8),
            )
            r = r + bonus
        return r, terminated, truncated, info
