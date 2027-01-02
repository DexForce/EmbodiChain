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

"""Paired perturbations for the threaded assembly gradient experiment."""

from __future__ import annotations

from typing import Any
import torch

from .cad_assembly import CADAssembly

__all__ = ["PerturbedAssembly"]


def _schedule(
    count: int, seed: int, episode: int, device: torch.device, condition: str
) -> torch.Tensor:
    """Draw an exogenous schedule without advancing the policy or reset RNG."""
    rng = torch.Generator(device=device).manual_seed(11_000_000 + seed * 1009 + episode)
    u = torch.rand((count, 5), generator=rng, device=device)
    kinds = ("plain", "entry", "axial", "twist")
    if condition == "mixed":
        if count % 2:
            raise ValueError("Mixed scenes need an even number of worlds")
        order = torch.randperm(count, device=device, generator=rng)
        mode = torch.where(order < count // 2, 0, 1 + order % 3)
    else:
        mode = torch.full((count,), kinds.index(condition), device=device)
    onset = torch.where(
        u[:, 0] < 0.5, 120 + (81 * u[:, 1]).floor(), 300 + (91 * u[:, 1]).floor()
    )
    direction = torch.where(u[:, 2] < 0.5, -1.0, 1.0)
    amplitude = torch.where(u[:, 3] < 0.5, 0.5, 1.0)
    return torch.stack((mode, onset, direction, amplitude, u[:, 4]), 1)


class PerturbedAssembly(CADAssembly):
    """Reuse the R12 controller, reward and thresholds with a paired load schedule."""

    def __init__(
        self,
        task: str,
        num_envs: int,
        *,
        condition: str = "mixed",
        seed: int = 11,
        curriculum_steps: int = 0,
        device: str = "cuda:0",
        strength: float = 2.0,
    ) -> None:
        self.condition = condition
        self.strength = strength
        self._scene_seed = seed
        self._episode = 0
        super().__init__(
            task,
            num_envs,
            seed=seed,
            curriculum_steps=curriculum_steps,
            device=device,
            variant="r12",
        )

    def reset(self, **kwargs: Any) -> tuple[torch.Tensor, dict]:
        """Use an independent schedule stream for each scene split."""
        seed = kwargs.get("seed")
        self._scene_seed = self._seed if seed is None else int(seed)
        self._episode = 0
        self.rng.manual_seed(self._seed + 100000)
        return super().reset(**kwargs)

    def _sample_initial_state(self, count, generator=None):
        x = super()._sample_initial_state(count, generator)
        self.plan = _schedule(
            count, self._scene_seed, self._episode, x.device, self.condition
        )
        self._episode += 1
        entry = self.plan[:, 0] == 1
        base = x[:, self.j : self.j + 3] - self.goal
        xy = base[:, :2] * (0.45 / 0.275)
        z = self.fresh[:, 0] + torch.where(self.plan[:, 4] < 0.5, 0.0002, 0.0005)
        adjust = self._interpolate(self.correction, z)[:, :2]
        arm = self._interpolate(self.knots, z) + (xy[:, :, None] * adjust).sum(1)
        x[:, : self.arm_dof] = torch.where(entry[:, None], arm, x[:, : self.arm_dof])
        xyz = self.goal + torch.cat((xy, z[:, None]), 1)
        x[:, self.j : self.j + 3] = torch.where(
            entry[:, None], xyz, x[:, self.j : self.j + 3]
        )
        self.fresh[:, 0] = torch.where(entry, z, self.fresh[:, 0])
        return x

    def _extra_checkpoint_tensors(self):
        return (
            *super()._extra_checkpoint_tensors(),
            self.plan,
            torch.tensor([self._scene_seed, self._episode]),
        )

    def _restore_extra_checkpoint_tensors(self, extra):
        super()._restore_extra_checkpoint_tensors(extra[:-2])
        self.plan = extra[-2]
        self._scene_seed, self._episode = extra[-1].tolist()

    def _action_to_ctrl(self, action):
        mode, onset, direction, amplitude, _ = self.plan.unbind(1)
        age = self._step_count + 1 - onset
        active = ((age >= 0) & (age < 8)) * amplitude * self.strength
        self._pulse = self._phys_state.new_zeros((self.num_envs, 6))
        self._pulse[:, 2] = active * (mode == 2) * direction * 1.5
        self._pulse[:, 5] = active * (mode == 3) * 0.018
        return super()._action_to_ctrl(action)

    def _applied_pulse(self) -> torch.Tensor:
        return self._pulse

    def _step_wrench(self, phys_state):
        wrench = super()._step_wrench(phys_state)
        wrench[:, -1, :] += self._applied_pulse()
        return wrench
