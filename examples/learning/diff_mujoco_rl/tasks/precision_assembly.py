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
"""Paired controller studies with common physical measurements and rewards."""

from __future__ import annotations
import torch
import os
from pathlib import Path
from .cad_assembly import CADAssembly, _load_cost

__all__ = ["PrecisionGear", "precision_pair"]


class PrecisionGear(CADAssembly):
    """Separate explicit load gradients from the rest of the CAD force graph."""

    load_gradient = True

    def __init__(
        self,
        num_envs: int,
        *,
        seed: int = 11,
        controller: str = "c0",
        condition: str = "nominal",
    ) -> None:
        if controller not in ("c0", "c1"):
            raise ValueError(controller)
        if condition not in (
            "train",
            "nominal",
            "offset",
            "stiffness",
            "damping",
            "friction",
            "combined",
        ):
            raise ValueError(condition)
        super().__init__("forge_gear", num_envs, variant="r13", seed=seed)
        self.controller = controller
        self.condition = condition
        self.origin = torch.zeros_like(self.command)
        self.scales = self.command.new_ones(num_envs, 3)

    def _sample_initial_state(self, count, generator=None):
        x = super()._sample_initial_state(count, generator)
        g = generator if generator is not None else self.rng
        draws = torch.rand(count, 3, device=self.device, generator=g)
        xy = x[:, self.j : self.j + 2] - self.goal[:2]
        if self.condition in ("offset", "combined"):
            delta = 0.5 * xy
            x[:, : self.arm_dof] += (
                delta[:, :, None]
                * self._interpolate(self.correction, self.fresh[:, 0])[:, :2]
            ).sum(1)
            x[:, self.j : self.j + 2] += delta
        self.fresh_xy = x[:, self.j : self.j + 2] - self.goal[:2]
        self.fresh_scales = 1.0 + (draws * 2 - 1) * 0.2
        return x

    def _set_material(self):
        k, d, f = self.scales.split(1, 1)
        self.parts.stiffness = k * 9500
        self.parts.damping = d * 9
        self.parts.friction = f[:, :, None] * 0.24

    def _reset_task_buffers(self, reset_mask):
        super()._reset_task_buffers(reset_mask)
        m = True if reset_mask is None else reset_mask[:, None]
        origin = self.fresh_xy
        if self.condition == "train":
            scales = self.fresh_scales
        else:
            scales = torch.ones_like(self.fresh_scales)
            for i, name in enumerate(("stiffness", "damping", "friction")):
                if self.condition in (name, "combined"):
                    scales[:, i] = 1.25 if i == 0 else 0.75
        if reset_mask is not None:
            origin = torch.where(m, origin, self.origin)
            scales = torch.where(m, scales, self.scales)
        self.origin, self.scales = origin, scales
        self._set_material()

    def _extra_checkpoint_tensors(self):
        return (*super()._extra_checkpoint_tensors(), self.origin, self.scales)

    def _restore_extra_checkpoint_tensors(self, extra):
        super()._restore_extra_checkpoint_tensors(extra[:-2])
        self.origin, self.scales = extra[-2:]
        self._set_material()

    def _action_to_ctrl(self, action):
        if self.controller == "c1":
            return super()._action_to_ctrl(action)
        z = (self.command[:, 0] - 0.00020 * action[:, 2]).clamp(-0.001, 0.077)
        angle = (self.command[:, 1] + 0.002 * action[:, 3]).clamp(-0.14, 0.14)
        # Zero lateral action keeps the reset-frame target, not the CAD axis.
        return self._joint_targets(action, z, angle, self.origin)

    def _contact_cost(self, peak_load: torch.Tensor) -> torch.Tensor:
        # Only this explicit loss is cut. Loads used in observations, support
        # forces and CAD wrenches keep their original treatment.
        peak = peak_load if self.load_gradient else peak_load.detach()
        return _load_cost(peak, self.limit) + 0.65 * torch.log1p(peak.square())


def precision_pair(task: str, n: int, m: int, seed: int, controller: str) -> tuple:
    """Create independent training and nominal evaluation worlds."""
    if task == "forge_gear":
        return (
            PrecisionGear(n, seed=seed, controller=controller, condition="train"),
            PrecisionGear(m, controller=controller),
        )
    if task == "pin":
        from .precision_pin import PrecisionPin

        return PrecisionPin(n, seed=seed, controller=controller), PrecisionPin(
            m, controller=controller, condition="nominal"
        )
    if task == "forge_nut":
        from .precision_nut import PrecisionNut

        root = Path(os.environ["STUDY_BANKS"])
        return (
            PrecisionNut(
                n, seed=seed, controller=controller, bank=root / "recovery_train.pt"
            ),
            PrecisionNut(m, controller=controller),
        )
    raise ValueError(task)
