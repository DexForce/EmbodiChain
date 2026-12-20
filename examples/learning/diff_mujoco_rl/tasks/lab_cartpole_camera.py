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
"""Balance the Isaac Lab cartpole from two stacked side-view images."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .lab_cartpole import _LabCartpole

__all__ = ["make_env", "TASK_SPEC", "IMAGE_SHAPE", "STATE_DIM"]

STATE_DIM = 4
IMAGE_SHAPE = (6, 96, 96)
# A 24 mm lens with a 20.955 mm aperture, 5 m from the rail, sees this width.
_VIEW_M = 5.0 * 20.955 / 24.0
_BACKGROUND = (0.85, 0.85, 0.85)
_RAIL = (0.9, 0.6, 0.2)
_CART = (0.3, 0.5, 0.7)
_POLE = (0.12, 0.18, 0.4)


class _LabCartpoleCamera(_LabCartpole):
    """Observe the cart state followed by two stacked RGB frames.

    The frames are drawn from the joint coordinates with soft edges, so the
    image is differentiable with respect to the physical state. The earlier
    frame is drawn one control step back along the current velocity, which
    keeps the observation a function of the present state.
    """

    obs_dim = STATE_DIM + math.prod(IMAGE_SHAPE)

    def _bind(self, *args, **kwargs) -> None:
        super()._bind(*args, **kwargs)
        size = IMAGE_SHAPE[1]
        pixel = _VIEW_M / size
        centers = (torch.arange(size, device=self.device) + 0.5) * pixel - _VIEW_M / 2
        # Rows run from the top of the image down, columns along the rail.
        self._py = centers.view(1, 1, size)
        self._pz = -centers.view(1, size, 1)
        self._soft = 0.5 * pixel
        color = lambda rgb: torch.tensor(rgb, device=self.device).view(1, 3, 1, 1)
        self._cart_rgb, self._pole_rgb = color(_CART), color(_POLE)
        rail = self._cover(self._py, self._pz, 4.0, 0.015).unsqueeze(1)
        self._scene = color(_BACKGROUND) * (1 - rail) + color(_RAIL) * rail
        self._frame_dt = self.dt * self.control_substeps

    def _cover(self, u: Tensor, w: Tensor, half_u: float, half_w: float) -> Tensor:
        qu, qw = u.abs() - half_u, w.abs() - half_w
        outside = torch.sqrt(
            qu.clamp_min(0).square() + qw.clamp_min(0).square() + 1e-12
        )
        distance = outside + torch.maximum(qu, qw).clamp_max(0)
        return torch.sigmoid(-distance / self._soft)

    def _frame(self, x: Tensor, angle: Tensor) -> Tensor:
        dy = self._py - x.view(-1, 1, 1)
        dz = self._pz.expand(1, -1, dy.shape[2])
        sin, cos = angle.sin().view(-1, 1, 1), angle.cos().view(-1, 1, 1)
        cart = self._cover(dy, dz, 0.125, 0.1).unsqueeze(1)
        # The pole box is centred 0.47 m along its axis from the hinge.
        along = -dy * sin + dz * cos - 0.47
        across = dy * cos + dz * sin
        pole = self._cover(along, across, 0.5, 0.03).unsqueeze(1)
        image = self._scene * (1 - cart) + self._cart_rgb * cart
        return image * (1 - pole) + self._pole_rgb * pole

    def _compute_obs(
        self, phys_state: Tensor, xpos: Tensor, xmat: Tensor, con_out: Tensor
    ) -> Tensor:
        x, angle, speed, omega = phys_state.unbind(1)
        earlier = self._frame(
            x - self._frame_dt * speed, angle - self._frame_dt * omega
        )
        frames = torch.cat((earlier, self._frame(x, angle)), 1)
        # Isaac Lab subtracts the per-image channel mean from RGB observations.
        frames = frames - frames.mean((2, 3), keepdim=True)
        return torch.cat((phys_state, frames.flatten(1)), 1)


TASK_SPEC = {"hidden": (256, 128)}


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> _LabCartpoleCamera:
    """Build the force-controlled cartpole observed through images.

    Args:
        num_envs: Number of parallel worlds.
        precision_mode: Suite adjoint precision preset.
        seed: Initial reset seed.

    Returns:
        A vectorized cartpole environment with image observations.
    """
    return _LabCartpoleCamera(num_envs, precision_mode, seed)
