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

"""Differentiable CartPole observed through two stacked RGB frames."""

# Task equations adapted from Isaac Lab v3.0.0 (BSD-3-Clause).
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_cartpole import (
    DiffCartPoleEnv,
)
from embodichain.lab.gym.utils.registration import register_env
from embodichain.lab.sim.objects import Robot

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffCartPoleCameraEnv"]


@register_env(
    "DiffCartPoleCamera-v1", supports_rl=True, supports_handwritten_demo=False
)
class DiffCartPoleCameraEnv(DiffCartPoleEnv):
    """Balance the CartPole from the cart state followed by two RGB frames.

    By default the frames are drawn from the joint coordinates with soft
    edges, so the image is differentiable with respect to the physical state
    and the task can be captured in a CUDA graph. A deployment that configures
    the sensor named :attr:`CAMERA` reads the frames from that scene camera
    instead; those carry no gradient, and a policy that reads them still
    receives the gradient of the return with respect to its actions through
    the differentiable transition. Either way the earlier frame shows the
    system one control step back along the current velocity, which keeps the
    observation a function of the present state. The first :attr:`STATE_DIM`
    entries are the privileged state for an asymmetric critic.
    """

    _camera_observations = True
    CAMERA: str = "camera"
    STATE_DIM: int = 4
    IMAGE_SHAPE: tuple[int, int, int] = (6, 96, 96)
    # A 24 mm lens with a 20.955 mm aperture, 5 m from the rail, sees this width.
    VIEW_WIDTH: float = 5.0 * 20.955 / 24.0
    BACKGROUND_RGB: tuple[float, float, float] = (0.85, 0.85, 0.85)
    RAIL_RGB: tuple[float, float, float] = (0.9, 0.6, 0.2)
    CART_RGB: tuple[float, float, float] = (0.3, 0.5, 0.7)
    POLE_RGB: tuple[float, float, float] = (0.12, 0.18, 0.4)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        robot = super()._setup_robot(**kwargs)
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.STATE_DIM + math.prod(self.IMAGE_SHAPE),),
            dtype=np.float32,
        )
        return robot

    def _setup_differentiation(self) -> None:
        super()._setup_differentiation()
        size = self.IMAGE_SHAPE[1]
        pixel = self.VIEW_WIDTH / size
        centers = (
            torch.arange(size, device=self.device) + 0.5
        ) * pixel - self.VIEW_WIDTH / 2
        # Rows run from the top of the image down, columns along the rail.
        self._pixel_y = centers.view(1, 1, size)
        self._pixel_z = -centers.view(1, size, 1)
        self._edge = 0.5 * pixel
        self._cart_rgb = self._color(self.CART_RGB)
        self._pole_rgb = self._color(self.POLE_RGB)
        rail = self._cover(self._pixel_y, self._pixel_z, 4.0, 0.015).unsqueeze(1)
        self._scene = (
            self._color(self.BACKGROUND_RGB) * (1 - rail)
            + self._color(self.RAIL_RGB) * rail
        )
        self._frame_dt = self.cfg.sim_steps_per_control * float(
            self.sim.sim_config.physics_dt
        )

    def _color(self, rgb: tuple[float, float, float]) -> torch.Tensor:
        return torch.tensor(rgb, device=self.device).view(1, 3, 1, 1)

    def _cover(
        self, u: torch.Tensor, w: torch.Tensor, half_u: float, half_w: float
    ) -> torch.Tensor:
        """Return the soft coverage of a box of the given half extents."""
        qu, qw = u.abs() - half_u, w.abs() - half_w
        outside = torch.sqrt(
            qu.clamp_min(0).square() + qw.clamp_min(0).square() + 1e-12
        )
        distance = outside + torch.maximum(qu, qw).clamp_max(0)
        return torch.sigmoid(-distance / self._edge)

    def _frame(self, x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
        dy = self._pixel_y - x.view(-1, 1, 1)
        dz = self._pixel_z.expand(1, -1, dy.shape[2])
        sin, cos = angle.sin().view(-1, 1, 1), angle.cos().view(-1, 1, 1)
        cart = self._cover(dy, dz, 0.125, 0.1).unsqueeze(1)
        # The pole box is centred 0.47 m along its axis from the hinge.
        along = -dy * sin + dz * cos - 0.47
        across = dy * cos + dz * sin
        pole = self._cover(along, across, 0.5, 0.03).unsqueeze(1)
        image = self._scene * (1 - cart) + self._cart_rgb * cart
        return image * (1 - pole) + self._pole_rgb * pole

    def _camera_frame(self, state: FunctionalSolverState) -> torch.Tensor:
        """Return the scene camera image of ``state`` as ``(B, 3, H, W)`` in [0, 1]."""
        color = self._camera_observation(state)[self.CAMERA]["color"]
        if tuple(color.shape[1:3]) != self.IMAGE_SHAPE[1:]:
            raise ValueError(
                f"{type(self).__name__} expects {self.IMAGE_SHAPE[1:]} images from "
                f"sensor {self.CAMERA!r}, got {tuple(color.shape[1:3])}."
            )
        return color[..., :3].permute(0, 3, 1, 2).float() / 255.0

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        physical = super()._observe(state, task)
        if self._reads_cameras:
            view = self.dynamics_view
            qpos, qvel = view.qpos(state).detach(), view.qvel(state).detach()
            earlier = self._functional_state_from_mujoco(
                torch.cat((qpos - self._frame_dt * qvel, qvel), dim=-1)
            )
            frames = torch.cat(
                (self._camera_frame(earlier), self._camera_frame(state)), dim=1
            )
        else:
            x, angle, speed, omega = physical.unbind(-1)
            earlier = self._frame(
                x - self._frame_dt * speed, angle - self._frame_dt * omega
            )
            frames = torch.cat((earlier, self._frame(x, angle)), dim=1)
        # Isaac Lab subtracts the per-image channel mean from RGB observations.
        frames = frames - frames.mean((2, 3), keepdim=True)
        return torch.cat((physical, frames.flatten(1)), dim=-1)
