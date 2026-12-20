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
"""OpenArm joint-position control of the lower Sektion drawer."""

# Adapted from Isaac Lab v3. See models/IsaacLab_v3_LICENSE.
from __future__ import annotations

import os

import torch
from torch import Tensor

from .lab_franka import _Drawer

__all__ = ["make_env", "TASK_SPEC"]


class _OpenArm(_Drawer):
    # LAB_OPENARM_MODEL selects another model file of the same robot and cabinet.
    _file = os.environ.get("LAB_OPENARM_MODEL", "lab_openarm.xml")
    _names = (
        "openarm_link7",
        "openarm_left_finger",
        "openarm_right_finger",
        "drawer_bottom",
    )
    _prefix = "openarm_"
    _handle = "bottom_handle_"
    _home_values = [1.57, 0.0, -1.57, 1.57, 0.0, 0.0, 0.0, 0.044, 0.044]
    # Upstream steps PhysX once per 1/60 s action. This solver's contacts soften with the
    # step, so the physics uses the 1/600 s step of the Franka cabinet scene, ten per action.
    _interval = (1 / 600, 10, 480)
    _rows = 1024
    _soft = 0.5
    _tcp = 0.1931 - 0.003
    _origin = (0.222, 0.005)
    _finger_height = 0.075
    _finger_y = 0.005
    _aperture = 0.088
    # Each finger joint has its own drive, as upstream (the action names both joints) and as
    # the Franka scene: each closes until it meets the handle.
    _opening = 0.044
    # The policies of this framework act in [-1, 1]. Clamping the handle needs joint 5 at its
    # limit, 1.57 rad from the default pose, so one unit of action is a quarter turn.
    _arm_scale = 1.5708

    def __init__(self, n: int, precision: str, seed: int) -> None:
        super().__init__(n, precision, seed)
        self._limits = self._home.new_tensor(
            [2.175] * 4 + [2.61] * 3 + [0.2] * 2 + [100.0] * 4
        )

    def _startup_materials(self) -> Tensor:
        # Sample 16 dynamic-friction buckets for each material family.
        robot = 0.8 + 0.45 * torch.rand(16, generator=self._rng, device=self.device)
        handle = 2.0 + 0.25 * torch.rand(16, generator=self._rng, device=self.device)
        ids = torch.randint(
            16,
            (self.num_envs, self.mj_model.ngeom),
            generator=self._rng,
            device=self.device,
        )
        chosen = torch.where(self._mu_min < 1.0, robot[ids], handle[ids])
        return self._mu_base * torch.where(self._mu_span > 0, chosen, 1.0)

    def _observed_action(self) -> Tensor:
        return self._issued

    def _cost(self, x: Tensor, action: Tensor, prev_action: Tensor) -> Tensor:
        # With the upstream weights (action rate 0.01, joint speed 0.0001) PPO steers this arm
        # by reversing the action every step, with the joints pinned at their speed limits.
        # Isaac Lab 3.0.0 raised both for the Franka cabinet: action rate 0.05, and joint
        # speed 5.0 under a 0.3 rad/s speed limit. The arm speeds are taken relative to their
        # own limits here, so a joint at its limit costs what it costs there.
        rate = 0.05 * (action - prev_action).square().sum(1)
        arm = 5.0 * (0.3 * x[:, 13:20] / self._limits[:7]).square().sum(1)
        return rate + arm + 0.0001 * x[:, 20:22].square().sum(1)


TASK_SPEC = {"hidden": (256, 128)}


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> _OpenArm:
    """Build the OpenArm drawer environment.

    Args:
        num_envs: Number of parallel worlds.
        precision_mode: Suite adjoint precision preset.
        seed: Random seed for startup and reset.

    Returns:
        The vectorized drawer environment.
    """
    return _OpenArm(num_envs, precision_mode, seed)
