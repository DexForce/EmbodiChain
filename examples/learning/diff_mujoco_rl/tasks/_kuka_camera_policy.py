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
"""Register camera-only adapters without changing the shared policy implementation."""

from __future__ import annotations
import torch
from torch import nn, Tensor
from embodichain.learning.rl.policies import registry, actor_critic
from embodichain.learning.models import EmpiricalNormalizer
from .._registry import DIFF_MUJOCO_ENV_SPECS
from ._kuka_camera import STATE, PROPRIO, RGB

__all__ = ["install", "CameraActor"]


class StateNorm(EmpiricalNormalizer):
    """Apply the policy normalizer only to non-image channels."""

    def __init__(self, size):
        super().__init__(STATE if size == STATE + RGB else size)

    def forward(self, value: Tensor) -> Tensor:
        n = self.mean.shape[-1]
        result = super().forward(value[..., :n])
        return torch.cat((result, value[..., n:]), -1)

    def update(self, value: Tensor):
        super().update(value[..., : self.mean.shape[-1]])


class CameraActor(nn.Module):
    def __init__(self, cfg, inp, out):
        super().__init__()
        assert inp == STATE + RGB
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 8, 4),
            nn.ELU(),
            nn.Conv2d(16, 32, 4, 2),
            nn.ELU(),
            nn.Conv2d(32, 32, 3, 1),
            nn.ELU(),
        )
        # 64 -> 15 -> 6 -> 4. Retain the expected coordinates of each channel.
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, 4), torch.linspace(-1, 1, 4), indexing="ij"
        )
        self.register_buffer("grid_xy", torch.stack((x, y), -1).reshape(16, 2))
        self.log_temperature = nn.Parameter(torch.zeros(32))
        self.head = _build(
            dict(type="mlp", network_cfg=cfg["network_cfg"]), PROPRIO + 64, out
        )

    def forward(self, obs: Tensor) -> Tensor:
        x = obs.reshape(-1, STATE + RGB)
        features = self.cnn(x[:, STATE:].reshape(-1, 3, 64, 64)).flatten(2)
        temperature = self.log_temperature.exp().clamp_min(1.0e-3)
        attention = torch.softmax(features / temperature[None, :, None], -1)
        xy = (attention @ self.grid_xy).flatten(1)
        out = self.head(torch.cat((x[:, :PROPRIO], xy), -1))
        return out.reshape(*obs.shape[:-1], out.shape[-1])


_build = registry.build_mlp_from_cfg


def _camera_factory(cfg, inp, out):
    if cfg.get("type") == "kuka_image":
        return CameraActor(cfg, inp, out)
    return _build(cfg, inp, out)


def install():
    for task in ("lift", "reorient"):
        for suffix in ("", "Grad", "WM"):
            key = "DiffMuJoCoLabKuka" + task.title() + "Camera" + suffix + "-v1"
            module = f"examples.learning.diff_mujoco_rl.tasks.lab_kuka_{task}_camera"
            if suffix:
                module += "_" + suffix.lower()
            # Use the original success metric, including orientation for reorient.
            DIFF_MUJOCO_ENV_SPECS[key] = (module, f"lab_kuka_{task}_approx")
    registry.build_mlp_from_cfg = _camera_factory
    actor_critic.EmpiricalNormalizer = StateNorm
