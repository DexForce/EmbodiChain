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

"""ACT policy and matching dual-camera input transforms."""

from __future__ import annotations
import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import IMAGENET_STATS
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig

__all__ = [
    "CAMS",
    "HORIZON",
    "EPISODE_STEPS",
    "KEY",
    "Transform",
    "init",
    "load",
    "new_policy",
    "save",
    "sha",
]


CAMS = ("front", "wrist")
KEY = "observation.images.front_wrist"
SIDE = 224
HORIZON = 20
EPISODE_STEPS = 300


def load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_bytes())


def save(p: Path, v: dict[str, Any]) -> None:
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")
    t.replace(p)


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def init(seed: int) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


class TwoViewBackbone(nn.Module):
    """Shared convolution sees each camera separately. Position encoding spans both output maps."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.shared = backbone

    def forward(self, mosaic: torch.Tensor) -> dict[str, torch.Tensor]:
        front, wrist = mosaic.split(SIDE, dim=-1)
        maps = self.shared(torch.cat((front, wrist), dim=0))["feature_map"]
        left, right = maps.chunk(2, dim=0)
        return {"feature_map": torch.cat((left, right), dim=-1)}


def new_policy() -> ACTPolicy:
    cfg = ACTConfig(
        device="cuda:0",
        push_to_hub=False,
        use_amp=False,
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (48,)),
            KEY: PolicyFeature(FeatureType.VISUAL, (3, SIDE, 2 * SIDE)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        optimizer_weight_decay=1e-4,
    )
    cfg.temporal_ensemble_coeff = None
    cfg.chunk_size = HORIZON
    cfg.n_action_steps = 5
    cfg.use_vae = False
    cfg.dim_model = 256
    cfg.n_heads = 8
    cfg.dim_feedforward = 1024
    cfg.n_encoder_layers = 4
    cfg.n_decoder_layers = 2
    cfg.dropout = 0.05
    cfg.optimizer_lr = 2e-4
    cfg.optimizer_lr_backbone = 5e-5
    policy = ACTPolicy(cfg)
    policy.model.backbone = TwoViewBackbone(policy.model.backbone)
    return policy.cuda()


class Transform:
    def __init__(self, stats: Path) -> None:
        norm = load(stats)["norm_stats"]

        def g(v):
            return torch.tensor(v, dtype=torch.float32, device="cuda")

        self.mean = {k: g(v["mean"]) for k, v in norm.items()}
        self.std = {k: g(v["std"]).clamp_min(1e-6) for k, v in norm.items()}
        self.im_m = g(IMAGENET_STATS["mean"]).reshape(1, 3, 1, 1)
        self.im_s = g(IMAGENET_STATS["std"]).reshape(1, 3, 1, 1)
        self.axis = torch.linspace(-1, 1, 128, device="cuda")

    def color_geometry(self, rgb: torch.Tensor) -> torch.Tensor:
        # Image-plane descriptors, including occlusion, from exactly the RGB delivered to the policy.
        im = F.avg_pool2d(rgb.cuda().permute(0, 3, 1, 2).float(), 2)
        r, g, b = im.unbind(1)
        other = torch.stack(
            [torch.maximum(g, b), torch.maximum(r, b), torch.maximum(r, g)], dim=1
        )
        weights = ((im - other > 38) & (im > 55)).float()
        mass = weights.sum((-2, -1))
        normal = mass.clamp_min(1)
        px = weights.sum(-2) / normal[..., None]
        py = weights.sum(-1) / normal[..., None]
        x = (px * self.axis).sum(-1)
        y = (py * self.axis).sum(-1)
        sx = (px * (self.axis - x[..., None]).square()).sum(-1).clamp_min(0).sqrt()
        sy = (py * (self.axis - y[..., None]).square()).sum(-1).clamp_min(0).sqrt()
        visible = mass >= 4
        desc = torch.stack(
            [3 * x, 3 * y, 8 * sx, 8 * sy, torch.log1p(mass) / 5, visible.float()],
            dim=-1,
        )
        return torch.where(visible[..., None], desc, 0.0).flatten(1)

    def inputs(
        self,
        images: Sequence[torch.Tensor],
        state: torch.Tensor,
        control_step: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        s = state.cuda()
        assert s.ndim == 2 and s.shape[1] == 8
        norm = (s - self.mean["state"]) / self.std["state"]
        vals = torch.cat(
            (norm[:, :3], s[:, 3:6].sin(), s[:, 3:6].cos(), norm[:, 6:]), dim=-1
        )
        cams = []
        for im in images:
            assert im.dtype == torch.uint8 and tuple(im.shape[1:]) == (256, 256, 3)
            x = F.interpolate(
                im.cuda().permute(0, 3, 1, 2).float().div_(255),
                size=(SIDE, SIDE),
                mode="area",
            )
            cams.append((x - self.im_m) / self.im_s)
        combined = torch.cat([vals, *[self.color_geometry(im) for im in images]], dim=1)
        combined = torch.cat(
            (combined, control_step.to(combined).reshape(-1, 1) / float(EPISODE_STEPS)),
            dim=1,
        )
        assert combined.shape[1] == 48 and combined.isfinite().all()
        return {"observation.state": combined, KEY: torch.cat(cams, dim=-1)}
