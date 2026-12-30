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


"""Signed per-pad resultants from the backend-neutral contact buffer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from tensordict import TensorDict

__all__: list[str] = []


def _pad_resultants(
    data: TensorDict,
    rows: torch.Tensor,
    body_ids: torch.Tensor,
    pad_ids: torch.Tensor,
    reference: torch.Tensor,
    duration: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce native contact points to each pad's action on the payload.

    The last axis packs normal magnitude, tangential force, total force, and
    moment about the row's reference point in arena axes. Preserve pointwise
    moments, including cancelling force pairs. Unavailable channels invalidate
    the whole affected row. Missing pairs are checked by the grasp controller.
    """
    a, b = data["user_ids"][rows].unbind(-1)
    other = torch.where(a == body_ids, b, torch.where(b == body_ids, a, -1))
    mask = (other[:, :, None, None] == pad_ids[:, None]) & data["is_valid"][
        rows, :, None, None
    ]
    normal = data["normal"][rows]
    impulse = data["impulse"][rows]
    friction = data["friction"][rows]
    point = data["position"][rows]
    valid = (
        data["impulse_valid"][rows]
        & data["friction_valid"][rows]
        & torch.isfinite(impulse)
        & (impulse >= 0)
        & torch.isfinite(point).all(-1)
        & torch.isfinite(normal).all(-1)
        & torch.isfinite(friction).all(-1)
    )
    lost = (mask.any(dim=(2, 3)) & ~valid).any(1)
    # Normal points from actor 0 to actor 1. Friction acts on actor 0.
    sign = torch.where(a == body_ids, -1.0, 1.0)[..., None]
    shear = -sign * friction
    force = sign * normal * impulse[..., None] + shear
    moment = torch.linalg.cross(point - reference[:, None], force, dim=-1)
    native = torch.cat((impulse[..., None], shear, force, moment), dim=-1)
    native = torch.where(valid[..., None], native, 0.0)
    return (
        torch.einsum("bcnp,bck->bnpk", mask.to(native.dtype), native) / duration,
        lost,
    )
