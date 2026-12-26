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

"""Clip-local horizontal support constraints for 50 Hz motion."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d
import torch

__all__: list[str] = []


class Feet(NamedTuple):
    """Bilateral ankle frames, lowest sole points in foot coordinates and heights."""

    position: torch.Tensor
    rotation: torch.Tensor
    local: torch.Tensor
    height: torch.Tensor

    def displacements(self) -> torch.Tensor:
        """Follow the same material point for one interval, including foot roll."""
        rotation = self.rotation.diff(dim=0)
        return self.position.diff(dim=0) + (
            rotation @ self.local[:-1, ..., None]
        ).squeeze(-1)


def _offset(displacement: np.ndarray, weight: np.ndarray, radius: float) -> np.ndarray:
    """Penalize translation, residual support displacement and second differences.

    A first difference couples two frames, a second difference couples three.
    Store only three diagonals and solve X and Y together in linear time.
    """
    n = len(displacement) + 1
    bands = np.zeros((3, n))
    bands[0] = 1.0
    confidence = 25.0 * weight
    edge = confidence.sum(1)
    bands[0, :-1] += edge
    bands[0, 1:] += edge
    bands[1, :-1] -= edge
    # D2.T @ D2 adds [1, -2, 1] outer products, including the endpoints.
    bands[0, :-2] += 100
    bands[0, 1:-1] += 400
    bands[0, 2:] += 100
    bands[1, :-2] -= 200
    bands[1, 1:-1] -= 200
    bands[2, :-2] += 100
    force = (confidence[:, :, None] * displacement).sum(1)
    rhs = np.zeros((n, 2))
    rhs[:-1] += force
    rhs[1:] -= force
    shift = solveh_banded(bands, rhs, lower=True)
    return shift / np.sqrt(1 + (shift**2).sum(axis=1, keepdims=True) / radius**2)


def stabilize(
    source: Feet,
    target: Feet,
    travel: torch.Tensor,
    anchor: torch.Tensor,
    radius: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit a smooth, bounded horizontal correction after contact projection."""
    base = gaussian_filter1d(anchor.cpu().numpy(), 1.5, axis=0, mode="nearest")
    # Contacts enter and leave smoothly. Use the same point on the heel or
    # forefoot for both endpoints, even if a different pad is lowest next.
    motion = source.displacements()
    weight = torch.exp(-motion.square().sum(-1) / 0.0025**2)
    for foot in (source, target):
        high = torch.maximum(foot.height[1:], foot.height[:-1])
        weight *= 1 - (high / 0.02).clamp(0, 1)
    weight = weight.cpu().numpy()
    displacement = (
        target.displacements()[:, :, :2] + travel.diff(dim=0)[:, None]
    ).cpu().numpy() + np.diff(base, axis=0)[:, None]
    shift = _offset(displacement, weight, radius)
    corrected = displacement + np.diff(shift, axis=0)[:, None]
    return base + shift, dict(
        support_weight=float(weight.sum()),
        peak_support_shift_m=float(np.linalg.norm(shift, axis=1).max()),
        support_speed_m_s=float(
            50
            * (np.linalg.norm(corrected, axis=2) * weight).sum()
            / max(weight.sum(), 1e-9)
        ),
    )
