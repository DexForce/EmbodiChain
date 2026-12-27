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

"""Clip-local sole contact constraints for 50 Hz motion."""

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

    def points(self) -> torch.Tensor:
        """World coordinates of the current contact patches."""
        return self.position + (self.rotation @ self.local[..., None]).squeeze(-1)

    def displacements(self) -> torch.Tensor:
        """Follow the same material point for one interval, including foot roll."""
        rotation = self.rotation.diff(dim=0)
        return self.position.diff(dim=0) + (
            rotation @ self.local[:-1, ..., None]
        ).squeeze(-1)


def _offset(
    displacement: np.ndarray,
    weight: np.ndarray,
    radius: float,
    *,
    smoothing: float = 100.0,
) -> np.ndarray:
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
    bands[0, :-2] += smoothing
    bands[0, 1:-1] += 4 * smoothing
    bands[0, 2:] += smoothing
    bands[1, :-2] -= 2 * smoothing
    bands[1, 1:-1] -= 2 * smoothing
    bands[2, :-2] += smoothing
    force = (confidence[:, :, None] * displacement).sum(1)
    rhs = np.zeros((n, 2))
    rhs[:-1] += force
    rhs[1:] -= force
    # Dirichlet boundary at the recording origin. Remove both couplings
    # to frame zero in lower-banded storage without moving later frames.
    bands[:, 0] = (1, 0, 0)
    rhs[0] = 0
    shift = solveh_banded(bands, rhs, lower=True)
    return shift / np.sqrt(1 + (shift**2).sum(axis=1, keepdims=True) / radius**2)


def _stance(foot: Feet) -> torch.Tensor:
    high = torch.maximum(foot.height[1:], foot.height[:-1])
    return 1 - (high / 0.02).clamp(0, 1)


def _confidence(source: Feet) -> torch.Tensor:
    speed = source.displacements().square().sum(-1)
    return torch.exp(-speed / 0.0025**2) * _stance(source)


def _displacement(target: Feet, travel: torch.Tensor) -> np.ndarray:
    return (
        (target.displacements()[:, :, :2] + travel.diff(dim=0)[:, None]).cpu().numpy()
    )


def _foot_shifts(
    target: Feet,
    travel: torch.Tensor,
    anchor: torch.Tensor,
    weight: torch.Tensor,
    radius: float,
    *,
    boundaries: np.ndarray | None = None,
) -> np.ndarray:
    """Solve each foot independently, including the smoothed global hip trajectory."""
    # Rows from different packed windows must not share any temporal
    # terms, including the anchor smoothing and second-difference penalty.
    if boundaries is None:
        boundaries = np.array([0, len(anchor)])
    base = anchor.cpu().numpy()
    delta = _displacement(target, travel)
    confidence = weight.cpu().numpy()
    shifts = np.empty((len(anchor), 2, 2), dtype=np.float64)
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        smooth = gaussian_filter1d(base[a:b], 1.5, axis=0, mode="nearest")
        edges = slice(a, b - 1)
        displacement = delta[edges] + np.diff(smooth, axis=0)[:, None]
        for i in range(2):
            shifts[a:b, i] = _offset(
                displacement[:, i : i + 1], confidence[edges, i : i + 1], radius
            )
    return shifts


def leg_offsets(
    source: Feet,
    target: Feet,
    travel: torch.Tensor,
    anchor: torch.Tensor,
    height_error: torch.Tensor,
    scale: torch.Tensor,
    limit: float,
) -> torch.Tensor:
    """Propose separate ankle goals for a second parallel, whole-body IK pass.

    Follow one material point through each interval. A raised target sole
    still needs a normal correction even when friction cannot hold it.
    """
    xy = _foot_shifts(target, travel, anchor, 6 * _confidence(source), 0.025)
    # The two constraints use different evidence. A sliding but planted
    # source can still support weight. Release both feet during flight.
    support = 1 - (source.height / 0.03).clamp(0, 1)
    gap = target.height - source.height.clamp_min(0) * scale
    shorten = height_error.clamp(0, limit)[:, None] * support.amax(1, keepdim=True)
    normal = shorten - support * gap.clamp(0, 0.03)
    offset = np.concatenate([xy * 1.35, normal.cpu().numpy()[..., None]], axis=2)
    return normal.new_tensor(gaussian_filter1d(offset, 0.8, axis=0, mode="nearest"))


def support_weights(source: Feet) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-frame normal confidence and per-interval sticking confidence."""
    motion = source.displacements()
    speed = motion[..., 2].abs()
    vertical = torch.zeros_like(source.height)
    vertical[1:] = speed
    vertical[:-1] = torch.maximum(vertical[:-1], speed)
    low = 1 - ((source.height - 0.018) / 0.027).clamp(0, 1)
    planted = low * torch.exp(-(vertical / 0.006).square())
    weight = torch.minimum(planted[1:], planted[:-1])
    weight *= torch.exp(-motion.square().sum(-1) / 0.004**2)
    return planted, weight


def contact_offsets(
    source: Feet,
    target: Feet,
    travel: torch.Tensor,
    anchor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Separate normal support from sticking friction after whole-body IK.

    Ground the source's low, level soles even with small clearance offsets.
    Release the normal on rising and falling steps. Only slow material
    points also resist tangential motion, so a deliberate slide remains free.
    """
    planted, weight = support_weights(source)
    xy = _foot_shifts(target, travel, anchor, 90 * weight, 0.045)
    # Split a support height mismatch across the two legs. The opposite
    # leg can shorten even when the supporting knee is fully extended.
    gap = (target.height - target.height.amin(1, keepdim=True)).clamp(
        max=0.032
    ) * planted
    normal = -0.8 * gap + 0.5 * gap.flip(1)
    offset = torch.cat((travel.new_tensor(xy), normal[..., None]), dim=2)
    return offset, planted.amax(1)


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
    weight = (_confidence(source) * _stance(target)).cpu().numpy()
    displacement = _displacement(target, travel) + np.diff(base, axis=0)[:, None]
    # The root needs to react faster than the individual leg goals.
    # Keep slow travel with the hip anchor and taper the origin constraint
    # on the same 100 ms time scale as the low-pass filter.
    shift = _offset(displacement, 4 * weight, radius, smoothing=25.0)
    sigma = 5.0
    shift -= gaussian_filter1d(shift, sigma, axis=0, mode="nearest")
    shift -= shift[:1] * np.exp(-np.arange(len(shift))[:, None] / sigma)
    length = np.linalg.norm(shift, axis=1, keepdims=True)
    shift /= np.maximum(1, length / np.nextafter(radius, 0.0))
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
