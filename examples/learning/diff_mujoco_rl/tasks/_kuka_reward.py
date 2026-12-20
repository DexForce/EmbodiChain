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
"""Kuka rewards shared by the forward, adjoint and learned dynamics paths."""

from __future__ import annotations
import torch
from torch import Tensor
from ._lab_dex import angle
from ._lab_reward import ORIGINAL, gate

__all__ = ["measure", "returns", "outcome"]


def measure(
    x: Tensor, sites: Tensor, force: Tensor, goal: Tensor, limits: Tensor
) -> tuple:
    pos = x[:, 23:26]
    reach = (sites - pos[:, None]).norm(dim=2).amax(1)
    dist = (pos - goal[:, :3]).norm(dim=1)
    rot = angle(x[:, 26:30], goal[:, 3:])
    speed = x[:, 30:53].abs()
    return (reach, torch.stack((dist, rot), 1), force.norm(dim=2), speed, limits)


def outcome(
    x: Tensor, limits: Tensor, difficulty: Tensor, steps: Tensor, horizon: int
) -> tuple:
    px, py, pz = x[:, 23:26].unbind(1)
    abnormal = (x[:, 30:53].abs() > limits).any(1)
    term = (
        (px < -1.5)
        | (px > 0.5)
        | (py.abs() > 2)
        | (pz < 0.3 * (1 - difficulty))
        | (pz > 2)
        | abnormal
    )
    return term, steps >= horizon, abnormal


def returns(
    reorient: bool,
    action: Tensor,
    metrics: tuple,
    best: Tensor,
    threshold: Tensor,
    original: bool = ORIGINAL,
    parts: bool = False,
) -> tuple:
    reach, err, f, speed, limits = metrics
    dist, rot = err.unbind(1)
    # A new command has no earlier error. The first sample seeds the record.
    initial = torch.isinf(best)
    base = torch.where(initial, err, best)

    def hard(t):
        return (f[:, 3] > t) & (f[:, :3] > t).any(1)

    hit = hard(0.01) & (dist < 0.05)
    if reorient:
        hit = hit & (rot < 0.5)
    if original:
        unsafe = (speed > limits).any(1).to(f)
        close = hard(1.0).to(f).clamp_min(0.1)
        count = (f > 0.01).to(f).sum(1)
        grasp = hard(0.01).to(f)
        paid = hard(0.1)[:, None] & (err < base - threshold)
        new_best = torch.where(paid, err, base)
        progress = paid.to(f)
    else:

        def soft(t):
            g = gate(f, t, 2 * t)
            return g[:, 3] * (1 - (1 - g[:, 0]) * (1 - g[:, 1]) * (1 - g[:, 2]))

        unsafe = gate((speed / limits).amax(1), 1.0, 1.1)
        close = 0.1 + 0.9 * soft(1.0)
        count = gate(f, 0.01, 0.02).sum(1)
        grasp = soft(0.01)
        gain = base - err
        progress = soft(0.1)[:, None] * gate(gain, threshold, 2 * threshold)
        # No credit on a command change. Keep the record monotone. Smooth
        # positive part is C1 at zero and exact outside one gate width.
        progress = torch.where(initial, 0.0, progress)
        t = (gain / (0.25 * threshold)).clamp(0.0, 1.0)
        new_best = base - progress * gain * (t * (2 - t))
    pos = 1 - torch.tanh(dist / 0.05)
    terms = [
        -0.01 * action.square().sum(1),
        -50.0 * unsafe,
        0.05 * (1 - torch.tanh(reach / 0.4)) * close,
        grasp,
        0.025 * count,
        5.0 * progress[:, 0],
    ]
    if reorient:
        terms.extend(
            [10.0 * progress[:, 1], 10.0 * grasp * pos * (1 - torch.tanh(rot / 0.5))]
        )
    else:
        terms.append(10.0 * grasp * pos.square())
    if parts:
        return torch.stack(terms, 1) / 30, new_best, hit
    return sum(terms) / 30, new_best, hit
