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

"""Gradient-friendly replacements shared by the Isaac Lab task rewards.

All training methods share one reward per task. Set ``LAB_ORIGINAL_REWARD=1`` to
restore the upstream step terms, hard gates and binary gripper command.
"""

from __future__ import annotations

import os

import torch
from torch import Tensor

__all__ = ["ORIGINAL", "boundary", "gate"]

ORIGINAL = os.environ.get("LAB_ORIGINAL_REWARD", "0") == "1"


def gate(value: Tensor, threshold: float | Tensor, ideal: float | Tensor) -> Tensor:
    """Soft version of a hard condition on ``value``.

    Args:
        value: Quantity tested by the upstream condition.
        threshold: Upstream threshold, where the soft gate equals 0.5.
        ideal: Value in the intended state. The gate is about 0.98 there, and the
            side of ``threshold`` it lies on gives the direction of the condition.

    Returns:
        A gate in [0, 1].
    """
    width = (ideal - threshold) / 4.0
    if ORIGINAL:
        return ((value - threshold) * width > 0).to(value.dtype)
    return torch.sigmoid((value - threshold) / width)


def boundary(value: Tensor, nominal: float | Tensor, limit: float | Tensor) -> Tensor:
    """Smooth counterpart of a hard termination bound.

    Args:
        value: Quantity tested by the termination condition.
        nominal: Value in the intended state, where the penalty is zero.
        limit: Value at which the episode terminates, where the penalty is one.

    Returns:
        Squared normalized distance towards the bound, clamped to [0, 1].
    """
    if ORIGINAL:
        return torch.zeros_like(value)
    return ((value - nominal) / (limit - nominal)).clamp(0.0, 1.0).square()
