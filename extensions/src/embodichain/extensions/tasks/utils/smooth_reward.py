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

"""Smooth counterparts of hard reward conditions for differentiable tasks."""

from __future__ import annotations

import torch

__all__ = ["soft_bound", "soft_gate"]


def soft_gate(
    value: torch.Tensor, threshold: float | torch.Tensor, ideal: float | torch.Tensor
) -> torch.Tensor:
    """Soft version of a hard condition on ``value``.

    Args:
        value: Quantity tested by the hard condition.
        threshold: Threshold of the hard condition, where the gate equals 0.5.
        ideal: Value in the intended state. The gate is about 0.98 there, and the
            side of ``threshold`` it lies on gives the direction of the condition.

    Returns:
        A gate in [0, 1].
    """
    return torch.sigmoid((value - threshold) / ((ideal - threshold) / 4.0))


def soft_bound(
    value: torch.Tensor, nominal: float | torch.Tensor, limit: float | torch.Tensor
) -> torch.Tensor:
    """Smooth counterpart of a hard termination bound.

    Args:
        value: Quantity tested by the termination condition.
        nominal: Value in the intended state, where the penalty is zero.
        limit: Value at which the episode terminates, where the penalty is one.

    Returns:
        Squared normalized distance towards the bound, clamped to [0, 1].
    """
    return ((value - nominal) / (limit - nominal)).clamp(0.0, 1.0).square()
