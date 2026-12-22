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

__all__ = ["bound_charge", "soft_bound", "soft_gate"]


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


def bound_charge(
    before: torch.Tensor,
    after: torch.Tensor,
    nominal: float | torch.Tensor,
    limit: float | torch.Tensor,
    discount: float = 1.0,
) -> torch.Tensor:
    """Charge of one step for moving towards a termination bound.

    A terminated episode loses the reward of its remaining steps. That loss has
    no gradient, so a learner that follows the reward gradient alone does not
    see it. This charge stands in for it. With ``p`` the squared normalized
    distance towards the bound, zero at ``nominal`` and one at ``limit``, the
    charge is ``discount * p(after) - p(before)``: a step towards the bound is
    charged and a step back refunded. The charges of ``n`` steps, discounted by
    ``discount`` per step, add up to ``discount**n * p(last) - p(first)``
    whatever the path. In the discounted return of the learner a detour that
    returns to ``nominal`` is therefore charged nothing, and an episode that
    starts at ``nominal`` and ends on the bound is charged ``discount**n``: what
    a penalty of one on its last step is worth at its first. The plain sum of
    the charges is not that total. With ``discount`` below one, a step that
    stays at ``p`` is refunded ``(1 - discount) * p``, so ``discount`` has to be
    the discount of the learner.

    Unlike :func:`soft_bound`, ``p`` keeps growing past ``limit``, so the state
    an episode terminates in still has a gradient.

    Args:
        before: Quantity tested by the termination condition, before the step.
        after: The same quantity after the step.
        nominal: Value in the intended state, where ``p`` is zero.
        limit: Value at which the episode terminates, where ``p`` is one.
        discount: Discount of the learner per step.

    Returns:
        The charge of the step, to be scaled by the reward at stake and
        subtracted from the step reward.
    """
    scale = limit - nominal
    return (
        discount * ((after - nominal) / scale).clamp(min=0.0).square()
        - ((before - nominal) / scale).clamp(min=0.0).square()
    )
