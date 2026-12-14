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

"""Synchronous DAgger action selection and cumulative dataset aggregation."""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = [
    "DaggerActions",
    "dagger_actions",
    "expert_window_mask",
]


@dataclass(frozen=True)
class DaggerActions:
    """Environment command and independent expert supervision for each lane."""

    executed: torch.Tensor
    target: torch.Tensor
    expert_executed: torch.Tensor
    label_valid: torch.Tensor


def dagger_actions(
    student: torch.Tensor,
    expert: torch.Tensor,
    *,
    takeover: torch.Tensor,
    expert_available: torch.Tensor,
    relabel_all: bool = False,
) -> DaggerActions:
    """Select an action per lane using proposals for the same pre-step state.

    The caller chooses takeover by gate or a Bernoulli draw and only queries
    required experts. Missing targets are zero-filled and explicitly masked.
    Inputs can be individual actions or complete proposed action chunks.
    """
    if (
        student.ndim < 1
        or expert.shape != student.shape
        or expert.dtype != student.dtype
        or expert.device != student.device
    ):
        raise ValueError(
            "Expert and student proposals must have identical batched action layouts"
        )
    for mask in (takeover, expert_available):
        if (
            mask.shape != student.shape[:1]
            or mask.dtype != torch.bool
            or mask.device != student.device
        ):
            raise ValueError("Expected one Boolean flag per lane")
    if torch.any(takeover & ~expert_available):
        raise ValueError("Takeover requires an expert action")
    expand = (-1,) + (1,) * (student.ndim - 1)
    valid = expert_available if relabel_all else takeover
    return DaggerActions(
        torch.where(takeover.reshape(expand), expert, student),
        torch.where(valid.reshape(expand), expert, 0),
        takeover.clone(),
        valid.clone(),
    )


def expert_window_mask(
    label_valid: torch.Tensor, segment: torch.Tensor
) -> torch.Tensor:
    """Keep the contiguous expert-labelled prefix of each candidate window.

    Segment identity must change at an episode boundary or a change of controller.
    Padding enters with label_valid=False.
    """
    if (
        label_valid.ndim != 2
        or label_valid.dtype != torch.bool
        or segment.shape != label_valid.shape
    ):
        raise ValueError(
            "Expected matching [batch, horizon] validity and segment tensors"
        )
    return (label_valid & (segment == segment[:, :1])).cumprod(1).bool()
