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

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

import torch

__all__ = [
    "DaggerActions",
    "DaggerRound",
    "advance_round",
    "dagger_actions",
    "expert_window_mask",
    "mixed_rollout_step",
]

Snapshot = TypeVar("Snapshot")
Dataset = TypeVar("Dataset")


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


@dataclass(frozen=True)
class DaggerRound(Generic[Snapshot, Dataset]):
    """Frozen policy and immutable per-round dataset handles."""

    policy: Snapshot
    datasets: tuple[Dataset, ...] = ()


def advance_round(
    previous: DaggerRound[Snapshot, Dataset],
    collect: Callable[[Snapshot], Dataset],
    fit: Callable[[Snapshot, tuple[Dataset, ...]], Snapshot],
) -> DaggerRound[Snapshot, Dataset]:
    """Collect from the published policy, aggregate, then publish the fitted policy.

    Callbacks return independently owned dataset and policy snapshots. A failed
    fit cannot publish a partial round through this function.
    """
    datasets = (*previous.datasets, collect(previous.policy))
    return DaggerRound(fit(previous.policy, datasets), datasets)


def mixed_rollout_step(
    student: torch.Tensor,
    query: Callable[[torch.Tensor], torch.Tensor],
    *,
    beta: float,
    generator: torch.Generator,
    relabel_all: bool = True,
    evaluation: bool = False,
) -> DaggerActions:
    """Apply RLinf-style beta mixing at batched prediction boundaries.

    The expert callback receives the selected lane indices and must use the
    same pre-step observation as the student. A single draw selects the acting
    policy for the batch. Evaluation bypasses both that draw and the expert.
    Task-driven per-lane interventions can call dagger_actions directly.
    """
    if not 0 <= beta <= 1:
        raise ValueError("beta must lie in [0, 1]")
    use_expert = (
        not evaluation
        and torch.rand((), generator=generator, device=generator.device).item() < beta
    )
    label = not evaluation and (use_expert or relabel_all)
    lanes = torch.arange(len(student), device=student.device)
    expert = query(lanes) if label else torch.zeros_like(student)
    return dagger_actions(
        student,
        expert,
        takeover=torch.full_like(lanes, use_expert, dtype=torch.bool),
        expert_available=torch.full_like(lanes, label, dtype=torch.bool),
        relabel_all=relabel_all,
    )
