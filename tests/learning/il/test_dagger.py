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

from __future__ import annotations

import pytest
import torch

from embodichain.learning.il import (
    DaggerRound,
    advance_round,
    dagger_actions,
    expert_window_mask,
)


@pytest.mark.parametrize("relabel", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
def test_student_execution_and_expert_label_are_independent(relabel, scalar):
    student = torch.tensor([[1.0], [2.0], [3.0]])
    if scalar:
        student = student[:, 0]
    result = dagger_actions(
        student,
        -student,
        takeover=torch.tensor([False, True, False]),
        expert_available=torch.tensor([True, True, False]),
        relabel_all=relabel,
    )
    assert result.executed.flatten().tolist() == [1, -2, 3]
    assert result.target.flatten().tolist() == [-1 if relabel else 0, -2, 0]
    assert result.label_valid.tolist() == [relabel, True, False]


def test_window_does_not_resume_across_gap_or_reset():
    mask = torch.tensor([[True, False, True], [True, True, True]])
    assert expert_window_mask(mask, torch.tensor([[0, 0, 0], [1, 2, 2]])).tolist() == [
        [True, False, False],
        [True, False, False],
    ]


def test_next_round_collects_with_fitted_student_and_keeps_old_labels():
    first = advance_round(
        DaggerRound(0), lambda policy: policy, lambda _, data: len(data)
    )
    second = advance_round(first, lambda policy: policy, lambda _, data: len(data))
    assert second == DaggerRound(2, (0, 1))
    assert first == DaggerRound(1, (0,))


@pytest.mark.parametrize(
    "beta,relabel,evaluation,acted,labelled",
    [
        (0, True, False, False, True),
        (1, False, False, True, True),
        (0, False, False, False, False),
        (1, True, True, False, False),
    ],
)
def test_mixed_rollout_queries_only_for_training_labels(
    beta, relabel, evaluation, acted, labelled
):
    from embodichain.learning.il import mixed_rollout_step

    observed = []

    def expert(lanes):
        observed.extend(lanes.tolist())
        return torch.zeros(2, 3, 1)

    result = mixed_rollout_step(
        torch.ones(2, 3, 1),
        expert,
        beta=beta,
        generator=torch.Generator().manual_seed(12),
        relabel_all=relabel,
        evaluation=evaluation,
    )
    assert observed == ([0, 1] if labelled else [])
    assert result.executed.eq(0 if acted else 1).all()
    assert result.label_valid.tolist() == [labelled] * 2
