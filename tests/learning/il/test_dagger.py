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
