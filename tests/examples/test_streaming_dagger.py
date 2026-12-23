# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""The Panda feedback expert must correct student errors on the visited state."""

from __future__ import annotations

import pytest
import torch

from examples.learning.dagger.streaming._reach import Servo

pytestmark = pytest.mark.no_sim


def test_feedback_is_a_bounded_absolute_target_on_each_lane() -> None:
    home = torch.tensor([0.0, -0.5, 0.0, -2.8, 0.0, 3.0, 0.7]).repeat(2, 1)
    current = torch.tensor([[0.1, -0.4, 0.0], [-0.1, -0.6, 0.0]])
    goal = torch.tensor([[0.05, -0.25, 0.0], [0.05, -0.25, 0.0]])
    obs = torch.cat((goal - current, current, home), dim=1)
    labels = Servo().label(obs, torch.arange(2))
    assert labels.valid.all()
    torch.testing.assert_close(
        labels.actions[:, :3], torch.tensor([[0.0675, -0.32, 0.0], [-0.02, -0.52, 0.0]])
    )
    torch.testing.assert_close(labels.actions[:, 3:], home[:, 3:])


def test_repeated_draws_count_once_but_other_episodes_still_count() -> None:
    from embodichain.learning.sl import SupervisedBatch
    from examples.learning.dagger.streaming.__main__ import ObservedLearner
    from examples.learning.dagger.streaming._reach import Student

    observed = []
    learner = ObservedLearner(
        Student(), lambda step, loss, used: observed.append((step, used))
    )
    batch = SupervisedBatch(
        torch.zeros(3, 13),
        torch.zeros(3, 7),
        metadata={
            "episode_id": torch.tensor([3, 3, 4]),
            "frame_index": torch.tensor([0, 0, 0]),
        },
    )
    learner.update(batch)
    learner.update(batch)
    assert observed == [(1, 2), (2, 2)]
