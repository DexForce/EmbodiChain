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

"""The world model sees intact windows even after FIFO history expires."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from embodichain.extensions.models.dynamics.rwm import TransitionReplay
from embodichain.extensions.tasks.locomotion.tracking._training.learning.archive import (
    WindowArchive,
)
from embodichain.extensions.tasks.locomotion.tracking._training.learning.method import (
    TrackingMethod,
)


def test_method_archives_real_windows_before_augmentation_and_survives_fifo_wrap():
    replay = TransitionReplay(
        4, 1, 1, 1, context_dim=1, extra_fields={"usable": (None, torch.bool)}
    )
    learner = object.__new__(TrackingMethod)
    learner.cfg = {"archive": dict(share=0.5, capacity=12), "sampling": {}}
    learner.batch, learner.horizon = 64, 2
    learner.hard, learner.flip = 0, 64
    learner._bind_sampling(SimpleNamespace(device=replay.device), replay)

    def augment(windows, count):
        windows["action"][:count].neg_()

    learner.mirror = SimpleNamespace(augment=augment)
    old = False
    for episode in range(160):
        for step in range(4):
            state = torch.tensor([[float(100 * (episode + 1) + step)]])
            replay.append(
                state,
                state + 5,
                state + 1,
                context=state + 10,
                terminated=torch.tensor([step == 3]),
                extras={"usable": torch.tensor([step != 0])},
            )
        windows = learner.windows()
        x = windows["state"]
        assert windows["valid"].all()
        assert (x[:, 0] % 100 >= 1).all() and (x.diff(dim=1) == 1).all()
        assert torch.equal(windows["next_state"], x + 1)
        assert torch.equal(windows["action"], -(x + 5))
        assert torch.equal(windows["context"], x + 10)
        old |= bool((x < 100 * (episode + 1 - 12)).any())
    assert old and learner.archive.size == 12
    snap = learner.archive.state_dict()
    restored = WindowArchive(replay, 64, 2, capacity=12, share=0.5)
    restored.load_state_dict(snap)
    for _ in range(8):
        a = replay.sample_complete_windows(64, 2)
        b = {k: v.clone() for k, v in a.items()}
        learner.archive.mix(a)
        restored.mix(b)
        for name in a:
            assert torch.equal(a[name], b[name])
    assert torch.equal(
        learner.archive.state_dict()["data"], restored.state_dict()["data"]
    )
    snap["data"][0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="historical replay data"):
        restored.validate_state_dict(snap)
