# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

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
    learner = TrackingMethod(
        dict(
            wm_batch=64,
            wm_horizon=2,
            execution=dict(replay_cuda_graph=False),
            method=dict(
                sampling={},
                augmentation=dict(mirror_fraction=1.0),
                archive=dict(share=0.5, capacity=12),
            ),
        )
    )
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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_archive_preserves_shuffled_priority_quota(device):
    replay = TransitionReplay(
        4,
        1,
        1,
        1,
        device=device,
        extra_fields={"frame": (None, torch.long), "usable": (None, torch.bool)},
    )
    flow = dict(
        wm_batch=8,
        wm_horizon=1,
        execution=dict(replay_cuda_graph=True),
        method=dict(
            sampling=dict(priority_fraction=1.0, lookahead=0, tilt_threshold=0.3),
            augmentation=dict(mirror_fraction=0.0),
            archive=dict(share=0.5, capacity=192),
        ),
    )
    with pytest.raises(ValueError, match="Priority and archive"):
        TrackingMethod(flow)
    flow["method"]["sampling"]["priority_fraction"] = 0.5
    learner = TrackingMethod(flow)
    # Only frame one has a tilted reference.
    rotations = torch.eye(3, device=device).repeat(2, 1, 1)
    rotations[1, 1, 1] = rotations[1, 2, 2] = -1
    motion = SimpleNamespace(
        num_frames=2,
        device=device,
        frame=lambda f: {"rot": rotations[f]},
        ends=torch.tensor([2], device=device),
        clip_ids=torch.zeros_like,
    )
    learner._bind_sampling(SimpleNamespace(device=replay.device, motion=motion), replay)

    def fill(values):
        for value in values:
            state = torch.tensor([[float(value)]], device=device)
            frame = torch.tensor([int(value == 1)], device=device)
            replay.append(
                state,
                state,
                state,
                extras={
                    "frame": frame,
                    "usable": torch.ones_like(frame, dtype=torch.bool),
                },
            )

    fill([0] * 4)
    learner.windows()
    old = learner.archive.state_dict()
    fill([1, 2, 1, 2])
    for _ in range(5):
        learner.archive.load_state_dict(old)
        windows = learner.windows()
        # The archive owns four slots, leaving four preferred starts and
        # no unreserved slots for the non-tilted, current value two.
        assert windows["state"].flatten().sort().values.tolist() == [0] * 4 + [1] * 4
    assert learner.replay_status == ("cuda_graph" if device == "cuda" else "eager")
