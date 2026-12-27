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

"""Training-library screening and actor-only starts, independent of physics replay."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodichain.compute.kinematics import TreeKinematics
from embodichain.data_pipeline.datasets.motion import MotionLibrary
from embodichain.extensions.tasks.locomotion.tracking._components import (
    ScreenCfg,
    StartCfg,
)
from embodichain.extensions.tasks.locomotion.tracking._screen import MotionScreen
from embodichain.extensions.tasks.locomotion.tracking._task import (
    MotionTrackingCfg,
    MotionTrackingTask,
)
from embodichain.extensions.tasks.locomotion.tracking._training.learning.starts import (
    ActorStarts,
)
from embodichain.extensions.tasks.locomotion.tracking.motion_model import (
    MotionModelStart,
)


@pytest.fixture
def env():
    # A zero-height prediction gives three exact ties on the first clip.
    pos = np.zeros((14, 8), np.float32)
    pos[:, 6] = 1
    pos[:, 7] = np.arange(14)
    pos[[1, 3, 5, 8, 9, 13], 2] = [0.1875, 0.1875, 0.1875, 0.25, 0.375, 0.0625]
    motion = MotionLibrary(
        pos,
        np.zeros((14, 7), np.float32),
        [7, 5, 2],
        ["tie", "fall", "short"],
        ["j"],
        50,
    )
    kin = TreeKinematics(
        """<robot name="test"><link name="root"/><link name="tip"/>
        <joint name="j" type="revolute"><parent link="root"/><child link="tip"/>
        <axis xyz="0 0 1"/><limit lower="-20" upper="20"/></joint></robot>""",
        ["j"],
    )
    task = MotionTrackingTask(
        kin,
        torch.zeros(1),
        torch.ones(1),
        kin.position_limits,
        torch.ones(1),
        ["root", "tip"],
        MotionTrackingCfg(history_steps=2, future_offsets=(1, 3)),
    )
    return SimpleNamespace(
        device=motion.device,
        motion=motion,
        task=task,
        context_dim=5,
        motion_cfg=SimpleNamespace(start_gap=0.0),
    )


class _LevelRobot(torch.nn.Module):
    """Track each setpoint exactly except for a fixed root height."""

    def __init__(self, corrupt_frame=None):
        super().__init__()
        self.height = torch.nn.Parameter(torch.zeros(()))
        self.corrupt_frame = corrupt_frame

    def forward(self, state, control, context):
        assert not torch.is_grad_enabled()
        # The setpoint encodes the successor. Padded rows must hold at the endpoint.
        step = control[:, 0] - state[:, 18]
        assert ((step == 1) | (step == 0)).all()
        result = state.clone()
        result[:, 2] = self.height
        result[:, 18] = control[:, 0]
        if self.corrupt_frame is not None:
            result[control[:, 0] == self.corrupt_frame, 2] = torch.nan
        return result


@pytest.mark.parametrize("batch,segment,pre_roll", [(2, 0, 0), (2, 2, 1), (8, 2, 0)])
def test_screen_preserves_first_peak_and_clip_boundaries(env, batch, segment, pre_roll):
    model = _LevelRobot()
    actor = torch.nn.Linear(
        env.task.observation_dim * 2 + env.task.goal_dim, 1, bias=False
    )
    actor.weight.detach().zero_()
    screen = MotionScreen(
        env, model, actor, ScreenCfg(batch=batch, segment=segment, pre_roll=pre_roll)
    )
    starts = []
    result = screen.run(starts.append)
    assert result.risk.tolist() == [0.75, 1.5, 0.25]
    assert result.peak_frame.tolist() == [1, 9, 13]
    assert result.practice_frame.tolist() == [1, 9, 13]
    assert result.body_error.tolist() == [0.1875, 0.375, 0.0625]
    assert not result.risk.requires_grad and not actor.weight.count_nonzero()
    assert actor.training and model.training and model.height.item() == 0
    assert any(sample.valid.any() for sample in starts)
    for sample in starts:
        frames = sample.frame[sample.valid]
        assert (env.motion.remaining(frames) > 0).all()
        torch.testing.assert_close(sample.state[sample.valid, 18], frames.float())


@pytest.mark.parametrize("transient, peak", [(0.21875, 1), (0.375, 4)])
def test_pre_roll_ignores_ordinary_error_but_retains_a_failure(env, transient, peak):
    # Frame four is scored after a predicted frame three. In the next window
    # frame four is run-up from a fresh reference pose with a different height.
    class RunUp(_LevelRobot):
        def forward(self, state, control, context):
            result = super().forward(state, control, context)
            result[(control[:, 0] == 4) & (state[:, 2] > 0), 2] = transient
            return result

    screen = MotionScreen(
        env,
        RunUp(),
        lambda x: torch.zeros_like(x[:, :1]),
        ScreenCfg(segment=2, pre_roll=1),
    )
    assert screen.run().peak_frame[0].item() == peak


@pytest.mark.parametrize("batch", [1, 8])
def test_practice_targets_first_crossing_even_if_a_later_window_is_worse(env, batch):
    class TwoFalls(_LevelRobot):
        def forward(self, state, control, context):
            result = super().forward(state, control, context)
            result[control[:, 0] == 2, 2] = 0.375
            result[control[:, 0] == 6, 2] = 0.5
            return result

    screen = MotionScreen(
        env,
        TwoFalls(),
        lambda x: torch.zeros_like(x[:, :1]),
        ScreenCfg(batch=batch, segment=2, pre_roll=0),
    )
    result = screen.run()
    assert result.risk[0] == 2
    assert result.peak_frame[0] == 6
    assert result.practice_frame[0] == 2


def test_nonfinite_prediction_is_local_failure_never_an_actor_start(env):
    screen = MotionScreen(
        env, _LevelRobot(1), lambda x: torch.zeros_like(x[:, :1]), ScreenCfg(segment=0)
    )
    starts = []
    result = screen.run(starts.append)
    assert result.risk.tolist() == [2.0, 1.5, 0.25]
    assert result.peak_frame.tolist() == [1, 9, 13]
    assert torch.isfinite(result.body_error).all()
    assert starts[0].frame[starts[0].valid].tolist() == [8]


def _starts(env, frames):
    frame = torch.tensor(frames)

    def pack(*dims):
        return frame.float().view(-1, *([1] * len(dims))).expand(-1, *dims).clone()

    return MotionModelStart(
        pack(20),
        pack(env.context_dim),
        frame,
        pack(2, env.task.observation_dim),
        pack(1),
        torch.ones(len(frames), dtype=torch.bool),
    )


def test_start_sources_are_disjoint_and_never_reinsert_imagined_rows(env):
    cfg = StartCfg(
        memory_share=0.25,
        priority_share=0.25,
        exam_share=0.25,
        exam_start=2,
        deployment_share=0.2,
        deployment_start=3,
    ).to_dict()
    starts = ActorStarts(env, cfg, seed=3)

    # Empty banks leave the original measured replay draw intact.
    def draw(step):
        return starts.mix(_starts(env, [0] * 10), updates=step)

    assert draw(3).frame.tolist() == [0] * 10
    for name, frame in (("exam", 1), ("practice", 2), ("deployment", 3)):
        sample = _starts(env, [0, frame, 6, -1, 14, 5, 4])
        sample.history[-2, 0, 0] = torch.nan
        sample.valid[-1] = False
        starts.banks[name].insert(sample)
        sample.frame.zero_()
        sample.state.zero_()
    assert draw(1).frame.tolist() == [0] * 10
    assert draw(2).frame.tolist() == [0] * 4 + [1] * 2 + [2] * 4
    mixed = draw(3)
    assert mixed.frame.tolist() == [0] * 4 + [1] * 2 + [2] * 2 + [3] * 2
    for field in ("state", "context", "previous_action", "history"):
        values = getattr(mixed, field).flatten(1)
        torch.testing.assert_close(
            values, mixed.frame[:, None].float().expand_as(values)
        )
    assert starts.banks["memory"].frames.tolist() == [0, -1, -1]


def test_actor_start_resume_restores_draws_and_rejects_wrong_frame_ownership(env):
    cfg = StartCfg(memory_share=0.5, priority_share=0.5).to_dict()
    starts = ActorStarts(env, cfg, seed=8)
    starts.risk[1] = 100
    starts.mix(_starts(env, [1, 7, 12]), updates=0)
    saved = deepcopy(starts.state_dict())
    restored = ActorStarts(env, cfg, seed=42)
    restored.load_state_dict(saved)
    for _ in range(3):
        actual = restored.mix(_starts(env, [0] * 16), updates=1)
        expected = starts.mix(_starts(env, [0] * 16), updates=1)
        assert actual.frame.tolist() == expected.frame.tolist()
        assert actual.frame[8:].tolist() == [7] * 8
    for frame in (6, 7):
        saved["banks"]["memory"][0][0] = frame
        with pytest.raises(ValueError, match="ownership"):
            restored.load_state_dict(saved)
    saved["risk"][0] = torch.nan
    with pytest.raises(ValueError, match="risk"):
        restored.load_state_dict(saved)


def test_prediction_memory_samples_the_whole_clip_and_keeps_short_clips(env):
    cfg = StartCfg(deployment_share=0.25).to_dict()
    starts = ActorStarts(env, cfg, seed=123)
    choices = set()
    for _ in range(24):
        store = starts.begin_screen(4)
        store(_starts(env, [1, 12]))
        store(_starts(env, [2]))
        store(_starts(env, [4, 5]))
        pool = starts.banks["deployment"]
        choices.add(int(pool.frames[0]))
        assert pool.frames[2] == 12
    assert choices == {1, 2}
