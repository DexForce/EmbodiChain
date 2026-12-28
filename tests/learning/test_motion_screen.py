# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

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


@pytest.mark.parametrize(
    "batch,segment,pre_roll", [(2, 0, 0), (2, 2, 1), (8, 2, 0), (4, 1, 0)]
)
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


def test_screen_bounds_initial_pose_and_history_but_keeps_raw_targets(env):
    # Two one-step windows start outside opposite joint limits.
    pos = np.zeros((3, 8), np.float32)
    pos[:, 6] = 1
    pos[:, 7] = [20.5, -21, 2]
    env.motion = MotionLibrary(
        pos, np.zeros((3, 7), np.float32), [3], ["outside"], ["j"], 50
    )

    def actor(obs):
        torch.testing.assert_close(obs[:, 0], torch.tensor([20.0, -20.0]))
        return torch.zeros_like(obs[:, :1])

    def model(state, control, context):
        torch.testing.assert_close(state[:, 18], torch.tensor([20.0, -20.0]))
        torch.testing.assert_close(control[:, 0], torch.tensor([-21.0, 2.0]))
        return state

    starts = []
    MotionScreen(env, model, actor, ScreenCfg(segment=1, pre_roll=0)).run(starts.append)
    assert starts[0].frame[starts[0].valid].tolist() == [1]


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


def test_training_screen_matches_diagnostics_and_preserves_setpoint_history(
    env, monkeypatch
):
    """Skip unused FK without dropping failed windows, valid starts or action history."""
    cfg = ScreenCfg(batch=3, segment=2, pre_roll=1)
    actor = torch.nn.Linear(
        env.task.observation_dim * 2 + env.task.goal_dim, 1, bias=False
    )
    actor.weight.detach().zero_()
    env.task.cfg.setpoint_history = True
    env.task.velocity_lead = torch.ones(1)
    model = _LevelRobot(corrupt_frame=1)
    diagnostics = MotionScreen(env, model, actor, cfg).run()
    monkeypatch.setattr(
        env.task, "tracking_errors", lambda *_: pytest.fail("Unexpected FK")
    )
    starts = []
    result = MotionScreen(env, model, actor, cfg, measure_body=False).run(starts.append)
    assert result.body_error is None
    torch.testing.assert_close(result.risk, diagnostics.risk, rtol=0, atol=0)
    assert torch.equal(result.peak_frame, diagnostics.peak_frame)
    assert torch.equal(result.practice_frame, diagnostics.practice_frame)
    assert result.risk[0].item() == 2
    assert any(s.valid.any() for s in starts)
    for s in starts:
        expected = s.frame[s.valid].float()
        torch.testing.assert_close(s.previous_action[s.valid, 0], expected)
        torch.testing.assert_close(s.history[s.valid, -1, -1], expected)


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


def test_directional_starts_keep_measured_rows_and_respect_clip_ends(env):
    # One backward window and one sideways one. Row 6 must never look
    # into the following clip, even if that would create an ideal window.
    pos = np.zeros((14, 8), np.float32)
    pos[:, 6] = 1
    pos[2, 0] = -1
    pos[9, 1] = 1
    pos[6, 0] = 2
    env.motion = MotionLibrary(
        pos, np.zeros((14, 7), np.float32), [7, 5, 2], ["a", "b", "c"], ["j"], 50
    )
    cfg = StartCfg(backward_share=0.25, lateral_share=0.25).to_dict()
    starts = ActorStarts(env, cfg, seed=12, horizon=2)
    original = [0, 7, 6, 6, 6, 6, 6, 6]
    draw = starts.mix(_starts(env, original), 0)
    assert draw.frame.tolist() == [0, 7, 6, 6, 0, 0, 7, 7]
    for field in ("history", "previous_action", "state", "context"):
        value = getattr(draw, field).flatten(1)
        torch.testing.assert_close(value, draw.frame[:, None].float().expand_as(value))
    sample = _starts(env, original)
    sample.valid[0] = False
    assert starts.mix(sample, 0).frame.tolist() == [0, 7, 6, 6, 6, 6, 7, 7]
    with pytest.raises(ValueError, match="start shares"):
        StartCfg(memory_share=0.8, backward_share=0.15, lateral_share=0.1)


def test_paired_direction_draws_preserve_other_sources_and_resume(env):
    from embodichain.extensions.tasks.locomotion.tracking._components import MethodCfg
    from embodichain.extensions.tasks.locomotion.tracking._training.practice import (
        Practice,
    )

    pos = np.zeros((14, 8), np.float32)
    pos[:, 6] = 1
    pos[2:4, 0], pos[9:11, 1] = -1, 1
    env.motion = MotionLibrary(
        pos, np.zeros((14, 7), np.float32), [7, 5, 2], ["a", "b", "c"], ["j"], 50
    )
    env.curriculum = None

    def sampler(backward, *, lateral=0.125, seed=12):
        cfg = StartCfg(
            memory_share=0.125,
            priority_share=0.125,
            exam_share=0.125,
            exam_start=0,
            backward_share=backward,
            lateral_share=lateral,
        )
        workflow = dict(
            method=MethodCfg(starts=cfg).to_dict(),
            paired_ablation=True,
            seed=seed,
            horizon=2,
            collections=100,
            updates_per_collect=1,
        )
        starts = Practice(SimpleNamespace(env=env, workflow=workflow)).starts
        for pool in ("exam", "practice"):
            starts.banks[pool].insert(_starts(env, [0, 7]))
        return starts

    plain, baseline, mixed = sampler(0.0, lateral=0), sampler(0.0), sampler(0.25)
    for frames in ([4, 10, 12, 7], [0, 1, 7, 8]):
        # First batch has no backward window. Either way, only its reserved
        # slots can differ; practice and lateral draws must stay paired.
        original, a, b = [
            s.mix(_starts(env, frames * 8), 0).frame for s in (plain, baseline, mixed)
        ]
        assert torch.equal(original[:28], a[:28])
        assert torch.equal(a[:20], b[:20]) and torch.equal(a[28:], b[28:])
        assert torch.equal(plain.rng.get_state(), mixed.rng.get_state())
    assert set(b[20:28].tolist()) <= {0, 1}
    saved = mixed.state_dict()
    restored = sampler(0.25, seed=99)
    with pytest.raises(ValueError, match="directional sampling stream"):
        restored.load_state_dict(plain.state_dict())
    restored.load_state_dict(saved)
    for step in range(1, 4):
        a, b = [
            s.mix(_starts(env, [0, 1, 7, 8] * 8), step).frame for s in (mixed, restored)
        ]
        assert torch.equal(a, b)


def test_start_sources_are_disjoint_and_never_reinsert_imagined_rows(env):
    cfg = StartCfg(
        memory_share=0.25,
        priority_share=0.25,
        exam_share=0.25,
        exam_start=2,
        deployment_share=0.2,
        deployment_start=3,
    ).to_dict()
    starts = ActorStarts(env, cfg, seed=3, horizon=4)

    # Empty banks leave the original measured replay draw intact.
    def draw(step):
        return starts.mix(_starts(env, [0] * 10), updates=step)

    assert draw(3).frame.tolist() == [0] * 10
    for name, frame in (("exam", 1), ("practice", 2), ("deployment", 3)):
        sample = _starts(env, [frame, 6, -1, 14, 5, 4])
        sample.history[-2, 0, 0] = torch.nan
        sample.valid[-1] = False
        starts.banks[name].insert(sample)
        sample.frame.zero_()
        sample.state.zero_()
    assert draw(1).frame.tolist() == [0] * 10
    half = draw(2).frame.tolist()
    assert half[:5] == [0] * 5 and half.count(1) in (2, 3) and set(half[5:]) == {1, 2}
    mixed = draw(3)
    assert mixed.frame.tolist() == [0] * 4 + [1] * 2 + [2] * 2 + [3] * 2
    for field in ("state", "context", "previous_action", "history"):
        values = getattr(mixed, field).flatten(1)
        torch.testing.assert_close(
            values, mixed.frame[:, None].float().expand_as(values)
        )
    assert starts.state_dict()["banks"]["memory"]["frames"].tolist() == [0]


def test_actor_start_resume_restores_draws_and_rejects_wrong_frame_ownership(env):
    cfg = StartCfg(memory_share=0.5, priority_share=0.5).to_dict()
    starts = ActorStarts(env, cfg, seed=8, horizon=4)
    starts.risk[1] = 100
    starts.mix(_starts(env, [1, 7, 12]), updates=0)
    saved = deepcopy(starts.state_dict())
    restored = ActorStarts(env, cfg, seed=42, horizon=4)
    restored.load_state_dict(saved)
    for _ in range(3):
        actual = restored.mix(_starts(env, [0] * 16), updates=1)
        expected = starts.mix(_starts(env, [0] * 16), updates=1)
        assert actual.frame.tolist() == expected.frame.tolist()
        assert actual.frame[8:].tolist() == [7] * 8
    for frame in (6, 7):
        saved["banks"]["memory"]["frames"][0] = frame
        with pytest.raises(ValueError, match="ownership"):
            restored.load_state_dict(saved)
    saved["risk"][0] = torch.nan
    with pytest.raises(ValueError, match="risk"):
        restored.load_state_dict(saved)


def test_prediction_memory_samples_the_whole_clip_and_keeps_short_clips(env):
    cfg = StartCfg(deployment_share=0.25).to_dict()
    starts = ActorStarts(env, cfg, seed=123, horizon=4)
    choices = set()
    for _ in range(24):
        store = starts.begin_screen()
        store(_starts(env, [1, 12]))
        store(_starts(env, [2]))
        store(_starts(env, [4, 5]))
        pool = starts.banks["deployment"]
        choices.add(int(pool.frame[0]))
        assert pool.frame[2] == 12
    assert choices == {1, 2}


def test_real_starts_prefer_full_rollouts_and_save_only_populated_slots(env):
    cfg = StartCfg(exam_share=0.75, exam_start=2, deployment_share=0.25).to_dict()
    starts = ActorStarts(env, cfg, seed=8, horizon=4)
    exam = torch.tensor([True, False])
    starts.record(_starts(env, [0, 7]), exam, updates=1)
    assert all(
        bank["rows"].numel() == 0 for bank in starts.state_dict()["banks"].values()
    )
    for step in range(6):
        starts.record(_starts(env, [step, min(7 + step, 10)]), exam, updates=2)
    saved = starts.state_dict()
    assert {k: len(v["rows"]) for k, v in saved["banks"].items()} == {
        "exam": 1,
        "practice": 1,
        "deployment": 0,
    }
    restored = ActorStarts(env, cfg, seed=42, horizon=4)
    restored.load_state_dict(saved)
    frames = restored.mix(_starts(env, [12] * 16), updates=2).frame
    assert (env.motion.remaining(frames) >= 4).all()
    assert frames[12:].tolist() == [7] * 4


def test_singleton_rounding_keeps_all_active_sources_and_resumes_exactly(env):
    cfg = StartCfg(
        exam_share=0.5, exam_start=0, deployment_share=0.25, deployment_start=0
    ).to_dict()
    starts = ActorStarts(env, cfg, seed=3, horizon=2)
    starts.record(_starts(env, [1, 7]), torch.tensor([True, False]), updates=0)
    starts.begin_screen()(_starts(env, [12]))
    restored = ActorStarts(env, cfg, seed=9, horizon=2)
    restored.load_state_dict(starts.state_dict())

    def draw(source):
        return [source.mix(_starts(env, [0]), step).frame.item() for step in range(64)]

    values = draw(starts)
    assert set(values) == {1, 7, 12}
    assert draw(restored) == values


def test_memory_balances_populated_sources_instead_of_clip_counts(env):
    cfg = StartCfg(memory_share=1, balance_sources=True).to_dict()
    starts = ActorStarts(
        env, cfg, seed=3, horizon=2, source_ids=torch.tensor([0, 0, 1])
    )
    frames = starts.mix(_starts(env, [0, 7, 12] * 2048), updates=1).frame
    assert (frames == 12).float().mean().item() == pytest.approx(0.5, abs=0.03)
