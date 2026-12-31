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
    result = screen.run()
    assert result.risk.tolist() == [0.75, 1.5, 0.25]
    assert result.peak_frame.tolist() == [1, 9, 13]
    assert result.practice_frame.tolist() == [1, 9, 13]
    assert result.body_error.tolist() == [0.1875, 0.375, 0.0625]
    assert not result.risk.requires_grad and not actor.weight.count_nonzero()
    assert actor.training and model.training and model.height.item() == 0


def test_pre_exam_limits_successors_and_stops_at_the_boundary(env):
    # The corrupt third successor falls outside the prefix. The second clip
    # reaches exactly 1 at frame 8, before the worse prediction at frame 9.
    screen = MotionScreen(
        env,
        _LevelRobot(corrupt_frame=3),
        lambda x: torch.zeros_like(x[:, :1]),
        ScreenCfg(batch=2, segment=0, prefix_steps=2, near_threshold=0.3),
    )
    result = screen.run()
    assert result.risk.tolist() == [0.75, 1.0, 0.25]
    assert result.practice_frame.tolist() == [1, 8, 13]
    selected = torch.tensor([False, True, False])
    torch.testing.assert_close(
        screen.run(selected), tuple(field[selected] for field in result)
    )
    assert screen.run(torch.zeros_like(selected)).risk.numel() == 0
    with pytest.raises(ValueError, match="screening schedule"):
        ScreenCfg(segment=100, prefix_steps=300)


def test_pre_exam_runs_only_at_publication_and_reports_full_table(env):
    from embodichain.data_pipeline.datasets.motion import MotionStartSampler
    from embodichain.extensions.tasks.locomotion.tracking._components import MethodCfg
    from embodichain.extensions.tasks.locomotion.tracking._curriculum import (
        CurriculumCfg,
        MotionCurriculum,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training.practice import (
        Practice,
    )

    env.curriculum = MotionCurriculum(
        MotionStartSampler(env.motion),
        CurriculumCfg(kind="exam", exam_start=2000),
        4,
        torch.Generator().manual_seed(97),
        profile="test",
        history_shape=(2, env.task.observation_dim),
    )
    method = MethodCfg(
        screen=ScreenCfg(
            actor="ema",
            first=2000,
            every=500,
            segment=0,
            prefix_steps=300,
            near_threshold=0.3,
            rotation=8,
        ),
        starts=StartCfg(exam_share=0.9),
    )
    practice = Practice(
        dict(
            method=method.to_dict(),
            collections=6000,
            updates_per_collect=1,
            seed=0,
            horizon=2,
            paired_ablation=False,
        ),
        env,
    )
    model = _LevelRobot()

    def after(step, pending=0):
        return practice.after(
            step,
            skipped=False,
            pending=pending,
            select=lambda source: {"ema": lambda x: torch.zeros_like(x[:, :1])}[source],
            model=model,
        )

    assert after(1999) is None and after(2000, pending=1) is None
    full = after(2000)
    assert full["screened_clips"] == 3 and full["predicted_failures"] == 1
    assert after(2499) is None
    # Only the first two clips are near the boundary. At most one of the
    # following two rotations can include the remaining clip.
    counts = [after(step)["screened_clips"] for step in (2500, 3000)]
    assert min(counts) == 2
    assert practice.starts.risk.tolist() == [0.75, 1.0, 0.25]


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

    MotionScreen(env, model, actor, ScreenCfg(segment=1, pre_roll=0)).run()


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


def test_nonfinite_prediction_is_local_failure(env):
    screen = MotionScreen(
        env, _LevelRobot(1), lambda x: torch.zeros_like(x[:, :1]), ScreenCfg(segment=0)
    )
    result = screen.run()
    assert result.risk.tolist() == [2.0, 1.5, 0.25]
    assert result.peak_frame.tolist() == [1, 9, 13]
    assert torch.isfinite(result.body_error).all()


def test_training_screen_matches_diagnostics_and_preserves_setpoint_history(
    env, monkeypatch
):
    """Skip unused FK without dropping failed windows or action history."""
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
    history = []

    def training_actor(obs):
        width = env.task.observation_dim
        history.append(obs[:, width : 2 * width])
        return actor(obs)

    result = MotionScreen(env, model, training_actor, cfg, measure_body=False).run()
    assert result.body_error is None
    torch.testing.assert_close(result.risk, diagnostics.risk, rtol=0, atol=0)
    assert torch.equal(result.peak_frame, diagnostics.peak_frame)
    assert torch.equal(result.practice_frame, diagnostics.practice_frame)
    assert result.risk[0].item() == 2
    latest = torch.cat(history)
    assert latest[:, -1].any()
    # At initialization previous_action is zero. Every later prediction
    # follows the command exactly, so the stored action equals joint position.
    assert ((latest[:, -1] == 0) | (latest[:, -1] == latest[:, 0])).all()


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
        return Practice(workflow, env).starts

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


def test_exam_weights_track_active_worlds_without_caching_old_origins(env):
    env.curriculum = SimpleNamespace(exam_mask=torch.tensor([False, True, True]))
    starts = ActorStarts(
        env, StartCfg(exam_share=0.9, exam_start=2).to_dict(), seed=3, horizon=4
    )
    assert starts.replay_weights(1) is None
    torch.testing.assert_close(
        starts.replay_weights(2), torch.tensor([0.1, 0.45, 0.45])
    )
    env.curriculum.exam_mask[2] = False
    torch.testing.assert_close(
        starts.replay_weights(3), torch.tensor([0.05, 0.9, 0.05])
    )
    env.curriculum.exam_mask.fill_(True)
    assert torch.equal(starts.replay_weights(4), torch.ones(3))
    assert not starts.state_dict()["banks"]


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


def test_nominal_stream_burns_once_resets_and_resumes_without_polluting_memory(env):
    cfg = StartCfg(
        memory_share=0.25,
        deployment_share=0.25,
        deployment_start=3,
        deployment_worlds=64,
        deployment_burn=2,
        deployment_steps=1,
    ).to_dict()

    def build(seed):
        starts = ActorStarts(env, cfg, seed=seed, horizon=2)
        starts.deployment.bind(_LevelRobot(), lambda x: torch.zeros_like(x[:, :1]))
        return starts

    starts = build(3)
    starts.mix(_starts(env, [0] * 32), 2)
    assert starts.deployment.current is None
    first = starts.mix(_starts(env, [0] * 32), 3)
    row = starts.deployment.current
    # Only the first clip survives three steps. Others must have reset.
    assert 3 in row.frame and not (set(row.frame.tolist()) & {8, 9, 10, 11, 13})
    assert (first.frame[:24] == 0).all()
    assert (env.motion.remaining(first.frame[24:]) >= 2).all()
    assert starts.state_dict()["banks"]["memory"]["frames"].tolist() == [0]
    saved = starts.state_dict()
    restored = build(9)
    restored.load_state_dict(saved)
    for step in range(4, 9):
        a, b = [s.mix(_starts(env, [0] * 32), step) for s in (starts, restored)]
        for key, value in vars(a).items():
            torch.testing.assert_close(value, getattr(b, key), rtol=0, atol=0)
        if step == 4:
            assert (starts.deployment.current.frame[row.frame == 3] == 4).all()
    saved["deployment"]["rows"]["frame"][0] = -1
    with pytest.raises(ValueError, match="deployment stream frames"):
        restored.load_state_dict(saved)


def test_deployment_short_tails_and_nonfinite_steps_keep_measured_starts(env):
    cfg = StartCfg(
        deployment_share=1.0,
        deployment_start=0,
        deployment_worlds=16,
        deployment_burn=0,
        deployment_steps=1,
    ).to_dict()
    starts = ActorStarts(env, cfg, seed=9, horizon=7)
    starts.deployment.bind(
        _LevelRobot(corrupt_frame=1), lambda x: torch.zeros_like(x[:, :1])
    )
    sample = starts.mix(_starts(env, [2] * 8), 0)
    assert sample.frame.tolist() == [2] * 8
    assert torch.isfinite(starts.deployment.current.state).all()
    assert set(starts.deployment.current.frame.tolist()) <= {0, 7, 12}


def test_memory_balances_populated_sources_instead_of_clip_counts(env):
    cfg = StartCfg(memory_share=1, balance_sources=True).to_dict()
    starts = ActorStarts(
        env, cfg, seed=3, horizon=2, source_ids=torch.tensor([0, 0, 1])
    )
    frames = starts.mix(_starts(env, [0, 7, 12] * 2048), updates=1).frame
    assert (frames == 12).float().mean().item() == pytest.approx(0.5, abs=0.03)
