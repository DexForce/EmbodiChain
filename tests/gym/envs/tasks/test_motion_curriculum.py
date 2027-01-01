# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Real traversal, prediction and measured-state contracts for motion curricula."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from embodichain.data_pipeline.datasets.motion import (
    MotionLibrary,
    MotionStartSampler,
    MotionStartSamplerCfg,
)
from embodichain.extensions.tasks.locomotion.tracking._curriculum import (
    CurriculumCfg,
    MotionCurriculum,
)


def _course(
    n: int, *, failure_fraction: float = 0, adaptive_sampling: bool = False, **options
) -> MotionCurriculum:
    qpos = torch.zeros(31, 8)
    qpos[:, 6] = 1
    motion = MotionLibrary(
        qpos, torch.zeros(31, 7), [13, 13, 5], ["a", "mirror", "short"], ["joint"], 2
    )
    sampler = MotionStartSampler(
        motion, MotionStartSamplerCfg(bin_seconds=1, failure_fraction=failure_fraction)
    )
    return MotionCurriculum(
        sampler,
        CurriculumCfg(**options),
        n,
        torch.Generator().manual_seed(97),
        profile="arm",
        adaptive_sampling=adaptive_sampling,
    )


def _step(
    c: MotionCurriculum, frame: torch.Tensor, *, fall=None, valid=None, timeout=None
):
    n = len(frame)
    zero = torch.zeros(n, dtype=torch.bool)
    return c.observe(
        frame,
        zero if fall is None else fall,
        zero if timeout is None else timeout,
        ~zero if valid is None else valid,
        torch.zeros(n),
    )


def test_exam_roles_reset_only_live_changed_rows_and_track_actual_outcomes():
    from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
        MotionTrackingEnv,
    )

    c = _course(
        6,
        kind="exam",
        train_steps=1,
        exam_start=2,
        exam_share=0.5,
        exam_share_max=1,
        exam_ramp=2,
        refresh_steps=1,
        exam_repeat_share=1,
    )
    ids = torch.arange(6)
    frames = c.sample(ids)
    practice = frames[:3].clone()

    def reset(*, options):
        changed = options["reset_ids"]
        assert len(changed)
        frames[changed] = c.sample(changed)

    env = SimpleNamespace(curriculum=c, reset=reset)
    assert not c.exam_mask.any()
    assert c.timeout(torch.ones_like(ids)).all()
    assert torch.equal(MotionTrackingEnv.reset_exam_roles(env, 2), ids[3:])
    assert not len(MotionTrackingEnv.reset_exam_roles(env, 2))
    assert torch.equal(frames[:3], practice)
    assert torch.equal(c.exam_mask, ids >= 3)
    clips = c.motion.clip_ids(frames)
    assert torch.equal(frames[3:], c.motion.starts[clips[3:]])
    assert torch.equal(c.timeout(torch.ones_like(ids)), ids < 3)
    # Fall, simulator-invalid and completed exam. Explicit starts stay out.
    c.exclude(ids[2:3])
    after = frames + 1
    after[5] = c.motion.ends[clips[5]] - 1
    _step(
        c,
        after,
        fall=(ids == 3) | (ids == 4) | (ids == 2),
        valid=(ids != 4),
        timeout=(ids < 3) | (ids == 5),
    )
    stats = c.statistics()
    assert stats["exam_failure"] == stats["invalid"] == stats["exam_success"] == 1
    assert stats["falls"] == 1 and stats["timeouts"] == 2
    assert not c.passes.any() and not c.falls.any()
    repeats = c.sample(ids[:2])
    assert ((repeats >= frames[3]) & (repeats < c.motion.ends[clips[3]] - 1)).all()
    assert torch.equal(MotionTrackingEnv.reset_exam_roles(env, 4), ids[:2])
    assert torch.equal(c.exam_mask, ids != 2)
    c.sample(ids[2:3])
    assert c.exam_mask.all()


def test_exam_course_initializes_only_mid_clip_history_from_reset_joints():
    from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
        MotionTrackingEnv,
    )

    c = _course(3, kind="exam", exam_start=2, reset_previous_setpoint=True)
    ids = torch.tensor([2, 0])
    frames = torch.tensor([13, 15])
    previous = torch.tensor([[0.0], [8.0], [0.0]])
    generator = torch.Generator().manual_seed(26)
    env = SimpleNamespace(
        motion=c.motion,
        motion_cfg=SimpleNamespace(reset_noise=True),
        task=SimpleNamespace(dof=1),
        kin=SimpleNamespace(position_limits=torch.tensor([[-0.01, 0.01]])),
        rest=torch.tensor([0.2]),
        scale=torch.tensor([0.5]),
        position_action=SimpleNamespace(history_actions=previous),
        get_generator=lambda _: generator,
        device=ids.device,
        _separator=None,
        _pose_noise=torch.ones(6),
        _velocity_noise=torch.ones(6),
    )
    MotionTrackingEnv._reset_state(env, ids, frames, c)
    assert previous[:, 0].tolist() == [0.0, 8.0, 0.0]
    c.set_progress(2)
    c.sample(ids)
    state = MotionTrackingEnv._reset_state(env, ids, frames, c)
    assert state["pos"].any(dim=1).all() and state["v"].any(dim=1).all()
    assert (state["q"].abs() <= 0.01).all()
    assert previous[2] == 0 and previous[1] == 8
    torch.testing.assert_close(previous[0], (state["q"][1] - env.rest) / env.scale)


def test_reset_options_preserve_inactive_checkpoint_settings_only():
    from embodichain.extensions.tasks.locomotion.tracking._storage.identity import (
        fixed_identity,
        resume_identity,
    )

    legacy = {"task": {"curriculum": {"kind": "none"}}}
    settings = dict(
        randomize_friction_once=False,
        curriculum=dict(
            kind="none",
            reset_previous_setpoint=False,
            refill_on_exam=False,
            physical_setpoint_clip=0.0,
        ),
    )
    current = {"task": settings}
    assert resume_identity(current) == legacy
    assert fixed_identity(current) == fixed_identity(legacy)
    settings["randomize_friction_once"] = True
    assert resume_identity(current) != legacy and fixed_identity(current) is None
    settings["randomize_friction_once"] = False
    settings["curriculum"]["physical_setpoint_clip"] = 20.0
    assert resume_identity(current) != legacy


def test_pre_exam_keeps_unselected_evidence_and_rotates_after_resume():
    c = _course(4, kind="exam")
    starts = c.motion.starts
    assert c.screen_selection(2000, 0.3, 2) is None
    c.set_progress(2000)
    risk = torch.tensor([0.1, 0.2, 1.0])
    c.observe_screen(risk, starts + 1)
    selected = c.screen_selection(2500, 0.3, 2)
    assert selected[2] and not selected[:2].all()
    c.set_progress(2500)
    merged = c.observe_screen(risk[selected] * 0.5, starts[selected] + 2, selected)
    torch.testing.assert_close(merged, torch.where(selected, risk * 0.5, risk))
    saved = c.state_dict()
    assert torch.equal(
        saved["buffers"]["exam_predicted_at"], torch.where(selected, 2500, 2000)
    )
    restored = _course(4, kind="exam")
    restored.load_state_dict(saved)
    next_mask = restored.screen_selection(3000, 0.3, 2)
    assert torch.equal(next_mask, c.screen_selection(3000, 0.3, 2))
    assert next_mask[2] and torch.equal(next_mask[:2], ~selected[:2])


def test_practice_failure_resets_exclude_invalid_and_exam_episodes():
    c = _course(
        8,
        kind="exam",
        exam_share=0.5,
        exam_share_max=0.5,
        exam_repeat_share=0,
        failure_fraction=1,
        refresh_steps=1,
    )
    rows = torch.arange(8)
    c.sample(rows)
    c.exclude(rows[3:4])
    # One practice fall and one timeout share a bin. An invalid row, an
    # explicitly requested start and all four exam episodes must not count.
    frames = torch.tensor([4, 4, 8, 8, 15, 15, 15, 15])
    fall = rows != 1
    eligible = _step(c, frames, fall=fall, timeout=~fall, valid=rows != 2)
    assert torch.equal(eligible, rows < 2)
    c.sampler.record_ends(frames[eligible] - 1, fall[eligible])
    assert c.sampler.failures.sum().item() == pytest.approx(0.05)
    assert c.falls.sum() == 1 and c.statistics()["exam_failure"] == 4
    # A fall on the departure from frame 3 biases the preceding [0, 2) bin.
    frames = c.sample(rows)
    assert (frames[:4] < 2).all()


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("failure_fraction", [0.0, 0.3])
def test_practice_returns_and_failure_locations_bias_distinct_bins(
    monkeypatch, adaptive, failure_fraction
):
    from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
        EmbodiedEnv,
        MotionTrackingEnv,
    )

    rows = torch.arange(2048)
    c = _course(
        len(rows),
        kind="exam",
        exam_start=100,
        train_steps=4,
        refresh_steps=1,
        adaptive_sampling=adaptive,
        failure_fraction=failure_fraction,
    )
    starts = c.sample(rows)
    # Fail after one step from bin [4, 6). Other rows receive full credit
    # for four planned steps, or for the shorter remaining clip suffix.
    fall = c.sampler.bins(starts) == 2
    duration = torch.where(fall, 1, c.motion.remaining(starts).clamp_max(4))
    gamma = 0.99
    rewards = torch.tensor([sum(gamma**t for t in range(n)) for n in range(5)])
    env = object.__new__(MotionTrackingEnv)
    env.motion_cfg = SimpleNamespace(
        adaptive_sampling=adaptive,
        gamma=gamma,
        sampler=c.sampler.cfg,
    )
    env.curriculum, env.start_sampler, env.motion = c, c.sampler, c.motion
    env.max_episode_steps = 2**31 - 1
    env.task = SimpleNamespace(max_step_reward=1.0)
    env._episode_start, env.motion_frame = starts, starts + duration
    env._episode_discounted_return = rewards[duration]
    env._transition_valid = torch.ones_like(fall)
    env._transition_state = {}
    env._margin = fall.float()
    env.position_action = SimpleNamespace(raw_actions=rows, setpoint_actions=rows)
    env._replay_only = lambda: True
    monkeypatch.setattr(EmbodiedEnv, "_hook_after_sim_step", lambda *a, **kw: None)
    info = {}
    env._hook_after_sim_step(
        None,
        None,
        None,
        env._transition_valid,
        info,
        terminateds=fall,
        truncateds=~fall,
    )
    if adaptive:
        expected = torch.where(fall, 1 / rewards[4], 1.0)
        torch.testing.assert_close(info["completed_normalized_return"], expected)
    else:
        assert not c.sampler.visits.any()
    # Each bin has 1/14 of the initial mass. Failure evidence targets the
    # previous bin, while low return targets the actual start bin.
    bins = c.sampler.bins(c.sample(rows))
    assert bool((bins == 1).float().mean() > 0.2) == bool(failure_fraction)
    assert bool((bins == 2).float().mean() > 0.2) == adaptive


def test_screen_and_physics_assign_boundary_failure_to_same_origin():
    c = _course(1, kind="review")
    c.observe_screen(torch.tensor([1.0, 0.0, 0.0]), torch.tensor([2, 13, 26]))
    c.sample(torch.tensor([0]))
    _step(c, torch.tensor([2]), fall=torch.tensor([True]))
    assert (
        c.falls.nonzero().flatten().tolist()
        == c.state_dict()["buffers"]["risk"].nonzero().flatten().tolist()
        == [0]
    )


def test_exam_legacy_practice_distribution_is_rebuilt_from_enabled_evidence():
    rows = torch.arange(1024)
    for failure_fraction in (0.0, 0.3):
        settings = dict(
            kind="exam",
            exam_start=10,
            adaptive_sampling=not failure_fraction,
            failure_fraction=failure_fraction,
        )
        c = _course(len(rows), **settings)
        # All but the first bin have high returns. Older writers applied
        # them with a failure quota, and omitted the table without a quota.
        c.sampler.update(c.sampler.lower, (c.sampler.lower != 0).float())
        c.sample(rows)
        saved = c.state_dict()
        if failure_fraction:
            saved["buffers"]["practice_cdf"].fill_(1)
        else:
            del saved["buffers"]["practice_cdf"]
        restored = _course(len(rows), **settings)
        restored.sampler.load_state_dict(c.sampler.state_dict())
        restored.load_state_dict(saved)
        share = (restored.sample(rows) < 2).float().mean()
        assert share < 0.15 if failure_fraction else share > 0.4


def test_screened_mirrors_need_disjoint_time_aligned_clips():
    c = _course(
        32,
        kind="review",
        review_share=1,
        recent_screens=1,
    )
    for pairs in ([[0, 2]], [[0, 1], [1, 0]], [[0, 3]]):
        with pytest.raises(ValueError, match="disjoint"):
            c.set_mirror_pairs(torch.tensor(pairs))
    c.set_mirror_pairs(torch.tensor([[0, 1]]))
    ids = torch.arange(32)
    peaks = c.motion.starts.clone()
    seen = set()
    for _ in range(24):
        c.observe_screen(torch.tensor([0.9, 0.0, 0.0]), peaks)
        seen.update(c.sample(ids).tolist())
    assert seen == {0, 13}
    assert c.falls.sum() == 0 and c.passes.sum() == 0
    c.observe_screen(torch.zeros(3), peaks)
    c.sample(ids)
    assert c.statistics()["review"] == 24 * len(ids)


def test_practice_and_exam_policies_both_explore_noisy_observations(monkeypatch):
    from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
        MotionTrackingEnv,
    )

    from embodichain.extensions.tasks.locomotion.tracking import _world
    from embodichain.extensions.tasks.locomotion.tracking._training.collector import (
        role_actions,
    )

    c = _course(4, kind="exam", actor="ema", exam_share=0.5, exam_share_max=0.5)
    ids = torch.arange(4)
    c.sample(ids)
    gen = torch.Generator().manual_seed(479)
    env = SimpleNamespace(
        curriculum=c,
        num_envs=len(ids),
        motion_cfg=SimpleNamespace(observation_noise=True),
        task=SimpleNamespace(noise_scale=torch.ones(3)),
        _history=torch.zeros(4, 2, 3),
        _goal=torch.zeros(4, 3),
        _critic_goal=torch.zeros(4, 3),
        _features=torch.zeros(4, 3),
        get_generator=lambda _: gen,
        device=ids.device,
    )
    for step, rows in enumerate((ids, None, ids[1:3]), 1):
        analytics = {
            k: torch.full((4, 3), float(step))
            for k in ("observation", "goal", "critic_goal", "features")
        }
        MotionTrackingEnv._refresh(
            env, rows, reset_history=rows is not None, analytics=analytics
        )
    clean = torch.tensor([[1.0, 2.0], [3.0, 3.0], [3.0, 3.0], [1.0, 2.0]])
    noise = (env._history - clean[:, :, None]).abs()
    assert (noise > 0).all() and (noise <= 1).all()
    action = role_actions(
        c,
        env._history,
        torch.zeros(4, 1),
        1,
        lambda _: lambda obs: torch.ones(len(obs), 1),
    )
    assert torch.equal(action[:, 0], (ids >= 2).float())
    monkeypatch.setattr(_world, "measure_step", lambda env, before, noisy: noisy)
    flow = {"action_noise": 0.1, "deterministic_fraction": 0.0}
    actual = _world.sample_transition(env, {}, action, flow, gen.manual_seed(7))
    expected = action + 0.1 * torch.randn(4, 1, generator=gen.manual_seed(7))
    torch.testing.assert_close(actual, expected)


def test_immediate_review_keeps_paired_draws_when_its_share_is_zero():
    """The short LAFAN1 schedule shares the reset RNG with review sampling."""
    ids = torch.arange(32)
    off, on = (_course(len(ids), kind="review", review_share=p) for p in (0.0, 1.0))
    for course in (off, on):
        course.observe_screen(torch.ones(3), course.motion.starts)
        course.sample(ids)
    assert off.statistics()["review"] == 0 and on.statistics()["review"] == len(ids)
    assert torch.equal(off.generator.get_state(), on.generator.get_state())

    saved = off.state_dict()
    # Earlier schema 9 writers also recorded a second, unused pool.
    saved["pools"] += (torch.tensor([0, 1, 2]),)
    resumed = _course(len(ids), kind="review", review_share=0.0)
    resumed.load_state_dict(saved)
    assert torch.equal(off.sample(ids), resumed.sample(ids))


def test_review_retires_only_after_a_clean_head_crossing_and_reopens_on_failure():
    c = _course(
        16,
        kind="review",
        review_share=1.0,
        refresh_steps=1,
    )
    ids = torch.arange(16)
    c.observe_screen(torch.tensor([0.8, 0.0, 0.0]), c.motion.starts)
    assert (c.sample(ids) == 0).all()
    _step(c, torch.full_like(ids, 2))
    c.sample(ids)
    assert c.statistics()["review"] == 16
    # Reopen the bin on a fresh screen. A simultaneous fall outranks a pass.
    c.observe_screen(torch.tensor([0.8, 0.0, 0.0]), c.motion.starts)
    assert (c.sample(ids) == 0).all()
    _step(c, torch.full_like(ids, 2), fall=ids == 0)
    assert (c.sample(ids) == 0).all()
    assert c.statistics()["review"] == 48
