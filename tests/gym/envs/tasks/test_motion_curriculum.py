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


def _course(n: int, **options) -> MotionCurriculum:
    qpos = torch.zeros(31, 8)
    qpos[:, 6] = 1
    motion = MotionLibrary(
        qpos, torch.zeros(31, 7), [13, 13, 5], ["a", "mirror", "short"], ["joint"], 2
    )
    sampler = MotionStartSampler(motion, MotionStartSamplerCfg(bin_seconds=1))
    return MotionCurriculum(
        sampler,
        CurriculumCfg(**options),
        n,
        torch.Generator().manual_seed(97),
        profile="arm",
        history_shape=(2, 3),
    )


def _step(
    c: MotionCurriculum, frame: torch.Tensor, *, fall=None, valid=None, timeout=None
):
    n = len(frame)
    zero = torch.zeros(n, dtype=torch.bool)
    state = c.motion.frame(frame)
    action = torch.arange(n, dtype=torch.float32)[:, None]
    state["pos"][:, 0] = action[:, 0] + 1
    state["q"][:, 0] = action[:, 0] + 2
    c.observe(
        frame,
        zero if fall is None else fall,
        zero if timeout is None else timeout,
        ~zero if valid is None else valid,
        torch.zeros(n),
        state=state,
        action=action,
        context=action.expand(n, 5) + 3,
        history=action[:, None].expand(n, 2, 3) + 4,
    )
    action.fill_(-999)
    state["pos"].zero_()


def test_exam_roles_change_only_on_reset_and_track_actual_outcomes():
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
    c.set_progress(2)
    assert not c.exam_mask.any()
    assert c.timeout(frames + 1, torch.ones_like(ids)).all()
    frames = c.sample(ids)
    assert torch.equal(c.exam_mask, ids < 3)
    clips = c.motion.clip_ids(frames)
    assert torch.equal(frames[:3], c.motion.starts[clips[:3]])
    assert torch.equal(c.timeout(frames + 1, torch.ones_like(ids)), ids >= 3)
    # Fall, simulator-invalid and completed full run; exclude an explicit reset.
    c.exclude(ids[-1:])
    after = frames + 1
    after[2] = c.motion.ends[clips[2]] - 1
    _step(
        c,
        after,
        fall=(ids == 0) | (ids == 1) | (ids == 5),
        valid=(ids != 1),
        timeout=(ids >= 2),
    )
    stats = c.statistics()
    assert stats["exam_failure"] == stats["invalid"] == stats["exam_success"] == 1
    assert stats["falls"] == 1 and stats["timeouts"] == 2
    assert c.passes.sum() == 1 and c.falls.sum() == 1
    repeats = c.sample(ids[3:])
    assert ((repeats >= frames[0]) & (repeats < c.motion.ends[clips[0]] - 1)).all()
    c.set_progress(4)
    c.sample(ids[:2])
    assert torch.equal(c.exam_mask, ids < 3)
    c.sample(ids[3:])
    assert c.exam_mask.all()


def test_reverse_bisection_and_screen_cannot_invent_physical_counts():
    c = _course(
        1,
        kind="review",
        review_share=0,
        reverse_share=1,
        carry_slots=0,
        refresh_steps=1,
        recent_screens=1,
    )
    ids = torch.tensor([0])
    peaks = torch.tensor([9, 13, 26])
    risk = torch.tensor([0.95, 0.0, 0.0])
    c.observe_screen(risk, peaks)
    assert c.active_clips() == 0
    assert c.sample(ids).item() == 4
    _step(c, torch.tensor([10]))
    assert c.passes.sum() == 0 and c.statistics()["local_pass"] == 1
    assert c.sample(ids).item() == 2
    _step(c, torch.tensor([9]), fall=torch.tensor([True]))
    assert c.active_clips() == 1 and c.falls[4] == 1
    c.observe_screen(torch.zeros(3), peaks)
    assert c.sample(ids).item() == 2
    assert c.statistics()["reverse"] == 3
    # Repassing a previously failed boundary reopens the longer run-up.
    _step(c, torch.tensor([10]))
    assert c.sample(ids).item() == 0
    with pytest.raises(ValueError, match="global practice frame"):
        c.observe_screen(risk, torch.tensor([9, 12, 26]))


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


def test_screened_mirrors_need_disjoint_time_aligned_clips():
    c = _course(
        32,
        kind="review",
        review_share=1,
        reverse_share=0,
        carry_slots=0,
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
    assert c.active_clips() == 0
    c.observe_screen(torch.zeros(3), peaks)
    c.sample(ids)
    assert c.statistics()["review"] == 24 * len(ids)


def test_carry_keeps_one_consistent_real_state_and_resumes_deterministically():
    opts = dict(
        kind="review",
        review_share=1,
        reverse_share=0,
        carry_slots=1,
        carry_max_age=1,
        recent_screens=1,
    )
    c = _course(64, **opts)
    ids = torch.arange(64)
    risk = torch.tensor([0.8, 0.0, 0.0])
    c.observe_screen(risk, c.motion.starts)
    assert torch.equal(c.sample(ids), torch.zeros_like(ids))
    _step(c, torch.full_like(ids, 2), valid=ids < 63)
    assert c.passes[0] == 63
    c.observe_screen(risk, torch.tensor([3, 13, 26]))
    snap = c.state_dict()
    twin = _course(64, **opts)
    twin.load_state_dict(snap)
    frames = c.sample(ids)
    assert torch.equal(twin.sample(ids), frames)
    selected, state, action, context, history = twin.restore_rows(ids)
    assert len(selected) and torch.equal(selected, (frames == 2).nonzero().flatten())
    assert (
        (action == 62).all()
        and (state["pos"][:, 0] == 63).all()
        and (state["q"] == 64).all()
    )
    assert (context == 65).all() and (history == 66).all()
    c.exclude(ids)
    frozen = c.state_dict()
    _step(c, frames + 1, fall=ids >= 0)
    after = c.state_dict()
    assert after["steps"] == frozen["steps"]
    assert torch.equal(after["rng"], frozen["rng"])
    for name, tensor in frozen["buffers"].items():
        assert torch.equal(after["buffers"][name], tensor)
    for _ in range(2):
        _step(twin, frames + 1)
    twin.sample(ids)
    assert twin.restore_rows(ids) is None
    snap["carry"]["rows"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="start cache rows"):
        twin.load_state_dict(snap)


def test_practice_bank_sees_clean_history_but_only_exam_policy_is_noise_free():
    from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
        MotionTrackingEnv,
    )

    c = _course(4, kind="exam", exam_share=0.5, exam_share_max=0.5)
    ids = torch.arange(4)
    c.sample(ids)
    gen = torch.Generator().manual_seed(479)
    env = SimpleNamespace(
        curriculum=c,
        motion_cfg=SimpleNamespace(observation_noise=True),
        task=SimpleNamespace(noise_scale=torch.ones(3)),
        _history=torch.zeros(4, 2, 3),
        clean_history=torch.zeros(4, 2, 3),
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
    assert torch.equal(
        env.clean_history[:, :, 0],
        torch.tensor([[1.0, 2.0], [3.0, 3.0], [3.0, 3.0], [1.0, 2.0]]),
    )
    assert torch.equal(env._history[:2], env.clean_history[:2])
    assert (env._history[2:] != env.clean_history[2:]).all()


def test_review_retires_only_after_a_clean_head_crossing_and_reopens_on_failure():
    c = _course(
        16,
        kind="review",
        review_share=1.0,
        reverse_share=0.0,
        carry_slots=0,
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
