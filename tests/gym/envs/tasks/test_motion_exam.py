# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Training-only first-frame exam priority, frontier practice and role changes."""

from __future__ import annotations

import torch

from embodichain.data_pipeline.datasets.motion import MotionLibrary, MotionStartSampler
from embodichain.extensions.tasks.locomotion.tracking._curriculum import CurriculumCfg
from embodichain.extensions.tasks.locomotion.tracking._curriculum.exam import (
    ExamSampler,
)


def _exam(count, length, rows, *, seed=421, **settings):
    positions = torch.zeros(count * length, 8)
    positions[:, 6] = 1
    motions = MotionLibrary(
        positions,
        torch.zeros(count * length, 7),
        [length] * count,
        [str(i) for i in range(count)],
        ["joint"],
        50,
    )
    sampler = MotionStartSampler(motions)
    exam = ExamSampler(
        motions,
        motions.clip_ids(sampler.lower),
        torch.arange(rows),
        CurriculumCfg(kind="exam", **settings),
        torch.Generator().manual_seed(seed),
    )
    return exam, torch.zeros_like(sampler.scores)


def test_rotation_uses_first_reset_seed_and_survives_restore():
    first, second, restored = (_exam(128, 2, 8, seed=i)[0] for i in range(3))
    # The environment creates the named generator before reset(seed=...).
    for exam in (first, second):
        exam.generator.manual_seed(93)
        exam.screen(torch.zeros(128), exam.motion.starts, 0)
    expected = first.selection(1, 1, 0.3, 8)
    assert expected.sum() == 16
    assert torch.equal(second.selection(1, 1, 0.3, 8), expected)
    for name, target in restored.buffers().items():
        target.copy_(first.buffers()[name])
    assert torch.equal(restored.selection(1, 1, 0.3, 8), expected)


def test_exam_share_uses_failure_grid_and_resumes_with_the_same_draws():
    settings = dict(exam_start=2000, exam_risk_ramp=True)
    exam, zeros = _exam(60, 3, 10, **settings)
    rows = torch.arange(10)
    base = torch.ones_like(rows)
    for failures, expected in ((60, 5), (37, 6), (25, 7), (10, 8), (0, 9)):
        risk = (torch.arange(60) < failures).float() * 1.1
        exam.screen(risk, exam.motion.starts + 1, 2000)
        exam.refresh()
        _, mask, _ = exam.sample(rows, base, 2000, zeros)
        assert torch.equal(mask, rows >= len(rows) - expected)
    restored, _ = _exam(60, 3, 10, **settings)
    for key, target in restored.buffers().items():
        target.copy_(exam.buffers()[key])
    restored.generator.set_state(exam.generator.get_state())
    torch.testing.assert_close(
        restored.sample(rows, base, 2001, zeros), exam.sample(rows, base, 2001, zeros)
    )


def test_frontier_prefers_real_exam_and_samples_to_last_departing_frame():
    exam, zeros = _exam(
        3, 121, 2048, exam_share=0, exam_share_max=0, exam_repeat_share=1
    )
    rows = torch.arange(2048)
    starts = exam.motion.starts
    # Forecast failures in all three clips. Actual exams failed late in
    # clip zero, passed clip one and never finished clip two.
    exam.screen(torch.full((3,), 1.2), starts + torch.tensor([5, 5, 80]), 5)
    clip = rows.clamp_max(2)
    exam.observe(
        clip,
        rows < 2,
        torch.ones_like(rows).float(),
        rows == 0,
        rows == 1,
        starts[clip] + torch.where(rows == 1, 120, 105),
        6,
    )
    exam.refresh()
    frames, mask, review = exam.sample(rows, torch.ones_like(rows), 6, zeros)
    assert not mask.any() and review.all()
    actual = exam.motion.clip_ids(frames)
    assert set(actual.tolist()) == {0, 2}
    assert 0.45 < (actual == 0).float().mean() < 0.55
    for i, lower in ((0, 55), (2, 30)):
        offsets = frames[actual == i] - starts[i]
        assert offsets.min() == lower and offsets.max() == 119


def test_exam_mixture_reserves_prior_and_uniform_coverage():
    # Disjoint thirds get all margin mass, all training failures, and neither.
    exam, falls = _exam(12000, 2, 3000, exam_share=1, exam_share_max=1)
    rows = torch.arange(3000)
    margin = (torch.arange(12000) < 4000).float() * 0.99
    exam.screen(margin, exam.motion.starts + 1, 0)
    falls[4000:8000] = 1
    frames, mask, _ = exam.sample(rows, torch.ones_like(rows), 0, falls)
    assert mask.all()
    clips = exam.motion.clip_ids(frames)
    assert torch.equal(frames, exam.motion.starts[clips])
    proportions = torch.bincount(clips // 4000) / len(rows)
    expected = torch.tensor([0.6, 0.2, 0.0]) + 0.2 / 3
    torch.testing.assert_close(proportions, expected, atol=0.03, rtol=0)


def test_boundary_sampling_prefers_fresher_evidence_over_stale_contradictions():
    # Physical exams place the first half at the boundary. Predictions
    # disagree. Swapping the ages should swap which group gets priority.
    rows = torch.arange(2048)
    first = rows < 1024
    for physical_at, prediction_at in ((5000, 0), (0, 5000)):
        exam, zeros = _exam(2048, 2, 2048, exam_share=1, exam_share_max=1)
        frame = exam.motion.starts + 1
        exam.observe(rows, rows >= 0, first.float(), first, ~first, frame, physical_at)
        exam.screen((~first).float() * 0.99, frame, prediction_at)
        draws = rows[:256]
        selected, _, _ = exam.sample(draws, draws, 5000, zeros)
        physical_share = first[exam.motion.clip_ids(selected)].float().mean()
        assert physical_share > 0.65 if physical_at else physical_share < 0.35
