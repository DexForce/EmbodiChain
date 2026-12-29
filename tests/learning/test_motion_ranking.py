# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Pair world-model screening with training-library physical observations."""

from __future__ import annotations

from copy import deepcopy

import pytest

from embodichain.extensions.tasks.locomotion.tracking.evaluation.ranking import (
    compare_screen,
)


def _reports():
    names = ["run", "mirror", "kick", "jump", "sit"]
    screen = dict(
        checkpoint_sha256="abc",
        actor_source="ema",
        motion_digest="train",
        corpus_digest="bank",
        start_gap=0.01,
        clearance=dict(
            left_leg=[["hip", "knee", 0.05]], right_leg=[["hip_r", "knee_r", 0.05]]
        ),
        full_horizon=True,
        seconds=1.0,
        clips=[
            dict(
                clip=k,
                group="run" if k == "mirror" else k,
                reference_steps=9,
                risk=risk,
                body_error_m=body,
                peak_frame=4,
                practice_frame=3 if risk > 1 else 4,
            )
            for k, risk, body in zip(
                names, [2.0, 1.0, 0.1, 2.0, 0.2], [0.3, 0.2, 0.1, 0.1, 0.4], strict=True
            )
        ],
    )
    physics = dict(
        checkpoint_sha256="abc",
        actor_source="ema",
        training_motion_digest="train",
        corpus_digest="bank",
        full_horizon=True,
        seconds=10.0,
        iteration=20,
        training=dict(run_id="pilot"),
        protocol=dict(
            start_gap=0.01,
            contact_proxies=dict(clearance=deepcopy(screen["clearance"])),
        ),
        identity=dict(motion="train"),
        evaluation_dataset=dict(clips=names, frames=[10] * len(names)),
        reset=dict(assigned_start_frames=list(range(0, 50, 10)), start_gap=0.01),
        clips=[
            dict(
                clip=k,
                reference_steps=9,
                measured_steps=6 if k in ("run", "mirror", "kick") else 9,
                failed=k in ("run", "mirror", "kick"),
                complete=k not in ("run", "mirror", "kick"),
                end_reasons=(
                    ["height"] if k in ("run", "mirror", "kick") else ["reference_end"]
                ),
            )
            for k in names
        ],
    )
    return screen, physics


def test_screen_uses_one_budget_and_matches_peaks_within_the_same_clip():
    screen, physics = _reports()
    old = deepcopy(physics)
    old.update(iteration=10, checkpoint_sha256="previous")
    result = compare_screen(screen, physics, fraction=0.4, historical=old)
    assert result["time_ratio"] == 0.1
    clips, groups = result["clips"], result["groups"]
    assert clips["budget"] == 2 and clips["failures"] == 3
    assert clips["recall_ceiling"] == pytest.approx(2 / 3)
    assert clips["screen"]["recall"] == pytest.approx(1 / 3)
    assert clips["screen"]["false_alarms"] == 1
    assert clips["screen"]["localization_mae_frames"] == 3
    assert clips["screen"]["peak_mae_frames"] == 2
    assert clips["historical"]["hits"] == 2
    assert clips["uniform"]["hits"] + clips["uniform"]["false_alarms"] == 2
    assert groups["count"] == 4 and groups["failures"] == 2
    assert groups["budget"] == 1 and groups["screen"]["recall"] == 0.5
    assert groups["screen"]["false_alarms"] == 0


def test_screen_does_not_treat_corrupt_physics_as_a_fall_or_a_clean_clip():
    screen, physics = _reports()
    for row in physics["clips"][:3]:
        row["end_reasons"] = ["invalid_transition"]
    summary = compare_screen(screen, physics, fraction=1)["clips"]
    assert summary["failures"] == 0 and summary["invalid"] == 3
    assert summary["recall_ceiling"] is None
    assert summary["screen"]["recall"] is None
    assert summary["screen"]["false_alarms"] == 2
    assert summary["screen"]["localization_mae_frames"] is None


def test_projected_screen_rejects_changed_leg_geometry():
    screen, physics = _reports()
    physics["protocol"]["contact_proxies"]["clearance"]["left_leg"][0][-1] += 0.02
    with pytest.raises(ValueError, match="clearance geometry"):
        compare_screen(screen, physics)
    screen["start_gap"] = physics["protocol"]["start_gap"] = physics["reset"][
        "start_gap"
    ] = 0.0
    assert compare_screen(screen, physics)["clips"]["failures"] == 3


def test_screen_rejects_mismatched_physics_and_future_history():
    screen, physics = _reports()
    for override in (
        dict(checkpoint_sha256="different"),
        dict(actor_source="live"),
        dict(motion_digest="heldout"),
        dict(start_gap=0.0),
        dict(corpus_digest="different"),
        dict(full_horizon=False),
        dict(evaluation_role="generalization"),
        dict(generalization={}),
        dict(clips=screen["clips"][:-1]),
        dict(clips=[dict(screen["clips"][0], practice_frame=5), *screen["clips"][1:]]),
    ):
        with pytest.raises(ValueError):
            compare_screen({**screen, **override}, physics)
    for held_out in (dict(generalization={}), dict(evaluation_role="generalization")):
        with pytest.raises(ValueError, match="training-split"):
            compare_screen(screen, {**physics, **held_out})
        previous = dict(physics, iteration=10, checkpoint_sha256="old", **held_out)
        with pytest.raises(ValueError, match="training-split"):
            compare_screen(screen, physics, historical=previous)
    with pytest.raises(ValueError, match="earlier"):
        compare_screen(screen, physics, historical=physics)
    physics["reset"]["assigned_start_frames"][-1] += 1
    with pytest.raises(ValueError, match="first frame"):
        compare_screen(screen, physics)
