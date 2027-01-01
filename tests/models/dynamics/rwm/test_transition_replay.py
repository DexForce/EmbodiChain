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

"""Owned ring storage, episode boundaries and exact sampling recovery."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from embodichain.extensions.models.dynamics.rwm.replay import TransitionReplay


def _append(replay: TransitionReplay, step: int) -> None:
    replay.append(
        torch.full((2, 3), float(step)),
        torch.full((2, 1), float(step)),
        torch.full((2, 3), float(step + 1)),
        terminated=torch.tensor([step == 3, False]),
        truncated=torch.tensor([False, step == 4]),
    )


def test_wraparound_windows_never_expose_following_episodes():
    replay = TransitionReplay(4, 2, 3, 1, seed=7)
    for step in range(6):
        _append(replay, step)
    windows = replay.sample_windows(128, 3)
    valid = windows["valid"]
    assert windows["state"].min() >= 2 and windows["state"].max() <= 5
    assert valid[:, 0].all()
    assert (~valid).any()
    assert torch.equal(
        windows["episode_id"], windows["episode_id"][:, :1].expand_as(valid)
    )
    for batch in range(len(valid)):
        count = int(valid[batch].sum())
        assert valid[batch, :count].all() and not valid[batch, count:].any()
        torch.testing.assert_close(
            windows["state"][batch, count:],
            windows["state"][batch, count - 1].expand(3 - count, -1),
        )
        torch.testing.assert_close(
            windows["next_state"][batch, :count], windows["state"][batch, :count] + 1
        )


def test_append_and_samples_own_storage_without_graphs():
    replay = TransitionReplay(2, 1, 3, 1)
    state = torch.ones(1, 3, requires_grad=True)
    replay.append(state, torch.ones(1, 1), state * 2)
    sampled = replay.sample_windows(1, 1)
    assert (
        not sampled["state"].requires_grad and not sampled["next_state"].requires_grad
    )
    with torch.no_grad():
        state.fill_(50)
    replay.append(state, torch.zeros(1, 1), state)
    replay.append(state, torch.zeros(1, 1), state)
    torch.testing.assert_close(sampled["state"], torch.ones(1, 1, 3))


def test_history_padding_respects_episode_and_oldest_retained_boundary():
    replay = TransitionReplay(4, 2, 3, 1, seed=9)
    for step in range(6):
        _append(replay, step)
    rng_before = replay.generator.get_state()
    starts = replay.sample_starts(128, 5)
    rng_after = replay.generator.get_state()
    valid = starts["history_valid"]
    assert valid[:, -1].all()
    assert not (valid[:, :-1] & ~valid[:, 1:]).any()
    assert torch.equal(
        starts["history"]["episode_id"],
        starts["start"]["episode_id"][:, None].expand_as(valid),
    )
    assert starts["history"]["state"].min() >= 2
    torch.testing.assert_close(
        starts["history"]["state"][:, -1], starts["start"]["state"]
    )
    # Only episodes starting at step 4 (env 0) or step 5 (env 1) can supply
    # complete reset-padded histories; the previous episodes lost their starts.
    torch.testing.assert_close(
        starts["history_complete"], starts["start"]["episode_id"] == 1
    )

    for fields, expected_keys in (
        (("episode_id", "state", "state"), ["state", "episode_id"]),
        ((), []),
    ):
        replay.generator.set_state(rng_before)
        selected = replay.sample_starts(128, 5, fields=fields)
        assert torch.equal(replay.generator.get_state(), rng_after)
        for group in ("start", "history"):
            assert list(selected[group]) == expected_keys
            for name in expected_keys:
                torch.testing.assert_close(
                    selected[group][name], starts[group][name], rtol=0, atol=0
                )
            if expected_keys:
                selected[group]["state"].zero_()
                assert starts[group]["state"].min() >= 2
        for name in ("history_valid", "history_complete"):
            assert torch.equal(selected[name], starts[name])

    # Output mutation leaves Replay intact; an explicit RNG owns its own draws.
    replay.generator.set_state(rng_before)
    generator = torch.Generator()
    generator.set_state(rng_before)
    fresh = replay.sample_starts(128, 5, generator=generator, fields=("state",))
    assert torch.equal(generator.get_state(), rng_after)
    assert torch.equal(replay.generator.get_state(), rng_before)
    for group in ("start", "history"):
        torch.testing.assert_close(
            fresh[group]["state"], starts[group]["state"], rtol=0, atol=0
        )


def test_snapshot_restores_content_boundaries_and_rng_before_mutation():
    replay = TransitionReplay(4, 2, 3, 1, seed=10)
    for step in range(6):
        _append(replay, step)
    state = replay.state_dict()
    expected = replay.sample_windows(32, 3)
    restored = TransitionReplay(4, 2, 3, 1, seed=99)
    restored.load_state_dict(state)
    actual = restored.sample_windows(32, 3)
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
    invalid = deepcopy(state)
    invalid["data"]["action"] = torch.zeros(4, 2, 2)
    before = restored.state_dict()
    with pytest.raises(ValueError, match="layout"):
        restored.load_state_dict(invalid)
    # Before the first wrap, the next write must follow the populated prefix.
    with pytest.raises(ValueError, match="cursor"):
        restored.load_state_dict(dict(state, size=1, cursor=0))
    after = restored.state_dict()
    for key in before["data"]:
        torch.testing.assert_close(
            before["data"][key], after["data"][key], atol=0, rtol=0
        )
    assert (before["size"], before["cursor"]) == (after["size"], after["cursor"])
    assert torch.equal(before["rng"], after["rng"])


def test_memory_budget_and_invalid_sampling_fail_without_waits():
    replay = TransitionReplay(4, 2, 3, 1)
    with pytest.raises(ValueError, match="max_bytes"):
        TransitionReplay(4, 2, 3, 1, max_bytes=replay.allocated_bytes - 1)
    bounded = TransitionReplay(4, 2, 3, 1, max_bytes=replay.allocated_bytes)
    _append(bounded, 3)
    with pytest.raises(ValueError, match="max_bytes"):
        bounded.sample_stratified_starts(
            1, 1, label_field="truncated", positive_fraction=1, valid_field="terminated"
        )
    assert bounded.allocated_bytes == replay.allocated_bytes
    with pytest.raises(ValueError, match="retained"):
        replay.sample_windows(1, 1)
    with pytest.raises(ValueError, match="nonempty"):
        replay.sample_starts(1, 2)
    _append(replay, 0)
    rng_before = replay.generator.get_state()
    with pytest.raises(ValueError, match="Unknown replay sample fields"):
        replay.sample_starts(1, 2, fields=("missing",))
    assert torch.equal(replay.generator.get_state(), rng_before)


def test_auxiliary_fields_are_aligned_owned_budgeted_and_restorable():
    fields = {"frame": (None, torch.int64), "policy_action": (1, torch.float32)}
    replay = TransitionReplay(4, 1, 3, 1, extra_fields=fields)
    base = TransitionReplay(4, 1, 3, 1)
    assert replay.allocated_bytes - base.allocated_bytes == 4 * (8 + 4)
    for step in range(6):
        action = torch.tensor([[float(step)]], requires_grad=True)
        replay.append(
            torch.full((1, 3), float(step)),
            action + 100,
            torch.full((1, 3), float(step + 1)),
            extras={"frame": torch.tensor([step + 1000]), "policy_action": action},
        )
    before = replay.state_dict()
    with pytest.raises(ValueError, match="declared"):
        replay.append(torch.zeros(1, 3), torch.zeros(1, 1), torch.zeros(1, 3))
    assert replay.cursor == before["cursor"]
    restored = TransitionReplay(4, 1, 3, 1, extra_fields=fields)
    restored.load_state_dict(before)
    for replay in (replay, restored):
        sample = replay.sample_windows(16, 2)
        torch.testing.assert_close(
            sample["frame"].float(), sample["state"][..., 0] + 1000
        )
        torch.testing.assert_close(sample["policy_action"] + 100, sample["action"])
        assert not sample["policy_action"].requires_grad


def test_intact_gather_preserves_order_and_can_prioritize_retained_starts() -> None:
    replay = TransitionReplay(
        6,
        2,
        3,
        1,
        seed=93,
        extra_fields={"frame": (None, torch.long), "usable": (None, torch.bool)},
    )
    for i in range(8):
        x = torch.full((2, 3), float(i))
        replay.append(
            x,
            x[:, :1],
            x + 1,
            terminated=torch.tensor([i == 4, False]),
            extras={
                "frame": torch.full((2,), i),
                "usable": torch.tensor([i != 3, True]),
            },
        )
    before = replay.generator.get_state()
    old = replay.sample_windows(128, 2)
    selected = torch.where(old["valid"].all(1) & old["usable"].all(1))[0][:32]
    after = replay.generator.get_state()
    replay.generator.set_state(before)
    actual = replay.sample_complete_windows(32, 2)
    assert torch.equal(replay.generator.get_state(), after)
    for k, v in actual.items():
        torch.testing.assert_close(v, old[k][selected])
    hard = replay.sample_complete_windows(
        32, 2, preferred_frames=torch.arange(8) == 6, preferred_count=16
    )
    assert int((hard["state"][:, 0, 0] == 6).sum()) >= 16


def test_complete_windows_reject_reference_jumps_within_one_episode() -> None:
    """A new clip can interrupt H1 reference frames without an episode reset."""
    replay = TransitionReplay(
        5, 1, 3, 1, seed=4, extra_fields={"frame": (None, torch.long)}
    )
    for frame in (0, 1, 9, 10, 11):
        state = torch.full((1, 3), float(frame))
        replay.append(
            state, state[:, :1], state + 1, extras={"frame": torch.tensor([frame])}
        )
    samples = replay.sample_complete_windows(64, 3, consecutive_frames=True)
    expected = torch.tensor([9.0, 10.0, 11.0]).expand(64, -1)
    torch.testing.assert_close(samples["state"][..., 0], expected)

    missing = TransitionReplay(5, 2, 3, 1)
    _append(missing, 0)
    with pytest.raises(ValueError, match="recorded frames"):
        missing.sample_complete_windows(1, 1, consecutive_frames=True)


@pytest.mark.parametrize(
    ("field", "dtype"), [("frame", torch.long), ("usable", torch.bool)]
)
def test_complete_windows_require_scalar_metadata_before_sampling(field, dtype):
    replay = TransitionReplay(2, 2, 3, 1, extra_fields={field: (1, dtype)})
    state = torch.zeros(2, 3)
    replay.append(
        state, state[:, :1], state, extras={field: torch.ones(2, 1, dtype=dtype)}
    )
    before = replay.generator.get_state()
    with pytest.raises(ValueError, match="scalar"):
        replay.sample_complete_windows(1, 1, consecutive_frames=field == "frame")
    assert torch.equal(replay.generator.get_state(), before)


def test_sdk_windows_apply_only_declared_selection_fields() -> None:
    """Prefer valid consecutive sensor samples independently of tracking conventions."""
    from embodichain.learning.dynamics.replay import (
        ReplayWindowSampler,
        TransitionReplay as DeviceReplay,
    )

    replay = DeviceReplay(
        7,
        1,
        1,
        1,
        seed=9,
        extra_fields={
            "tick": (None, torch.int64),
            "calibrated": (None, torch.bool),
            "usable": (None, torch.bool),
        },
    )
    for tick in (0, 1, 4, 5, 6, 7, 8):
        state = torch.tensor([[float(tick)]])
        replay.append(
            state,
            state,
            state + 1,
            extras={
                "tick": torch.tensor([tick]),
                "calibrated": torch.tensor([tick != 5]),
                "usable": torch.tensor([False]),
            },
        )

    # Of the preferred starts 1, 4 and 6, the first crosses a discontinuity,
    # the second leads to an uncalibrated step and only the third is valid.
    preferred = torch.zeros(9, dtype=torch.bool)
    preferred[[1, 4, 6]] = True
    sampler = ReplayWindowSampler(
        replay,
        1,
        2,
        valid_field="calibrated",
        index_field="tick",
        consecutive=True,
        preferred_mask=preferred,
        preferred_count=1,
        fields=("tick",),
    )
    # Consider every two-step start once, independent of random oversampling.
    starts = torch.arange(6)
    rows, envs, enough = sampler.select(starts, torch.zeros_like(starts))
    assert enough
    sample = sampler.fetch(rows, envs, torch.tensor([0]))
    assert set(sample) == {"valid", "tick"}
    assert sample["valid"].all()
    torch.testing.assert_close(sample["tick"], torch.tensor([[6, 7]]))


def test_external_resets_cut_only_open_episodes():
    replay = TransitionReplay(4, 2, 3, 1, seed=9)
    for step in range(4):
        _append(replay, step)
    replay.truncate_episodes(torch.tensor([0, 1]))
    _append(replay, 4)
    batch = replay.sample_starts(128, 3)
    data = batch["start"]
    last = data["state"][:, 0] == 3
    reset = data["state"][:, 0] == 4
    assert last.any() and reset.any()
    assert data["terminated"][last].any() and data["truncated"][last].any()
    assert torch.equal(data["truncated"][last], ~data["terminated"][last])
    assert (data["episode_id"][reset] == 1).all()
    assert not batch["history_valid"][reset, :-1].any()


def test_stratified_starts_follow_recorded_roles_through_wrap_and_restore():
    replay = TransitionReplay(
        8,
        2,
        1,
        1,
        seed=7,
        extra_fields={"exam": (None, torch.bool), "usable": (None, torch.bool)},
    )

    def append(step: int) -> None:
        # Both worlds switch at step 8. The new exam has one invalid transition.
        state = torch.tensor([[float(step)], [100.0 + step]])
        role = torch.tensor([step >= 8, step < 8])
        replay.append(
            state,
            state,
            state,
            extras={
                "exam": role,
                "usable": torch.tensor([step != 9, True]),
            },
        )

    def draw():
        return replay.sample_stratified_starts(
            4096,
            3,
            label_field="exam",
            positive_fraction=0.9,
            valid_field="usable",
            fields=("state", "exam", "usable"),
        )

    for step in range(8):
        append(step)
    draw()
    replay.truncate_episodes(torch.arange(2))
    for step in range(8, 11):
        append(step)
    snapshot = replay.state_dict()
    batch = draw()
    assert batch["history_complete"].all() and batch["history"]["usable"].all()
    actual = batch["start"]["state"].flatten()
    exam = batch["start"]["exam"]
    # Steps 3 and 4 lost their predecessors. Step 8 is a true, padded reset.
    # Step 10 in the new exam still depends on unusable step 9.
    assert set(actual[exam].tolist()) == {105, 106, 107, 8}
    assert set(actual[~exam].tolist()) == {5, 6, 7, 108, 109, 110}
    assert exam.float().mean().item() == pytest.approx(0.9, abs=0.025)
    assert not batch["history_valid"][actual == 8, :-1].any()
    for step in range(11, 15):
        append(step)
    draw()
    replay.load_state_dict(snapshot)
    torch.testing.assert_close(draw(), batch)


def test_stratified_starts_fall_back_only_when_a_class_has_no_intact_history():
    replay = TransitionReplay(
        5,
        1,
        1,
        1,
        seed=8,
        extra_fields={"label": (None, torch.bool), "ok": (None, torch.bool)},
    )

    def draw():
        return replay.sample_stratified_starts(
            64, 3, label_field="label", positive_fraction=1, valid_field="ok"
        )["start"]["state"]

    for step in range(7):
        state = torch.tensor([[float(step)]])
        replay.append(
            state,
            state,
            state,
            extras={
                "label": torch.tensor([step != 4]),
                "ok": torch.tensor([step not in (0, 5)]),
            },
        )
        if step == 0:
            with pytest.raises(RuntimeError, match="no usable"):
                draw()
        if step in (3, 5):
            assert (draw() == 3).all()
    # The only positive history has now lost its first predecessor.
    assert (draw() == 4).all()
