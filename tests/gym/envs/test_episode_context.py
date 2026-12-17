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

"""Exercise recording eligibility independently of simulation and storage."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from embodichain.lab.gym.envs.episode_context import EpisodeContext
from embodichain.lab.gym.utils.gym_utils import config_to_cfg


def ready_context(count=4, device="cpu"):
    context = EpisodeContext(count, device=device)
    context._begin_episode(list(range(count)))
    context._finish_initialization(list(range(count)))
    return context


def test_initialization_and_partial_row_reset():
    context = EpisodeContext(4)
    assert not len(context.filter_recordable())
    context._begin_episode([3, 1])
    context._finish_initialization([3, 1])
    assert context.filter_recordable([3, 2, 1]).tolist() == [3, 1]
    assert [row["episode"] for row in context.snapshot()] == [-1, 0, -1, 0]


@pytest.mark.parametrize(
    ("selection", "rows"),
    [
        (None, [0, 1, 2, 3]),
        ([3, 1], [3, 1]),
        (torch.tensor([3, 1], dtype=torch.int32), [3, 1]),
        (torch.tensor([3, 0, 1, 0])[::2], [3, 1]),
        (slice(None, None, -1), [3, 2, 1, 0]),
        ([], []),
    ],
)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_selection_forms_preserve_snapshot_order_and_eligibility(
    selection, rows, device
):
    context = ready_context(device=device)
    if isinstance(selection, torch.Tensor):
        selection = selection.to(device)
    context._begin_episode([2])
    with context.check("rejected", [1]) as finish:
        finish(accepted=False)
    with context.check("pending", [3]) as finish:
        snapshots = context.snapshot(selection)
        assert [row["env_id"] for row in snapshots] == rows
        assert [row["initialized"] for row in snapshots] == [row != 2 for row in rows]
        assert [row["recordable"] for row in snapshots] == [row == 0 for row in rows]
        assert context.filter_recordable(selection).tolist() == [
            row for row in rows if row == 0
        ]
        finish(accepted=True)


def test_snapshot_preserves_custom_recordable_filter():
    class EvenRows(EpisodeContext):
        def filter_recordable(self, env_ids=None):
            ids = super().filter_recordable(env_ids)
            return ids[ids % 2 == 0]

    context = EvenRows(4)
    context._begin_episode([0, 1, 2, 3])
    context._finish_initialization([0, 1, 2, 3])
    snapshots = context.snapshot([3, 2, 0])
    assert [row["env_id"] for row in snapshots] == [3, 2, 0]
    assert [row["recordable"] for row in snapshots] == [False, True, True]


def test_snapshot_preserves_partial_row_order_and_pending_eligibility():
    context = EpisodeContext(5)
    context._finish_initialization([0, 3])
    with context.check("layout", [3]) as finish:
        selected = context.snapshot([3, 1, 0])
        assert [
            (row["env_id"], row["initialized"], row["recordable"]) for row in selected
        ] == [(3, True, False), (1, False, False), (0, True, True)]
        assert context.snapshot(torch.tensor([3, 1, 0])) == selected
        assert context.snapshot([]) == []
        finish(accepted=True)


def test_checks_combine_without_overwriting_other_sources():
    context = ready_context()
    with context.check("one", [1, 3]) as one:
        with context.check("two", [1]) as two:
            one(accepted=True, metadata={"variant_id": "a"})
            assert context.filter_recordable().tolist() == [0, 2]
            two(accepted=False, reasons="unverified")
        assert context.filter_recordable().tolist() == [0, 2]
    assert context.filter_recordable().tolist() == [0, 2, 3]
    row = context.snapshot([1])[0]
    assert set(row["sources"]) == {"one", "two"}
    assert row["rejections"]["two"]["reason"] == "unverified"


def test_rejection_belongs_to_buffers_until_consumed():
    context = ready_context()
    with context.check("layout", [1]) as finish:
        finish(accepted=False)
    with context.check("layout", [1]) as finish:
        finish(accepted=True)
    assert not len(context.filter_recordable([1]))
    context._begin_episode([])
    assert not len(context.filter_recordable([1]))
    context._begin_episode([1])
    context._finish_initialization([1])
    assert context.filter_recordable([1]).tolist() == [1]
    assert context.snapshot([1])[0]["sources"] == {}


def test_scope_survives_internal_resets():
    context = ready_context()
    with context.check("attempt", [1, 3]) as finish:
        context._begin_episode([1, 3])
        context._finish_initialization([1, 3])
        assert context.filter_recordable().tolist() == [0, 2]
        finish(accepted=[True, False], metadata={1: {"id": "a"}, 3: {"id": "b"}})
    assert context.filter_recordable().tolist() == [0, 1, 2]
    assert context.snapshot([3])[0]["sources"]["attempt"]["metadata"]["id"] == "b"


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_exception_overrides_successful_report(error):
    context = ready_context()
    with pytest.raises(error):
        with context.check("test", [1]) as finish:
            finish(accepted=True)
            raise error("failed later")
    assert not len(context.filter_recordable([1]))
    assert context.snapshot([1])[0]["pending_sources"] == []


def test_missing_duplicate_late_and_overlapping_reports():
    context = ready_context()
    with pytest.raises(RuntimeError, match="without a report"):
        with context.check("test", [1]) as finish:
            pass
    with pytest.raises(RuntimeError, match="exactly once"):
        finish(accepted=True)
    with context.check("test", [0]) as finish:
        with pytest.raises(RuntimeError, match="already covers"):
            with context.check("test", [0]):
                pass
        finish(accepted=True)
        with pytest.raises(RuntimeError, match="exactly once"):
            finish(accepted=True)
    assert context.filter_recordable().tolist() == [0, 2, 3]


@pytest.mark.parametrize(
    ("device", "selection_device", "selection_dtype"),
    [
        ("cpu", "cpu", torch.int32),
        pytest.param("cuda", "cpu", torch.int32, marks=pytest.mark.gpu),
        pytest.param("cuda", "cuda", torch.int64, marks=pytest.mark.gpu),
    ],
)
def test_report_and_snapshots_are_owned(device, selection_device, selection_dtype):
    context = ready_context(device=device)
    value = {"ids": ["source"]}
    selection = torch.tensor([1], device=selection_device, dtype=selection_dtype)
    selected = context.filter_recordable(selection)
    with context.check("layout", selection) as finish:
        selection.fill_(2)
        assert context.filter_recordable().tolist() == [0, 2, 3]
        finish(accepted=torch.tensor([True]), metadata=value)
        value["ids"].append("mutated")
    row = context.snapshot([1])[0]
    row["sources"]["layout"]["metadata"]["ids"].clear()
    assert context.snapshot([1])[0]["sources"]["layout"]["metadata"] == {
        "ids": ["source"]
    }
    assert context.snapshot([2])[0]["sources"] == {}
    assert selected.tolist() == [1]
    assert context.filter_recordable().tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "metadata", [{"value": float("nan")}, {"value": object()}, {2: {}}, []]
)
def test_invalid_reports_never_publish_success(metadata):
    context = ready_context()
    with pytest.raises((TypeError, ValueError)):
        with context.check("layout", [1]) as finish:
            finish(accepted=True, metadata=metadata)
    assert not len(context.filter_recordable([1]))


@pytest.mark.parametrize(
    ("selection", "device"),
    [
        ([1, 1], "cpu"),
        ([-1], "cpu"),
        ([4], "cpu"),
        ([True], "cpu"),
        ([1.0], "cpu"),
        (torch.tensor([[1]]), "cpu"),
        (torch.tensor([1, 1]), "cpu"),
        (torch.tensor([-1]), "cpu"),
        (torch.tensor([4]), "cpu"),
        (torch.tensor([True]), "cpu"),
        pytest.param(torch.tensor([1, 1]), "cuda", marks=pytest.mark.gpu),
        pytest.param(torch.tensor([-1]), "cuda", marks=pytest.mark.gpu),
        pytest.param(torch.tensor([4]), "cuda", marks=pytest.mark.gpu),
    ],
)
def test_invalid_rows_fail_before_state_changes(selection, device):
    context = ready_context(device=device)
    if isinstance(selection, torch.Tensor):
        selection = selection.to(device)
    before = context.snapshot()
    with pytest.raises(ValueError):
        with context.check("layout", selection):
            pass
    with pytest.raises(ValueError):
        context.filter_recordable(selection)
    assert context.snapshot() == before


def test_background_workers_cannot_update_context():
    context = ready_context()
    with ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(RuntimeError, match="environment thread"):
            executor.submit(context.snapshot).result()


def test_nested_empty_checks_leave_current_buffers_unchanged() -> None:
    context = ready_context()
    before = context.snapshot()
    with context.check("empty", []) as outer:
        with context.check("empty", []) as inner:
            inner(accepted=True)
        outer(accepted=False)
    assert context.snapshot() == before


@pytest.mark.parametrize("embodied", [False, True])
def test_info_can_omit_provenance_without_disabling_episode_checks(embodied):
    from types import SimpleNamespace
    from embodichain.lab.gym.envs.base_env import BaseEnv, EnvCfg
    from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv

    assert EnvCfg().episode_context_in_info is True
    context = ready_context()
    env = SimpleNamespace(
        cfg=SimpleNamespace(),
        num_envs=4,
        device=torch.device("cpu"),
        _elapsed_steps=torch.zeros(4),
        episode_context=context,
        evaluate=lambda **kwargs: {},
        compute_task_state=lambda **kwargs: (
            torch.zeros(4, dtype=torch.bool),
            torch.zeros(4, dtype=torch.bool),
            {},
        ),
    )
    if embodied:
        env.termination_manager = SimpleNamespace(snapshot=lambda: {"accepted": True})
    get_info = EmbodiedEnv.get_info if embodied else BaseEnv.get_info
    assert "episode_context" in get_info(env)
    env.cfg.episode_context_in_info = False
    with context.check("layout", [1]) as finish:
        finish(accepted=False, reasons="invalid placement")
    info = get_info(env)
    assert "episode_context" not in info
    if embodied:
        assert info["task_outcome"] == {"accepted": True}
    assert context.filter_recordable().tolist() == [0, 2, 3]
    assert (
        context.snapshot([1])[0]["rejections"]["layout"]["reason"]
        == "invalid placement"
    )


@pytest.mark.parametrize("value", [True, False, None])
def test_episode_context_info_config(value: bool | None) -> None:
    config = {
        "id": "EpisodeContextInfo-v0",
        "physics": "default",
        "env": {},
        "robot": {"uid": "ConfigOnly"},
    }
    if value is not None:
        config["env"]["episode_context_in_info"] = value
    assert config_to_cfg(config).episode_context_in_info is (
        True if value is None else value
    )


@pytest.mark.parametrize("value", ["false", 0, None])
def test_episode_context_info_rejects_non_boolean(value: object) -> None:
    config = {
        "id": "EpisodeContextInfo-v0",
        "physics": "default",
        "env": {"episode_context_in_info": value},
        "robot": {"uid": "ConfigOnly"},
    }
    with pytest.raises(TypeError, match="episode_context_in_info must be a bool"):
        config_to_cfg(config)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("width", [0, 1, 2, 32, 33])
def test_tensor_selection_owns_unique_ordered_rows(device, width):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    ctx = EpisodeContext(40, device=device)
    rows = torch.arange(width, device=device, dtype=torch.int32).flip(0)
    selected = ctx._ids(rows)
    rows.fill_(0)
    assert selected.dtype == torch.int64
    assert selected.tolist() == list(reversed(range(width)))
    if width:
        for invalid in (-1, 40):
            rows[-1] = invalid
            with pytest.raises(ValueError, match="unique valid rows"):
                ctx._ids(rows)
    if width > 1:
        rows.zero_()
        with pytest.raises(ValueError, match="unique valid rows"):
            ctx._ids(rows)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("inference", [False, True])
def test_validated_ids_scope_reuses_rows_and_detects_mutation(
    device: str, inference: bool
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    ctx = EpisodeContext(4100, device=device)
    cm = torch.inference_mode() if inference else pytest.MonkeyPatch().context()
    with cm:
        raw = torch.tensor([95, 12, 4099, 0], device=device, dtype=torch.int32)
        with ctx._validated_ids_scope(raw) as scoped:
            raw.fill_(0)  # Mutating caller input must not affect scoped tensor.
            assert ctx._ids(scoped) is scoped
            ids_out, rows_out = ctx._ids_and_rows(scoped)
            assert ids_out is scoped
            assert rows_out == (95, 12, 4099, 0)
            assert ctx._rows(scoped) == (95, 12, 4099, 0)
            ctx._begin_episode(scoped)
            ctx._finish_initialization(scoped)
            assert ctx.filter_recordable(scoped).tolist() == [95, 12, 4099, 0]

            # Nested scope preserves outer scope after exiting.
            with ctx._validated_ids_scope([12]) as inner:
                assert ctx._rows(inner) == (12,)
                assert ctx._rows(scoped) == (95, 12, 4099, 0)
            assert ctx._rows(scoped) == (95, 12, 4099, 0)

            # A reset hook may reorder its selection before publishing row-local checks.
            scoped.copy_(scoped.sort().values)
            with ctx.check("events/validate", scoped) as finish:
                scoped[0] = 18
                finish(accepted=[True, False, False, False])
            assert ctx.filter_recordable([0, 12, 95, 4099]).tolist() == [0]
            ctx._begin_episode([18])
            ctx._finish_initialization([18])
            assert ctx.filter_recordable([18]).tolist() == [18]

            scoped[0] = -1
            with pytest.raises(ValueError, match="unique valid rows"):
                ctx._ids(scoped)
            scoped[0] = 12  # duplicate
            with pytest.raises(ValueError, match="unique valid rows"):
                ctx._ids_and_rows(scoped)
        assert ctx._scoped_ids == []

        # Empty selection and None selection work without errors.
        with ctx._validated_ids_scope(
            torch.empty(0, device=device, dtype=torch.int64)
        ) as empty_scoped:
            assert ctx._ids_and_rows(empty_scoped) == (empty_scoped, ())
        with ctx._validated_ids_scope(None) as all_scoped:
            assert all_scoped.numel() == 4100
            assert len(ctx._rows(all_scoped)) == 4100

        # Large selections still validate uniqueness before updating any rows.
        large = torch.arange(4097, device=device, dtype=torch.int64)
        assert ctx._ids(large).numel() == 4097
        large[-1] = 0
        with pytest.raises(ValueError, match="unique valid rows"):
            ctx._ids(large)
        with pytest.raises(ValueError, match="unique valid rows"):
            ctx._ids_and_rows(large)


def test_validated_ids_scope_reuses_pretransferred_host_rows(monkeypatch):
    ctx = EpisodeContext(16, torch.device("cpu"))
    raw = torch.tensor([5, 2, 11], dtype=torch.int64)
    tolist_calls = 0
    orig_tolist = torch.Tensor.tolist

    def counted_tolist(self, *args, **kwargs):
        nonlocal tolist_calls
        tolist_calls += 1
        return orig_tolist(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "tolist", counted_tolist)
    with ctx._validated_ids_scope(raw, rows=(5, 2, 11)) as scoped:
        assert ctx._rows(scoped) == (5, 2, 11)
        assert ctx._ids(scoped) is scoped
    assert tolist_calls == 0

    with pytest.raises(ValueError, match="unique valid rows"):
        with ctx._validated_ids_scope(raw, rows=(5, 5, 11)):
            pass
    with pytest.raises(ValueError, match="unique valid rows"):
        with ctx._validated_ids_scope(raw, rows=(5, 2, 99)):
            pass
