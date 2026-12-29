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

"""Fractional update ratios, model warmup and schedule restoration."""

from __future__ import annotations

import pytest
from embodichain.learning.dynamics import (
    OnlineModelBasedLoop,
    OnlineModelBasedScheduleCfg,
    OnlineModelBasedSchedule,
)


def test_prefill_warmup_and_resumed_fractional_update_credit():
    schedule = OnlineModelBasedSchedule(
        OnlineModelBasedScheduleCfg(
            warmup_updates=2, updates_per_collect=0.4, model_updates_per_cycle=3
        )
    )
    events = []

    def collect():
        events.append("collect")
        return 8

    def model():
        events.append("model")
        return {"loss": 2.0}

    def policy():
        events.append("policy")
        return {"loss": 3.0}

    schedule.collect(collect, prefill=True)
    with pytest.raises(RuntimeError, match="warmup"):
        schedule.step(collect, model, policy)
    schedule.warmup(model)
    schedule.warmup(model)
    schedule.step(collect, model, policy)
    schedule.step(collect, model, policy)
    assert events == ["collect", "model", "model", "collect", "collect"]
    restored = OnlineModelBasedSchedule(schedule.cfg)
    saved = schedule.state_dict()
    before = restored.state_dict()
    for changes in (
        {"credit": 0.0},
        {"model_updates": 3},
        {"warmup_updates": 1, "model_updates": 1},
    ):
        with pytest.raises(ValueError, match="schedule"):
            restored.load_state_dict({**saved, **changes})
        assert restored.state_dict() == before
    restored.load_state_dict(saved)
    events.clear()
    for _ in range(3):
        restored.step(collect, model, policy)
    assert events == [
        "collect",
        "model",
        "model",
        "model",
        "policy",
        "collect",
        "collect",
        "model",
        "model",
        "model",
        "policy",
    ]
    assert (
        restored.iterations == 5
        and restored.policy_updates == 2
        and restored.model_updates == 8
    )
    assert restored.prefill_steps == 1 and restored.physical_transitions == 48
    assert restored.credit == pytest.approx(0.0)


def test_online_loop_refill_preserves_credit_without_extensions():
    """A resumed physics-free loop spends its credit only at the next publication."""
    import subprocess
    import sys
    import textwrap

    subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
        import sys
        import math
        class NoExtensions:
            def find_spec(self, fullname, *args):
                if fullname.startswith("embodichain.extensions"):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoExtensions())
        from embodichain.learning.dynamics import (
            OnlineModelBasedLoop, OnlineModelBasedSchedule, OnlineModelBasedScheduleCfg,
        )
        events = []
        def record(name, result):
            def run():
                events.append(name)
                return result
            return run
        def make(batches, warmup):
            schedule = OnlineModelBasedSchedule(OnlineModelBasedScheduleCfg(
                warmup_updates=warmup, updates_per_collect=0.4, model_updates_per_cycle=batches))
            return OnlineModelBasedLoop(schedule, collect=record('collect', 8),
                update_model=record('model', {'loss':1.0}),update_policy=record('policy', {}))
        for batches,warmup in ((5, 1), (0, 0)):
            original = make(batches,warmup)
            original.prepare(1)
            original.step()
            original.step()
            restored = make(batches,warmup)
            restored.schedule.load_state_dict(original.schedule.state_dict())
            events.clear()
            restored.prepare(64)
            assert events == ['collect']*64
            assert math.isclose(restored.schedule.credit, 0.8)
            events.clear()
            restored.step(collect=record('publish', 8),update_model=record('fit', {}))
            assert events == ['publish']+['fit']*batches+['policy']
            assert math.isclose(restored.schedule.credit, 0.2)
            assert restored.schedule.physical_transitions == (65+3)*8
            assert restored.schedule.model_updates == warmup+batches
            assert restored.schedule.policy_updates == 1
            restored.step()
            assert events[-1] == 'collect'
    """),
        ],
        check=True,
    )


def test_online_model_only_phase_collects_and_resumes_at_the_switch():
    cfg = OnlineModelBasedScheduleCfg(
        warmup_updates=0,
        updates_per_collect=0.5,
        model_updates_per_cycle=3,
        model_only_cycles=2,
        switch_cycle=3,
        later_model_updates=1,
    )
    schedule = OnlineModelBasedSchedule(cfg)
    calls = []

    def advance():
        return schedule.step(
            lambda: 8,
            lambda: calls.append((schedule.cycles, schedule.batch_index))
            or {"mse": 1.0},
            lambda: {"reward": 2.0},
        )

    for _ in range(2):
        assert advance() == {}
        assert advance() == {"model/mse": 1.0}
    assert schedule.physical_transitions == 32 and schedule.policy_updates == 0
    assert calls == [(i, j) for i in range(2) for j in range(3)]
    for _ in range(3):
        advance()
    state = schedule.state_dict()
    schedule = OnlineModelBasedSchedule(cfg)
    schedule.load_state_dict(state)
    assert advance() == {"model/mse": 1.0, "policy/reward": 2.0}
    assert (schedule.cycles, schedule.model_updates, schedule.policy_updates) == (
        4,
        10,
        2,
    )
    assert calls[-2:] == [(2, 2), (3, 0)]
    with pytest.raises(ValueError, match="progress"):
        schedule.load_state_dict(dict(state, model_updates=6))


@pytest.mark.parametrize(
    "switch_cycle,expected", [(0, [3, 3, 1]), (1, [3, 1, 1]), (7, [3, 3, 1])]
)
def test_first_of_wall_time_and_cycle_selects_the_later_fit_budget(
    switch_cycle, expected
):
    cfg = OnlineModelBasedScheduleCfg(
        warmup_updates=0,
        updates_per_collect=1.0,
        model_updates_per_cycle=3,
        model_only_cycles=1,
        switch_seconds=5.0,
        switch_cycle=switch_cycle,
        later_model_updates=1,
    )
    schedule = OnlineModelBasedSchedule(cfg)
    loop = OnlineModelBasedLoop(
        schedule, collect=lambda: 8, update_model=dict, update_policy=dict
    )
    with pytest.raises(ValueError, match="elapsed"):
        loop.step()
    assert schedule.physical_transitions == 0
    for now, fits in zip((0.0, 4.99, 5.0), expected, strict=True):
        count = schedule.model_updates
        loop.step(elapsed_seconds=now)
        assert schedule.model_updates - count == fits
    saved = schedule.state_dict()
    restored = OnlineModelBasedSchedule(cfg)
    restored.load_state_dict(saved)
    restored.step(lambda: 8, dict, dict, elapsed_seconds=6.0)
    assert restored.model_updates == sum(expected) + 1
    assert restored.policy_updates == 3 and restored.physical_transitions == 32
    with pytest.raises(ValueError, match="progress"):
        restored.load_state_dict(dict(saved, late_cycles=4))
