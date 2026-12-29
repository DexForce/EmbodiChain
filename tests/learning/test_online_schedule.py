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
