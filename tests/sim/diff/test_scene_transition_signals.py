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

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from embodichain.lab.sim.diff._transition import _SceneTransition


class _Contacts:
    def __init__(self, raw: torch.Tensor) -> None:
        self.raw = raw
        self.normal_force = raw[..., 0]

    @classmethod
    def from_state(cls, state: torch.Tensor) -> _Contacts:
        return cls(state)


@pytest.mark.no_sim
def test_dynamics_step_reports_worlds_without_a_usable_gradient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One undifferentiable interval marks the whole control step for that world."""
    monkeypatch.setitem(
        sys.modules,
        "dexsim.engine.newton_physics",
        SimpleNamespace(DifferentiableContactView=_Contacts),
    )
    # Three worlds, two contact slots, two record fields per interval.
    clean = torch.ones(3, 2, 2)
    late_failure = clean.clone()
    late_failure[1] = float("nan")
    intervals = iter([clean, late_failure])

    transition = object.__new__(_SceneTransition)
    transition.mode = "dynamics"
    transition.intervals = 2
    transition.dt = 0.5
    transition.binding = None
    transition._target_indices = None
    transition._compute_impulse = True
    transition.check_current = lambda: None
    transition.scene = SimpleNamespace(
        functional_step=lambda state, control, **kwargs: next(intervals)
    )

    _, signals = transition.advance(None, {"target": torch.zeros(3, 1)})

    assert signals["adjoint_valid"].tolist() == [True, False, True]
    # The existing impulse signal already turns NaN for the same world.
    assert torch.isfinite(signals["contact_impulse"]).tolist() == [True, False, True]
    torch.testing.assert_close(
        signals["contact_impulse"][[0, 2]], torch.full((2,), 2.0)
    )


@pytest.mark.no_sim
def test_dynamics_step_reads_explicit_adjoint_valid_without_contact_impulse() -> None:
    """Explicit history['adjoint_valid'] works even when num_substeps > 1."""
    clean = SimpleNamespace(history={"adjoint_valid": torch.tensor([True, True, True])})
    partial = SimpleNamespace(
        history={"adjoint_valid": torch.tensor([True, False, True])}
    )
    intervals = iter([clean, partial])

    transition = object.__new__(_SceneTransition)
    transition.mode = "dynamics"
    transition.intervals = 2
    transition.dt = 0.5
    transition.binding = None
    transition._target_indices = None
    transition._compute_impulse = False
    transition._explicit_adjoint_valid = True
    transition.check_current = lambda: None
    transition.scene = SimpleNamespace(
        functional_step=lambda state, control, **kwargs: next(intervals)
    )

    assert transition.signals == frozenset({"adjoint_valid"})
    _, signals = transition.advance(None, {"target": torch.zeros(3, 1)})
    assert set(signals) == {"adjoint_valid"}
    assert signals["adjoint_valid"].tolist() == [True, False, True]
