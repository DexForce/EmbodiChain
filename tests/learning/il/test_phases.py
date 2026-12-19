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

"""Committed-update activation, nominal execution and phase recovery contracts."""

from __future__ import annotations

import copy
import pytest
import torch

from embodichain.learning.il.phases import DaggerPhaseCfg, DaggerPhaseController
from embodichain.learning.sl import LossResult, SupervisedBatch, SupervisedLearner


class _Regression:
    def compute_loss(self, model, batch):
        return LossResult((model(batch.inputs) - batch.targets).square().mean())


def _learner():
    model = torch.nn.Linear(1, 1)
    return SupervisedLearner(
        model, _Regression(), torch.optim.SGD(model.parameters(), lr=0.01)
    )


def test_optimizer_failure_cannot_activate_student_control(monkeypatch):
    controller = DaggerPhaseController(
        DaggerPhaseCfg(total_updates=6, warmup_updates=2, beta_rampdown_updates=2)
    )
    learner = _learner()
    batch = SupervisedBatch(torch.ones(1, 1), torch.zeros(1, 1))
    with pytest.raises(RuntimeError, match="bootstrap"):
        controller.on_update(learner)
    controller.finish_bootstrap()
    learner.update(batch)
    controller.on_update(learner)
    before = controller.state_dict()

    def fail():
        raise ArithmeticError("optimizer failed")

    original = learner.optimizer.step
    monkeypatch.setattr(learner.optimizer, "step", fail)
    with pytest.raises(ArithmeticError):
        learner.update(batch)
    controller.on_update(learner)  # Reobserving the committed count is harmless.
    assert controller.state_dict() == before
    assert controller.beta == 1.0
    monkeypatch.setattr(learner.optimizer, "step", original)
    learner.update(batch)
    controller.on_update(learner)
    assert controller.state_dict()["phase"] == "dagger"
    assert controller.beta == 0.5
    assert controller.state_dict()["activation_reason"] == "successful_update_threshold"
    learner.update(batch)
    controller.on_update(learner)
    assert controller.beta == 0.25


@pytest.mark.parametrize("feedback, expected", [(True, 0.3), (False, 1.0)])
def test_constant_beta_and_expert_only_execution_are_explicit(feedback, expected):
    controller = DaggerPhaseController(
        DaggerPhaseCfg(
            total_updates=3,
            warmup_updates=0,
            feedback_enabled=feedback,
            beta_kind="constant",
            beta_start=0.3,
        )
    )
    controller.finish_bootstrap()
    assert controller.beta == expected
    for updates in (1, 2, 3):
        controller.commit_update(updates)
        assert controller.beta == expected
    assert controller.state_dict()["phase"] == "complete"


def test_phase_checkpoint_continues_same_beta_and_policy_sequence():
    cfg = DaggerPhaseCfg(total_updates=8, warmup_updates=2, beta_rampdown_updates=4)
    full = DaggerPhaseController(cfg)
    full.finish_bootstrap()
    for updates in (1, 2, 3):
        full.commit_update(updates)
    full.record_policy_version(7)
    state = full.state_dict()
    restored = DaggerPhaseController(cfg)
    restored.load_state_dict(state)
    state["cfg"]["warmup_updates"] = 0
    assert restored.cfg.warmup_updates == 2
    for updates in (4, 5, 6, 7, 8):
        full.commit_update(updates)
        restored.commit_update(updates)
        assert full.state_dict() == restored.state_dict()
    assert restored.beta == 0
    with pytest.raises(ValueError, match="successful"):
        restored.commit_update(9)


def test_phase_restore_rejects_inconsistent_or_changed_contract_before_mutation():
    controller = DaggerPhaseController(
        DaggerPhaseCfg(total_updates=6, warmup_updates=2)
    )
    controller.finish_bootstrap()
    controller.commit_update(1)
    before = controller.state_dict()
    bad = copy.deepcopy(before)
    bad["successful_updates"] = 3
    with pytest.raises(ValueError, match="inconsistent"):
        controller.load_state_dict(bad)
    assert controller.state_dict() == before
    changed = DaggerPhaseController(DaggerPhaseCfg(total_updates=6, warmup_updates=1))
    with pytest.raises(ValueError, match="Incompatible"):
        changed.load_state_dict(before)
    assert changed.state_dict()["phase"] == "bootstrap"
    with pytest.raises(ValueError, match="successful"):
        controller.commit_update(3)
    controller.record_policy_version(2)
    with pytest.raises(ValueError, match="backwards"):
        controller.record_policy_version(1)


def test_round_resume_validates_phase_before_restoring_model(tmp_path):
    from test_standard_dagger import make_trainer

    source = make_trainer(tmp_path / "source", phased=True)
    source.run(stop_after=1)
    state = torch.load(tmp_path / "source/run/last.pt", weights_only=True)
    state["training_states"]["dagger_phase"]["beta_position"] = 99
    corrupted = tmp_path / "inconsistent-phase.pt"
    torch.save(state, corrupted)
    target = make_trainer(tmp_path / "source", phased=True)
    target.output = tmp_path / "target"
    before = copy.deepcopy(target.learner.model.state_dict())
    with pytest.raises(ValueError, match="inconsistent"):
        target.resume(corrupted)
    assert target.learner.num_updates == 0
    assert target.phase_controller.successful_updates == 0
    for key, value in before.items():
        torch.testing.assert_close(
            target.learner.model.state_dict()[key], value, rtol=0, atol=0
        )


def test_common_bc_boundary_initializes_nominal_and_feedback_without_fake_updates():
    nominal = DaggerPhaseController(
        DaggerPhaseCfg(total_updates=6, warmup_updates=2, feedback_enabled=False),
        initial_updates=2,
        bootstrap_complete=True,
    )
    feedback = DaggerPhaseController(
        DaggerPhaseCfg(total_updates=6, warmup_updates=2),
        initial_updates=2,
        bootstrap_complete=True,
    )
    assert nominal.successful_updates == feedback.successful_updates == 2
    assert nominal.beta == 1.0 and feedback.beta == 0.5
    assert nominal.state_dict()["phase"] == "expert_only"
    assert feedback.state_dict()["phase"] == "dagger"
    with pytest.raises(ValueError, match="BC update boundary"):
        DaggerPhaseController(
            DaggerPhaseCfg(total_updates=6, warmup_updates=2), initial_updates=2
        )


def test_nominal_interleave_ratio_preserves_default_and_interleaves_deterministically():
    default_ctrl = DaggerPhaseController(
        DaggerPhaseCfg(total_updates=100, warmup_updates=10, beta_rampdown_updates=20),
        initial_updates=30,
        bootstrap_complete=True,
    )
    assert [default_ctrl.beta_for_collection(i) for i in range(6)] == [0.0] * 6

    ctrl = DaggerPhaseController(
        DaggerPhaseCfg(
            total_updates=100,
            warmup_updates=10,
            beta_start=0.5,
            beta_end=0.0,
            beta_rampdown_updates=20,
            nominal_interleave_ratio=0.5,
        ),
        initial_updates=30,
        bootstrap_complete=True,
    )
    seq = [ctrl.beta_for_collection(i) for i in range(6)]
    assert seq == [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
