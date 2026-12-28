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

"""Device fitting and reset padding must preserve the measured training contract."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from embodichain.extensions.tasks.locomotion.tracking._training.learning.online import (
    _GraphWorldLearner,
)
from embodichain.learning.sl import LossResult, SupervisedBatch


class _Fit(_GraphWorldLearner):
    """Reuse diagnostic storage like a captured graph, including on a CPU."""

    def _fit_complete(self, batch: SupervisedBatch) -> LossResult:
        self.model.weight.grad = batch.inputs["initial_state"].clone()
        self.metric.copy_(batch.targets.reshape(()))
        return LossResult(self.metric, {"mse": self.metric}, weight=2.0)


_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.gpu,
            pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ],
    ),
]


@pytest.mark.parametrize("device", _DEVICES)
def test_fused_adam_commits_only_the_finite_prefix(device):
    def learner():
        model = torch.nn.Linear(1, 1, bias=False, device=device)
        torch.nn.init.ones_(model.weight)
        fit = _Fit(
            model,
            None,
            torch.optim.Adam(model.parameters(), fused=True),
            max_grad_norm=1.0,
        )
        fit.metric = torch.empty((), device=device)
        return fit

    def batch(value, grad=1.0, valid=True):
        return SupervisedBatch(
            {"initial_state": torch.tensor([[grad]], device=device)},
            torch.tensor(value, device=device),
            {"valid": torch.tensor([True, valid], device=device)},
        )

    def state(learner):
        return (
            learner.model.state_dict(),
            learner.optimizer.state_dict()["state"],
            learner.num_updates,
        )

    eager, gated = learner(), learner()
    for fit in (eager, gated):
        fit.update(batch(0.0))
    samples = (batch(1.0, 2.0), batch(4.0, -0.5), batch(2.5))
    metrics = [eager.update(sample) for sample in samples]
    for sample in samples[:-1]:
        assert gated.fit_window(sample, flush=False) == {}
    assert gated.fit_window(samples[-1], flush=True) == pytest.approx(
        {key: sum(row[key] for row in metrics) / len(metrics) for key in metrics[0]}
    )
    torch.testing.assert_close(state(gated), state(eager), atol=0, rtol=0)
    for bad, error in (
        (batch(float("inf")), FloatingPointError),
        (batch(1.0, float("nan")), FloatingPointError),
        (batch(1.0, valid=False), RuntimeError),
    ):
        eager.update(samples[0])
        gated.fit_window(samples[0], flush=False)
        gated.fit_window(bad, flush=False)
        with pytest.raises(error):
            gated.fit_window(samples[-1], flush=True)
        torch.testing.assert_close(state(gated), state(eager), atol=0, rtol=0)


def test_timed_switch_flushes_before_policy_and_rejects_incomplete_windows():
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.online import (
        OnlineWorld,
    )
    from embodichain.learning.dynamics import (
        OnlineModelBasedSchedule,
        OnlineModelBasedScheduleCfg,
    )

    schedule = OnlineModelBasedSchedule(
        OnlineModelBasedScheduleCfg(
            warmup_updates=0,
            updates_per_collect=1,
            model_updates_per_cycle=3,
            switch_seconds=5,
            later_model_updates=2,
        )
    )
    model = torch.nn.Linear(1, 1, bias=False)
    learner = _Fit(model, None, torch.optim.Adam(model.parameters(), fused=True))
    learner.metric = torch.empty(())
    samples = iter([1.0, 2.0, 3.0, 4.0, 5.0, -1.0, 7.0])

    def windows():
        value = torch.tensor(next(samples)).view(1, 1, 1)
        return dict(
            state=torch.ones(1, 1, 1),
            action=value,
            context=value,
            next_state=value,
            valid=value[..., 0] > 0,
        )

    world = SimpleNamespace(
        device_fit_gate=True,
        schedule=schedule,
        learner=learner,
        learning=SimpleNamespace(windows=windows),
        compile_mode=None,
        model=SimpleNamespace(
            cfg=SimpleNamespace(context_dim=0), update_normalization=lambda *_: None
        ),
        norm_update_every=5,
        first_call_seconds={},
        phase_times={"wm": 0.0},
    )

    def cycle(elapsed):
        return schedule.step(
            lambda: 1,
            lambda: OnlineWorld.update_model(world),
            lambda: {"seen": learner.num_updates},
            elapsed_seconds=elapsed,
        )

    assert cycle(0)["apg/seen"] == 3
    second = cycle(5)
    assert second["apg/seen"] == 5 and second["wm/loss"] == 4.5
    with pytest.raises(RuntimeError, match="Incomplete"):
        cycle(6)
    assert schedule.model_updates == learner.num_updates == 5
    assert schedule.policy_updates == 2


@pytest.mark.parametrize("device", _DEVICES)
def test_sparse_reset_padding_keeps_other_worlds_and_random_stream(device):
    from embodichain.compute.kinematics import TreeKinematics
    from embodichain.data_pipeline.datasets.motion import MotionLibrary
    from embodichain.extensions.tasks.locomotion.tracking._task import (
        MotionTrackingTask,
    )
    from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
        MotionTrackingEnv,
    )
    from embodichain.utils.cuda_graph import CUDAGraphCallable

    class Env(SimpleNamespace):
        _reset_rows = MotionTrackingEnv._reset_rows
        _reset_views = MotionTrackingEnv._reset_views
        _refresh = MotionTrackingEnv._refresh

    fixture = Path(__file__).parents[1] / "fixtures/kinematics/seven_dof.urdf"
    names = [f"j{i}" for i in range(7)]
    kin = TreeKinematics(fixture.read_text(), names, device=device)
    task = MotionTrackingTask(
        kin,
        torch.zeros(7, device=device),
        torch.ones(7, device=device),
        kin.position_limits,
        torch.ones(7, device=device),
        ["link6", "base"],
        reference_orientation_history=True,
    )
    pos = torch.zeros(12, 14)
    pos[:, 6] = 1
    pos[:, 7:] = torch.arange(12)[:, None] / 12
    motion = MotionLibrary(
        pos,
        torch.zeros(12, 13),
        [6, 6],
        ["a", "b"],
        names,
        50,
        device=device,
        compact=True,
    )
    ids = torch.arange(6, device=device)
    measured = motion.frame(ids)

    def refresh(padded):
        gen = torch.Generator(device=device).manual_seed(43)
        env = Env(
            motion_cfg=SimpleNamespace(observation_noise=True),
            task=task,
            motion=motion,
            motion_frame=ids.clone(),
            position_action=SimpleNamespace(
                history_actions=measured["q"], position_bias=-measured["q"]
            ),
            _history=torch.zeros(6, 2, task.observation_dim, device=device),
            clean_history=torch.zeros(6, 2, task.observation_dim, device=device),
            _goal=torch.zeros(6, task.goal_dim, device=device),
            _critic_goal=torch.zeros(6, task.critic_goal_dim, device=device),
            _features=torch.zeros(6, task.feature_dim, device=device),
            _task_features=task.critic_features,
            _reset_slots=ids[:4],
            _reset_graph=None,
            curriculum=None,
            get_generator=lambda _: gen,
            device=motion.device,
        )
        if padded:
            env._reset_graph = (
                CUDAGraphCallable(
                    env._reset_views,
                    device=motion.device,
                    warmup_steps=1,
                    use_capture_guards=False,
                    isolated_workspace=True,
                )
                if device == "cuda"
                else env._reset_views
            )
        for rows in (ids, ids[[5, 2]], ids[:1], ids[[1, 3, 4]]):
            env.motion_frame.add_(1)
            env._refresh(rows, state=measured, reset_history=True)
        if padded and device == "cuda":
            assert env._reset_graph.is_captured
        return (
            env._history,
            env.clean_history,
            env._goal,
            env._critic_goal,
            env._features,
            gen.get_state(),
        )

    torch.testing.assert_close(refresh(True), refresh(False), atol=0, rtol=0)
