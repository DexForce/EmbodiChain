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

from copy import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from embodichain.extensions.models.dynamics.rwm import RWMFitter
from embodichain.extensions.models.dynamics.rwm._graph_learner import _GraphWorldLearner
from embodichain.extensions.tasks.locomotion.tracking._training.pipeline import (
    TrackingPipeline,
)
from embodichain.learning.dynamics import (
    OnlineModelBasedLoop,
    OnlineModelBasedSchedule,
    OnlineModelBasedScheduleCfg,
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
        TrackingUpdates,
    )

    schedule = OnlineModelBasedSchedule(
        OnlineModelBasedScheduleCfg(
            warmup_updates=0,
            updates_per_collect=1,
            model_updates_per_cycle=3,
            switch_seconds=5,
            later_model_updates=2,
        ),
        metric_names=("wm", "apg"),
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

    model.cfg = SimpleNamespace(context_dim=0)
    model.update_normalization = lambda *_: None
    updates = TrackingUpdates(
        None,
        RWMFitter(learner),
        SimpleNamespace(
            windows=windows, execution=dict(device_fit_gate=True, compile_mode=None)
        ),
        schedule,
        5,
        {"wm": 0.0},
        {},
    )

    def cycle(elapsed):
        return schedule.step(
            lambda: 1,
            updates.update_model,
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
        MotionTrackingCfg,
        MotionTrackingTask,
    )
    from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
        MotionTrackingEnv,
    )

    class Env(SimpleNamespace):
        _actor_cache = None
        _capture_reset_graph = MotionTrackingEnv._capture_reset_graph
        _padded_reset_rows = MotionTrackingEnv._padded_reset_rows
        policy_observation = MotionTrackingEnv.policy_observation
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
        MotionTrackingCfg(actor_body_errors=True),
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

    @torch.no_grad()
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
        if padded and device == "cuda":
            env._capture_reset_graph(ids[:4], measured)
        elif padded:
            env._reset_task = task
            env._reset_heading = task.cfg.reference_heading_preview
            env._reset_graph = env._reset_views
        policies = []
        for rows in (ids, ids[[5, 2]], ids[:1], ids[[1, 3, 4]], ids[[3, 0]]):
            env.motion_frame.add_(1)
            env._refresh(rows, state=measured, reset_history=True)
            # A restored history can differ from the initial reset view.
            env._history[rows, -1, 0] += 0.25
            policies.append(env.policy_observation())
        # A different task can have the same tensor widths. Refill the
        # actor cache, then patch a row that must use the new rest pose.
        env.task = copy(task)
        env.task.resting_position = task.resting_position + 0.25
        env.policy_observation()
        env._refresh(ids[:1], state=measured, reset_history=True)
        policies.append(env.policy_observation())
        if padded and device == "cuda":
            assert env._reset_graph.is_captured
        return (
            policies,
            env._history,
            env.clean_history,
            env._goal,
            env._critic_goal,
            env._features,
            gen.get_state(),
        )

    torch.testing.assert_close(refresh(True), refresh(False), atol=0, rtol=0)


def test_staged_fitting_reads_the_previous_ring_then_commits_before_policy() -> None:
    schedule = OnlineModelBasedSchedule(
        OnlineModelBasedScheduleCfg(
            warmup_updates=0,
            updates_per_collect=0.4,
            model_updates_per_cycle=3,
            switch_cycle=1,
            later_model_updates=2,
        ),
        metric_names=("wm", "apg"),
    )
    ring, reads, starts = [], [], []

    def collect():
        ring.append(len(ring) + 1)
        return 4

    def fit(*, batch_index=None):
        reads.append(ring[-1])
        return {"loss": ring[-1]}

    def actor():
        starts.append(ring[-1])
        return {}

    online = OnlineModelBasedLoop(
        schedule, collect=collect, update_model=fit, update_policy=actor
    )
    pipeline = TrackingPipeline(
        dict(
            collections=5, wm_staged_batches=2, execution={"overlap_collection": False}
        ),
        SimpleNamespace(env=SimpleNamespace(device=torch.device("cpu"))),
        online,
        SimpleNamespace(update_model=fit),
        None,
        {},
    )
    records = [pipeline.step() for _ in range(5)]
    assert reads == [2, 2, 3, 4, 4] and starts == [3, 5]
    assert records[2]["wm/loss"] == pytest.approx(7 / 3)
    assert schedule.model_updates == 5 and schedule.physical_transitions == 20
    schedule.validate_state_dict(schedule.state_dict())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_fit_pipeline_orders_async_reads_before_replay_overwrite() -> None:
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.execution import (
        FitPipeline,
    )

    pipeline = FitPipeline(torch.device("cuda"))
    ring = torch.zeros(65536, device="cuda")
    reads = []

    def fit():
        reads.append(ring.clone())
        return [{"loss": 0.0}]

    def collect(*, before_publish):
        before_publish()
        ring.add_(1)
        return 1

    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            ring.fill_(1)
            for _ in range(16):
                assert pipeline.run(collect, fit) == (1, [{"loss": 0.0}])
            values = torch.stack(reads).cpu()
        torch.testing.assert_close(
            values, torch.arange(1.0, 17.0)[:, None].expand_as(values)
        )
        with pytest.raises(RuntimeError, match="fit failure"):
            pipeline.run(
                collect, lambda: (_ for _ in ()).throw(RuntimeError("fit failure"))
            )
        assert ring[0].item() == 17
    finally:
        pipeline.close()


def test_lookahead_stops_at_publication_and_checkpoint_boundaries() -> None:

    session = SimpleNamespace(
        workflow=dict(checkpoint_every=0, snapshot_every=0, eval_every=0),
        schedule=SimpleNamespace(
            cfg=SimpleNamespace(updates_per_collect=0.4),
            credit=0.8,
            policy_updates=16,
            iterations=42,
        ),
        practice=SimpleNamespace(
            deadline=float("inf"), needs_current_evidence=lambda u: u == 50
        ),
        target=100,
        _pipeline_start=16,
    )
    lookahead = TrackingPipeline._lookahead
    assert lookahead(session) == (2, 0)
    session.schedule.credit = 0.6
    assert lookahead(session) == (3, 0)
    session.target = 44
    assert lookahead(session) == (1, 2)
    session.target = 100
    session.workflow["snapshot_every"] = 43
    assert lookahead(session) == (3, 0)
    for key in ("checkpoint_every", "eval_every", "first_eval"):
        session.workflow[key] = 44
        assert lookahead(session) == (1, 2)
        session.workflow[key] = 43
        assert lookahead(session) == (0, 3)
        session.workflow[key] = 0
    session.schedule.credit = 0.4
    assert lookahead(session) == (0, 0)
    session.schedule.credit = 0.8
    session._pipeline_start = 116
    session.schedule.policy_updates = 100
    assert lookahead(session) == (0, 0)
    session.schedule.policy_updates = 116
    assert lookahead(session) == (2, 0)
    session._pipeline_start = 16
    session.schedule.policy_updates = 49
    assert lookahead(session) == (0, 2)
    session.schedule.policy_updates = 50
    rate = session.schedule.cfg.updates_per_collect = 0.13548387096773548
    session.target = 500
    credit = 0.0
    for _ in range(147):
        credit += rate
        if credit >= 1.0 - 1e-12:
            credit = max(0.0, credit - 1)
    session.schedule.credit = credit
    session.schedule.iterations = 147
    assert lookahead(session) == (7, 0)
    session.practice.deadline = 0
    assert lookahead(session) == (0, 7)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_cycle_isolates_parameters_normalization_and_rows(device: str) -> None:
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.execution import (
        CyclePipeline,
    )

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    live = torch.nn.Linear(1, 1, bias=False, device=device)
    live.cfg = SimpleNamespace(amp_bfloat16=True)
    live.register_buffer("mean", torch.zeros((), device=device))
    pipeline = CyclePipeline(live, torch.device(device), overlap=True)
    assert live.cfg.amp_bfloat16 and not pipeline.actor.cfg.amp_bfloat16

    @torch.no_grad()
    def learn():
        live.weight.add_(2)
        live.mean.add_(1)
        return {"updated": True}

    def collect():
        frozen = pipeline.actor
        row = frozen(torch.ones((1, 1), device=device)) + frozen.mean
        pipeline.pending.append((row, {}, None))

    try:
        with torch.no_grad():
            live.weight.fill_(1)
        for i in range(3):
            pipeline.snapshot(live)
            assert pipeline.run(learn, collect)["updated"]
            with pytest.raises(RuntimeError, match="Unpublished"):
                pipeline.snapshot(live)
            assert pipeline.pending.popleft()[0].item() == 1 + 3 * i
        assert pipeline.overlapped == (3 if device == "cuda" else 0)

        def partial():
            collect()
            raise RuntimeError("failed simulation")

        pipeline.deferred = 2
        with pytest.raises(RuntimeError, match="failed simulation"):
            pipeline.run(learn, partial)
        assert not pipeline.pending and not pipeline.deferred
    finally:
        pipeline.close()


def test_lagged_actor_resume_consumes_only_published_rows():
    """A cut between frozen rows must not spend the remaining actor on refill."""
    from embodichain.extensions.tasks.locomotion.tracking._training.collector import (
        TrackingCollector,
    )
    from embodichain.extensions.models.dynamics.rwm.robot_state import (
        unpack_robot_state,
    )

    config = dict(
        collections=35,
        checkpoint_every=0,
        eval_every=0,
        lagged_actor=True,
        execution=dict(compile_mode=None, overlap_collection=False),
        action_noise=0.0,
        deterministic_fraction=1.0,
    )
    actor = torch.nn.Linear(1, 1, bias=False)
    actor.cfg = SimpleNamespace(amp_bfloat16=False)
    torch.nn.init.ones_(actor.weight)
    policy = SimpleNamespace(actor=actor, update_actor_normalization=lambda obs: None)
    state = unpack_robot_state(torch.zeros(1, 20))
    rows = []
    end = torch.zeros(1, dtype=torch.bool)

    def step(action):
        after = dict(
            state=state, action=action, setpoint_action=action + 2, usable=~end
        )
        return None, action.flatten(), end, end, {"transition": after}

    env = SimpleNamespace(
        device=torch.device("cpu"),
        num_envs=1,
        curriculum=None,
        step=step,
        task=SimpleNamespace(cfg=SimpleNamespace(setpoint_history=True)),
        capture_transition_start=lambda: dict(state=state, frame=0, previous_action=0),
        policy_observation=lambda: torch.ones(1, 1),
    )
    replay = SimpleNamespace(
        extra_fields={"policy_action": None},
        append=lambda *args, extras, **kwargs: rows.append(
            float(extras["policy_action"])
        ),
    )
    practice = SimpleNamespace(
        deadline=float("inf"), needs_current_evidence=lambda i: False
    )

    @torch.no_grad()
    def advance():
        actor.weight.add_(1)
        return {}

    def build():
        collector = TrackingCollector(env, policy, replay, config, None, None)
        schedule = OnlineModelBasedSchedule(
            OnlineModelBasedScheduleCfg(
                warmup_updates=0, updates_per_collect=0.5, model_updates_per_cycle=1
            )
        )
        online = OnlineModelBasedLoop(
            schedule,
            collect=collector.collect,
            update_model=dict,
            update_policy=advance,
        )
        return TrackingPipeline(
            config, collector, online, None, practice, {"collect": 0.0}
        )

    initial = build()
    for _ in range(34):
        initial.step()
    assert initial.pending_collections == 1 and len(rows) == 34
    with pytest.raises(RuntimeError, match="unpublished"):
        initial.state_dict()
    initial.step()
    saved = initial.state_dict()
    assert saved["deferred"] == 1 and rows[-2:] == [19, 19]
    restored = build()
    restored.schedule.load_state_dict(initial.schedule.state_dict())
    with pytest.raises(ValueError, match="actor layout"):
        restored.load_state_dict(dict(saved, actor={}))
    restored.load_state_dict(saved)
    restored.online.prepare(1)
    restored.step()
    restored.step()
    assert rows[-3:] == [20, 19, 21]
    assert restored.state_dict() == dict(deferred=0, actor=None)
