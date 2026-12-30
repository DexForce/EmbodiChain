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

"""Wire compatibility across fixed and curriculum tracking sessions."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from embodichain.extensions.tasks.locomotion.tracking._config import compose, deployment
from embodichain.extensions.tasks.locomotion.tracking._deployment import (
    deployment_options,
    resolve_options,
)
from embodichain.extensions.tasks.locomotion.tracking._storage.checkpoint import (
    RunMetadata,
    TrackingCheckpoints,
    TrackingStreams,
    load_evaluation_state,
)
from embodichain.extensions.tasks.locomotion.tracking._storage.identity import (
    canonical_recipe,
)
from embodichain.extensions.tasks.locomotion.tracking._training.learning.online import (
    TrainingClock,
)
from embodichain.extensions.tasks.locomotion.tracking._training.practice import Practice
from embodichain.learning.dynamics import (
    OnlineModelBasedSchedule,
    OnlineModelBasedScheduleCfg,
)


def _run(preset: str, **options) -> RunMetadata:
    path = "embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/env.g1.mujoco_warp.yaml"
    config = compose(
        dict(trainer=dict(gym_config=path), workflow=dict(preset=preset, **options)),
        Path.cwd(),
    )
    gym = deployment(config).gym
    profile, task = resolve_options(deployment_options(gym))
    flow = config["workflow"]
    schedule = OnlineModelBasedSchedule(
        OnlineModelBasedScheduleCfg(
            warmup_updates=0,
            updates_per_collect=flow["updates_per_collect"],
            model_updates_per_cycle=flow["wm_batches"],
            switch_seconds=flow.get("wm_switch_seconds", 0),
            later_model_updates=flow.get("wm_batches_after_switch", 0),
        )
    )
    return RunMetadata(
        method=preset,
        run_id="test",
        num_updates=0,
        config=config,
        gym_config=gym,
        execution={},
        wm_source_digests=(),
        schedule=schedule.state_dict(),
        identity=dict(
            training=canonical_recipe(config),
            corpus_digest=None,
            gym=gym,
            task=task.to_dict(),
            observation=dict(setpoint_history=False),
            clearance=profile.clearance,
            policy=dict(twin_critic=False, reflection=None),
            wm=dict(body_loss=0.0, body_links=(), semi_implicit=None),
        ),
    )


@pytest.mark.parametrize("preset", ["supermimic", "blinkmimic", "xmimic_v2"])
def test_fixed_exports_preserve_original_schema_and_expand_losslessly(preset, tmp_path):
    run = _run(preset)
    state = run.snapshot({}, skipped=0, snapshots=[])
    assert state["schema"] == 8
    assert state["schedule"]["config"].keys() == {
        "warmup_updates",
        "updates_per_collect",
        "model_updates_per_cycle",
    }
    flow = state["config"]["workflow"]
    assert set(flow["method"]) == {
        "world_model",
        "muon",
        "sampling",
        "symmetry",
        "augmentation",
        "lr_schedule",
        "ema",
    }
    assert set(flow["execution"]) == {
        "compile_mode",
        "fit_cuda_graph",
        "replay_cuda_graph",
        "optimizer_cuda_graph",
    }
    identity = state["identity"]
    assert identity["training"] == canonical_recipe(state["config"])
    assert not identity["policy"] and not identity["wm"] and not identity["observation"]
    assert "clearance" not in identity and "curriculum" not in identity["task"]
    assert "curriculum" in run.identity["task"]
    assert compose(state["config"], Path.cwd()) == run.config
    # Untagged policy-only exports from original schema 8 writers remain readable.
    del state["actor_source"]
    path = tmp_path / "policy.pt"
    torch.save(state, path)
    assert load_evaluation_state(path)["actor_source"] == "exported"
    torch.save(dict(state, practice={}), path)
    with pytest.raises(ValueError, match="Schema 8"):
        load_evaluation_state(path)


@pytest.mark.parametrize(
    ("preset", "options"),
    [
        ("mimicnow", {}),
        ("xmimic_v6", {}),
        ("blinkmimic_v2", {}),
        ("supermimic", dict(method=dict(archive=dict(share=0.15)))),
        ("supermimic", dict(task_options=dict(task=dict(velocity_feedforward=0.25)))),
    ],
)
def test_schema_follows_components_even_for_a_modified_fixed_preset(preset, options):
    run = _run(preset, **options)
    state = run.snapshot({}, skipped=0, snapshots=[])
    assert state["schema"] == 9
    assert state["identity"] == run.identity and state["config"] == run.config


def test_curriculum_resume_checks_participants_before_modifying_learner(tmp_path):
    run = _run(
        "supermimic",
        wm_switch_seconds=30,
        wm_batches_after_switch=2,
        lagged_actor=True,
        execution=dict(compile_mode=None),
    )
    clock = TrainingClock(0.0)
    practice = Practice(
        run.config["workflow"], SimpleNamespace(device="cpu", curriculum=None)
    )
    trainer, learner, sampler, pipeline = Mock(), Mock(), Mock(), Mock()
    trainer.state_dict.return_value = dict(
        policy={}, algorithm={}, num_updates=0, num_skipped_updates=0
    )
    learner.state_dict.return_value = dict(num_updates=0)
    sampler.state_dict.return_value = {}
    pipeline.state_dict.return_value = dict(deferred=0, actor=None)
    session = TrackingCheckpoints(
        trainer=trainer,
        learner=learner,
        sampler=sampler,
        ema=None,
        schedule=OnlineModelBasedSchedule(
            OnlineModelBasedScheduleCfg(**run.schedule["config"])
        ),
        streams=TrackingStreams(
            device=torch.device("cpu"),
            replay=torch.Generator(),
            imagination=torch.Generator(),
            paired={},
            environment_states=dict,
            get_generator=Mock(),
        ),
        lessons=dict(practice=practice, wall_clock=clock, pipeline=pipeline),
    )
    path = tmp_path / "latest.pt"
    session.checkpoint(path, run, best=None, training_s=0.0, invalid_transitions=0)
    state = torch.load(path, weights_only=True)
    assert state["schema"] == 9
    for field in ("practice", "wall_clock", "pipeline"):
        torch.save({k: v for k, v in state.items() if k != field}, path)
        with pytest.raises(ValueError, match="curriculum components"):
            session.restore(path, run.identity)
    for slot in (sampler, trainer, learner, pipeline):
        slot.load_state_dict.assert_not_called()
    # Original schema 9 saved neither ancestry nor an outstanding frozen actor.
    del state["pipeline"], state["wm_source_digests"]
    torch.save(state, path)
    resumed = session.restore(path, run.identity)
    assert resumed.wm_source_digests == (None,)
    assert clock.carried == state["wall_clock"]["elapsed"]
    pipeline.load_state_dict.assert_not_called()
