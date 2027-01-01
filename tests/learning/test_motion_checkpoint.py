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

from copy import deepcopy
import json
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
    resume_identity,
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
            policy=dict(near_frames=0, critic_bins=0),
            wm=dict(drive_features=(), body_frame=False),
        ),
    )


@pytest.mark.parametrize("preset", ["supermimic", "xmimic_v2"])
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


def test_fixed_run_records_execution_switches_only_in_full_recipe(tmp_path):
    from embodichain.extensions.tasks.locomotion.tracking._training.session import (
        TrackingSession,
    )

    run = _run(
        "xmimic_v2",
        execution=dict(
            compile_mode=None, actor_geometry="batched", policy_cuda_graph=True
        ),
        eval_every=0,
    )
    session = Mock(
        output=tmp_path, config=run.config, workflow=run.config["workflow"], index=0
    )
    session._run_metadata.return_value = run
    # Read the actual durable recipe, stopping before physical collection.
    session.update.side_effect = RuntimeError("stop before collection")
    with pytest.raises(RuntimeError, match="stop before collection"):
        TrackingSession.run(session, target=1)
    saved = json.loads((tmp_path / "configs/train.json").read_text())
    assert compose(saved, tmp_path) == run.config
    state = run.snapshot({}, skipped=0, snapshots=[])
    assert state["schema"] == 8
    assert {"actor_geometry", "policy_cuda_graph"}.isdisjoint(
        state["config"]["workflow"]["execution"]
    )


@pytest.mark.parametrize(
    ("preset", "options"),
    [
        ("xmimic_v6", {}),
        ("blinkmimic", {}),
        ("supermimic", dict(method=dict(snapshots=dict(count=2)))),
        ("supermimic", dict(task_options=dict(task=dict(velocity_feedforward=0.25)))),
    ],
)
def test_schema_follows_components_even_for_a_modified_fixed_preset(preset, options):
    run = _run(preset, **options)
    state = run.snapshot({}, skipped=0, snapshots=[])
    assert state["schema"] == 9
    assert state["identity"] == run.identity and state["config"] == run.config


def test_schema9_migrates_legacy_actuator_limit_before_evaluation_and_resume(tmp_path):
    from embodichain.extensions.tasks.locomotion.tracking.evaluation.physical import (
        prepare_evaluation,
    )

    run = _run("blinkmimic")
    actor = torch.nn.Linear(1, 1, bias=False)
    state = deepcopy(run.fields())
    # Schema 9 stored the same limit in the bound recipe, both deployments,
    # the effective task and the sampler's private configuration.
    state["identity"]["gym"] = deepcopy(state["gym_config"])
    for options in (
        state["config"]["workflow"]["task_options"],
        deployment_options(state["gym_config"]),
        deployment_options(state["identity"]["gym"]),
        state["identity"]["task"],
    ):
        options["curriculum"]["physical_setpoint_clip"] = options.pop(
            "physical_setpoint_clip"
        )
    course = dict(kind="exam", physical_setpoint_clip=20.0)
    state.update(
        purpose="training",
        policy={"actor.weight": actor.weight.detach()},
        ema=torch.optim.swa_utils.AveragedModel(actor).state_dict(),
        trainer=dict(num_skipped_updates=0),
        practice=dict(snapshots=[]),
        course=dict(identity=(course, "unitree/g1")),
    )
    assert compose(state["config"], tmp_path) == run.config
    assert resume_identity(state["identity"]) == resume_identity(run.identity)
    path = tmp_path / "latest.pt"
    torch.save(state, path)
    loaded = load_evaluation_state(path)
    assert loaded["course"]["identity"] == (dict(kind="exam"), "unitree/g1")
    assert loaded["config"] == run.config
    assert loaded["identity"]["physical_setpoint_clip"] == 20.0
    options = prepare_evaluation(loaded["gym_config"])
    _, task = resolve_options(options)
    assert task.curriculum.kind == "none" and task.physical_setpoint_clip == 20.0
    course["physical_setpoint_clip"] = 21.0
    torch.save(state, path)
    with pytest.raises(ValueError, match="physical_setpoint_clip"):
        load_evaluation_state(path)


def test_curriculum_resume_checks_participants_before_modifying_learner(tmp_path):
    run = _run("supermimic", method=dict(bound_critic=True))
    practice = Practice(
        run.config["workflow"], SimpleNamespace(device="cpu", curriculum=None)
    )
    trainer, learner, sampler = Mock(), Mock(), Mock()
    trainer.state_dict.return_value = dict(
        policy={}, algorithm={}, num_updates=0, num_skipped_updates=0
    )
    learner.state_dict.return_value = dict(num_updates=0)
    sampler.state_dict.return_value = {}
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
        lessons=dict(practice=practice),
    )
    path = tmp_path / "latest.pt"
    session.checkpoint(path, run, best=None, training_s=0.0, invalid_transitions=0)
    state = torch.load(path, weights_only=True)
    assert state["schema"] == 9
    torch.save({k: v for k, v in state.items() if k != "practice"}, path)
    with pytest.raises(ValueError, match="curriculum components"):
        session.restore(path, run.identity)
    for slot in (sampler, trainer, learner):
        slot.load_state_dict.assert_not_called()
    del state["wm_source_digests"]
    torch.save(state, path)
    resumed = session.restore(path, run.identity)
    assert resumed.wm_source_digests == (None,)
