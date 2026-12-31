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

from copy import deepcopy
import json
from pathlib import Path

from embodichain.utils.utility import load_config

import pytest

from embodichain.extensions.tasks.locomotion.tracking._config import (
    compose,
    deployment,
    validate_recipe,
)
from embodichain.extensions.tasks.locomotion.tracking._deployment import (
    deployment_options,
    resolve_options,
)
from embodichain.extensions.tasks.locomotion.tracking._storage.identity import (
    canonical_recipe,
    fixed_metadata,
    motion_identity,
    resume_identity,
    training_digest,
    training_motion,
    verify_deployment,
    verify_motion,
)
from embodichain.extensions.tasks.locomotion.tracking._storage.checkpoint import (
    SCHEMA,
    TrackingCheckpoints,
    load_evaluation_state,
)

_ROOT = "embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking"


@pytest.mark.parametrize(
    "method", ["supermimic", "blinkmimic", "xmimic_v2", "xmimic_v6"]
)
def test_solver_selection_is_independent_of_profile_and_method(method):
    """Each robot keeps its controls and protocol when the solver changes."""

    selector = load_config(f"{_ROOT}/agents/{method}.yaml")
    shared_recipe = None
    for robot, dof in (("g1", 29), ("h1", 31), ("rp1", 28)):
        physical = None
        for solver in ("mujoco_warp", "dexuni"):
            selector["trainer"]["gym_config"] = f"{_ROOT}/env.{robot}.{solver}.yaml"
            config = compose(selector, Path.cwd())
            gym = deployment(config).gym
            physics = gym["physics_config"]
            assert gym["physics"] == "newton"
            assert gym["headless"] and gym["renderer"] == "no-render"
            assert gym["scene_node_capacity"] == 131071
            assert physics["solver_cfg"]["solver_type"] == solver
            assert physics["physics_dt"] * gym["env"][
                "sim_steps_per_control"
            ] == pytest.approx(0.02)
            assert physics["num_substeps"] == 4
            profile, _ = resolve_options(gym["env"]["extensions"]["motion_tracking"])
            assert len(profile.joint_names) == dof
            if physical is None:
                physical = gym["env"], gym["robot"]
            assert physical == (gym["env"], gym["robot"])
            if shared_recipe is None:
                shared_recipe = canonical_recipe(config)
            assert shared_recipe == canonical_recipe(config)


@pytest.mark.parametrize("robot", ["g1", "h1", "rp1"])
def test_supermimic_retains_original_schedule_and_observations(robot):
    """Lock down the SuperMimic baseline independently of compact method defaults."""
    config = compose(_load_recipe(f"supermimic.{robot}"), Path.cwd())
    validate_recipe(config, deployment(config).gym)
    flow = config["workflow"]
    assert (flow["collections"], flow["updates_per_collect"], flow["wm_batches"]) == (
        60000,
        0.4,
        10,
    )
    assert (
        flow["prefill_steps"],
        flow["learning_batch"],
        flow["wm_batch"],
        flow["horizon"],
    ) == (64, 4096, 2048, 32)
    method = flow["method"]
    wm = method["world_model"]
    assert wm["kind"] == "kinematic" and wm["hidden_dims"] == [2048] * 3
    assert wm["optimizer"]["learning_rate"] == 0.0002
    assert wm["optimizer"]["kwargs"]["betas"] == [0.9, 0.999]
    assert method["lr_schedule"]["counter"] == "collections"
    assert not method["ema"]["enabled"]
    assert not any(
        method["muon"][key]
        for key in ("actor_encoder", "actor_decoder", "critic", "world_model")
    )
    assert config["policy"]["cfg"]["latent_dim"] == 128

    gym = deployment(config).gym
    _, options = resolve_options(gym["env"]["extensions"]["motion_tracking"])
    assert options.reference_displacement and not options.xy_feedback
    assert not options.randomize_com_once and not options.full_reference_residual
    assert not options.reference_orientation_history
    assert (
        options.adaptive_sampling
        and options.domain_randomization
        and options.reset_noise
    )


@pytest.mark.parametrize("method", ["blinkmimic", "xmimic_v2", "supermimic"])
def test_component_can_own_complete_task_options(tmp_path, method):
    """The agent must not inspect an unexpanded deployment to select its settings."""
    import json

    source = _load_recipe(method + ".rp1")
    inline = deployment(compose(source, Path.cwd())).gym
    env = load_config(f"{_ROOT}/env.mujoco_warp.yaml")
    env["env"] = inline["env"]
    entry = {
        "id": inline["id"],
        "environment": {"component": "world.yaml"},
        "robot": inline["robot"],
        "sensor": [],
    }
    (tmp_path / "world.yaml").write_text(json.dumps(env))
    shared = tmp_path / "shared"
    shared.mkdir()
    target = shared / "deployment"
    target.write_text(json.dumps(entry))
    (tmp_path / "run.yaml").symlink_to(target)
    source["trainer"]["gym_config"] = "run.yaml"
    resolved = deployment(compose(source, tmp_path)).gym
    assert resolved["env"] == inline["env"]
    assert resolved["physics_config"] == inline["physics_config"]


@pytest.mark.parametrize(
    "owner,name", [("algorithm", "APG_ACTOR_CRITIC"), ("policy", "MOTION_TRACKING")]
)
def test_case_insensitive_recipe_validation_preserves_checkpoint_identity(owner, name):
    config = compose(_load_recipe("model_based.g1"), Path.cwd())
    block = config[owner]
    block["name"] = name
    original = deepcopy(config)
    saved_identity = canonical_recipe(config)
    resumed = deepcopy(config)
    resumed["workflow"]["collections"] = 20
    validate_recipe(resumed, deployment(resumed).gym)
    assert config == original
    original["workflow"]["collections"] = 20
    assert resumed == original
    assert canonical_recipe(resumed) == saved_identity
    resumed["workflow"]["eval_cap"] = 128
    assert canonical_recipe(resumed) != saved_identity
    assert saved_identity["algorithm"]["name"] == config["algorithm"]["name"]


@pytest.mark.parametrize("name", ["ppo", None, 1])
def test_recipe_validation_rejects_unsupported_algorithm_names(name):
    config = compose(_load_recipe("supermimic.g1"), Path.cwd())
    config["algorithm"]["name"] = name
    with pytest.raises(ValueError, match="requires algorithm.name='apg_actor_critic'"):
        validate_recipe(config, deployment(config).gym)


def test_scene_preserves_explicit_physics_and_named_rest_positions() -> None:
    from types import SimpleNamespace
    from embodichain.extensions.robots.motion import load_tracking_profile
    from embodichain.extensions.tasks.locomotion.tracking._scene import configure_scene
    from embodichain.extensions.tasks.locomotion.tracking._deployment import (
        TrackingOptions,
    )
    from embodichain.lab.sim.cfg import RobotCfg

    robot = RobotCfg.from_dict(
        dict(
            uid="robot",
            root_props={"fixed_base": False, "self_collision_enabled": True},
            attrs={"material_props": {"dynamic_friction": 0.83}},
            link_attrs={
                "foot": {
                    "link_names_expr": ["sole"],
                    "attrs": {"material_props": {"dynamic_friction": 0.7}},
                }
            },
        )
    )
    profile = load_tracking_profile("roboparty/rp1")
    configure_scene(
        SimpleNamespace(robot=robot),
        profile,
        TrackingOptions(),
    )
    assert robot.root_props.self_collision_enabled
    assert robot.attrs.material_props.dynamic_friction == 0.83
    assert set(robot.link_attrs) == {"foot"}
    assert robot.link_attrs["foot"].attrs.material_props.dynamic_friction == 0.7
    assert dict(zip(robot.init_qpos_joint_names, robot.init_qpos, strict=True)) == dict(
        zip(profile.joint_names, profile.rest, strict=True)
    )


def test_scene_rejects_changed_joint_targets_under_same_profile() -> None:
    """Changing the reference-relative convention must invalidate a saved policy."""
    from types import SimpleNamespace
    import torch
    from embodichain.extensions.robots.motion import load_tracking_profile
    from embodichain.extensions.tasks.locomotion.tracking._storage.identity import (
        identity,
    )
    from embodichain.extensions.tasks.locomotion.tracking._task import MotionTrackingCfg

    profile = load_tracking_profile("unitree/g1")
    task = SimpleNamespace(
        cfg=MotionTrackingCfg(),
        reference_displacement=True,
        reference_orientation_history=False,
        xy_feedback=False,
        reference_weight=torch.tensor(profile.reference_weights(False)),
    )
    env = SimpleNamespace(
        profile=profile,
        names=profile.joint_names,
        rest=torch.tensor(profile.rest),
        scale=torch.tensor(profile.scale),
        motion=SimpleNamespace(content_digest="dance"),
        step_dt=0.02,
        solver_steps=4,
        task=task,
        urdf="<robot/>",
    )
    saved = {"identity": identity(env)}
    for key in (
        "velocity_feedforward",
        "setpoint_history",
        "critic_root_error",
        "reference_heading_preview",
    ):
        del saved["identity"]["observation"][key]
    env.motion.content_digest = "walk"
    verify_deployment(saved, identity(env))
    task.cfg.reference_heading_preview = True
    with pytest.raises(ValueError, match="controls differ"):
        verify_deployment(saved, identity(env))
    task.cfg.reference_heading_preview = False
    task.cfg.velocity_feedforward = 0.25
    with pytest.raises(ValueError, match="controls differ"):
        verify_deployment(saved, identity(env))
    task.cfg.velocity_feedforward = 0.0
    original = profile.clearance["left_leg"][0][-1]
    profile.clearance["left_leg"][0][-1] += 0.02
    with pytest.raises(ValueError, match="controls differ"):
        verify_deployment(saved, identity(env))
    profile.clearance["left_leg"][0][-1] = original
    env.scale *= 2
    with pytest.raises(ValueError, match="controls differ"):
        verify_deployment(saved, identity(env))
    env.scale /= 2
    profile.absolute_joints = ()
    task.reference_weight = torch.tensor(profile.reference_weights(False))
    with pytest.raises(ValueError, match="controls differ"):
        verify_deployment(saved, identity(env))


@pytest.mark.parametrize("saved_digest", ["motion-v1:old", None])
def test_motion_checkpoint_mismatch_precedes_learning_state_restore(
    tmp_path, saved_digest
):
    from unittest.mock import Mock
    import torch

    participants = {
        key: Mock() for key in ("trainer", "learner", "schedule", "sampler", "streams")
    }
    checkpoints = TrackingCheckpoints(ema=None, **participants)
    current = {"motion": {"content_digest": "motion-v1:current"}}
    saved_motion = {} if saved_digest is None else {"content_digest": saved_digest}
    path = tmp_path / "checkpoint.pt"
    torch.save({"schema": SCHEMA, "identity": {"motion": saved_motion}}, path)
    with pytest.raises(ValueError, match="task identity differs"):
        checkpoints.restore(path, current)
    for owner in participants.values():
        assert owner.mock_calls == []


def test_scored_checkpoint_identifies_loaded_weights_during_atomic_replacement(
    tmp_path,
):
    import hashlib
    import torch
    from embodichain.extensions.tasks.locomotion.tracking.evaluation.rollout import (
        load_scored_checkpoint,
    )

    latest, new = tmp_path / "latest.pt", tmp_path / "next.pt"
    torch.save({"actor": torch.tensor([1])}, latest)
    torch.save({"actor": torch.tensor([2])}, new)
    expected = hashlib.sha256(latest.read_bytes()).hexdigest()

    def load(path):
        state = torch.load(path, weights_only=True, mmap=True)
        new.replace(latest)
        return state

    state, digest = load_scored_checkpoint(latest, load)
    assert state["actor"].item() == 1 and digest == expected


def test_full_checkpoint_inference_uses_averaged_actor_and_rejects_old_schema(
    tmp_path, monkeypatch
):
    """Scoring latest.pt and a numbered snapshot must select the same actor."""
    import torch

    path = tmp_path / "latest.pt"
    actor = torch.nn.Linear(1, 1)
    actor.register_buffer("count", torch.tensor(8))
    ema = torch.optim.swa_utils.AveragedModel(actor, use_buffers=True)
    ema.update_parameters(actor)
    state = dict(
        schema=SCHEMA,
        purpose="training",
        method="blinkmimic",
        run_id="a",
        num_updates=1,
        schedule={"iterations": 3},
        identity={},
        gym_config={},
        trainer={"num_skipped_updates": 0},
        policy={
            "actor.weight": torch.zeros(1, 1),
            "actor.bias": torch.zeros(1),
            "actor.count": torch.tensor(2),
            "critic.weight": torch.ones(1),
        },
        ema=ema.state_dict(),
    )
    # A self-contained schema 8 recipe keeps its original EMA-only export,
    # even when the current preset of the same name uses snapshots.
    # Rebuild the old, fixed learning configuration from the common defaults.
    config = compose(
        dict(
            trainer=_load_recipe("blinkmimic.g1")["trainer"],
            policy=dict(cfg=dict(latent_dim=32)),
            algorithm=dict(cfg=dict(optimizer=dict(learning_rate=0.0016))),
            workflow=dict(
                source_preset="blinkmimic",
                learning_batch=2048,
                wm_batches=5,
                method=dict(ema=dict(enabled=True, decay=0.995, evaluation="ema")),
            ),
        ),
        tmp_path,
    )
    state["config"] = compose(config, tmp_path)
    assert state["config"] == config
    state["identity"]["training"] = canonical_recipe(state["config"])
    torch.save(state, path)
    policy = load_evaluation_state(path)["policy"]
    torch.testing.assert_close(policy["actor.weight"], actor.weight)
    assert policy["actor.count"] == 8 and policy["critic.weight"] == 1
    assert torch.load(path, weights_only=True)["policy"]["actor.count"] == 2
    tampered = deepcopy(state)
    tampered["config"]["workflow"]["method"]["ema"]["evaluation"] = "live"
    for purpose in ("training", "evaluation"):
        torch.save(dict(tampered, purpose=purpose), path)
        with pytest.raises(ValueError, match="learning configuration"):
            load_evaluation_state(path)
    torch.save({k: v for k, v in state.items() if k != "ema"}, path)
    with pytest.raises(ValueError, match="Averaged actor"):
        load_evaluation_state(path)
    for missing in ("module.bias", "module.count"):
        torch.save(
            dict(state, ema={k: v for k, v in state["ema"].items() if k != missing}),
            path,
        )
        with pytest.raises(ValueError, match="Averaged actor"):
            load_evaluation_state(path)
    from embodichain.extensions.tasks.locomotion.tracking.evaluation.runner import (
        evaluate,
    )
    from embodichain.extensions.tasks.locomotion.tracking.evaluation import physical

    state["gym_config"] = {
        "id": "MotionTrackingRL-v1",
        "physics_config": {},
        "env": {"extensions": {"motion_tracking": {"profile": "unitree/g1"}}},
    }
    state["identity"].update(
        policy={}, wm={}, motion={"names": ["walk"], "content_digest": "test"}
    )
    torch.save(state, path)
    with pytest.raises(ValueError, match="UnitreeG1.*DexforceH1"):
        evaluate(path, tmp_path / "mismatch.json", expected_robot="DexforceH1")

    def replay(*args, state, **kwargs):
        return {"identity": {}, "count": state["policy"]["actor.count"].item()}

    monkeypatch.setattr(physical, "evaluate", replay)
    for source, count in (("live", 2), ("ema", 8)):
        output = tmp_path / f"{source}.json"
        evaluate(path, output, actor=source)
        report = json.loads(output.read_text())
        assert (report["actor_source"], report["count"]) == (source, count)
    torch.save(dict(state, schema=SCHEMA - 1), path)
    with pytest.raises(ValueError, match="self-contained"):
        load_evaluation_state(path)


@pytest.fixture
def early_schema8(tmp_path):
    """Reproduce the pre-corpus G1 layout written by #1468 (bb6464765)."""
    import numpy as np
    from embodichain.data_pipeline.datasets.motion import MotionLibrary

    config = compose(_load_recipe("supermimic.g1"), tmp_path)
    gym = deployment(config).gym
    profile, task = resolve_options(deployment_options(gym))
    joints = profile.joint_names
    pos = np.zeros((2, 7 + len(joints)), np.float32)
    pos[:, 6] = 1
    motion = MotionLibrary(pos, np.zeros_like(pos[:, 1:]), [2], ["walk"], joints, 50)
    current = dict(
        gym=gym,
        task=task.to_dict(),
        joints=joints,
        motion=motion_identity(motion),
        training=canonical_recipe(config),
        corpus_digest=None,
    )
    current["task"].pop("compile_mode")
    original = fixed_metadata(config, gym, current)
    saved, config = original["identity"], original["config"]
    del saved["corpus_digest"]
    # The resolver filled only the task copy, not either persisted Gym config.
    del deployment_options(saved["gym"])["motion_path"]
    saved["gym"]["robot"]["fpath"] = "LAFAN1G1/robot/g1_29dof_rev_1_0.urdf"
    for field in ("clusters", "failure_fraction"):
        del saved["task"]["sampler"][field]
    snapshot = dict(
        schema=8,
        purpose="evaluation",
        config=config,
        identity=saved,
        gym_config=deepcopy(saved["gym"]),
        method="supermimic",
        run_id="early",
        schedule=dict(iterations=3, policy_updates=1, model_updates=10),
        policy={},
        num_updates=1,
    )
    return snapshot, motion, current


def test_early_schema8_policy_keeps_motion_and_joint_checks(tmp_path, early_schema8):
    import torch

    snapshot, motion, current = early_schema8
    path = tmp_path / "last.pt"
    torch.save(snapshot, path)
    state = load_evaluation_state(path)
    gym = state["gym_config"]
    _, task = resolve_options(deployment_options(gym))
    assert task.motion_path == "LAFAN1G1/motion.npz"
    assert gym["robot"]["fpath"] == current["gym"]["robot"]["fpath"]
    expected = training_motion(state)
    verify_motion(motion, expected)
    motion.content_digest = "changed-qvel"
    with pytest.raises(ValueError, match="(?i)motion"):
        verify_motion(motion, expected)
    with pytest.raises(ValueError, match="controls differ"):
        verify_deployment(state, {"joints": current["joints"][::-1]})


@pytest.mark.parametrize("in_identity", [False, True])
def test_early_schema8_rejects_conflicting_archive(
    tmp_path, early_schema8, in_identity
):
    import torch

    snapshot, _, _ = early_schema8
    gym = snapshot["identity"]["gym"] if in_identity else snapshot["gym_config"]
    deployment_options(gym)["motion_path"] = "other/motion.npz"
    path = tmp_path / "last.pt"
    torch.save(snapshot, path)
    with pytest.raises(ValueError, match="motion path"):
        load_evaluation_state(path)


def test_early_schema8_resume_restores_only_matching_runs(tmp_path, early_schema8):
    from unittest.mock import Mock
    import torch
    from embodichain.data_pipeline.datasets.motion import MotionStartSampler
    from embodichain.learning.checkpoint import capture_rng

    snapshot, motion, current = early_schema8
    sampler = MotionStartSampler(motion)
    old = sampler.state_dict()
    old["config"] = snapshot["identity"]["task"]["sampler"].copy()
    old["visits"].fill_(7)
    state = dict(
        snapshot,
        purpose="training",
        trainer=dict(num_updates=1, num_skipped_updates=0),
        model=dict(num_updates=10),
        algorithm={},
        sampler=old,
        simulation={},
        rng=capture_rng(motion.device),
        best=None,
        training_s=1.0,
        invalid_transitions=0,
    )
    path = tmp_path / "latest.pt"
    torch.save(state, path)
    checkpoints = TrackingCheckpoints(
        trainer=Mock(),
        learner=Mock(),
        schedule=Mock(),
        sampler=sampler,
        ema=None,
        streams=Mock(device=motion.device),
    )
    for changed in (
        dict(current, joints=current["joints"][::-1]),
        dict(current, motion=dict(current["motion"], content_digest="changed-qvel")),
    ):
        with pytest.raises(ValueError, match="identity"):
            checkpoints.restore(path, changed)
    assert not sampler.visits.any()
    assert checkpoints.restore(path, current).run_id == "early"
    assert sampler.visits.item() == 7


def _load_recipe(recipe: str) -> dict:
    preset, robot = recipe.split(".")
    data = load_config(f"{_ROOT}/agents/{preset}.yaml")
    data["trainer"]["gym_config"] = f"{_ROOT}/env.{robot}.mujoco_warp.yaml"
    return data


@pytest.mark.parametrize(
    "recipe",
    ["supermimic.g1", "supermimic.h1", "xmimic_v2.g1", "blinkmimic.h1"],
)
def test_training_recipe_roundtrip_and_rejected_nested_workflow(recipe):
    """An expanded run config must resolve to the same physical deployment."""
    import json

    selector = _load_recipe(recipe)
    expanded = compose(selector, Path.cwd())
    actual = compose(json.loads(json.dumps(expanded)), Path.cwd())
    for source in (selector, expanded):
        with pytest.raises(ValueError, match="seed"):
            compose(dict(source, seed=1234), Path.cwd())
    assert deployment(actual).gym == deployment(expanded).gym
    assert canonical_recipe(actual) == canonical_recipe(expanded)
    assert "preset" not in actual["workflow"]
    actual["workflow"]["source_preset"] = "blinkmimic"
    renamed = compose(actual, Path.cwd())
    assert deployment(renamed).gym == deployment(expanded).gym
    assert canonical_recipe(renamed) == canonical_recipe(expanded)
    actual["workflow"]["preset"] = "xmimic_v2"
    with pytest.raises(ValueError, match="workflow.source_preset"):
        compose(actual, Path.cwd())
    selector["trainer"]["workflow"] = selector.pop("workflow")
    with pytest.raises(ValueError, match="top-level workflow"):
        compose(selector, Path.cwd())


@pytest.mark.parametrize("recipe", ["blinkmimic.g1", "xmimic_v2.h1"])
def test_compact_optional_workflow_fields(recipe):
    """Optional clip and evaluation controls share the full recipe schema."""
    selector = _load_recipe(recipe)
    clips = ["walk1_subject1"]
    selector["workflow"].update(clips=clips, eval_cap=32)
    config = compose(selector, Path.cwd())
    options = deployment(config).gym["env"]["extensions"]["motion_tracking"]
    validate_recipe(config, deployment(config).gym)
    assert options["clips"] == clips and config["workflow"]["eval_cap"] == 32
    selector["workflow"]["eval_caps"] = 32
    with pytest.raises(ValueError, match="eval_caps"):
        compose(selector, Path.cwd())


def test_prefill_tracks_deployed_history_and_world_model_horizon() -> None:
    config = compose(_load_recipe("supermimic.rp1"), Path.cwd())
    gym = deployment(config).gym
    settings = gym["env"]["extensions"]["motion_tracking"]
    config["workflow"].update(buffer_steps=8, prefill_steps=4, wm_horizon=4)
    settings["task"] = {"history_steps": 4}
    validate_recipe(config, gym)
    settings["task"]["history_steps"] = 5
    with pytest.raises(ValueError, match="replay window"):
        validate_recipe(config, gym)
    settings["task"]["history_steps"] = 3
    config["workflow"]["wm_horizon"] = 5
    with pytest.raises(ValueError, match="replay window"):
        validate_recipe(config, gym)


def test_resume_compares_effective_learning_and_control_settings(tmp_path, monkeypatch):
    config = compose(_load_recipe("blinkmimic.g1"), tmp_path)
    controls = dict(
        velocity_feedforward=0.0,
        setpoint_history=False,
        critic_root_error=False,
        imagined_contact_weight=0.0,
        imagined_contact_height=0.045,
    )
    current = dict(
        training=canonical_recipe(config),
        task=dict(task=controls),
        observation=controls,
    )
    saved = deepcopy(current)
    saved["task"]["task"].clear()
    cfg = saved["training"]["algorithm"]["cfg"]
    del cfg["actor_spike_scale"], cfg["actor_spike_window"], cfg["critic_target_tau"]
    method = saved["training"]["workflow"]["method"]
    del (
        method["actor_cost"]["progress_weight"],
        method["actor_cost"]["progress_steps"],
        method["actor_cost"]["progress_speed_scale"],
        method["adjoint_clip"],
        method["adjoint_clip_mode"],
        method["action_adjoint_rms_clip"],
        method["ema"]["start_seconds"],
        method["ema"]["half_life_seconds"],
    )
    assert resume_identity(current) == resume_identity(saved)
    assert "actor_spike_window" in current["training"]["algorithm"]["cfg"]
    for block, key in (
        (controls, "critic_root_error"),
        (controls, "imagined_contact_weight"),
        (current["training"]["workflow"], "wm_staged_batches"),
        (current["training"]["workflow"]["method"]["ema"], "start_seconds"),
        (current["training"]["workflow"]["method"]["actor_cost"], "progress_weight"),
        (current["training"]["workflow"]["method"], "action_adjoint_rms_clip"),
        (current["training"]["algorithm"]["cfg"], "critic_target_tau"),
        (current["training"]["algorithm"]["cfg"], "actor_spike_scale"),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(block, key, 1)
            assert resume_identity(current) != resume_identity(saved)


def test_adjoint_clipping_identity_preserves_legacy_median_and_separates_rms():
    recipe = _load_recipe("supermimic.g1")
    recipe["workflow"]["method"] = dict(adjoint_clip=2.0)
    config = compose(recipe, Path.cwd())
    current = dict(training=canonical_recipe(config))
    old = deepcopy(current)
    legacy = old["training"]["workflow"]["method"]
    assert legacy.pop("adjoint_clip_mode") == "median"
    assert legacy.pop("action_adjoint_rms_clip") == 0
    assert resume_identity(old) == resume_identity(current)
    config["workflow"]["method"]["adjoint_clip_mode"] = "rms"
    assert resume_identity(old) != resume_identity(
        dict(training=canonical_recipe(config))
    )


def test_adjoint_clipping_rejects_ambiguous_or_invalid_rules():
    recipe = _load_recipe("xmimic_v6.g1")
    config = compose(recipe, Path.cwd())
    method = config["workflow"]["method"]
    assert method["adjoint_clip_mode"] == "rms"
    assert method["adjoint_clip"] == 2
    assert method["action_adjoint_rms_clip"] == 3
    gym = deployment(config).gym
    validate_recipe(config, gym)
    for key, value in (
        ("adjoint_clip", -1),
        ("adjoint_clip_mode", "mean"),
        ("action_adjoint_rms_clip", -1),
    ):
        invalid = deepcopy(config)
        invalid["workflow"]["method"][key] = value
        with pytest.raises(ValueError, match=key):
            validate_recipe(invalid, gym)
    config["workflow"]["action_adjoint_max_norm"] = 1.0
    with pytest.raises(ValueError, match="action_adjoint_max_norm"):
        validate_recipe(config, gym)


def test_equivalent_optimizer_and_inactive_multiplier_share_curve_identity(tmp_path):
    def resolved(beta, start, final_fraction):
        cfg = _load_recipe("supermimic.g1")
        cfg["workflow"]["method"] = {
            "world_model": {"optimizer": {"kwargs": {"betas": [beta, 0.95]}}},
            "lr_schedule": {
                "actor_multiplier": {"start": start, "final_fraction": final_fraction}
            },
        }
        return compose(cfg, tmp_path)

    def signature(config):
        key = canonical_recipe(config)
        return key, training_digest(dict(training=key, policy=config["policy"], wm={}))

    original = resolved(0, 0, 1.0)
    equivalent = resolved(0.0, 100, 1.0)
    assert signature(original) == signature(equivalent)
    assert signature(original) != signature(resolved(0.0, 100, 0.5))


@pytest.mark.parametrize("method", ["supermimic", "blinkmimic", "xmimic_v2"])
def test_corpus_reset_controls_are_independent_of_recipe_and_robot(tmp_path, method):
    def select(*, sampling, evaluation):
        manifest = dict(
            preset="unrelated",
            sampling=sampling,
            evaluation=evaluation,
            sources={"train": {"gait": {}}},
            train={
                "content_digest": "test",
                "candidate_digest": "test",
                "clips": [
                    {
                        "name": "walk",
                        "source": "gait",
                        "group": "take",
                        "frames": 12,
                        "pose_sha256": "hash",
                    }
                ],
            },
        )
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    for robot in ("g1", "h1", "rp1"):
        recipe = _load_recipe(f"{method}.{robot}")
        baseline = compose(recipe, tmp_path)
        original = deployment(baseline).gym["env"]["extensions"]
        _, defaults = resolve_options(original["motion_tracking"])
        assert defaults.sampler.clusters == 0
        assert defaults.sampler.failure_fraction == (
            0.3 if method == "blinkmimic" else 0
        )
        assert defaults.motion_path == f"LAFAN1{robot.upper()}/motion.npz"
        recipe["workflow"]["corpus"] = "./"
        config = compose(recipe, tmp_path)
        assert config["workflow"]["corpus"] == str(tmp_path)
        select(sampling={}, evaluation="deployment")
        regression = deployment(config).gym["env"]["extensions"]
        _, settings = resolve_options(regression["motion_tracking"])
        assert settings.sampler == defaults.sampler
        assert regression.get("motion_evaluation") == original.get("motion_evaluation")
        select(sampling=dict(clusters=24, failure_fraction=0.3), evaluation="full_clip")
        extensions = deployment(config).gym["env"]["extensions"]
        _, mixed = resolve_options(extensions["motion_tracking"])
        assert mixed.motion_path == str(tmp_path / "train/motion.npz")
        assert mixed.adaptive_sampling and mixed.sampler.clusters == 24
        assert mixed.sampler.failure_fraction == 0.3
        assert "motion_evaluation" not in extensions
        assert canonical_recipe(config) == canonical_recipe(baseline)
    recipe["workflow"]["task_options"] = {"sampler": {"failure_fraction": 0.0}}
    options = deployment(compose(recipe, tmp_path)).gym["env"]["extensions"][
        "motion_tracking"
    ]
    assert options["sampler"] == {"clusters": 24, "failure_fraction": 0.0}
    recipe["workflow"]["clips"] = ["only-one"]
    with pytest.raises(ValueError, match="complete clip selection"):
        deployment(compose(recipe, tmp_path))


def test_generalization_reports_each_source_including_early_terminations():
    from embodichain.extensions.tasks.locomotion.tracking.evaluation.metrics import (
        by_source,
    )

    good = dict(
        complete=True,
        measured_steps=50,
        tracking_rmse={"root_pos": 0.1, "body_pos": 0.04},
        coverage=1.0,
        normalized_return=0.9,
        end_reasons=["reference_end"],
    )
    early = dict(
        complete=False,
        measured_steps=5,
        tracking_rmse={"root_pos": 0.3, "body_pos": 0.12},
        coverage=0.1,
        normalized_return=0.05,
        end_reasons=["height"],
    )
    groups = by_source(
        [
            dict(clip="opaque", **good),
            dict(clip="ground/b", **early),
            dict(clip="dance/c", **good),
        ],
        {"opaque": "ground", "ground/b": "ground", "dance/c": "dance"},
    )
    assert groups["dance"]["success_rate"] == 1
    assert groups["ground"]["success_rate"] == 0.5
    assert groups["ground"]["root_pos_rmse_m"] == pytest.approx(0.2)
    assert groups["ground"]["body_pos_rmse_m"] == pytest.approx(0.08)


@pytest.fixture
def paired_motion(tmp_path):
    from embodichain.data_pipeline.datasets.motion import MotionLibrary, build_corpus
    import numpy as np

    for i, name in enumerate(("a", "b", "c")):
        pos = np.zeros((2, 8), np.float32)
        pos[:, 0] = i
        pos[:, 6] = 1
        MotionLibrary(pos, np.zeros((2, 7)), [2], [name], ["q"], 50).save_npz(
            tmp_path / f"{name}.npz"
        )
    for key in ("b", "c"):
        build_corpus(
            dict(
                train={"same": {"path": "a.npz"}},
                heldout={"other": {"path": f"{key}.npz"}},
            ),
            tmp_path,
            tmp_path / key,
            ("q",),
        )
    recipe = _load_recipe("blinkmimic.h1")
    gym = deployment(compose(recipe, tmp_path)).gym
    gym["env"]["extensions"]["motion_evaluation"] = "absent.yaml"
    path = tmp_path / "gym.json"
    path.write_text(json.dumps(gym))
    recipe["trainer"]["gym_config"] = str(path)
    recipe["workflow"]["corpus"] = "b"
    config = compose(recipe, tmp_path)
    resolved = deployment(config)
    assert "motion_evaluation" not in resolved.gym["env"]["extensions"]
    corpus = resolved.corpus
    state = dict(
        purpose="training",
        config=config,
        gym_config=resolved.gym,
        identity=dict(
            joints=("q",),
            corpus_digest=corpus.digest,
            motion=dict(
                names=corpus.train.names, content_digest=corpus.train.content_digest
            ),
        ),
    )
    (tmp_path / "checkpoint").touch()
    return corpus, state


def test_relocated_corpus_preserves_resume_identity(
    tmp_path, monkeypatch, paired_motion
):
    import shutil
    from types import SimpleNamespace
    from embodichain.data_pipeline.datasets.motion import MotionLibrary
    from embodichain.extensions.tasks.locomotion.tracking._storage import identity

    original, state = paired_motion
    monkeypatch.setattr(identity, "identity", lambda _: {"joints": ("q",)})

    def resolve(root):
        config = deepcopy(state["config"])
        config["workflow"]["corpus"] = str(root)
        gym, corpus = deployment(config)
        options = deployment_options(gym)
        profile, task = resolve_options(options)
        motion = MotionLibrary.from_npz(
            task.motion_path, ["q"], quaternion_order="xyzw"
        )
        corpus.train.verify(motion.content_digest, motion.names)
        env = SimpleNamespace(profile=profile, motion_cfg=task, motion=motion)
        result = identity.training_identity(
            env,
            gym,
            config,
            corpus_digest=corpus.digest,
            reflection=None,
            model={},
            policy={},
        )
        assert options["motion_path"] == task.motion_path == str(corpus.train.path)
        return result

    before = resolve(tmp_path / "b")
    moved = tmp_path / "moved"
    shutil.move(tmp_path / "b", moved)
    after = resolve(moved)
    # Both locators are mandatory for pre-refactor schema 8 readers.
    assert identity.resume_identity(before) == identity.resume_identity(after)
    assert before["task"]["motion_path"] == str(original.train.path)
    assert deployment_options(before["gym"])["motion_path"] == str(original.train.path)
    assert after["task"]["motion_path"] == str(moved / "train" / "motion.npz")
    # Also read interim schema 8 checkpoints that omitted these locators.
    stripped = identity.resume_identity(before)
    assert "motion_path" not in stripped["task"]
    assert "motion_path" not in deployment_options(stripped["gym"])
    assert identity.resume_identity(stripped) == identity.resume_identity(after)
    # Same training split, different held-out clips.
    different = resolve(tmp_path / "c")
    assert identity.resume_identity(different) != identity.resume_identity(after)


def test_imported_world_model_sources_survive_policy_export(
    tmp_path, monkeypatch, paired_motion
):
    from types import SimpleNamespace
    import torch
    from embodichain.extensions.tasks.locomotion.tracking import workflow
    from embodichain.extensions.tasks.locomotion.tracking._training import session
    from embodichain.extensions.tasks.locomotion.tracking.evaluation import (
        physical,
        runner,
    )

    corpus, state = paired_motion
    weights = torch.nn.Linear(1, 1).state_dict()

    class Session(session.TrackingSession):
        def __init__(self, config, resolved, directory, *, resume):
            self.model = torch.nn.Linear(1, 1)
            self.env = SimpleNamespace(device="cpu")
            self.config, self.gym_config = config, resolved.gym
            self.identity = dict(
                state["identity"], training=canonical_recipe(config), wm={}, policy={}
            )
            self.method, self.run_id = "supermimic", "run"
            self.trainer = SimpleNamespace(num_updates=1, num_skipped_updates=0)
            self.practice = SimpleNamespace(snapshots=SimpleNamespace(state_dict=list))
            self.schedule = SimpleNamespace(state_dict=lambda: {"iterations": 1})
            self.execution_report = self.evaluation_weights = dict

        def run(self, **kwargs):
            torch.testing.assert_close(self.model.state_dict(), weights)
            return self.snapshot()

        def close(self):
            pass

    monkeypatch.setattr(session, "TrackingSession", Session)
    monkeypatch.setattr(
        physical, "evaluate", lambda *a, **kw: dict(clips=[], identity={})
    )

    def generalization(checkpoint, snapshot):
        torch.save(snapshot, checkpoint)
        return runner.evaluate(
            checkpoint, tmp_path / "result.json", generalization=tmp_path / "b"
        )["generalization"]

    def evaluate(name, **source):
        checkpoint = tmp_path / f"{name}.pt"
        torch.save(source, checkpoint)
        snapshot = workflow.train(
            _load_recipe("model_based_fixed_wm.g1"),
            config_path=tmp_path / "agent.yaml",
            output=tmp_path / name,
            corpus=tmp_path / "b",
            wm_checkpoint=checkpoint,
        )
        # Evaluation must not need the source checkpoint again.
        return generalization(checkpoint, snapshot)

    heldout = corpus.heldout.content_digest
    with pytest.raises(ValueError, match="world model.*held-out"):
        evaluate(
            "direct",
            model={"model": weights},
            identity={"motion": {"content_digest": heldout}},
        )
    with pytest.raises(ValueError, match="world model.*held-out"):
        evaluate(
            "indirect",
            model={"model": weights},
            identity=state["identity"],
            wm_source_digests=(heldout, None),
        )
    # Legacy online runs lost their initialization path after --resume.
    resumed = dict(state, model={"model": weights})
    assert not resumed["config"]["workflow"].get("wm_checkpoint")
    legacy = Session(
        state["config"], deployment(state["config"]), tmp_path, resume=None
    )
    legacy.wm_source_digests = ()
    export = legacy.snapshot()
    del export["wm_source_digests"]
    direct = generalization(tmp_path / "legacy-policy.pt", export)
    assert direct["wm_source_digests"] == [None]
    assert not direct["wm_provenance_complete"]
    report = evaluate("resumed", **resumed)
    assert report["wm_source_digests"] == [None, corpus.train.content_digest]
    assert not report["wm_provenance_complete"]
    fresh = evaluate("fresh", **resumed, wm_source_digests=())
    assert fresh["wm_provenance_complete"]
    assert fresh["wm_source_digests"] == [corpus.train.content_digest]
    unknown = evaluate("legacy", learner={"model": weights})
    assert not unknown["wm_provenance_complete"]
    known = evaluate(
        "standalone",
        learner={"model": weights},
        identity={"motion": corpus.train.content_digest},
    )
    assert known["wm_provenance_complete"]
    assert known["wm_source_digests"] == [corpus.train.content_digest]


@pytest.mark.parametrize("frozen", [False, True])
def test_default_evaluation_checks_loaded_training_split(
    tmp_path, monkeypatch, paired_motion, frozen
):
    from itertools import count
    from types import SimpleNamespace
    from embodichain.extensions.tasks.locomotion.tracking.evaluation import (
        physical,
        prediction,
        runner,
    )
    from embodichain.data_pipeline.datasets.motion import MotionLibrary

    corpus, state = paired_motion
    library = MotionLibrary.from_npz(corpus.train.path, ["q"], quaternion_order="xyzw")
    simulated = SimpleNamespace(
        motion=library, device="cpu", close=lambda: None, reset=lambda **kw: None
    )

    class ScoringStarted(Exception):
        pass

    def start_scoring(*args, **kwargs):
        raise ScoringStarted

    attempts = count()

    def score_training(**kwargs):
        output = tmp_path / f"result-{next(attempts)}"
        if frozen:
            prediction.evaluate_world_model(
                tmp_path / "checkpoint",
                output=output,
                control="policy",
                num_envs=1,
                collect_steps=64,
                batch_size=1,
                horizons=[1],
                seed=0,
                **kwargs,
            )
        else:
            runner.evaluate(tmp_path / "checkpoint", output, num_envs=1, **kwargs)

    monkeypatch.setattr(
        prediction if frozen else runner,
        "load_evaluation_state",
        lambda _: deepcopy(state),
    )
    monkeypatch.setattr(
        prediction if frozen else physical,
        "identity",
        lambda env: {"motion": env.motion.content_digest},
    )
    if frozen:
        monkeypatch.setattr(prediction, "build_measured_env", lambda *a: simulated)
        monkeypatch.setattr(prediction, "load_prediction", start_scoring)
    else:
        monkeypatch.setattr(physical, "config_to_cfg", lambda _: SimpleNamespace())
        monkeypatch.setattr(physical, "build_env", lambda *a, **kw: simulated)
        monkeypatch.setattr(physical, "write_run_metadata", start_scoring)
    with pytest.raises(ScoringStarted):
        score_training()
    monkeypatch.setattr(library, "names", ("renamed",))
    with pytest.raises(ValueError, match="Motion corpus split"):
        score_training()
    monkeypatch.setattr(library, "names", corpus.train.names)
    monkeypatch.setattr(library, "content_digest", "changed-qvel")
    with pytest.raises(ValueError, match="Motion corpus split"):
        score_training()
    with pytest.raises(ScoringStarted):
        score_training(motion_path=tmp_path / "c.npz")


def test_generalization_requires_both_archives_of_paired_corpus(
    tmp_path, monkeypatch, paired_motion
):
    import numpy as np
    from embodichain.extensions.tasks.locomotion.tracking.evaluation import (
        physical,
        runner,
    )

    corpus, state = paired_motion
    monkeypatch.setattr(runner, "load_evaluation_state", lambda _: state)
    with pytest.raises(ValueError, match="paired training corpus"):
        runner.evaluate(
            tmp_path / "checkpoint", tmp_path / "result", generalization=tmp_path / "c"
        )

    def unexpected_scoring(*args, **kwargs):
        pytest.fail("Changed archives must be rejected before physical scoring")

    monkeypatch.setattr(physical, "evaluate", unexpected_scoring)

    def evaluate_pair():
        runner.evaluate(
            tmp_path / "checkpoint", tmp_path / "result", generalization=tmp_path / "b"
        )

    for _, split in corpus.splits():
        split.verify_archive(state["identity"]["joints"])
        original = split.path.read_bytes()
        with np.load(split.path) as archive:
            arrays = dict(archive)
        # The packed digest assumes 50 Hz, so the stored rate needs its own check.
        np.savez(split.path, **dict(arrays, fps=25))
        with pytest.raises(ValueError, match="layout differs"):
            evaluate_pair()
        # Change only a velocity. Names, poses, lengths and manifest still match.
        arrays["qvel"][0, 0] += 1
        np.savez(split.path, **arrays)
        with pytest.raises(ValueError, match="split does not match"):
            evaluate_pair()
        split.path.write_bytes(original)
    corpus.train.path.unlink()
    with pytest.raises(FileNotFoundError):
        evaluate_pair()
    assert not (tmp_path / "result").exists()


def test_curriculum_ablation_validates_effective_sources() -> None:
    trainer = {"gym_config": f"{_ROOT}/env.g1.mujoco_warp.yaml"}

    def resolve(preset, **method):
        recipe = compose(
            dict(trainer=trainer, workflow=dict(preset=preset, method=method)),
            Path.cwd(),
        )
        validate_recipe(recipe, deployment(recipe).gym)
        return recipe["workflow"]["method"]

    settings = resolve(
        "xmimic_v6",
        world_model={"semi_implicit": None},
        lr_schedule={"adaptive": True},
    )
    assert settings["world_model"]["semi_implicit"] is None
    assert settings["lr_schedule"]["adaptive"]
    with pytest.raises(ValueError, match="Physical progress"):
        resolve("supermimic", lr_schedule={"adaptive": True})
    with pytest.raises(ValueError, match="Priority starts"):
        resolve("xmimic_v2", starts={"priority_share": 0.1})
    with pytest.raises(ValueError, match="requires enabled EMA"):
        resolve("supermimic", screen={"every": 250, "actor": "ema"})
    method = resolve(
        "blinkmimic", snapshots={"source": "live"}, screen={"actor": "live"}
    )
    assert method["ema"]["evaluation"] == "ema"


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (dict(horizon_switch=0), "horizon_switch"),
        (dict(method=dict(muon=dict(normuon=False))), "Preconditioning"),
        (dict(method=dict(ema=dict(start_seconds=30))), "update-based EMA"),
        (dict(method=dict(symmetry=dict(average_actor=True))), "tied weights"),
        (dict(method=dict(ema=dict(enabled=False))), "EMA"),
    ],
)
def test_invalid_v6_combinations_fail_before_simulation(change, error):
    recipe = _load_recipe("xmimic_v6.g1")
    recipe["workflow"].update(change)
    with pytest.raises(ValueError, match=error):
        cfg = compose(recipe, Path.cwd())
        validate_recipe(cfg, deployment(cfg).gym)


def test_v6_components_can_be_removed_without_changing_the_deployment():
    recipe = _load_recipe("xmimic_v6.rp1")
    original = compose(recipe, Path.cwd())
    recipe["workflow"].update(
        horizon_switch=0,
        late_horizon=0,
        late_batch=0,
        method=dict(
            muon=dict(normuon=False, precondition=0.0),
            symmetry=dict(tie_critic=False),
            world_model=dict(contact_features=False),
        ),
    )
    recipe["policy"] = dict(cfg=dict(near_frames=0, critic_bins=0))
    cfg = compose(recipe, Path.cwd())
    gym = deployment(cfg).gym
    validate_recipe(cfg, gym)
    assert gym == deployment(original).gym
    method = cfg["workflow"]["method"]
    assert method["world_model"]["body_frame"]
    assert method["symmetry"]["tie_actor"]
    assert not method["symmetry"]["tie_critic"]
    assert method["muon"]["world_model"] and not method["muon"]["normuon"]
    assert canonical_recipe(cfg) != canonical_recipe(original)


def test_actor_reward_discount_never_changes_the_bootstrap_discount() -> None:
    """Only the actor reward clock is replaceable by this override."""
    recipe = _load_recipe("xmimic_v6.g1")
    recipe["algorithm"] = dict(cfg=dict(reward_gamma=1.02, normalize_return=False))
    config = compose(recipe, Path.cwd())
    gym = deployment(config).gym
    validate_recipe(config, gym)
    cfg = config["algorithm"]["cfg"]
    assert cfg["gamma"] == 0.99
    assert cfg["reward_gamma"] == 1.02 and not cfg["normalize_return"]
    assert deployment_options(gym)["gamma"] == cfg["gamma"]
    cfg["reward_gamma"] = -0.1
    with pytest.raises(ValueError, match="reward_gamma"):
        validate_recipe(config, gym)
