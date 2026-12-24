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
from pathlib import Path

from embodichain.utils.utility import load_config

import pytest

from embodichain.extensions.tasks.locomotion.tracking._training.config import (
    recipe_identity,
    compose,
    deployment,
    validate_recipe,
)

from embodichain.extensions.tasks.locomotion.tracking._training.storage.checkpoint import (
    SCHEMA,
)

_ROOT = "embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking"


@pytest.mark.parametrize("robot", ["g1", "rp1"])
def test_supermimic_retains_original_schedule_and_observations(robot):
    """Lock down the scene baseline independently of compact method defaults."""
    config = compose(
        load_config(f"{_ROOT}/agents/model_based_full.{robot}.yaml"), Path.cwd()
    )
    validate_recipe(config, "scene")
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
    assert flow["wm_hidden"] == [2048] * 3 and flow["wm_learning_rate"] == 0.0002
    assert "mimic" not in flow and config["policy"]["cfg"]["latent_dim"] == 128
    from embodichain.extensions.tasks.locomotion.tracking._deployment import (
        TrackingOptions,
    )

    gym = deployment(config)
    options = TrackingOptions.from_options(gym["env"]["extensions"]["motion_tracking"])
    assert options.reference_displacement and not options.xy_feedback
    assert not options.randomize_com_once and not options.full_reference_residual
    assert not options.reference_orientation_history
    assert (
        options.adaptive_sampling
        and options.domain_randomization
        and options.reset_noise
    )


@pytest.mark.parametrize("layout", ["scene", "packed"])
def test_deployment_requires_explicit_layout_and_profile(layout):
    from embodichain.extensions.tasks.locomotion.tracking._deployment import (
        deployment_options,
    )

    path = "env.g1.newton.yaml" if layout == "scene" else "env.h1.dexuni.yaml"
    for key in ("state_layout", "profile"):
        gym = load_config(f"{_ROOT}/{path}")
        del gym["env"]["extensions"]["motion_tracking"][key]
        with pytest.raises(ValueError, match="state_layout and profile"):
            deployment_options(gym)


@pytest.mark.parametrize(
    "owner,name", [("algorithm", "APG_ACTOR_CRITIC"), ("policy", "MOTION_TRACKING")]
)
def test_case_insensitive_recipe_validation_preserves_checkpoint_identity(owner, name):
    config = load_config(f"{_ROOT}/agents/model_based.g1.yaml")
    block = config[owner]
    block["name"] = name
    original = deepcopy(config)
    saved_identity = recipe_identity(config)
    resumed = deepcopy(config)
    resumed["workflow"]["collections"] = 20
    validate_recipe(resumed, "scene")
    assert config == original
    original["workflow"]["collections"] = 20
    assert resumed == original
    assert recipe_identity(resumed) == saved_identity
    resumed["workflow"]["eval_cap"] = 128
    assert recipe_identity(resumed) != saved_identity
    assert saved_identity["algorithm"]["name"] == config["algorithm"]["name"]


@pytest.mark.parametrize("name", ["ppo", None, 1])
def test_recipe_validation_rejects_unsupported_algorithm_names(name):
    config = {
        "trainer": {},
        "policy": {"name": "motion_tracking"},
        "algorithm": {"name": name},
        "workflow": {},
    }
    with pytest.raises(ValueError, match="requires algorithm.name='apg_actor_critic'"):
        validate_recipe(config, "scene")


def test_packed_requires_complete_drive_calibration_before_simulation() -> None:
    from types import SimpleNamespace
    from embodichain.extensions.tasks.locomotion.tracking._packed import prepare_packed

    profile = SimpleNamespace(drives={"stiffness": {}, "damping": {}})
    with pytest.raises(ValueError, match="Missing packed drive tables.*armature"):
        with prepare_packed(SimpleNamespace(), profile):
            pytest.fail("An incomplete calibration reached scene compilation")


def test_scene_preserves_explicit_physics_and_named_rest_positions() -> None:
    from types import SimpleNamespace
    from embodichain.extensions.robots._motion import load_tracking_profile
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
        '<robot><link name="empty"/></robot>',
    )
    assert robot.root_props.self_collision_enabled
    assert robot.attrs.material_props.dynamic_friction == 0.83
    assert robot.link_attrs["foot"].attrs.material_props.dynamic_friction == 0.7
    assert dict(zip(robot.init_qpos_joint_names, robot.init_qpos, strict=True)) == dict(
        zip(profile.joint_names, profile.rest, strict=True)
    )


def test_scene_rejects_changed_joint_targets_under_same_profile() -> None:
    """Changing the reference-relative convention must invalidate a saved policy."""
    from types import SimpleNamespace
    import torch
    from embodichain.extensions.robots._motion import load_tracking_profile
    from embodichain.extensions.tasks.locomotion.tracking._training.backends import (
        verify_deployment,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training.backends.scene import (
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
    env.motion.content_digest = "walk"
    verify_deployment(saved, identity(env))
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
    from types import SimpleNamespace
    from unittest.mock import Mock
    import torch
    from embodichain.extensions.tasks.locomotion.tracking._training.session import (
        MotionTraining,
    )

    config = {
        "trainer": {},
        "policy": {"name": "motion_tracking", "cfg": {}},
        "algorithm": {"name": "apg_actor_critic", "cfg": {}},
        "workflow": {},
    }
    workflow = object.__new__(MotionTraining)
    workflow.env = SimpleNamespace(device=torch.device("cpu"), start_sampler=Mock())
    workflow.config = config
    workflow.identity = {"motion": {"content_digest": "motion-v1:current"}}
    workflow.schedule = Mock()
    workflow.policy, workflow.learner, workflow.algorithm = Mock(), Mock(), Mock()
    saved_motion = {} if saved_digest is None else {"content_digest": saved_digest}
    path = tmp_path / "checkpoint.pt"
    torch.save(
        {"schema": SCHEMA, "config": config, "identity": {"motion": saved_motion}}, path
    )
    with pytest.raises(ValueError, match="task identity differs"):
        workflow.restore(path)
    for owner in (
        workflow.policy,
        workflow.learner,
        workflow.algorithm,
        workflow.schedule,
        workflow.env.start_sampler,
    ):
        assert owner.mock_calls == []


def test_full_checkpoint_inference_uses_averaged_actor_and_rejects_old_schema(tmp_path):
    """Scoring latest.pt and a numbered snapshot must select the same actor."""
    import torch
    from embodichain.extensions.tasks.locomotion.tracking._training.evaluation.runner import (
        _load_evaluation_state,
    )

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
        config={"workflow": {"mimic": {"name": "blinkmimic"}}},
        policy={
            "actor.weight": torch.zeros(1, 1),
            "actor.bias": torch.zeros(1),
            "actor.count": torch.tensor(2),
            "critic.weight": torch.ones(1),
        },
        ema=ema.state_dict(),
    )
    torch.save(state, path)
    policy = _load_evaluation_state(path)["policy"]
    torch.testing.assert_close(policy["actor.weight"], actor.weight)
    assert policy["actor.count"] == 8 and policy["critic.weight"] == 1
    assert torch.load(path, weights_only=True)["policy"]["actor.count"] == 2
    torch.save({k: v for k, v in state.items() if k != "ema"}, path)
    with pytest.raises(ValueError, match="Averaged actor"):
        _load_evaluation_state(path)
    for missing in ("module.bias", "module.count"):
        torch.save(
            dict(state, ema={k: v for k, v in state["ema"].items() if k != missing}),
            path,
        )
        with pytest.raises(ValueError, match="Averaged actor"):
            _load_evaluation_state(path)
    from embodichain.extensions.tasks.locomotion.tracking._training.evaluation.runner import (
        evaluate,
    )

    state["gym_config"] = {
        "id": "MotionTrackingRL-v1",
        "env": {
            "extensions": {
                "motion_tracking": {"profile": "unitree/g1", "state_layout": "scene"}
            }
        },
    }
    torch.save(state, path)
    with pytest.raises(ValueError, match="UnitreeG1.*DexforceH1"):
        evaluate(path, tmp_path / "mismatch.json", expected_robot="DexforceH1")
    torch.save(dict(state, schema=SCHEMA - 1), path)
    with pytest.raises(ValueError, match="self-contained"):
        _load_evaluation_state(path)


def _load_recipe(recipe: str) -> dict:
    if recipe.startswith("model_based"):
        return load_config(f"{_ROOT}/agents/{recipe}.yaml")
    preset, robot = recipe.split(".")
    data = load_config(f"{_ROOT}/agents/{preset}.yaml")
    data["trainer"][
        "gym_config"
    ] = f"{_ROOT}/env.{robot}.{'dexuni' if robot == 'h1' else 'newton'}.yaml"
    return data


@pytest.mark.parametrize(
    "recipe",
    ["model_based_full.g1", "model_based_full.h1", "xmimic_v2.g1", "blinkmimic.h1"],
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
    assert deployment(actual) == deployment(expanded)
    assert recipe_identity(actual) == recipe_identity(expanded)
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
    options = deployment(config)["env"]["extensions"]["motion_tracking"]
    validate_recipe(config, options["state_layout"])
    assert options["clips"] == clips and config["workflow"]["eval_cap"] == 32
    selector["workflow"]["eval_caps"] = 32
    with pytest.raises(ValueError, match="eval_caps"):
        compose(selector, Path.cwd())
