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

import pytest

from examples.learning.motion_tracking._configuration import (
    normalize_recipe,
    recipe_identity,
    validate_recipe,
)


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        ("algorithm", "APG_ACTOR_CRITIC"),
        ("policy", "MOTION_TRACKING"),
        ("learning_env", "motiontrackingmodelrl"),
    ],
)
def test_case_insensitive_recipe_validation_preserves_checkpoint_identity(owner, name):
    config = {
        "trainer": {"learning_env": {"name": "MotionTrackingModelRL", "cfg": {}}},
        "policy": {"name": "motion_tracking", "cfg": {}},
        "algorithm": {"name": "apg_actor_critic", "cfg": {}},
        "workflow": {"iterations": 10},
    }
    block = config["trainer"][owner] if owner == "learning_env" else config[owner]
    block["name"] = name
    original = deepcopy(config)
    saved_identity = recipe_identity(config)
    resumed = normalize_recipe(config)
    resumed["workflow"]["iterations"] = 20
    validate_recipe(resumed)
    assert config == original
    original["workflow"]["iterations"] = 20
    assert resumed == original
    assert recipe_identity(resumed) == saved_identity
    assert saved_identity["algorithm"]["name"] == config["algorithm"]["name"]


@pytest.mark.parametrize("name", ["ppo", None, 1])
def test_recipe_validation_rejects_unsupported_algorithm_names(name):
    config = {
        "trainer": {"learning_env": {"name": "MotionTrackingModelRL"}},
        "policy": {"name": "motion_tracking"},
        "algorithm": {"name": name},
        "workflow": {},
    }
    with pytest.raises(ValueError, match="requires algorithm.name='apg_actor_critic'"):
        validate_recipe(config)


@pytest.mark.parametrize("saved_digest", ["motion-v1:old", None])
def test_motion_checkpoint_mismatch_precedes_learning_state_restore(
    tmp_path, monkeypatch, saved_digest
):
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock
    import torch

    example = Path(__file__).resolve().parents[2] / "examples/learning/motion_tracking"
    monkeypatch.syspath_prepend(str(example))
    from examples.learning.motion_tracking.train import MotionTraining

    config = {
        "trainer": {"learning_env": {"name": "MotionTrackingModelRL", "cfg": {}}},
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
        {"schema": 1, "config": config, "identity": {"motion": saved_motion}}, path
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


def test_full_setpoint_context_preserves_control_and_observation_offsets() -> None:
    """The learner observes q plus bias and commands target minus bias."""
    import torch
    from examples.learning.motion_tracking._newton_stream import policy_context

    source = torch.arange(66, dtype=torch.float32).reshape(2, 33) / 100
    original = source.clone()
    offset = policy_context(source)
    torch.testing.assert_close(offset[:, 0], original[:, 0])
    torch.testing.assert_close(offset[:, 30:], original[:, 30:])
    q = torch.full_like(original[:, 1:30], 0.35)
    torch.testing.assert_close(q - offset[:, 1:30], q + original[:, 1:30])
    torch.testing.assert_close(q + offset[:, 1:30], q - original[:, 1:30])
    torch.testing.assert_close(source, original)
    with pytest.raises(ValueError):
        policy_context(source[:, :32])


def test_newton_stream_uses_terminal_successor_before_reset() -> None:
    from types import SimpleNamespace
    import torch
    from examples.learning.motion_tracking._newton_stream import NewtonStream

    stream = NewtonStream.__new__(NewtonStream)
    stream._first = True
    stream.invalid = torch.zeros((), dtype=torch.long)
    action = torch.ones(2, 29)
    stream._offset = torch.full_like(action, -0.01)
    terminal = {
        k: torch.tensor([i, i + 1])
        for i, k in enumerate(("pos", "rot", "v", "w", "q", "qd"))
    }
    info = {
        "transition": {
            "state": terminal,
            "usable": torch.tensor([True, False]),
            "target_qpos": 0.2 + 0.5 * action + stream._offset,
        }
    }
    stream.env = SimpleNamespace(
        task=SimpleNamespace(resting_position=0.2, action_scale=0.5),
        step=lambda a: (
            torch.zeros(2),
            torch.ones(2),
            torch.tensor([True, False]),
            torch.tensor([False, True]),
            info,
        ),
    )
    state, cut, *rest = stream.step(action)
    assert cut.tolist() == [True, True]
    assert int(stream.invalid) == 1
    for actual, expected in zip(state, terminal.values(), strict=True):
        torch.testing.assert_close(actual, expected)
    assert rest[0].tolist() == [True, False]


def test_horizontal_error_uses_heading_and_keeps_position_gradient() -> None:
    import torch
    from examples.learning.motion_tracking._newton_stream import horizontal_error

    pose = torch.tensor([[[1.0, 2.0, 0.0], [1.0, 2.0, 1.0]]], requires_grad=True)
    rot = torch.tensor(
        [
            [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            ]
        ]
    )
    target = torch.tensor([[[1.25, 1.5, 2.0], [1.25, 1.5, 2.0]]])
    delta = horizontal_error(pose, rot, target)
    torch.testing.assert_close(delta, torch.tensor([[[0.25, -0.5], [-0.5, -0.25]]]))
    delta.sum().backward()
    torch.testing.assert_close(
        pose.grad, torch.tensor([[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0]]])
    )


def test_partial_reset_keeps_initial_com_and_resamples_other_context() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    import torch
    from embodichain.extensions.tasks.locomotion.managers.events import (
        randomize_motion_context,
    )

    generator = torch.Generator().manual_seed(12)
    env = SimpleNamespace(
        num_envs=3,
        _torso_com_initialized=False,
        robot=Mock(),
        sim=Mock(),
        device="cpu",
        get_generator=lambda name: generator,
        motion_cfg=SimpleNamespace(randomize_com_once=True),
        episode_context=SimpleNamespace(_ids=lambda x: x),
        _default_torso_com=torch.zeros(3, 1, 7),
        _com_offset=torch.zeros(3, 3),
        _friction=torch.zeros(3, 1),
        task=SimpleNamespace(dof=29),
        position_action=SimpleNamespace(position_bias=torch.zeros(3, 29)),
    )
    randomize_motion_context(env, torch.tensor([2]))
    initial = env._com_offset.clone()
    assert not torch.equal(initial[0], initial[1])
    torch.testing.assert_close(
        env.robot.set_com_pose.call_args.args[0][:, 0, :3], initial
    )
    randomize_motion_context(env, torch.arange(3))
    biases = env.position_action.position_bias.clone()
    friction = env._friction.clone()
    randomize_motion_context(env, torch.tensor([1]))
    assert env.robot.set_com_pose.call_count == 1
    assert torch.equal(initial, env._com_offset)
    for old, new in (
        (biases, env.position_action.position_bias),
        (friction, env._friction),
    ):
        assert torch.equal(old[[0, 2]], new[[0, 2]]) and not torch.equal(old[1], new[1])
    env.motion_cfg.randomize_com_once = False
    randomize_motion_context(env, torch.tensor([0]))
    assert not torch.equal(initial[0], env._com_offset[0])
    assert torch.equal(initial[1:], env._com_offset[1:])


@pytest.mark.parametrize(
    ("flag", "saved", "expected"),
    [
        (None, None, False),
        ("--xy-feedback", None, True),
        ("--no-xy-feedback", True, False),
    ],
)
def test_tracking_actor_localization_is_opt_in(
    tmp_path, monkeypatch, flag: str | None, saved: bool | None, expected: bool
) -> None:
    """Fresh training is position-free and the CLI overrides saved feedback."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    import yaml

    example = Path(__file__).resolve().parents[2] / "examples/learning/motion_tracking"
    monkeypatch.syspath_prepend(str(example))
    from examples.learning.motion_tracking import train

    recipe = tmp_path / "recipe.yaml"
    out = tmp_path / "trained"
    workflow = dict(collection_env="env.yaml", evaluation_env="env.yaml", iterations=10)
    if saved is not None:
        workflow["xy_feedback"] = saved
    (tmp_path / "env.yaml").write_text("{}")
    recipe.write_text(
        yaml.safe_dump(
            dict(
                trainer={"learning_env": {"name": "MotionTrackingModelRL", "cfg": {}}},
                algorithm={"name": "apg_actor_critic", "cfg": {}},
                policy={"name": "motion_tracking", "cfg": {}},
                workflow=workflow,
            )
        )
    )
    argv = [
        "train.py",
        "--config",
        str(recipe),
        "--output",
        str(out),
        "--learner",
        "xmimic-v2",
        "--motion-dir",
        str(tmp_path),
    ]
    if flag:
        argv.append(flag)
    monkeypatch.setattr(sys, "argv", argv)
    observed = []
    monkeypatch.setitem(
        sys.modules,
        "_xmimic_v2",
        SimpleNamespace(
            run=lambda cfg, output, motion_dir: observed.append(cfg["xy_feedback"])
        ),
    )
    train.main()
    assert observed == [expected]
    assert (
        yaml.safe_load((out / "config.yaml").read_text())["workflow"]["xy_feedback"]
        is expected
    )
