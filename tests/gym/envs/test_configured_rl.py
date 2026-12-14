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

"""Configured RL contracts, tested without native simulation."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml

from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv, EmbodiedEnvCfg
from embodichain.lab.gym.envs.episode_context import EpisodeContext
from embodichain.lab.gym.envs.managers import ConditionCfg, RLTaskCfg, SceneEntityCfg
from embodichain.lab.gym.envs.managers.conditions import (
    object_near_target,
    object_below_height,
)
from embodichain.lab.gym.envs.managers.manager_base import Functor
from embodichain.lab.gym.envs.managers.termination_manager import TerminationManager
from embodichain.lab.gym.envs.objectives import (
    ConditionResult,
    evaluate_near_target,
    evaluate_below_height,
)
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import get_env_spec

_ROOT = Path(__file__).resolve().parents[3]
_CONFIG = (
    _ROOT
    / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/push_cube/env.configured_rl.yaml"
)


def _task():
    return RLTaskCfg(
        success={
            "goal": ConditionCfg(
                func=object_near_target,
                params={
                    "entity_cfg": SceneEntityCfg(uid="cube"),
                    "target_pose_key": "goal_pose",
                    "axes": [0, 1],
                    "tolerance": 0.1,
                },
            )
        },
        failure={
            "fallen": ConditionCfg(
                func=object_below_height,
                params={"entity_cfg": SceneEntityCfg(uid="cube"), "height": -0.1},
            )
        },
    )


def _env():
    env = object.__new__(EmbodiedEnv)
    env._num_envs = 2
    env.cfg = SimpleNamespace(
        rl_task=_task(),
        task_program=None,
        ignore_terminations=False,
        episode_context_in_info=True,
    )
    env.pose = torch.eye(4).repeat(2, 1, 1)
    env.sim = SimpleNamespace(
        device=torch.device("cpu"),
        asset_uids=["cube"],
        get_rigid_object=lambda uid: (
            SimpleNamespace(get_local_pose=lambda **kwargs: env.pose)
            if uid == "cube"
            else None
        ),
    )
    env.goal_pose = torch.eye(4).repeat(2, 1, 1)
    env.termination_manager = TerminationManager(env.cfg.rl_task, env)
    env._task_initial_states = [{}, {}]
    env.episode_context = EpisodeContext(2)
    env._elapsed_steps = torch.zeros(2, dtype=torch.int32)
    env.physical_objective = None
    env.rollout_buffer = None
    env._profiler = SimpleNamespace(section=lambda *args, **kwargs: nullcontext())
    env._write_trajectory_step = lambda frame, **kwargs: None
    env.episode_success_status = torch.zeros(2, dtype=torch.bool)
    env._active_task_program_bridge = None
    return env


def test_geometry_independent_axes_boundary_height_and_invalid_rows():
    position = torch.tensor([[0.3, 0.4, 8.0], [0.0, 0.0, float("nan")]])
    target = torch.zeros(3)
    strict = evaluate_near_target(position, target, 0.5, axes=(0, 1), inclusive=False)
    assert strict.satisfied.tolist() == [False, False]
    assert strict.valid.tolist() == [True, False]
    assert strict.metrics["distance"][0].item() == pytest.approx(0.5)
    assert evaluate_near_target(
        position, target, 0.5, axes=(0, 1)
    ).satisfied.tolist() == [True, False]
    assert not evaluate_near_target(position[:1], target, 0.5).satisfied.item()
    assert evaluate_below_height(
        torch.tensor([[0.0, 0.0, -0.2], [0.0, 0.0, -0.1]]), -0.1
    ).satisfied.tolist() == [True, False]


def test_near_target_functor_preserves_strict_boundary_and_invalid_rows():
    env = _env()
    boundary = torch.tensor(0.1)
    below = torch.nextafter(boundary, torch.tensor(0.0))
    env.pose[:, 0, 3] = torch.stack((boundary, below))
    env.termination_manager.compute()
    result = env.termination_manager.snapshot()["conditions"]["success.goal"]
    assert result["satisfied"].tolist() == [False, True]
    torch.testing.assert_close(
        result["metrics"]["distance"], torch.stack((boundary, below)), rtol=0, atol=0
    )

    # Even on excluded axes, nonfinite physical measurements invalidate the row.
    env.pose[1, 2, 3] = float("nan")
    env.termination_manager.compute()
    result = env.termination_manager.snapshot()["conditions"]["success.goal"]
    assert result["valid"].tolist() == [True, False]
    assert result["satisfied"].tolist() == [False, False]


def test_registered_graph_is_an_rl_condition_with_cached_outcome_and_limits():
    from embodichain.lab.evaluation import (
        PredicateDefinition,
        PredicateMeasurement,
        builtin_predicates,
    )
    from embodichain.lab.gym.envs.managers.conditions import evaluation_condition

    registry = builtin_predicates()

    def clearance(values, params):
        height = torch.minimum(values["position"][:, 2], values["same_position"][:, 2])
        return PredicateMeasurement(
            height >= params["minimum"], torch.isfinite(height), {"height": height}
        )

    registry.register(
        "clearance_test",
        PredicateDefinition(1, ("position", "same_position"), dict, clearance),
    )
    env = _env()
    read_pose = Mock(side_effect=lambda **kwargs: env.pose)
    env.sim.get_rigid_object = Mock(
        return_value=SimpleNamespace(get_local_pose=read_pose)
    )
    cfg = RLTaskCfg(
        success={
            "clearance": ConditionCfg(
                func=evaluation_condition,
                params={
                    "registry": registry,
                    "sources": {
                        "cube": {"rigid_object": "cube"},
                        "alias": {"rigid_object": "cube"},
                        "unused": {"rigid_object": "other"},
                    },
                    "root": "clear",
                    "rules": {
                        "clear": {
                            "kind": "clearance_test",
                            "bindings": {"position": "cube", "same_position": "alias"},
                            "params": {"minimum": 0.1},
                        }
                    },
                },
            )
        }
    )
    manager = TerminationManager(cfg, env)
    env.sim.get_rigid_object.assert_called_once_with("cube")
    env.pose[:, 2, 3] = torch.tensor([0.1, float("nan")])
    manager.compute(time_out=torch.tensor([True, False]))
    read_pose.assert_called_once_with(to_matrix=True)
    evidence = manager.snapshot()["conditions"]["success.clearance"]["rules"]["clear"]
    assert evidence["metrics"]["height"][0].item() == pytest.approx(0.1)
    assert torch.isnan(evidence["metrics"]["height"][1])
    assert evidence["parameters"] == {"minimum": 0.1}
    assert manager.task_state()[0].tolist() == [False, False]
    assert manager.terminated.tolist() == [False, True]
    assert manager.truncated.tolist() == [True, False]
    env.pose[:, 2, 3] = 0.1
    assert manager.task_state()[0].tolist() == [False, False]
    manager.compute()
    assert manager.task_state()[0].tolist() == [True, True]

    command = ConditionCfg(
        func=evaluation_condition,
        params={
            "sources": {
                "left": {"attribute": "left_qpos", "kind": "joint_positions"},
                "right": {"attribute": "right_command", "kind": "joint_command"},
            },
            "root": "matched",
            "rules": {
                "matched": {
                    "kind": "command_position_match",
                    "bindings": {"position": "left", "command": "right"},
                    "params": {"tolerance": 0.1},
                },
            },
        },
    )
    with pytest.raises(RuntimeError, match="one joint layout"):
        TerminationManager(RLTaskCfg(success={"matched": command}), env)


def test_outcome_queries_partial_reset_and_invalid_failure():
    env = _env()
    assert env.is_task_success().tolist() == [False, False]
    env.initialize_task_outcome()
    env.termination_manager.compute()
    initial = env.get_info()
    assert initial["success"].tolist() == [True, True]
    for _ in range(3):
        env.get_info()
        env.evaluate()
        env.is_task_success()
    assert env.termination_manager.snapshot()["steps"].tolist() == [1, 1]
    initial["task_outcome"]["accepted"].fill_(False)
    env.termination_manager.terminated.fill_(False)
    assert env.is_task_success().all()
    assert env.termination_manager.terminated.all()
    env.initialize_task_outcome([1])
    assert env.is_task_success().tolist() == [True, False]
    assert env.termination_manager.snapshot()["steps"].tolist() == [1, 0]
    assert env.termination_manager.terminated.tolist() == [True, False]
    env.pose[1, 2, 3] = float("nan")
    env.termination_manager.compute()
    assert env.get_info()["fail"].tolist() == [False, True]
    assert env.get_info()["task_outcome"]["invalid_measurement"].tolist() == [
        False,
        True,
    ]


def test_failure_and_actual_time_limit_override_physical_success():
    env = _env()
    env.pose[1, 2, 3] = -0.2
    env.termination_manager.compute(time_out=torch.tensor([True, False]))
    assert env.is_task_success().tolist() == [False, False]
    assert env.get_info()["task_outcome"]["physical_success"].tolist() == [True, True]
    assert env.get_info()["fail"].tolist() == [False, True]


def test_empty_success_set_never_accepts():
    env = _env()
    manager = TerminationManager(RLTaskCfg(), env)
    manager.compute()
    assert manager.task_state()[0].tolist() == [False, False]


@pytest.mark.parametrize("task_program", [None, object()])
def test_unconfigured_host_keeps_legacy_and_task_program_acceptance(task_program):
    env = _env()
    env.termination_manager = None
    env.cfg = SimpleNamespace(task_program=task_program, episode_context_in_info=True)
    env.initialize_task_outcome([0])
    info = env.get_info()
    assert "task_outcome" not in info
    assert "task_initial_state" not in info
    assert not info["success"].any()
    assert env.is_task_success().tolist() == [task_program is None] * 2
    assert not env.check_truncated({}, info).any()
    with pytest.raises(ValueError, match="rl_task"):
        env.restore_task_initial_state({})


@pytest.mark.parametrize("integration", ["program", "adapter"])
def test_rl_task_constructor_rejects_task_program_integration(integration):
    cfg = EmbodiedEnvCfg(rl_task=_task())
    kwargs = {}
    if integration == "program":
        cfg.task_program = object()
    else:
        kwargs["task_program_adapter_factory"] = object()
    with pytest.raises(ValueError, match="cannot share"):
        EmbodiedEnv(cfg, **kwargs)


def test_reset_target_is_required_and_initial_context_is_owned():
    env = _env()
    del env.goal_pose
    with pytest.raises(ValueError, match="reset target"):
        env.initialize_task_outcome()
    env.goal_pose = torch.eye(4).repeat(2, 1, 1)
    env.initialize_task_outcome()
    env.goal_pose[0, 0, 3] = 10
    assert env.get_task_initial_state()["targets"]["goal_pose"][0][3] == 0
    exported = env.get_task_initial_state()
    exported["targets"]["goal_pose"][0][3] = 99
    assert env.get_task_initial_state()["targets"]["goal_pose"][0][3] == 0


@pytest.mark.parametrize(
    "change, error, message",
    [
        ("missing_entity", ValueError, "absent"),
        ("bad_param", ValueError, "unexpected"),
        ("bad_threshold", RuntimeError, "tolerance"),
        ("bad_height", RuntimeError, "height"),
        ("bad_target_key", RuntimeError, "target_pose_key"),
    ],
)
def test_conditions_fail_during_binding(change, error, message):
    env = _env()
    task = _task()
    if change == "missing_entity":
        task.success["goal"].params["entity_cfg"].uid = "absent"
    elif change == "bad_param":
        task.success["goal"].params["unexpected"] = 1
    elif change == "bad_threshold":
        task.success["goal"].params["tolerance"] = -1
    elif change == "bad_height":
        task.failure["fallen"].params["height"] = float("nan")
    else:
        task.success["goal"].params["target_pose_key"] = " "
    with pytest.raises(error, match=message):
        TerminationManager(task, env)


def test_config_registers_once_and_rejects_changed_declarations():
    config = yaml.safe_load(_CONFIG.read_text())
    config["id"] = "ConfiguredRLDecodeTest-v1"
    cfg = config_to_cfg(config, source_path=_CONFIG)
    assert isinstance(cfg, EmbodiedEnvCfg)
    assert get_env_spec(config["id"]).cls is EmbodiedEnv
    assert get_env_spec(config["id"]).supports_rl
    runtime_change = deepcopy(config)
    runtime_change.update(num_envs=3, device="cpu", seed=11)
    config_to_cfg(runtime_change, source_path=_CONFIG)
    changed = deepcopy(config)
    changed["rl_task"]["success"]["goal"]["params"]["tolerance"] = 0.2
    with pytest.raises(ValueError, match="different declaration"):
        config_to_cfg(changed, source_path=_CONFIG)


@pytest.mark.parametrize(
    "declaration",
    [{"unknown": {}}, {"success": {"goal": {"func": "object_near_target", "typo": 1}}}],
)
def test_invalid_task_schema_fails_before_registration(declaration):
    config = yaml.safe_load(_CONFIG.read_text())
    config["rl_task"] = declaration
    with pytest.raises((ValueError, TypeError)):
        config_to_cfg(config, source_path=_CONFIG)


def test_rl_and_task_program_are_mutually_exclusive():
    config = yaml.safe_load(_CONFIG.read_text())
    config["task_program"] = {}
    with pytest.raises(ValueError, match="cannot share"):
        config_to_cfg(config, source_path=_CONFIG)


def test_task_context_restore_rejects_missing_metadata_and_restores_goal():
    env = _env()
    env._num_envs = 1
    env.goal_pose = env.goal_pose[:1]
    env.pose = env.pose[:1]
    env.episode_context = EpisodeContext(1)
    env.termination_manager = TerminationManager(env.cfg.rl_task, env)
    env.initialize_task_outcome()
    original = env.get_task_initial_state()
    env.goal_pose[:, 0, 3] = 20
    with pytest.raises(ValueError, match="task_initial_state"):
        env.restore_task_initial_state({})
    env.restore_task_initial_state(original)
    assert env.goal_pose[0, 0, 3] == 0
    assert env.termination_manager.snapshot()["steps"].tolist() == [0]


class _CountingCondition(Functor):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.counts = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def __call__(self, env):
        self.counts += 1
        return ConditionResult(
            self.counts > 0,
            torch.ones_like(self.counts, dtype=torch.bool),
            {"count": self.counts},
        )

    def reset(self, env_ids=None):
        self.counts[env_ids] = 0


def test_stateful_condition_advances_only_on_compute_and_resets_selected_rows():
    env = _env()
    manager = TerminationManager(
        RLTaskCfg(success={"count": ConditionCfg(func=_CountingCondition)}), env
    )
    manager.compute()
    old = manager.snapshot()
    manager.snapshot()
    manager.task_state()
    manager.reset([1])
    manager.compute()
    assert manager.task_state()[2]["success.count.count"].tolist() == [2, 1]
    assert old["conditions"]["success.count"]["metrics"]["count"].tolist() == [1, 1]


@pytest.mark.parametrize("manager", ["actions", "observations"])
def test_registration_preserves_ordered_policy_interface(manager):
    config = yaml.safe_load(_CONFIG.read_text())
    config["id"] = f"ConfiguredRLOrder-{manager}-v1"
    if manager == "actions":
        config["env"][manager] = {
            "first": {"func": "JointPositionAction", "params": {"joint_ids": [0]}},
            "second": {"func": "JointPositionAction", "params": {"joint_ids": [1]}},
        }
    config_to_cfg(config, source_path=_CONFIG)
    config["env"][manager] = dict(reversed(tuple(config["env"][manager].items())))
    with pytest.raises(ValueError, match="different declaration"):
        config_to_cfg(config, source_path=_CONFIG)


@pytest.mark.parametrize("ignore_terminations", [False, True])
def test_step_uses_one_condition_snapshot_for_obs_reward_flags_and_recording(
    monkeypatch, ignore_terminations
):
    env = _env()
    env._demo_episode_metadata = [
        env._new_demo_episode_metadata(row) for row in range(2)
    ]
    env.cfg.events = None
    env.cfg.ignore_terminations = ignore_terminations
    env.cfg.rl_task.success["count"] = ConditionCfg(func=_CountingCondition)
    env.termination_manager = TerminationManager(env.cfg.rl_task, env)
    env.max_episode_steps = 2
    env._elapsed_steps[1] = 1  # Only the second row expires on this step.
    env._profiler = SimpleNamespace(section=lambda *args, **kwargs: nullcontext())
    env.sim.render_frame = lambda **kwargs: nullcontext()
    env._demo_no_auto_reset = True
    env._advance_physics = lambda: None
    env._preprocess_action = lambda action: action
    env._step_action = lambda action: action
    env._postprocess_action = lambda action: action
    env.get_obs = lambda **kwargs: {"accepted": env.is_task_success()}
    env.get_reward = lambda obs, action, info: info["success"].float() * 10
    env._extend_reward = lambda rewards, **kwargs: rewards
    recorded = []
    monkeypatch.setattr(
        EmbodiedEnv,
        "_update_episode_success_status",
        lambda self, info, dones: recorded.append(info["success"].clone()),
    )
    obs, reward, terminated, truncated, info = env.step(torch.zeros(2, 1))
    assert obs["accepted"].tolist() == [True, False]
    assert reward.tolist() == [10, 0]
    assert terminated.tolist() == [not ignore_terminations, False]
    assert truncated.tolist() == [False, True]
    assert info["success"].tolist() == recorded[0].tolist() == [True, False]
    assert info["task_outcome"]["physical_success"].tolist() == [True, True]
    assert info["task_outcome"]["terminated"].tolist() == terminated.tolist()
    assert info["task_outcome"]["truncation"].tolist() == truncated.tolist()
    assert info["metrics"]["success.count.count"].tolist() == [1, 1]
    assert env.termination_manager.snapshot()["steps"].tolist() == [1, 1]
    reports = info["terminal_outcomes"]
    assert set(reports) == ({1} if ignore_terminations else {0, 1})
    assert reports[1]["physical"]["conditions"]["physical_success"] is True
    assert reports[1]["acceptance"]["accepted"] is False
    assert reports[1]["termination"]["truncated"] is True
    assert reports[1]["persistence"] is None
    reports[1]["physical"]["conditions"]["steps"] = -1
    env.termination_manager.reset([1])
    assert (
        env.get_demo_episode_metadata(1)["episode_outcome"]["physical"]["conditions"][
            "steps"
        ]
        == 1
    )


@pytest.mark.parametrize("ignore_terminations", [False, True])
def test_unconfigured_host_preserves_info_failure_and_time_limit_flags(
    ignore_terminations,
):
    env = _env()
    env.termination_manager = None
    env.cfg.ignore_terminations = ignore_terminations
    env.max_episode_steps = 2
    env._elapsed_steps[:] = torch.tensor([1, 2])
    terminated, truncated = env._get_termination_flags(
        {},
        {"success": torch.tensor([True, False]), "fail": torch.tensor([False, True])},
    )
    assert terminated.tolist() == [not ignore_terminations] * 2
    assert truncated.tolist() == [False, True]


def test_unrecorded_partial_reset_discards_only_completed_row_outcomes() -> None:
    env = _env()
    env.cfg.seed = 7
    env.cfg.events = env.cfg.observations = env.cfg.rewards = env.cfg.dataset = None
    env.dataset_manager = None
    env.action_manager = None
    env._demo_reset_provenance = {"seed": 7}
    env._demo_metadata_initialized = False
    env._demo_episode_metadata = [{}, {}]
    env._new_demo_episode_metadata = Mock(
        side_effect=AssertionError("Unrecorded resets must retain lazy metadata.")
    )
    env.episode_context._begin_episode([0, 1])
    env.episode_context._finish_initialization([0, 1])
    env.pose[1, 2, 3] = -0.2
    env._elapsed_steps[:] = torch.tensor([1, 2])
    env.termination_manager.compute()
    first_info = env.get_info()
    env._seal_step_outcomes(
        torch.tensor([0, 1]),
        env.termination_manager.terminated,
        env.termination_manager.truncated,
        first_info,
    )
    first = deepcopy(first_info["terminal_outcomes"][0])
    peer = deepcopy(env._demo_episode_metadata[1])
    assert first["acceptance"]["accepted"] is True
    sealed = env._demo_episode_metadata[0]["episode_outcome"]
    env._demo_episode_metadata[0]["task_outcome"]["changed"] = True
    assert "changed" not in sealed["physical"]["conditions"]
    first_info["terminal_outcomes"][0]["physical"]["conditions"]["external"] = True
    assert "external" not in sealed["physical"]["conditions"]
    del first_info["terminal_outcomes"][0]["physical"]["conditions"]["external"]

    env._initialize_episode(torch.tensor([0]))
    assert env._demo_episode_metadata[0] == {}
    assert env._demo_episode_metadata[1] == peer
    assert env._demo_metadata_initialized is False
    env._new_demo_episode_metadata.assert_not_called()

    env.episode_context._begin_episode([0])
    env.episode_context._finish_initialization([0])
    env.termination_manager.reset([0])
    env.pose[0, 2, 3] = -0.2
    env._elapsed_steps[0] = 7
    env.termination_manager.compute()
    second_info = env.get_info()
    env._seal_step_outcomes(
        torch.tensor([0]),
        env.termination_manager.terminated,
        env.termination_manager.truncated,
        second_info,
    )
    second = second_info["terminal_outcomes"][0]
    assert second["acceptance"]["accepted"] is False
    assert second["execution"]["length"] == 7
    assert second["identity"]["episode"] == first["identity"]["episode"] + 1
    assert first_info["terminal_outcomes"][0] == first
    assert env._demo_episode_metadata[1] == peer


def test_explicit_export_does_not_inherit_previous_episode_success():
    env = _env()
    env.initialize_task_outcome()
    env.pose[0, 0, 3] = 1
    env.termination_manager.compute()
    env._demo_episode_metadata = [{"segments": []}, {"segments": []}]
    env._demo_steps = torch.ones(2, dtype=torch.long)
    env.rollout_buffer = None
    env._task_success = torch.ones(2, dtype=torch.bool)  # Previous reset snapshot.
    env.episode_success_status = torch.zeros(2, dtype=torch.bool)
    metadata = env.get_demo_episode_metadata(0)
    assert metadata["success"] is False
    assert metadata["segments"][0]["success"] is False
    assert metadata["task_outcome"]["accepted"] is False


def test_trajectory_only_export_retains_final_gym_flags():
    env = _env()
    env.initialize_task_outcome()
    env.termination_manager.compute(time_out=torch.tensor([True, False]))
    env._demo_episode_metadata = [{"segments": []}, {"segments": []}]
    env._demo_steps = torch.ones(2, dtype=torch.long)
    env.rollout_buffer = None
    env._task_success = torch.zeros(2, dtype=torch.bool)
    env.episode_success_status = torch.zeros(2, dtype=torch.bool)
    metadata = env.get_demo_episode_metadata(0)
    assert metadata["success"] is False
    assert metadata["truncated"] is True
    assert metadata["terminated"] is False
    assert metadata["terminal_reason"] == "truncated"


def test_configured_rl_composes_existing_physical_and_embodiment_components(tmp_path):
    source = yaml.safe_load(_CONFIG.read_text())
    physical = {
        "environment_id": "configured_rl_composition_fixture",
        "physics": source["physics"],
        "max_episode_steps": source["max_episode_steps"],
        "simulation": {
            key: source[key]
            for key in (
                "light",
                "background",
                "rigid_object",
                "rigid_object_group",
                "articulation",
            )
        },
        "env": source["env"],
    }
    embodiment = {
        "embodiment_id": "configured_rl_robot_fixture",
        "simulation": source["robot"],
        "sensor": source["sensor"],
    }
    (tmp_path / "environment.yaml").write_text(yaml.safe_dump(physical))
    (tmp_path / "embodiment.yaml").write_text(yaml.safe_dump(embodiment))
    deployment = {
        "id": "ConfiguredRLComponentsTest-v1",
        "environment": {"component": "environment.yaml"},
        "embodiment": {"component": "embodiment.yaml"},
        "rl_task": source["rl_task"],
    }
    cfg = config_to_cfg(deployment, source_path=tmp_path / "task.yaml")
    assert isinstance(cfg, EmbodiedEnvCfg)
    assert cfg.robot.uid == "Manipulator"
    assert cfg.rl_task.success["goal"].params["entity_cfg"].uid == "cube"
    assert get_env_spec(deployment["id"]).supports_rl


def test_configured_rl_rejects_mid_episode_virtual_target_resampling():
    config = yaml.safe_load(_CONFIG.read_text())
    config["env"]["events"]["randomize_goal"]["mode"] = "interval"
    with pytest.raises(ValueError, match="sampled in reset mode"):
        config_to_cfg(config, source_path=_CONFIG)


def test_falling_is_failure_only_in_configured_deployment(monkeypatch):
    from embodichain.extensions.tasks.manipulation.push_cube import PushCubeEnv

    env = _env()
    env.pose[:, 2, 3] = -0.2
    monkeypatch.setattr(EmbodiedEnv, "__init__", lambda *args, **kwargs: None)
    legacy = PushCubeEnv()
    legacy._num_envs = env.num_envs
    legacy.sim = env.sim
    legacy.goal_pose = env.goal_pose
    old_success, old_failure, _ = legacy.compute_task_state()
    assert old_success.all()  # XY alone is at the goal, as in the old task.
    assert not old_failure.any()
    assert legacy.check_truncated({}, {}).all()
    env.termination_manager.compute()
    info = env.get_info()
    assert info["fail"].all()
    assert not info["success"].any()
    assert not env.check_truncated({}, info).any()


def _program_reward_config():
    path = (
        _ROOT
        / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/tableware/stack_blocks_two/task.policy.cobotmagic.yaml"
    )
    raw = yaml.safe_load(path.read_text())
    raw["rl_task"]["reward_composition"] = {
        "discount": 0.99,
        "skills": [
            {
                "stage": "lift_block",
                "objective": {
                    "skill_id": "pick_up",
                    "binding": {
                        "robot": "CobotMagic",
                        "motion_part": "right_arm",
                        "object": "block_2",
                        "support": "table",
                        "pad_links": ["right_link7", "right_link8"],
                        "hand_links": [
                            "right_gripper_base",
                            "right_link7",
                            "right_link8",
                        ],
                    },
                    "goal": {"position": [0.75, 0.1, 1.05]},
                },
            }
        ],
    }
    return path, raw


@pytest.mark.parametrize("explicit_success", [False, True])
def test_checkpoint_freezes_effective_reward_defaults_when_program_yaml_changes(
    tmp_path, explicit_success
):
    from embodichain.learning.rl.train import (
        _configure_checkpoint_files,
        _gym_snapshot_fingerprint,
    )

    path, raw = _program_reward_config()
    if explicit_success:
        physical = yaml.safe_load((path.parent / "env.policy.yaml").read_text())
        physical["env"].setdefault("rewards", {})["manual_success"] = {
            "func": "success_reward",
            "params": {},
            "mode": "add",
            "weight": 1.0,
        }
        physical_path = tmp_path / "physical.yaml"
        physical_path.write_text(yaml.safe_dump(physical))
        raw["environment"]["component"] = str(physical_path)
    program = yaml.safe_load(
        (path.parent / "task_program/program.measured.yaml").read_text()
    )
    program_path = tmp_path / "program.yaml"
    program_path.write_text(yaml.safe_dump(program))
    raw["task_program"]["program"] = str(program_path)
    cfg = config_to_cfg(raw, source_path=path, _register_env=False)
    expected_success = 0 if explicit_success else 10
    assert cfg.rewards.composed_outcome.params["success"] == expected_success
    trainer = SimpleNamespace(env=SimpleNamespace(cfg=cfg), _checkpoint_config={})
    run = tmp_path / "run"
    _configure_checkpoint_files(
        trainer, tmp_path / "train.yaml", run, gym_config=path, gym_data=raw
    )
    checkpoint = run / "checkpoint.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"checkpoint fixture")
    trainer._checkpoint_callback(
        {"latest_checkpoint_path": str(checkpoint), "best_checkpoint_path": None}
    )
    snapshot = run / "configs/gym.yaml"
    frozen = yaml.safe_load(snapshot.read_text())
    fingerprint = trainer._checkpoint_gym_snapshot_hash
    assert _gym_snapshot_fingerprint(frozen) == fingerprint

    program["rewards"] = {
        "success": 70,
        "failure": -90,
        "milestone_budget": 4,
        "time_cost": 3,
        "weight": 2,
    }
    program_path.write_text(yaml.safe_dump(program))
    changed = config_to_cfg(raw, source_path=path, _register_env=False)
    assert changed.rewards.composed_outcome.params["success"] == 70
    restored = config_to_cfg(frozen, source_path=snapshot, _register_env=False)
    assert _gym_snapshot_fingerprint(frozen) == fingerprint
    assert (
        restored.rewards.composed_outcome.params == cfg.rewards.composed_outcome.params
    )
    assert (
        restored.rewards.composed_potential.weight
        == cfg.rewards.composed_potential.weight
    )
    assert {
        key: frozen["rl_task"]["reward_composition"][key] for key in program["rewards"]
    } == {
        "success": expected_success,
        "failure": -10,
        "milestone_budget": 1,
        "time_cost": 0,
        "weight": 1,
    }


def test_measured_place_accepts_the_linked_object_support_surface():
    path, raw = _program_reward_config()
    program = yaml.safe_load(
        (
            _ROOT / "examples/learning/task_program_progress/program_rewards.yaml"
        ).read_text()
    )
    raw["task_program"]["program"] = {"inline": program}
    raw["rl_task"]["reward_composition"] = deepcopy(program["rewards"])
    explicit = config_to_cfg(raw, source_path=path, _register_env=False)
    program["program"][1]["steps"]["place"]["on"] = "block_1"
    by_object = config_to_cfg(raw, source_path=path, _register_env=False)
    assert (
        by_object.observations.skill_objective_1.params["objective"]
        == explicit.observations.skill_objective_1.params["objective"]
    )


def test_call_index_objectives_remain_unambiguous_when_a_stage_name_shadows_an_alias(
    tmp_path,
):
    path, raw = _program_reward_config()
    program = yaml.safe_load(
        (path.parent / "task_program/program.measured.yaml").read_text()
    )
    program["program"][1]["segment"] = "call:0"
    raw["task_program"]["program"] = {"inline": program}
    raw["rl_task"]["success"]["stages"]["params"]["stage"] = "call:0"
    physical = yaml.safe_load((path.parent / "env.policy.yaml").read_text())
    for term in physical["env"]["rewards"].values():
        if term["params"].get("stage") == "stack_block":
            term["params"]["stage"] = "call:0"
    physical_path = tmp_path / "physical.yaml"
    physical_path.write_text(yaml.safe_dump(physical))
    raw["environment"]["component"] = str(physical_path)
    goals = yaml.safe_load(
        (
            _ROOT / "examples/learning/task_program_progress/program_rewards.yaml"
        ).read_text()
    )["rewards"]["skills"]
    raw["rl_task"]["reward_composition"]["skills"] = [
        {"call_index": index, "objective": goal["objective"]}
        for index, goal in enumerate(goals)
    ]
    cfg = config_to_cfg(raw, source_path=path, _register_env=False)
    assert [
        skill["call_index"] for skill in cfg.rl_task.reward_composition["skills"]
    ] == [0, 1]
    raw["rl_task"]["reward_composition"]["skills"][0] = {
        "stage": ("call", 0),
        "objective": goals[0]["objective"],
    }
    with pytest.raises(ValueError, match="stage must"):
        config_to_cfg(raw, source_path=path, _register_env=False)


def test_program_rewards_bind_to_the_same_semantic_object_and_endpoint():
    path, raw = _program_reward_config()
    cfg = config_to_cfg(raw, source_path=path, _register_env=False)
    assert "composed_potential" in vars(cfg.rewards)
    objective = raw["rl_task"]["reward_composition"]["skills"][0]["objective"]
    objective["binding"]["object"] = "block_1"
    with pytest.raises(ValueError, match="exact object"):
        config_to_cfg(raw, source_path=path, _register_env=False)
    objective["binding"]["object"] = "block_2"
    objective["binding"]["motion_part"] = "left_arm"
    with pytest.raises(ValueError, match="motion endpoint"):
        config_to_cfg(raw, source_path=path, _register_env=False)


def test_duplicate_program_reward_declarations_cannot_charge_an_occurrence_twice():
    path, raw = _program_reward_config()
    cfg = config_to_cfg(raw, source_path=path, _register_env=False)
    raw["rl_task"]["reward_composition"]["skills"].append(
        deepcopy(raw["rl_task"]["reward_composition"]["skills"][0])
    )
    with pytest.raises(ValueError, match="Duplicate skill shaping|Overlapping"):
        config_to_cfg(raw, source_path=path, _register_env=False)


@pytest.mark.parametrize("selection", ["opposite_hand", "missing_palm"])
def test_measured_hand_evidence_must_match_the_selected_grasp_endpoint(selection):
    path, raw = _program_reward_config()
    binding = raw["rl_task"]["reward_composition"]["skills"][0]["objective"]["binding"]
    if selection == "opposite_hand":
        for key in ("pad_links", "hand_links"):
            binding[key] = [link.replace("right_", "left_") for link in binding[key]]
    else:
        binding["hand_links"] = list(binding["pad_links"])
    with pytest.raises(ValueError, match="selected grasp|collision links"):
        config_to_cfg(raw, source_path=path, _register_env=False)


def test_measured_hand_links_are_resolved_from_the_selected_gripper():
    path, raw = _program_reward_config()
    binding = raw["rl_task"]["reward_composition"]["skills"][0]["objective"]["binding"]
    binding.pop("pad_links")
    binding.pop("hand_links")
    cfg = config_to_cfg(raw, source_path=path, _register_env=False)
    selected = cfg.observations.skill_objective_0.params["objective"]["binding"]
    assert selected["pad_links"] == ["right_link7", "right_link8"]
    assert set(selected["hand_links"]) == {
        "right_gripper_base",
        "right_link7",
        "right_link8",
    }


def _target_reward_config(target):
    path, raw = _program_reward_config()
    program = yaml.safe_load(
        (path.parent / "task_program/program.measured.yaml").read_text()
    )
    program["targets"] = {"destination": target}
    program["program"][1]["steps"] = {
        "place": {"object": "block_2", "at": "destination"}
    }
    raw["task_program"]["program"] = {"inline": program}
    objective = raw["rl_task"]["reward_composition"]["skills"][0]["objective"]
    objective["skill_id"] = "place"
    objective["binding"]["support"] = "block_1"
    objective["goal"] = {"position": list(target["position"])}
    if target["kind"] == "scene_relative":
        objective["goal"].update(reference=target["entity"], frame=target["frame"])
    raw["rl_task"]["reward_composition"]["skills"] = [
        {"stage": "stack_block", "objective": objective}
    ]
    return path, raw


@pytest.mark.parametrize("position", [[0, 0, 1], [0.0, 0.0, 1.0]])
def test_measured_world_targets_accept_equivalent_integer_and_float_coordinates(
    position,
):
    path, raw = _target_reward_config(
        {
            "kind": "pose",
            "frame": "world",
            "position": [0.0, 0.0, 1.0],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        }
    )
    raw["rl_task"]["reward_composition"]["skills"][0]["objective"]["goal"][
        "position"
    ] = position
    cfg = config_to_cfg(raw, source_path=path, _register_env=False)
    assert (
        cfg.observations.skill_objective_0.params["objective"]["goal"]["position"]
        == position
    )


@pytest.mark.parametrize("preserve", [True, False])
def test_place_at_honors_effective_orientation_option(preserve):
    path, raw = _target_reward_config(
        {
            "kind": "pose",
            "frame": "world",
            "position": [0.0, 0.0, 1.0],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        }
    )
    integration = yaml.safe_load(
        (path.parent / "task_program/integration.yaml").read_text()
    )
    integration["profile"]["skill_options"]["place"][
        "preserve_current_object_orientation"
    ] = preserve
    raw["task_program"]["integration"] = {"inline": integration}
    cfg = config_to_cfg(raw, source_path=path, _register_env=False)
    goal = cfg.observations.skill_objective_0.params["objective"]["goal"]
    if preserve:
        assert goal.get("preserve_orientation") is True
        assert "quaternion_xyzw" not in goal
    else:
        assert not goal.get("preserve_orientation", False)
        assert goal["quaternion_xyzw"] == [0.0, 0.0, 0.0, 1.0]


def test_program_scene_relative_goal_declares_occurrence_local_reference_snapshot():
    path, raw = _target_reward_config(
        {
            "kind": "scene_relative",
            "entity": "block_1",
            "frame": "world_axes",
            "position": [0.0, 0.0, 0.0],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        }
    )
    cfg = config_to_cfg(raw, source_path=path, _register_env=False)
    assert cfg.observations.skill_objective_0.params.get("freeze_reference") is True


@pytest.mark.parametrize("reference", ["reference_arm", "reference_tcp"])
def test_measured_scene_relative_goals_reject_unsupported_nonrigid_frames(
    reference, tmp_path
):
    path, raw = _target_reward_config(
        {
            "kind": "scene_relative",
            "entity": reference,
            "frame": "parent",
            "position": [0.0, 0.0, 0.0],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        }
    )
    integration = yaml.safe_load(
        (path.parent / "task_program/integration.yaml").read_text()
    )
    integration["scene_binding"]["articulations"] = [
        {"entity_id": "reference_arm", "simulation_uid": "reference_fixture"}
    ]
    integration["scene_binding"]["links"] = [
        {
            "entity_id": "reference_tcp",
            "articulation_id": "reference_arm",
            "native_link_name": "right_link6",
        }
    ]
    raw["task_program"]["integration"] = {"inline": integration}
    urdf = tmp_path / "reference.urdf"
    urdf.write_text(
        '<robot name="reference_fixture"><link name="root"/><link name="right_link6"/>'
        '<joint name="joint" type="revolute"><parent link="root"/><child link="right_link6"/>'
        '<axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint></robot>'
    )
    physical = yaml.safe_load((path.parent / "env.policy.yaml").read_text())
    physical["simulation"]["articulation"] = [
        {"uid": "reference_fixture", "fpath": str(urdf)}
    ]
    physical_path = tmp_path / "reference.yaml"
    physical_path.write_text(yaml.safe_dump(physical))
    raw["environment"]["component"] = str(physical_path)
    raw["rl_task"]["reward_composition"]["skills"][0]["objective"]["goal"].pop(
        "reference"
    )
    with pytest.raises(ValueError, match="rigid-object reference"):
        config_to_cfg(raw, source_path=path, _register_env=False)


def test_asset_replacement_rejects_measured_goals_before_reset_event(tmp_path):
    path, raw = _program_reward_config()
    physical = yaml.safe_load((path.parent / "env.policy.yaml").read_text())
    physical["env"]["events"]["replace_goal"] = {
        "func": "replace_assets_from_group",
        "mode": "reset",
        "params": {"entity_cfg": {"uid": "block_2"}, "folder_path": "unused"},
    }
    physical_path = tmp_path / "replace.yaml"
    physical_path.write_text(yaml.safe_dump(physical))
    raw["environment"]["component"] = str(physical_path)
    with pytest.raises(ValueError, match="replacement.*measured|measured.*replacement"):
        config_to_cfg(raw, source_path=path, _register_env=False)


def test_multicall_parent_segment_id_is_valid_for_success_and_explicit_rewards(
    tmp_path,
):
    from embodichain.lab.gym.envs.managers.cfg import RewardCfg
    from embodichain.lab.gym.envs.managers.rewards import program_stage_reward
    from embodichain.lab.task_program.integrations.progress import (
        _validate_policy_deployment,
    )

    path, raw = _program_reward_config()
    raw["id"] = "MultiCallParentRewardFixture-v1"
    physical = yaml.safe_load((path.parent / "env.policy.yaml").read_text())
    physical["env"]["rewards"] = {}
    physical_path = tmp_path / "multicall.yaml"
    physical_path.write_text(yaml.safe_dump(physical))
    raw["environment"]["component"] = str(physical_path)
    program = yaml.safe_load(
        (path.parent / "task_program/program.measured.yaml").read_text()
    )
    pick, place = program["program"]
    program["program"] = [
        {**pick, "segment": "cycle", "steps": [pick["steps"], place["steps"]]}
    ]
    raw["task_program"]["program"] = {"inline": program}
    goals = yaml.safe_load(
        (
            _ROOT / "examples/learning/task_program_progress/program_rewards.yaml"
        ).read_text()
    )["rewards"]["skills"]
    raw["rl_task"]["reward_composition"]["skills"] = [
        {"call_index": i, "objective": item["objective"]}
        for i, item in enumerate(goals)
    ]
    cfg = config_to_cfg(raw, source_path=path)
    registration = get_env_spec(raw["id"]).task_program_adapter_factory.registration
    compiled = registration.catalog.preflight(cfg.task_program, strict_contracts=True)
    parent = next(compiled.iter_segments()).segment_id
    cfg.rl_task.success["stages"].params["stage"] = parent
    cfg.rewards.explicit_parent = RewardCfg(
        func=program_stage_reward,
        mode="add",
        weight=2.0,
        params={"stage": parent, "mode": "first_achievement", "scope": "occurrence"},
    )
    result = _validate_policy_deployment(cfg, registration)
    assert len(next(result.iter_segments()).calls) == 2


@pytest.mark.parametrize("declaration", ["omitted", "null"])
def test_standalone_skill_cannot_be_silently_ignored_without_reward_composition(
    declaration,
):
    raw = yaml.safe_load(_CONFIG.read_text())
    raw["rl_task"]["skill"] = {
        "skill_id": "move_joints",
        "binding": {"robot": "robot", "motion_part": "arm"},
        "goal": {"positions": [0.0] * 7},
    }
    if declaration == "null":
        raw["rl_task"]["reward_composition"] = None
    with pytest.raises(ValueError, match="skill.*reward_composition"):
        config_to_cfg(raw, source_path=_CONFIG, _register_env=False)


def test_outcome_clone_preserves_isolation_aliasing_cycles_and_custom_types() -> None:
    from embodichain.lab.gym.envs.embodied_env import _clone_outcome_value

    # 1. Newly sealed standard outcome isolation across every nested section.
    env = _env()
    env.termination_manager = None
    env.physical_objective = None
    env.task_program_progress = None
    env._final_acceptance_rules = ()
    env._demo_episode_metadata = [{}, {}]
    env._elapsed_steps = torch.tensor([12, 34], dtype=torch.long)
    env.episode_context._begin_episode([0, 1])
    env.episode_context._finish_initialization([0, 1])
    info = {"success": torch.tensor([True, False])}
    reports = env._seal_step_outcomes(
        torch.tensor([0, 1]),
        torch.tensor([False, True]),
        torch.tensor([False, False]),
        info,
    )
    assert reports is not None
    sealed0 = env._demo_episode_metadata[0]["episode_outcome"]
    report0 = reports[0]
    assert report0 == sealed0
    assert report0 is not sealed0
    for section in ("identity", "execution", "physical", "acceptance", "termination"):
        assert report0[section] is not sealed0[section]
    assert report0["execution"]["segments"] is not sealed0["execution"]["segments"]
    report0["identity"]["episode"] = -99
    report0["execution"]["segments"].append({"injected": True})
    report0["physical"]["objective"] = {"mutated": 1}
    report0["acceptance"]["accepted"] = False
    report0["termination"]["reason"] = "tampered"
    report0["persistence"] = {
        "dataset_selected": True,
        "dataset": ["x"],
        "trajectory": None,
    }
    assert sealed0["identity"]["episode"] != -99
    assert sealed0["execution"]["segments"] == []
    assert sealed0["physical"]["objective"] is None
    assert sealed0["acceptance"]["accepted"] is True
    assert sealed0["termination"]["reason"] == "success"
    assert sealed0["persistence"] is None

    # 2. Already-sealed outcome with unknown custom keys and intra-report shared references.
    shared = {"flag": 1, "items": [10, 20]}
    existing = {
        "identity": {"row": 1, "custom_ref": shared},
        "custom_section": {"alias": shared, "tuple_with_mutable": (shared, 2)},
        "persistence": None,
    }
    env._demo_episode_metadata[1] = {"episode_outcome": existing}
    already_info = {"success": torch.tensor([False, False])}
    already_reports = env._seal_step_outcomes(
        torch.tensor([1]),
        torch.tensor([False, True]),
        torch.tensor([False, False]),
        already_info,
    )
    cloned1 = already_reports[1]
    assert cloned1 == existing
    assert cloned1["identity"]["custom_ref"] is cloned1["custom_section"]["alias"]
    assert (
        cloned1["identity"]["custom_ref"]
        is cloned1["custom_section"]["tuple_with_mutable"][0]
    )
    assert cloned1["identity"]["custom_ref"] is not shared
    cloned1["identity"]["custom_ref"]["flag"] = 999
    cloned1["identity"]["custom_ref"]["items"].append(30)
    assert shared == {"flag": 1, "items": [10, 20]}

    # 3. Cyclic plain dict/list and cyclic tuple fallback.
    cyc_dict: dict[str, object] = {"k": 1}
    cyc_dict["self"] = cyc_dict
    cyc_list: list[object] = []
    cyc_list.append(cyc_list)
    cyc_dict["list"] = cyc_list
    cloned_cyc = _clone_outcome_value(cyc_dict)
    assert cloned_cyc is not cyc_dict
    assert cloned_cyc["self"] is cloned_cyc
    assert cloned_cyc["list"] is not cyc_list
    assert cloned_cyc["list"][0] is cloned_cyc["list"]

    holder: list[object] = []
    cyc_tuple = (holder,)
    holder.append(cyc_tuple)
    cloned_tuple = _clone_outcome_value(cyc_tuple)
    assert cloned_tuple is not cyc_tuple
    assert cloned_tuple[0] is not holder
    assert cloned_tuple[0][0] is cloned_tuple

    # 4. Non-plain container subclass / custom object / Tensor fallback keeps aliasing.
    class CustomDict(dict):
        pass

    custom = CustomDict(a=1)
    tensor = torch.tensor([1.0, 2.0])
    payload = {
        "plain": shared,
        "plain_alias": shared,
        "custom": custom,
        "custom_alias": custom,
        "t": tensor,
    }
    cloned_payload = _clone_outcome_value(payload)
    assert isinstance(cloned_payload["custom"], CustomDict)
    assert cloned_payload["custom"] is cloned_payload["custom_alias"]
    assert cloned_payload["custom"] is not custom
    assert cloned_payload["plain"] is cloned_payload["plain_alias"]
    assert cloned_payload["plain"] is not shared
    assert torch.equal(cloned_payload["t"], tensor)
    assert cloned_payload["t"] is not tensor
