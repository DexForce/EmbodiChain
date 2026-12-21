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

"""Tests for segment-aware demonstration execution and annotations."""

from __future__ import annotations
from embodichain.lab.gym.utils.gym_utils import _init_raw_rollout
from tensordict import TensorDict

from embodichain.lab.gym.envs.episode_context import EpisodeContext

import threading
from contextlib import nullcontext
from types import MethodType, SimpleNamespace
from typing import Any
from unittest.mock import Mock
from uuid import UUID

import pytest
import torch

from embodichain.lab.gym.envs.demo import (
    DemoExecutionCfg,
    DemoQualification,
    DemoSegment,
    DemoSegmentResult,
    execute_demo_episode,
)
from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv, EmbodiedEnvCfg
from embodichain.lab.gym.envs.expert_trajectory import build_expert_action_spec
from embodichain.lab.gym.envs.types import ControllerAction
from embodichain.lab.gym.envs.managers import (
    EventCfg,
    Functor,
)
from embodichain.lab.gym.envs.managers.record import record_camera_data


def test_demo_segment_result_owns_json_safe_lifecycle_metadata() -> None:
    metadata = {
        "runtime": {"status": "completed"},
        "validation": {"accepted_mask": [True, False]},
    }
    result = DemoSegmentResult(
        segment_id=0,
        name="place",
        start_step=0,
        end_step=2,
        success=False,
        metadata=metadata,
    )

    metadata["runtime"]["status"] = "mutated"
    exported = result.to_metadata()
    exported["metadata"]["validation"]["accepted_mask"][0] = False

    assert result.metadata["runtime"]["status"] == "completed"
    assert result.metadata["validation"]["accepted_mask"] == [True, False]


def test_demo_segment_result_rejects_non_json_metadata() -> None:
    with pytest.raises(TypeError, match="non-JSON value Tensor"):
        DemoSegmentResult(
            segment_id=0,
            name="place",
            start_step=0,
            end_step=1,
            success=True,
            metadata={"mask": torch.tensor([True])},
        )


@pytest.mark.parametrize(
    ("validation", "expected"),
    [
        (
            {
                "runtime_success_mask": [False],
                "post_policy_success_mask": None,
                "validators": [],
                "accepted_mask": [False],
            },
            "runtime_failed",
        ),
        (
            {
                "runtime_success_mask": [True],
                "post_policy_success_mask": [False],
                "validators": [],
                "accepted_mask": [False],
            },
            "post_policy_failed",
        ),
        (
            {
                "runtime_success_mask": [True],
                "post_policy_success_mask": [True],
                "validators": [{"result_mask": [False]}],
                "accepted_mask": [False],
            },
            "validation_failed",
        ),
    ],
)
def test_demo_segment_result_preserves_first_authoritative_failure_phase(
    validation: dict[str, object], expected: str
) -> None:
    result = DemoSegmentResult(
        segment_id=0,
        name="place",
        start_step=0,
        end_step=2,
        success=False,
        failure_reason="segment_validation_failed",
        metadata={"validation": validation},
        active=(True,),
        start_steps=(0,),
        end_steps=(2,),
        successes=(False,),
        failure_reasons=("segment_validation_failed",),
    )

    assert result.outcome_kind == expected
    assert result.outcome_kinds == (expected,)
    assert result.to_metadata(0)["outcome_kind"] == expected


def test_demo_execution_cfg_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="mode must be"):
        DemoExecutionCfg(mode="resume")  # type: ignore[arg-type]


def test_demo_execution_cfg_rejects_failed_fragment_policy_in_continuous_mode() -> None:
    with pytest.raises(ValueError, match="only valid in segment_fragments"):
        DemoExecutionCfg(save_failed_fragments=True)


def _controller_action_env() -> EmbodiedEnv:
    env = object.__new__(EmbodiedEnv)
    env._num_envs = 2
    env._traj_buffer = None
    env.action_manager = Mock()
    env.dataset_manager = Mock()
    env._demo_no_auto_reset = False
    env.active_joint_ids = [0, 1, 2]
    env.robot = Mock()
    env.robot.get_qpos.return_value = torch.zeros(2, 3)
    env.sim = Mock(device=torch.device("cpu"))
    return env


def test_embodied_env_skips_preprocessing_for_controller_action() -> None:
    env = _controller_action_env()
    action = ControllerAction(value=torch.ones(2, 3))

    normalized = env._normalize_demo_action(action)
    prepared = env._preprocess_action(normalized)

    assert isinstance(normalized, ControllerAction)
    assert normalized is not action
    assert isinstance(prepared, ControllerAction)
    assert prepared is not normalized
    assert torch.equal(prepared.value, action.value)
    env.action_manager.process_action.assert_not_called()


def test_embodied_env_preprocesses_raw_action_before_controller_validation() -> None:
    env = _controller_action_env()
    raw_action = torch.ones(2, 3)

    processed = env._preprocess_action(raw_action)

    assert torch.equal(processed, raw_action)
    env.action_manager.process_action.assert_called_once_with(raw_action)


def test_policy_action_processes_and_applies_through_manager() -> None:
    env = _controller_action_env()
    raw_action = torch.ones(2, 3)

    processed = env._preprocess_action(raw_action)
    returned = env._step_action(processed)

    env.action_manager.process_action.assert_called_once_with(raw_action)
    env.action_manager.apply_action.assert_called_once_with()
    torch.testing.assert_close(returned, raw_action)


def test_policy_action_masks_completed_demo_rows_through_manager() -> None:
    """Sticky vector-demo completion delegates safe row masking to the manager."""
    env = _controller_action_env()
    env._demo_no_auto_reset = True
    env._demo_active_mask = torch.tensor([False, True])
    raw_action = torch.ones(2, 3)

    env._preprocess_action(raw_action)

    env.action_manager.mask_inactive.assert_called_once_with(env._demo_active_mask)


def test_raw_demo_action_masks_completed_rows_without_action_manager() -> None:
    """Sticky vector demos also hold inactive rows on the legacy path."""
    env = _controller_action_env()
    env.action_manager = None
    env.dataset_manager = None
    env._demo_no_auto_reset = True
    env._demo_active_mask = torch.tensor([False, True])

    processed = env._preprocess_action(torch.ones(2, 3))

    torch.testing.assert_close(processed[0], torch.zeros(3))
    torch.testing.assert_close(processed[1], torch.ones(3))


def test_controller_action_refreshes_executed_qpos_snapshot() -> None:
    """A direct controller command must not reuse a prior manager snapshot."""
    env = _controller_action_env()
    env._last_action_manager_qpos = torch.full((2, 3), 99.0)

    prepared = env._preprocess_action(ControllerAction(torch.ones(2, 3)))

    assert isinstance(prepared, ControllerAction)
    torch.testing.assert_close(env._last_action_manager_qpos, torch.ones(2, 3))


@pytest.mark.parametrize("expert_recording", [False, True])
def test_action_snapshot_requires_a_recorder(expert_recording: bool) -> None:
    """Training processes actions without reading an unused qpos snapshot."""
    env = _controller_action_env()
    env.dataset_manager = None
    env.rollout_buffer = object() if expert_recording else None
    env._rollout_buffer_mode = "expert"
    env.action_manager._processed_qpos.return_value = torch.ones(2, 3)

    env._preprocess_action(torch.ones(2, 3))

    env.action_manager.process_action.assert_called_once()
    assert env.action_manager._processed_qpos.call_count == int(expert_recording)
    if expert_recording:
        torch.testing.assert_close(env._last_action_manager_qpos, torch.ones(2, 3))
    else:
        assert env._last_action_manager_qpos is None


def test_policy_history_snapshots_manager_owned_flat_action() -> None:
    """Dataset history captures manager state after validation and owns it."""
    env = _controller_action_env()
    env._record_raw_actions = True
    env._raw_action_history = [[], []]
    manager_action = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    env.action_manager.action = manager_action

    env._preprocess_action(manager_action.clone())
    manager_action.fill_(9.0)

    torch.testing.assert_close(
        env.get_raw_action_history(0), torch.tensor([[0.1, 0.2, 0.3]])
    )


def test_controller_action_does_not_append_policy_history() -> None:
    """Expert controller commands never masquerade as policy actions."""
    env = _controller_action_env()
    env._record_raw_actions = False
    env._raw_action_history = [[], []]

    env._preprocess_action(ControllerAction(torch.ones(2, 3)))

    assert env.get_raw_action_history(0).shape == (0, 0)


def test_action_histories_allocate_on_first_recorded_sample() -> None:
    """Disabled recording stays empty; first samples retain owned snapshots."""
    env = _controller_action_env()
    env._raw_action_history = None
    env._expert_controller_qpos_history = None
    env._record_raw_actions = False
    action = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    env._record_raw_action(action)
    env._record_expert_controller_qpos(None, torch.tensor([1]))
    assert env._raw_action_history is None
    assert env._expert_controller_qpos_history is None
    assert env.get_raw_action_history(0).shape == (0, 0)
    assert env.get_expert_controller_qpos_history(1).shape == (0, 3)

    env._record_raw_actions = True
    env._record_raw_action(action)
    env._record_expert_controller_qpos(action, torch.tensor([1]))
    expected = action.clone()
    action.fill_(99)
    torch.testing.assert_close(env.get_raw_action_history(0), expected[0:1])
    torch.testing.assert_close(env.get_expert_controller_qpos_history(1), expected[1:2])
    assert env.get_expert_controller_qpos_history(0).shape == (0, 3)


def test_policy_recorder_rejects_controller_action_before_execution() -> None:
    """A controller-ready expert cannot enter a policy dataset layout."""
    env = _controller_action_env()
    env._record_raw_actions = True

    with pytest.raises(ValueError, match="policy action recording"):
        env._preprocess_action(ControllerAction(torch.ones(2, 3)))

    env.action_manager.process_action.assert_not_called()


def test_policy_recorder_validates_before_manager_processing() -> None:
    """Invalid contract actions fail before term state or robot commands change."""
    env = _controller_action_env()
    env._record_raw_actions = True
    env.dataset_manager = Mock()
    env.dataset_manager.validate_policy_action.side_effect = ValueError(
        "invalid policy action"
    )
    action = torch.ones(2, 3)

    with pytest.raises(ValueError, match="invalid policy action"):
        env._preprocess_action(action)

    env.dataset_manager.validate_policy_action.assert_called_once_with(action)
    env.action_manager.process_action.assert_not_called()


def _policy_rollout_env() -> EmbodiedEnv:
    from gymnasium.spaces import Box

    env = _controller_action_env()
    env._explicit_policy_rollout = True
    env._record_raw_actions = True
    env._raw_action_history = [[], []]
    env.dataset_manager = None
    env.action_manager.total_action_dim = 7
    env.action_manager.single_action_space = Box(-1.0, 1.0, shape=(7,))

    def process_action(action: torch.Tensor) -> None:
        env.action_manager.action = action.clone()

    env.action_manager.process_action.side_effect = process_action
    return env


def test_policy_request_rollout_preserves_legacy_config_default() -> None:
    assert EmbodiedEnvCfg().rollout_action_semantics == "expert_controller_command"
    assert (
        EmbodiedEnvCfg(
            rollout_action_semantics="policy_request"
        ).rollout_action_semantics
        == "policy_request"
    )


def test_explicit_policy_rollout_records_without_dataset_manager() -> None:
    env = _policy_rollout_env()
    action = torch.full((2, 7), 0.25)
    prepared = env._preprocess_action(action)
    env._step_action(prepared)

    env.action_manager.process_action.assert_called_once_with(action)
    env.action_manager.apply_action.assert_called_once_with()
    torch.testing.assert_close(env.get_raw_action_history(0), action[:1])


@pytest.mark.parametrize("invalid", ["nonfinite", "bounds", "shape", "dtype"])
def test_explicit_policy_rollout_rejects_invalid_request_before_processing(
    invalid: str,
) -> None:
    env = _policy_rollout_env()
    action = torch.zeros(2, 7)
    if invalid == "nonfinite":
        action[0, 0] = float("nan")
    elif invalid == "bounds":
        action[0, -1] = 1.01
    elif invalid == "shape":
        action = action[:, :-1]
    else:
        action = action.to(torch.long)
    with pytest.raises((TypeError, ValueError)):
        env._preprocess_action(action)
    env.action_manager.process_action.assert_not_called()
    assert env.get_raw_action_history(0).shape == (0, 0)


def test_policy_trajectory_uses_policy_action_space() -> None:
    """Action-managed trajectories allocate the flat policy width."""
    policy_space = object()
    expert_space = object()
    env = SimpleNamespace(
        action_manager=object(),
        action_space=policy_space,
        _expert_action_space=expert_space,
    )

    assert EmbodiedEnv._trajectory_action_space(env) is policy_space


def test_policy_trajectory_metadata_uses_action_descriptors() -> None:
    """Saved policy trajectories never advertise an expert qvel layout."""
    descriptor = SimpleNamespace(to_dict=lambda: {"name": "arm_action"})
    env = SimpleNamespace(
        _trajectory_action_kind="policy",
        action_manager=SimpleNamespace(
            total_action_dim=2,
            descriptors=(descriptor,),
        ),
        expert_action_spec=build_expert_action_spec(
            joint_names=["joint_0", "joint_1"],
            joint_command_mode="position_velocity",
        ),
        step_dt=0.04,
    )

    metadata = EmbodiedEnv._trajectory_action_metadata(env)

    assert metadata == {
        "action_kind": "policy",
        "action_dim": 2,
        "action_terms": [{"name": "arm_action"}],
    }
    assert "qvel_slice" not in metadata


def test_policy_trajectory_ignores_expert_position_velocity_encoding() -> None:
    """Flat policy trajectories retain manager raw input regardless of expert mode."""
    env = _controller_action_env()
    env._traj_buffer = object()
    env._trajectory_action_kind = "policy"
    env._record_raw_actions = False
    env.expert_action_spec = build_expert_action_spec(
        joint_names=["joint_0", "joint_1", "joint_2"],
        joint_command_mode="position_velocity",
    )
    manager_action = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    env.action_manager.action = manager_action

    env._preprocess_action(manager_action.clone())

    torch.testing.assert_close(env._traj_raw_action, manager_action)


def test_policy_trajectory_rejects_controller_action() -> None:
    """One fixed-width trajectory cannot mix policy and expert schemas."""
    env = _controller_action_env()
    env._traj_buffer = object()
    env._trajectory_action_kind = "policy"

    with pytest.raises(ValueError, match="policy trajectory"):
        env._preprocess_action(ControllerAction(torch.ones(2, 3)))


@pytest.mark.parametrize("key", ["qpos", "qvel"])
def test_controller_action_bypasses_manager(key: str) -> None:
    env = _controller_action_env()
    value = TensorDict({key: torch.zeros(env.num_envs, 3)}, batch_size=[env.num_envs])

    prepared = env._preprocess_action(ControllerAction(value))
    returned = env._step_action(prepared)

    env.action_manager.process_action.assert_not_called()
    env.action_manager.apply_action.assert_not_called()
    getattr(env.robot, f"set_{key}").assert_called_once()
    torch.testing.assert_close(returned[key], value[key])


def test_embodied_env_validates_controller_action_batch_size() -> None:
    env = _controller_action_env()
    action = ControllerAction(value=torch.ones(1, 3))

    with pytest.raises(ValueError, match=r"shape \(num_envs, D\)"):
        env._preprocess_action(action)


def test_embodied_env_rejects_unsupported_controller_action_key() -> None:
    env = _controller_action_env()
    action = ControllerAction(
        value=TensorDict({"eef_pose": torch.ones(2, 7)}, batch_size=[2])
    )

    with pytest.raises(ValueError, match="must contain at least one"):
        env._preprocess_action(action)


def test_embodied_env_preserves_controller_action_auxiliary_fields() -> None:
    env = _controller_action_env()
    action = ControllerAction(
        value=TensorDict(
            {
                "qpos": torch.ones(2, 3),
                "ik_success": torch.tensor([True, False]),
            },
            batch_size=[2],
        )
    )

    controller = env._preprocess_action(action)

    assert isinstance(controller, ControllerAction)
    assert torch.equal(controller.value["ik_success"], torch.tensor([True, False]))


def test_position_velocity_trajectory_recording_captures_effective_targets() -> None:
    env = _controller_action_env()
    env._traj_buffer = object()
    env.expert_action_spec = build_expert_action_spec(
        joint_names=["joint_0", "joint_1", "joint_2"],
        joint_command_mode="position_velocity",
    )
    action = ControllerAction(
        value=TensorDict(
            {
                "qpos": torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
                "qvel": torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
            },
            batch_size=[2],
        )
    )

    env._preprocess_action(action)

    torch.testing.assert_close(
        env._traj_raw_action,
        torch.tensor(
            [
                [1.0, 2.0, 3.0, 0.1, 0.2, 0.3],
                [4.0, 5.0, 6.0, 0.4, 0.5, 0.6],
            ]
        ),
    )


class _SegmentedEnv:
    """Small environment stub that supports lazy two-segment planning."""

    def __init__(self) -> None:
        self.num_envs = 1
        self.state = 0
        self.actions: list[int] = []
        self.no_auto_reset_during_steps: list[bool] = []
        self.segment_results = []

    def create_demo_segments(self):
        yield DemoSegment(
            actions=(1, 2),
            name="pick_a",
            target_uid="object_a",
            instruction="place object a",
        )
        assert self.state == 2
        yield DemoSegment(
            actions=(3,),
            name="pick_b",
            target_uid="object_b",
            instruction="place object b",
        )

    def step(self, action: int):
        self.actions.append(action)
        self.state = action
        self.no_auto_reset_during_steps.append(self._demo_no_auto_reset)
        success = torch.tensor([action == 3])
        return (
            None,
            torch.zeros(1),
            torch.zeros(1, dtype=torch.bool),
            torch.zeros(1, dtype=torch.bool),
            {"success": success},
        )

    def is_task_success(self) -> torch.Tensor:
        return torch.tensor([self.state == 3])

    def _end_demo_segment_recording(self, result) -> None:
        self.segment_results.append(result)


def test_execute_demo_episode_runs_lazy_segments_as_one_episode() -> None:
    """A task can plan the second object after the first segment executes."""
    env = _SegmentedEnv()

    result = execute_demo_episode(env, episode_index=7)

    assert env.actions == [1, 2, 3]
    assert result.length == 3
    assert result.completed
    assert result.all_success
    assert result.terminal_reason == "success"
    assert [(item.start_step, item.end_step) for item in result.segments] == [
        (0, 2),
        (2, 3),
    ]
    assert [item.target_uid for item in result.segments] == ["object_a", "object_b"]
    assert all(env.no_auto_reset_during_steps)
    assert not env._demo_no_auto_reset


@pytest.mark.parametrize("total", [None, 3])
def test_execute_demo_episode_exposes_declared_progress_total_for_lazy_actions(
    total,
) -> None:
    """A progress wrapper can render a total without consuming a generator."""

    class _ProgressTotalEnv(_SegmentedEnv):
        def create_demo_segments(self):
            def actions():
                for action in (1, 2, 3):
                    assert self.state == action - 1
                    yield action

            return (
                DemoSegment(
                    actions=actions(),
                    name="move_cube",
                    progress_total_steps=total,
                ),
            )

    def progress(actions, description: str):
        assert description == "Ep 0 · Seg #1 · move_cube"
        assert env.actions == []
        if total is None:
            with pytest.raises(TypeError):
                len(actions)
        else:
            assert len(actions) == total
        return actions

    env = _ProgressTotalEnv()
    result = execute_demo_episode(env, progress=progress)

    assert result.all_success


class _LifecycleMetadataEnv:
    """Populate one shared metadata mapping at lazy lifecycle boundaries."""

    def __init__(self) -> None:
        self.num_envs = 1
        self.lifecycle = {"runtime": None, "validation": None}

    def create_demo_segments(self):
        def actions():
            yield 1
            self.lifecycle["runtime"] = {"status": "completed"}

        def validate() -> bool:
            self.lifecycle["validation"] = {"accepted_mask": [True]}
            return True

        return (
            DemoSegment(
                actions=actions(),
                name="lifecycle",
                metadata=self.lifecycle,
                validator=validate,
            ),
        )

    def step(self, action: int):
        del action
        return (
            None,
            torch.zeros(1),
            torch.zeros(1, dtype=torch.bool),
            torch.zeros(1, dtype=torch.bool),
            {"success": torch.tensor([True])},
        )

    def is_task_success(self) -> torch.Tensor:
        return torch.tensor([True])


class _EmptySuccessfulSegmentEnv:
    """Expose an empty ordinary segment whose callbacks otherwise succeed."""

    num_envs = 1

    def __init__(self) -> None:
        self.validator_calls = 0
        self.step_calls = 0

    def create_demo_segments(self):
        return (
            DemoSegment(
                actions=(),
                name="empty",
                validator=self._validate,
            ),
        )

    def _validate(self) -> bool:
        self.validator_calls += 1
        return True

    def step(self, action: object):
        del action
        self.step_calls += 1
        raise AssertionError("An empty segment must not call env.step().")

    @staticmethod
    def is_task_success() -> torch.Tensor:
        return torch.tensor([True])


def test_execute_demo_episode_snapshots_finalized_lifecycle_metadata() -> None:
    env = _LifecycleMetadataEnv()

    result = execute_demo_episode(env)
    env.lifecycle["runtime"]["status"] = "mutated"

    assert result.segments[0].metadata == {
        "runtime": {"status": "completed"},
        "validation": {"accepted_mask": [True]},
    }


def test_empty_ordinary_segment_keeps_existing_empty_segment_guard() -> None:
    env = _EmptySuccessfulSegmentEnv()

    result = execute_demo_episode(env)

    assert env.step_calls == 0
    assert env.validator_calls == 0
    assert not result.completed
    assert result.terminal_reason == "empty_segment"
    assert result.segments[0].failure_reason == "empty_segment"


class _GeneratorFailureEnv:
    """Raise between lazy actions and expose an emergency hold callback."""

    def __init__(self) -> None:
        self.num_envs = 1
        self.actions: list[int] = []
        self.abort_calls: list[tuple[str, bool]] = []

    def create_demo_segments(self):
        def actions():
            yield 1
            raise ValueError("planner stream failed")

        def abort(reason: str, *, last_action_consumed: bool):
            self.abort_calls.append((reason, last_action_consumed))
            yield 0

        return (DemoSegment(actions=actions(), abort_actions=abort),)

    def step(self, action: int):
        self.actions.append(action)
        return (
            None,
            torch.zeros(1),
            torch.zeros(1, dtype=torch.bool),
            torch.zeros(1, dtype=torch.bool),
            {},
        )


def test_action_generator_failure_safe_stops_before_propagating() -> None:
    env = _GeneratorFailureEnv()
    observations = []

    def observe(active, action, observation):
        observations.append((active, action, observation))

    with pytest.raises(RuntimeError, match="action generation") as error:
        execute_demo_episode(env, step_observer=observe)

    assert isinstance(error.value.__cause__, ValueError)
    assert env.actions == [1, 0]
    assert env.abort_calls == [("action_generation_failed", True)]
    # Both the acknowledged command and the safe hold are real boundaries.
    assert observations == [((True,), 1, None), ((True,), 0, None)]


class _TerminatingEnv(_SegmentedEnv):
    def create_demo_segments(self):
        return (DemoSegment(actions=(1, 2, 3), name="pick"),)

    def step(self, action: int):
        self.actions.append(action)
        self.state = action
        self.no_auto_reset_during_steps.append(self._demo_no_auto_reset)
        terminated = torch.tensor([action == 2])
        return (
            None,
            torch.zeros(1),
            terminated,
            torch.zeros(1, dtype=torch.bool),
            {"success": terminated.clone()},
        )


def test_execute_demo_episode_stops_immediately_on_success_termination() -> None:
    """No action after a terminal transition leaks into the next episode."""
    env = _TerminatingEnv()

    result = execute_demo_episode(env)

    assert env.actions == [1, 2]
    assert result.length == 2
    assert result.completed
    assert result.all_success
    assert result.terminal_reason == "success"


class _StaggeredVectorEnv:
    """Two-row stub whose environments reach success on different steps."""

    def __init__(self) -> None:
        self.num_envs = 2
        self.step_count = 0
        self.actions: list[int] = []
        self.masked_actions: list[tuple[int, tuple[bool, ...]]] = []
        self.requested_second_segment = False

    def create_demo_segments(self):
        yield DemoSegment(actions=(1, 2, 3, 4), name="shared")
        self.requested_second_segment = True
        yield DemoSegment(actions=(5,), name="must_not_run")

    def _mask_demo_action(self, action: int, active_mask: tuple[bool, ...]) -> int:
        self.masked_actions.append((action, active_mask))
        return action

    def step(self, action: int):
        self.actions.append(action)
        self.step_count += 1
        terminated = torch.tensor(
            [self.step_count == 1, self.step_count == 3], dtype=torch.bool
        )
        return (
            None,
            torch.zeros(self.num_envs),
            terminated,
            torch.zeros(self.num_envs, dtype=torch.bool),
            {"success": terminated.clone()},
        )

    def is_task_success(self) -> torch.Tensor:
        return torch.ones(self.num_envs, dtype=torch.bool)


def test_execute_demo_episode_supports_staggered_vector_success() -> None:
    """A completed row freezes while unfinished rows continue their shared plan."""
    env = _StaggeredVectorEnv()

    result = execute_demo_episode(env)

    assert env.actions == [1, 2, 3]
    assert env.masked_actions == [(2, (False, True)), (3, (False, True))]
    assert not env.requested_second_segment
    assert result.length == 3
    assert result.lengths == (1, 3)
    assert result.completed_by_env == (True, True)
    assert result.terminal_reasons == ("success", "success")
    assert result.terminated == (True, True)
    assert result.all_success
    assert result.segments[0].end_steps == (1, 3)
    assert result.segments[0].successes == (True, True)


class _VectorFailureEnv(_StaggeredVectorEnv):
    def create_demo_segments(self):
        return (DemoSegment(actions=(1, 2, 3), name="shared"),)

    def step(self, action: int):
        self.actions.append(action)
        self.step_count += 1
        terminated = torch.tensor([self.step_count == 2, False], dtype=torch.bool)
        return (
            None,
            torch.zeros(self.num_envs),
            terminated,
            torch.zeros(self.num_envs, dtype=torch.bool),
            {"success": torch.zeros(self.num_envs, dtype=torch.bool)},
        )


def test_vector_failure_aborts_peer_and_preserves_per_env_reason() -> None:
    """Batch-atomic failure distinguishes the failing row from its peer."""
    env = _VectorFailureEnv()

    result = execute_demo_episode(env)

    assert env.actions == [1, 2]
    assert not result.completed
    assert result.terminal_reason == "failure"
    assert result.terminal_reasons == ("failure", "batch_aborted")
    assert result.terminated == (True, False)
    assert result.success == (False, False)
    assert result.lengths == (2, 2)


class _RowIndependentFailureEnv(_VectorFailureEnv):
    def create_demo_segments(self):
        return (
            DemoSegment(
                actions=(1, 2, 3),
                name="shared",
                failure_policy="row_independent",
            ),
        )


def test_row_independent_failure_freezes_only_failed_environment() -> None:
    env = _RowIndependentFailureEnv()

    result = execute_demo_episode(env)

    assert env.actions == [1, 2, 3]
    assert env.masked_actions == [(3, (False, True))]
    assert result.completed_by_env == (False, True)
    assert result.terminal_reasons == ("failure", "success")
    assert result.success == (False, True)
    assert result.lengths == (2, 3)


class _ValidatedSegmentEnv(_SegmentedEnv):
    def __init__(self, validation: bool) -> None:
        super().__init__()
        self.validation = validation
        self.requested_second_segment = False

    def create_demo_segments(self):
        yield DemoSegment(
            actions=(1,),
            name="pick",
            validator=lambda: torch.tensor([self.validation]),
        )
        self.requested_second_segment = True
        yield DemoSegment(actions=(3,), name="place")


def test_segment_validator_stops_invalid_lazy_plan() -> None:
    """Subtask validation is independent from episode-level Gym termination."""
    env = _ValidatedSegmentEnv(validation=False)

    result = execute_demo_episode(env)

    assert env.actions == [1]
    assert not env.requested_second_segment
    assert not result.completed
    assert result.terminal_reason == "segment_validation_failed"
    assert result.terminal_reasons == ("segment_validation_failed",)
    assert result.segments[0].failure_reason == "segment_validation_failed"


def test_segment_validator_allows_next_lazy_segment() -> None:
    """A validated subtask advances the lazy planner without abusing terminated."""
    env = _ValidatedSegmentEnv(validation=True)

    result = execute_demo_episode(env)

    assert env.actions == [1, 3]
    assert env.requested_second_segment
    assert result.all_success
    assert [segment.name for segment in result.segments] == ["pick", "place"]


class _TruncatingEnv(_TerminatingEnv):
    def step(self, action: int):
        self.actions.append(action)
        return (
            None,
            torch.zeros(1),
            torch.zeros(1, dtype=torch.bool),
            torch.ones(1, dtype=torch.bool),
            {"success": torch.ones(1, dtype=torch.bool)},
        )


def test_execute_demo_episode_never_accepts_truncated_rollout() -> None:
    """Truncation wins over a conflicting success flag and discards the episode."""
    env = _TruncatingEnv()

    result = execute_demo_episode(env)

    assert env.actions == [1]
    assert not result.completed
    assert not result.any_success
    assert result.terminal_reason == "truncated"


class _ConflictingTerminalEnv(_TerminatingEnv):
    def step(self, action: int):
        self.actions.append(action)
        return (
            None,
            torch.zeros(1),
            torch.ones(1, dtype=torch.bool),
            torch.ones(1, dtype=torch.bool),
            {
                "success": torch.ones(1, dtype=torch.bool),
                "fail": torch.zeros(1, dtype=torch.bool),
            },
        )


def test_terminated_and_truncated_flags_are_both_sticky() -> None:
    """A conflicting Gym transition keeps both flags while truncation wins."""
    result = execute_demo_episode(_ConflictingTerminalEnv())

    assert result.terminated == (True,)
    assert result.truncated == (True,)
    assert result.success == (False,)
    assert result.terminal_reason == "truncated"


class _SuccessAndFailureEnv(_TerminatingEnv):
    def step(self, action: int):
        self.actions.append(action)
        return (
            None,
            torch.zeros(1),
            torch.ones(1, dtype=torch.bool),
            torch.zeros(1, dtype=torch.bool),
            {
                "success": torch.ones(1, dtype=torch.bool),
                "fail": torch.ones(1, dtype=torch.bool),
            },
        )


def test_explicit_failure_wins_over_conflicting_success() -> None:
    """The task failure signal cannot be committed as a successful episode."""
    result = execute_demo_episode(_SuccessAndFailureEnv())

    assert not result.completed
    assert result.success == (False,)
    assert result.terminal_reason == "failure"


class _InactiveStaleTruncationEnv(_StaggeredVectorEnv):
    def create_demo_segments(self):
        return (DemoSegment(actions=(1, 2), name="shared"),)

    def step(self, action: int):
        self.actions.append(action)
        self.step_count += 1
        if self.step_count == 1:
            terminated = torch.tensor([True, False])
            truncated = torch.tensor([False, False])
            success = torch.tensor([True, False])
        else:
            terminated = torch.tensor([False, True])
            truncated = torch.tensor([True, False])
            success = torch.tensor([True, False])
        return None, torch.zeros(2), terminated, truncated, {"success": success}


def test_inactive_stale_truncation_does_not_change_active_failure_reason() -> None:
    """Signals from a frozen row cannot relabel a peer's current failure."""
    result = execute_demo_episode(_InactiveStaleTruncationEnv())

    assert result.terminal_reason == "failure"
    assert result.terminal_reasons == ("success", "failure")
    assert result.truncated == (False, False)


class _VectorValidatorEnv(_StaggeredVectorEnv):
    def create_demo_segments(self):
        return (
            DemoSegment(
                actions=(1,),
                name="validated",
                validator=lambda: torch.tensor([True, False]),
            ),
        )

    def step(self, action: int):
        self.actions.append(action)
        return (
            None,
            torch.zeros(2),
            torch.zeros(2, dtype=torch.bool),
            torch.zeros(2, dtype=torch.bool),
            {"success": torch.zeros(2, dtype=torch.bool)},
        )


def test_validator_batch_abort_has_consistent_peer_status() -> None:
    """A batch-aborted peer is not simultaneously marked segment-successful."""
    result = execute_demo_episode(_VectorValidatorEnv())

    assert result.segments[0].successes == (False, False)
    assert result.segments[0].failure_reasons == (
        "batch_aborted",
        "segment_validation_failed",
    )
    assert result.segments[0].failure_reason == "segment_validation_failed"


class _RowIndependentValidatorEnv(_VectorValidatorEnv):
    def create_demo_segments(self):
        return (
            DemoSegment(
                actions=(1,),
                name="validated",
                validator=lambda: torch.tensor([True, False]),
                failure_policy="row_independent",
            ),
        )


def test_row_independent_validator_keeps_accepted_peer_active() -> None:
    result = execute_demo_episode(_RowIndependentValidatorEnv())

    assert result.segments[0].successes == (True, False)
    assert result.segments[0].failure_reasons == (
        None,
        "segment_validation_failed",
    )
    assert result.completed_by_env == (True, False)
    assert result.terminal_reasons == ("success", "segment_validation_failed")


def test_demo_segment_rejects_unknown_failure_policy() -> None:
    with pytest.raises(ValueError, match="failure_policy"):
        DemoSegment(actions=(1,), failure_policy="continue")


class _CancellationEnv(_ValidatedSegmentEnv):
    def __init__(self) -> None:
        super().__init__(validation=True)
        self.validator_called = False

    def create_demo_segments(self):
        yield DemoSegment(
            actions=(1,),
            name="first",
            validator=self._validate,
        )
        self.requested_second_segment = True
        yield DemoSegment(actions=(3,), name="second")

    def _validate(self) -> torch.Tensor:
        self.validator_called = True
        return torch.ones(1, dtype=torch.bool)


def test_cancellation_after_last_action_does_not_advance_lazy_plan() -> None:
    """Cancellation is observed before validation or requesting another segment."""
    env = _CancellationEnv()

    result = execute_demo_episode(env, should_stop=lambda: bool(env.actions))

    assert env.actions == [1]
    assert not env.validator_called
    assert not env.requested_second_segment
    assert result.terminal_reason == "interrupted"
    assert result.terminal_reasons == ("interrupted",)


@pytest.mark.parametrize("explicit_segments", [False, True])
@pytest.mark.parametrize(
    "terminal", ["success", "segment_validation_failed", "interrupted"]
)
def test_segment_completion_observer_receives_recorded_terminal_boundaries(
    explicit_segments: bool, terminal: str
) -> None:
    env = (
        _CancellationEnv()
        if terminal == "interrupted"
        else _ValidatedSegmentEnv(validation=terminal == "success")
    )
    observed: list[DemoSegmentResult] = []
    next_requested: list[bool] = []

    def observe(result: DemoSegmentResult) -> None:
        assert env.segment_results[-1] is result
        observed.append(result)
        next_requested.append(env.requested_second_segment)

    result = execute_demo_episode(
        env,
        segments=env.create_demo_segments() if explicit_segments else None,
        should_stop=(lambda: bool(env.actions)) if terminal == "interrupted" else None,
        on_segment_completed=observe,
    )

    assert result.terminal_reason == terminal
    assert len(observed) == len(result.segments)
    assert all(
        left is right for left, right in zip(observed, result.segments, strict=True)
    )
    assert next_requested == ([False, True] if terminal == "success" else [False])
    assert env.actions == ([1, 3] if terminal == "success" else [1])


def test_segment_completion_observer_rejects_noncallable_before_execution() -> None:
    env = _SegmentedEnv()

    with pytest.raises(TypeError, match="on_segment_completed must be callable"):
        execute_demo_episode(env, on_segment_completed=object())

    assert env.actions == []
    assert env.segment_results == []


def test_segment_completion_observer_error_restores_execution_scope() -> None:
    env = _ValidatedSegmentEnv(validation=True)

    def fail(result: DemoSegmentResult) -> None:
        assert env.segment_results[-1] is result
        raise ValueError("boundary acquisition failed")

    with pytest.raises(ValueError, match="boundary acquisition failed"):
        execute_demo_episode(env, on_segment_completed=fail)

    assert env.actions == [1]
    assert len(env.segment_results) == 1
    assert not env.requested_second_segment
    assert not env._demo_no_auto_reset
    assert env._demo_instruction_snapshot is None


class _LegacyEnv(_SegmentedEnv):
    create_demo_segments = EmbodiedEnv.create_demo_segments
    metadata = {"dataset": {"instruction": {"lang": "Complete the legacy task"}}}

    def create_demo_action_list(self):
        return (3,)

    def step(self, action: int):
        obs, reward, terminated, truncated, info = super().step(action)
        # Real EmbodiedEnv instances always expose compute_task_state() in
        # info, while legacy expert tasks often only override is_task_success().
        info["success"] = torch.tensor([False])
        return obs, reward, terminated, truncated, info


def test_execute_demo_episode_adapts_legacy_action_list() -> None:
    """Existing tasks remain a one-segment episode without code changes."""
    env = _LegacyEnv()

    result = execute_demo_episode(env)

    assert result.all_success
    assert len(result.segments) == 1
    assert result.segments[0].name == "legacy"
    assert result.segments[0].instruction == "Complete the legacy task"


class _NormalizingSegmentedEnv(_SegmentedEnv):
    def create_demo_segments(self):
        return (DemoSegment(actions=(1, 2, 3), name="normalized"),)

    def _normalize_demo_action(self, action: int) -> int:
        return action + 10

    def is_task_success(self) -> torch.Tensor:
        return torch.tensor([self.state == 13])


def test_execute_demo_episode_normalizes_segment_actions() -> None:
    """New segment planners use the same action normalization hook as legacy plans."""
    env = _NormalizingSegmentedEnv()

    result = execute_demo_episode(env)

    assert result.all_success
    assert env.actions == [11, 12, 13]


def _make_rollout_buffer(num_envs: int, steps: int) -> TensorDict:
    return TensorDict(
        {
            "obs": {"state": torch.zeros(num_envs, steps, 2)},
            "actions": torch.zeros(num_envs, steps, 2),
            "rewards": torch.zeros(num_envs, steps),
            "valid": torch.zeros(num_envs, steps, dtype=torch.bool),
            "episode_step": torch.full((num_envs, steps), -1, dtype=torch.long),
            "segment_id": torch.full((num_envs, steps), -1, dtype=torch.long),
            "segment_step": torch.full((num_envs, steps), -1, dtype=torch.long),
            "segment_start": torch.zeros(num_envs, steps, dtype=torch.bool),
            "segment_end": torch.zeros(num_envs, steps, dtype=torch.bool),
            "segment_accepted": torch.zeros(num_envs, steps, dtype=torch.bool),
            "segment_attempt_id": torch.full((num_envs, steps), -1, dtype=torch.long),
            "continuity_id": torch.full((num_envs, steps), -1, dtype=torch.long),
            "terminated": torch.zeros(num_envs, steps, dtype=torch.bool),
            "truncated": torch.zeros(num_envs, steps, dtype=torch.bool),
        },
        batch_size=[num_envs, steps],
    )


class _RolloutWriterStub:
    """Attributes required by EmbodiedEnv's pure rollout writer method."""

    num_envs = 2
    device = torch.device("cpu")
    _max_rollout_steps = 5
    _demo_active_segment_id = 4
    _seed_expert_observations = EmbodiedEnv._seed_expert_observations

    def __init__(self) -> None:
        self.episode_context = EpisodeContext(2)
        self.rollout_buffer = _make_rollout_buffer(2, 5)
        self.rollout_steps = torch.tensor([0, 2], dtype=torch.long)
        self.current_rollout_step = 2
        self._demo_attempt_id = 3
        self._demo_continuity_id = 0
        self._demo_active_segment_start_steps = torch.tensor([0, 2])
        self.rollout_buffer["obs"]["state"][0, 0] = 10.0
        self.rollout_buffer["obs"]["state"][1, 2] = 20.0


def test_expert_rollout_writer_uses_independent_per_env_lengths() -> None:
    """Partial resets do not overwrite another environment's active episode."""
    env = _RolloutWriterStub()
    obs = TensorDict({"state": torch.tensor([[1.0, 1.0], [2.0, 2.0]])}, batch_size=[2])

    EmbodiedEnv._write_episode_rollout_step(
        env,
        obs=obs,
        action=torch.tensor([[3.0, 3.0], [4.0, 4.0]]),
        rewards=torch.tensor([0.5, 1.0]),
        terminateds=torch.tensor([False, True]),
        truncateds=torch.tensor([False, False]),
    )

    assert env.rollout_steps.tolist() == [1, 3]
    assert env.rollout_buffer["valid"][0, 0]
    assert env.rollout_buffer["valid"][1, 2]
    assert env.rollout_buffer["segment_id"][0, 0].item() == 4
    assert env.rollout_buffer["segment_step"][1, 2].item() == 0
    assert env.rollout_buffer["segment_end"][1, 2]
    assert env.rollout_buffer["segment_attempt_id"][0, 0].item() == 3
    assert env.rollout_buffer["continuity_id"][1, 2].item() == 0
    assert torch.equal(
        env.rollout_buffer["obs"]["state"][0, 0], torch.tensor([10.0, 10.0])
    )
    assert torch.equal(
        env.rollout_buffer["obs"]["state"][1, 2], torch.tensor([20.0, 20.0])
    )
    assert torch.equal(
        env.rollout_buffer["obs"]["state"][0, 1], torch.tensor([1.0, 1.0])
    )
    assert torch.equal(
        env.rollout_buffer["obs"]["state"][1, 3], torch.tensor([2.0, 2.0])
    )
    assert env.current_rollout_step == 3


def test_policy_rollout_writer_ignores_expert_position_velocity_schema() -> None:
    """A policy contract stores the flat manager input, not expert encoding."""
    env = _RolloutWriterStub()
    env._record_raw_actions = True
    env.active_joint_ids = [0, 1]
    env.expert_action_spec = build_expert_action_spec(
        joint_names=["joint_0", "joint_1"],
        joint_command_mode="position_velocity",
    )
    action = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    obs = TensorDict({"state": torch.zeros(2, 2)}, batch_size=[2])

    EmbodiedEnv._write_episode_rollout_step(
        env,
        obs=obs,
        action=action,
        rewards=torch.zeros(2),
    )

    torch.testing.assert_close(env.rollout_buffer["actions"][0, 0], action[0])
    torch.testing.assert_close(env.rollout_buffer["actions"][1, 2], action[1])


def test_seven_dimensional_policy_request_keeps_pre_action_observation_alignment() -> (
    None
):
    recording_env = _policy_rollout_env()
    request = torch.full((2, 7), 0.25)
    prepared = recording_env._preprocess_action(request)
    applied = recording_env._step_action(prepared)
    writer = _RolloutWriterStub()
    writer._record_raw_actions = True
    writer.rollout_buffer["actions"] = torch.zeros(2, 5, 7)
    writer.expert_action_spec = build_expert_action_spec(
        joint_names=[f"joint_{index}" for index in range(8)],
        joint_command_mode="position",
    )
    after = TensorDict({"state": torch.full((2, 2), 99.0)}, batch_size=[2])
    EmbodiedEnv._write_episode_rollout_step(
        writer, obs=after, action=applied, rewards=torch.zeros(2)
    )

    assert writer.expert_action_spec.width == 8
    torch.testing.assert_close(writer.rollout_buffer["actions"][0, 0], request[0])
    torch.testing.assert_close(writer.rollout_buffer["actions"][1, 2], request[1])
    torch.testing.assert_close(
        writer.rollout_buffer["obs", "state"][0, 0], torch.full((2,), 10.0)
    )
    torch.testing.assert_close(
        writer.rollout_buffer["obs", "state"][0, 1], after["state"][0]
    )


def test_end_segment_retroactively_annotates_accepted_frame_spans() -> None:
    """The bridge result, not a new evaluator, qualifies every segment frame."""
    env = _RolloutWriterStub()
    env._demo_segment_participants = torch.tensor([True, True])
    env._demo_active_segment_start_steps = torch.tensor([0, 0])
    env._demo_active_rollout_start_steps = torch.tensor([0, 0])
    env._demo_steps = torch.tensor([2, 2])
    env.rollout_steps = torch.tensor([2, 2])
    env._demo_episode_metadata = [{"segments": []}, {"segments": []}]
    env.rollout_buffer["valid"][:, :2] = True

    result = DemoSegmentResult(
        segment_id=0,
        name="pick",
        start_step=0,
        end_step=2,
        success=False,
        active=(True, True),
        start_steps=(0, 0),
        end_steps=(2, 2),
        successes=(True, False),
        failure_reasons=(None, "segment_validation_failed"),
        attempt_id=3,
        continuity_id=0,
    )

    EmbodiedEnv._end_demo_segment_recording(env, result)

    assert env.rollout_buffer["segment_accepted"][0, :2].all()
    assert not env.rollout_buffer["segment_accepted"][1, :2].any()
    assert env.rollout_buffer["segment_end"][:, 1].all()
    assert env._demo_episode_metadata[0]["segments"][0]["outcome_kind"] == ("succeeded")
    assert env._demo_episode_metadata[1]["segments"][0]["outcome_kind"] == (
        "validation_failed"
    )


def test_expert_rollout_writer_freezes_inactive_demo_row() -> None:
    """Sticky terminal rows do not receive frames from later shared actions."""
    env = _RolloutWriterStub()
    env._demo_active_mask = torch.tensor([False, True])
    obs = TensorDict({"state": torch.tensor([[1.0, 1.0], [2.0, 2.0]])}, batch_size=[2])

    EmbodiedEnv._write_episode_rollout_step(
        env,
        obs=obs,
        action=torch.tensor([[3.0, 3.0], [4.0, 4.0]]),
        rewards=torch.tensor([0.5, 1.0]),
        terminateds=torch.zeros(2, dtype=torch.bool),
        truncateds=torch.zeros(2, dtype=torch.bool),
    )

    assert env.rollout_steps.tolist() == [0, 3]
    assert not env.rollout_buffer["valid"][0].any()
    assert env.rollout_buffer["valid"][1, 2]


def test_expert_rollout_writer_stores_position_and_velocity_targets() -> None:
    env = _RolloutWriterStub()
    env.active_joint_ids = [1, 3]
    env.expert_action_spec = build_expert_action_spec(
        joint_names=["joint_1", "joint_3"],
        joint_command_mode="position_velocity",
    )
    env.rollout_buffer["actions"] = torch.zeros(2, 5, 4)
    obs = TensorDict({"state": torch.tensor([[1.0, 1.0], [2.0, 2.0]])}, batch_size=[2])
    action = TensorDict(
        {
            "qpos": torch.tensor([[5.0, 10.0, 7.0, 20.0], [6.0, 11.0, 8.0, 21.0]]),
            "qvel": torch.tensor([[0.0, 1.0, 0.0, 2.0], [0.0, 1.1, 0.0, 2.1]]),
        },
        batch_size=[2],
    )

    EmbodiedEnv._write_episode_rollout_step(
        env,
        obs=obs,
        action=action,
        rewards=torch.tensor([0.5, 1.0]),
        terminateds=torch.zeros(2, dtype=torch.bool),
        truncateds=torch.zeros(2, dtype=torch.bool),
    )

    torch.testing.assert_close(
        env.rollout_buffer["actions"][0, 0],
        torch.tensor([10.0, 20.0, 1.0, 2.0]),
    )
    torch.testing.assert_close(
        env.rollout_buffer["actions"][1, 2],
        torch.tensor([11.0, 21.0, 1.1, 2.1]),
    )


@pytest.mark.parametrize("command_key", ["qvel", "qf"])
def test_expert_rollout_writer_rejects_non_qpos_position_actions(
    command_key: str,
) -> None:
    """Joint-position datasets cannot silently relabel velocity or force."""
    env = _RolloutWriterStub()
    env.active_joint_ids = [0, 1]
    env.expert_action_spec = build_expert_action_spec(
        joint_names=["joint_0", "joint_1"],
        joint_command_mode="position",
    )
    obs = TensorDict({"state": torch.zeros(2, 2)}, batch_size=[2])
    action = TensorDict({command_key: torch.ones(2, 2)}, batch_size=[2])

    with pytest.raises(ValueError, match="joint-position recording requires qpos"):
        EmbodiedEnv._write_episode_rollout_step(
            env,
            obs=obs,
            action=action,
            rewards=torch.zeros(2),
        )


class _RobotQposStub:
    def get_qpos(self) -> torch.Tensor:
        return torch.tensor([[0.1, 0.2], [0.3, 0.4]])


class _ActionMaskStub:
    num_envs = 2
    active_joint_ids = [0, 1]
    robot = _RobotQposStub()
    _demo_active_mask = torch.tensor([False, True])


def test_controller_qpos_action_holds_inactive_row() -> None:
    """Inactive qpos-controlled rows hold their measured joint position."""
    env = _ActionMaskStub()

    masked = EmbodiedEnv._mask_controller_demo_action(
        env, torch.tensor([[9.0, 9.0], [8.0, 8.0]])
    )

    assert torch.allclose(masked[0], torch.tensor([0.1, 0.2]))
    assert torch.allclose(masked[1], torch.tensor([8.0, 8.0]))


def test_controller_qpos_action_supports_full_robot_layout() -> None:
    """A full-DOF IK command holds measured full qpos for inactive rows."""
    env = _ActionMaskStub()
    env.active_joint_ids = [0]

    masked = EmbodiedEnv._mask_controller_demo_action(
        env, torch.tensor([[9.0, 9.0], [8.0, 8.0]])
    )

    assert torch.allclose(masked[0], torch.tensor([0.1, 0.2]))
    assert torch.allclose(masked[1], torch.tensor([8.0, 8.0]))


class _FullDofRobotStub:
    def __init__(self) -> None:
        self.command = None
        self.joint_ids = None

    def get_qpos(self) -> torch.Tensor:
        return torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

    def set_qpos(self, qpos: torch.Tensor, joint_ids: list[int]) -> None:
        self.command = qpos
        self.joint_ids = joint_ids


def test_full_dof_hold_is_sliced_before_active_joint_step() -> None:
    """Masking and application agree when IK returns full robot qpos."""
    env = type(
        "FullDofActionStub",
        (),
        {
            "num_envs": 2,
            "device": torch.device("cpu"),
            "active_joint_ids": [0, 2],
            "_demo_active_mask": torch.tensor([False, True]),
            "robot": _FullDofRobotStub(),
        },
    )()
    action = TensorDict(
        {"qpos": torch.tensor([[9.0, 9.0, 9.0], [8.0, 8.0, 8.0]])},
        batch_size=[2],
    )

    masked = EmbodiedEnv._mask_controller_demo_action(env, action)
    applied = EmbodiedEnv._step_action(env, masked)

    assert torch.allclose(
        env.robot.command,
        torch.tensor([[0.1, 0.3], [8.0, 8.0]]),
    )
    assert env.robot.joint_ids == [0, 2]
    assert applied["qpos"].shape == (2, 2)


def test_controller_velocity_action_zeros_inactive_row() -> None:
    """Inactive velocity-controlled rows receive a no-op command."""
    env = _ActionMaskStub()
    action = TensorDict(
        {"qvel": torch.tensor([[9.0, 9.0], [8.0, 8.0]])}, batch_size=[2]
    )

    masked = EmbodiedEnv._mask_controller_demo_action(env, action)

    assert torch.equal(masked["qvel"][0], torch.zeros(2))
    assert torch.equal(masked["qvel"][1], torch.tensor([8.0, 8.0]))


class _TrajectoryRobotStub:
    def get_local_pose(self) -> torch.Tensor:
        return torch.ones(2, 7)

    def get_qpos(self) -> torch.Tensor:
        return torch.tensor([[0.1, 0.2], [0.3, 0.4]])


class _TrajectoryWriterStub:
    num_envs = 2
    device = torch.device("cpu")

    def __init__(self) -> None:
        self._traj_buffer = TensorDict(
            {
                "states": {
                    "robot": {
                        "root_pose": torch.zeros(2, 4, 7),
                        "qpos": torch.zeros(2, 4, 2),
                    }
                },
                "actions": torch.zeros(2, 4, 2),
            },
            batch_size=[2, 4],
        )
        from embodichain.lab.gym.envs.managers.observation_manager import (
            ObservationManager,
        )
        from embodichain.lab.gym.envs.managers.observation_types import (
            ObservationDescriptor,
            ObservationSample,
            ObservationFrame,
        )

        self.episode_context = EpisodeContext(2)
        self.episode_context._begin_episode([0, 1])
        self.episode_context._finish_initialization([0, 1])
        fields = {"robot/qpos": self._traj_buffer["states"]["robot"]["qpos"]}
        self.episode_context = self.episode_context
        self.observation_manager = ObservationManager({}, self)
        self.observation_manager._env._rollout_storage = getattr(
            self.observation_manager._env, "_rollout_storage", None
        )
        if self.observation_manager._env._rollout_storage is None:
            self.observation_manager._env._rollout_storage = TensorDict(
                {},
                batch_size=[
                    len(self.observation_manager._env.episode_context.episode_ids)
                ],
            )
        _init_raw_rollout(
            self.observation_manager._env._rollout_storage,
            self.observation_manager._env.episode_context,
            **dict(
                fields=fields,
                actions=self._traj_buffer["actions"][:, :3],
            ),
        )
        self.observation_manager.bind_rollout_storage(
            self.observation_manager._env._rollout_storage
        )
        descriptor = ObservationDescriptor(
            "robot",
            "qpos",
            "joint",
            "joint_order",
            ("joint_units",),
            (2,),
            torch.float32,
        )

        def frame(values, revision):
            return ObservationFrame(
                None,
                {
                    "robot/qpos": ObservationSample(
                        descriptor,
                        values,
                        torch.ones(2, dtype=torch.bool),
                        (None, None),
                    )
                },
                self.episode_context.episode_ids,
                revision,
                episode_owner=self.episode_context,
            )

        self.frame = frame(torch.tensor([[0.1, 0.2], [0.3, 0.4]]), 0)
        EmbodiedEnv._record_initial_observation(self, self.frame, [0, 1])
        self.frame = frame(torch.tensor([[0.1, 0.2], [0.3, 0.4]]), 1)
        _append_fixture(self, self.frame, torch.zeros(2, 2))
        self.frame = frame(torch.tensor([[0.1, 0.2], [0.3, 0.4]]), 2)
        self._traj_steps = self._rollout_storage["raw_steps"]
        self._traj_raw_action = torch.tensor([[9.0, 9.0], [8.0, 8.0]])
        self._demo_active_mask = torch.tensor([False, True])
        self.robot = _TrajectoryRobotStub()
        self.sim = type(
            "SimulationStub",
            (),
            {"_articulations": {}, "_rigid_objects": {}},
        )()
        self._traj_buffer["states"]["robot"]["qpos"][1, 1] = torch.tensor([0.3, 0.4])


def test_trajectory_writer_freezes_inactive_demo_row() -> None:
    """Trajectory cursors obey the same sticky activity mask as rollout rows."""
    env = _TrajectoryWriterStub()

    frozen = env._traj_buffer["states"]["robot"]["qpos"][0, 1].clone()
    EmbodiedEnv._write_trajectory_step(env, env.frame)

    assert env._traj_steps.tolist() == [1, 2]
    assert torch.equal(env._traj_buffer["states"]["robot"]["qpos"][0, 1], frozen)
    assert torch.equal(
        env._traj_buffer["states"]["robot"]["qpos"][1, 1],
        torch.tensor([0.3, 0.4]),
    )
    assert torch.equal(env._traj_buffer["actions"][1, 1], torch.tensor([8.0, 8.0]))


def test_success_status_freezes_after_staggered_demo_completion() -> None:
    """Later stale done signals cannot clear an already successful frozen row."""
    env = type(
        "SuccessStatusStub",
        (),
        {
            "episode_success_status": torch.tensor([True, False]),
            "_demo_no_auto_reset": True,
            "_demo_active_mask": torch.tensor([False, True]),
        },
    )()

    EmbodiedEnv._update_episode_success_status(
        env,
        {"success": torch.tensor([False, True])},
        torch.tensor([True, True]),
    )

    assert env.episode_success_status.tolist() == [True, True]


def test_clear_expert_rows_preserves_unrelated_environment() -> None:
    """Clearing a completed row is an actual in-place selective mutation."""
    env = _RolloutWriterStub()
    for key in env.rollout_buffer.keys(include_nested=True, leaves_only=True):
        value: Any = env.rollout_buffer[key]
        if value.dtype == torch.bool:
            value[:] = True
        else:
            value[:] = 5

    EmbodiedEnv._clear_expert_rollout_rows(env, torch.tensor([0]))

    assert not env.rollout_buffer["valid"][0].any()
    assert env.rollout_buffer["valid"][1].all()
    assert (env.rollout_buffer["segment_id"][0] == -1).all()
    assert (env.rollout_buffer["segment_id"][1] == 5).all()


def test_legacy_metadata_reports_consistent_episode_success() -> None:
    """Fallback metadata agrees at the episode and segment levels."""
    env = _RolloutWriterStub()
    task_instruction = "Hold still while recording"
    env.metadata = {"dataset": {"instruction": {"lang": task_instruction}}}
    env._demo_episode_metadata = [
        {
            "schema_version": 2,
            "episode_index": 0,
            "env_id": env_id,
            "length": 0,
            "completed": False,
            "success": False,
            "terminated": False,
            "truncated": False,
            "terminal_reason": "unknown",
            "segments": [],
        }
        for env_id in range(env.num_envs)
    ]
    env.episode_success_status = torch.tensor([False, True])
    env._task_success = torch.tensor([False, False])

    metadata = EmbodiedEnv.get_demo_episode_metadata(env, 1)

    assert metadata["completed"]
    assert metadata["success"]
    assert metadata["terminal_reason"] == "success"
    assert metadata["segments"][0]["success"]
    assert metadata["segments"][0]["instruction"] == task_instruction


@pytest.mark.parametrize("seed", (None, 0, 12))
@pytest.mark.parametrize("recorder", ("rollout", "trajectory", "action_history"))
def test_demo_metadata_exposes_the_effective_environment_seed(
    seed: int | None, recorder: str
) -> None:
    """Finalizing an episode retains its seed after the next reset reseeds."""
    env = _RolloutWriterStub()
    env.cfg = SimpleNamespace(
        seed=seed, events=None, observations=None, rewards=None, dataset=None
    )
    env.dataset_manager = None
    if recorder != "rollout":
        if recorder == "trajectory":
            env._traj_buffer = env.rollout_buffer
        env.rollout_buffer = None
        env._demo_steps = env.rollout_steps.clone()
    env._demo_metadata_initialized = False
    env._demo_episode_metadata = [{} for _ in range(env.num_envs)]
    env._new_demo_episode_metadata = MethodType(
        EmbodiedEnv._new_demo_episode_metadata, env
    )
    if recorder == "action_history":
        env.set_rollout_buffer = MethodType(EmbodiedEnv.set_rollout_buffer, env)
    scope = (
        EmbodiedEnv._action_history_scope(env)
        if recorder == "action_history"
        else nullcontext()
    )
    with scope:
        EmbodiedEnv._initialize_episode(env)
        env._elapsed_steps = env.rollout_steps.clone()
        env._seal_episode_outcome = MethodType(EmbodiedEnv._seal_episode_outcome, env)
        info = {"success": torch.tensor([False, True])}
        EmbodiedEnv._seal_step_outcomes(
            env,
            torch.tensor([1]),
            torch.tensor([False, True]),
            torch.zeros(2, dtype=torch.bool),
            info,
        )
        # Terminal reports must already have identities before the metadata
        # getter can lazily initialize a missing recording identity.
        identity = info["terminal_outcomes"][1]["identity"]
        assert str(UUID(identity["episode_uuid"])) == identity["episode_uuid"]
        assert identity["seed"] == seed
        assert identity["env_id"] == 1
        env.cfg.seed = 35
        metadata = EmbodiedEnv.get_demo_episode_metadata(env, 1)
        assert metadata["seed"] == seed
        assert metadata["env_id"] == 1
        EmbodiedEnv._initialize_episode(env, [1])
        assert EmbodiedEnv.get_demo_episode_metadata(env, 1)["seed"] == 35
        assert EmbodiedEnv.get_demo_episode_metadata(env, 0)["seed"] == seed

    env.rollout_buffer = None
    env._traj_buffer = None
    env._demo_metadata_initialized = False
    env._demo_episode_metadata = [{} for _ in range(env.num_envs)]
    env._new_demo_episode_metadata = Mock(side_effect=AssertionError("unused metadata"))
    EmbodiedEnv._initialize_episode(env)
    assert not env._demo_metadata_initialized


def test_explicit_segment_instructions_are_preserved() -> None:
    """Dataset-level fallback never overwrites explicit segment instructions."""
    env = _RolloutWriterStub()
    env.metadata = {"dataset": {"instruction": {"lang": "Complete the overall task"}}}
    expected_segments = [
        {
            "segment_id": 0,
            "name": "pick",
            "start_step": 0,
            "end_step": 1,
            "instruction": "Pick up the cube",
        },
        {
            "segment_id": 1,
            "name": "place",
            "start_step": 1,
            "end_step": 2,
            "instruction": "Place the cube",
        },
    ]
    env._demo_episode_metadata = [
        {
            "schema_version": 2,
            "episode_index": 0,
            "env_id": env_id,
            "length": 2,
            "completed": True,
            "success": True,
            "terminated": True,
            "truncated": False,
            "terminal_reason": "success",
            "segments": expected_segments,
        }
        for env_id in range(env.num_envs)
    ]

    metadata = EmbodiedEnv.get_demo_episode_metadata(env, 1)

    assert metadata["segments"] == expected_segments


class _CloseDependencyStub:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.error = error

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append((args, kwargs))
        if self.error is not None:
            raise self.error


class _EventRecorder(record_camera_data):
    """Camera-free recorder exposing the native ownership boundary."""

    def __init__(self, cfg, env):
        Functor.__init__(self, cfg, env)
        self.label = cfg.params["label"]
        self.fail = cfg.params.get("fail", False)

    def __call__(self, env, env_ids, *, label, fail=False):
        env.calls.append((label, "capture"))

    def discard_and_clear(self, env_ids=None):
        self._env.calls.append((self.label, "discard"))

    def flush(self):
        self._env.calls.append((self.label, "flush"))
        if self.fail:
            raise OSError("write failed")

    def finalize(self):
        self._env.calls.append((self.label, "finalize"))


def _event_env():
    return SimpleNamespace(
        cfg=SimpleNamespace(events=None, seed=12),
        event_manager=None,
        num_envs=1,
        device=torch.device("cpu"),
        calls=[],
        _traj_steps=None,
        rollout_buffer=None,
    )


@pytest.mark.parametrize("fail", [False, True])
def test_flush_recordings_is_reusable_and_attempts_every_recorder(fail) -> None:
    env = _event_env()
    EmbodiedEnv.add_events(
        env,
        {
            "first": EventCfg(
                func=_EventRecorder, params={"label": "first", "fail": fail}
            ),
            "second": EventCfg(func=_EventRecorder, params={"label": "second"}),
        },
    )
    for _ in range(2):
        if fail:
            with pytest.raises(RuntimeError, match="write failed"):
                EmbodiedEnv.flush_recordings(env)
        else:
            EmbodiedEnv.flush_recordings(env)
    assert env.calls == [
        (name, operation)
        for _ in range(2)
        for name in ("first", "second")
        for operation in ("discard", "flush")
    ]
    assert env.cfg.events["first"].func is _EventRecorder
    EmbodiedEnv._discard_pending_recordings(env)
    assert env.calls[-4:] == [
        ("first", "discard"),
        ("first", "finalize"),
        ("second", "discard"),
        ("second", "finalize"),
    ]


def test_failed_event_addition_keeps_created_recorders_owned_for_cleanup() -> None:
    env = _event_env()

    class BrokenEvent(Functor):
        def __init__(self, cfg, env):
            raise OSError("constructor failed")

        def __call__(self, env, env_ids):
            pass

    with pytest.raises(RuntimeError, match="constructor failed"):
        EmbodiedEnv.add_events(
            env,
            {
                "recorder": EventCfg(func=_EventRecorder, params={"label": "kept"}),
                "invalid": EventCfg(func=BrokenEvent),
            },
        )
    assert list(env.cfg.events) == ["recorder"]
    assert env.cfg.events["recorder"].func is _EventRecorder
    EmbodiedEnv._discard_pending_recordings(env)
    assert env.calls == [("kept", "discard"), ("kept", "finalize")]


class _CloseEnvStub(EmbodiedEnv):
    def __init__(self, *, finalize_error: Exception | None = None) -> None:
        self._closed = False
        self._close_error = None
        self._close_lock = threading.RLock()
        self.discard = _CloseDependencyStub()
        self.finalize = _CloseDependencyStub(error=finalize_error)
        self.report = _CloseDependencyStub()
        self.sim_close = _CloseDependencyStub()
        self.dataset_manager = type(
            "DatasetManagerStub", (), {"finalize": self.finalize}
        )()
        self._profiler = type("ProfilerStub", (), {"report": self.report})()
        self.sim = type("SimulationStub", (), {"close": self.sim_close})()

    def _discard_pending_recordings(self) -> None:
        self.discard()


def test_close_is_idempotent_and_never_commits_pending_data() -> None:
    """Only the first close aborts pending data and finalizes committed writes."""
    env = _CloseEnvStub()

    EmbodiedEnv.close(env)
    EmbodiedEnv.close(env)

    assert len(env.discard.calls) == 1
    assert len(env.finalize.calls) == 1
    assert len(env.report.calls) == 1
    assert env.sim_close.calls == [((), {})]


def test_gym_wrapper_keeps_body_error_when_recording_and_close_fail() -> None:
    import gymnasium as gym
    from unittest.mock import Mock

    env = _CloseEnvStub(finalize_error=OSError("recording failed"))
    env.sim.close = Mock(side_effect=RuntimeError("world failed"))
    original = ValueError("step failed")
    with pytest.raises(ValueError) as caught:
        with gym.Wrapper(env):
            raise original
    assert caught.value is original
    assert "recording failed" in original.__notes__[0]
    assert "world failed" in original.__notes__[1]
    env.sim.close.assert_called_once_with()


def test_close_propagates_durability_failure_before_process_exit() -> None:
    """Recorder failures are observable and simulator cleanup cannot hide them."""
    env = _CloseEnvStub(finalize_error=OSError("disk full"))

    with pytest.raises(RuntimeError, match="disk full"):
        EmbodiedEnv.close(env)

    with pytest.raises(RuntimeError, match="disk full"):
        EmbodiedEnv.close(env)

    assert env.sim_close.calls == [((), {})]
    assert len(env.discard.calls) == 1
    assert len(env.finalize.calls) == 1


@pytest.mark.parametrize(
    ("override", "dynamic", "task", "expected", "source"),
    [
        ("Episode goal", "Dynamic goal", "Handwritten goal", "Episode goal", "episode"),
        (None, "Dynamic goal", "Handwritten goal", "Dynamic goal", "task_program"),
        (None, None, "Handwritten goal", "Handwritten goal", "task"),
    ],
)
def test_demo_instruction_uses_task_sources_without_a_recorder(
    override, dynamic, task, expected, source
) -> None:
    from embodichain.lab.gym.envs.demo import resolve_demo_instruction

    env = SimpleNamespace(
        cfg=SimpleNamespace(
            task_instruction=task, task_program=None, filter_dataset_saving=True
        )
    )
    program = SimpleNamespace(instruction=dynamic) if dynamic is not None else None
    assert resolve_demo_instruction(
        env, instruction=override, task_program=program
    ) == (expected, source)


def test_dynamic_program_without_language_never_uses_static_program_goal() -> None:
    from embodichain.lab.gym.envs.demo import resolve_demo_instruction

    env = SimpleNamespace(
        cfg=SimpleNamespace(task_program=SimpleNamespace(instruction="Static goal"))
    )
    assert resolve_demo_instruction(
        env, task_program=SimpleNamespace(instruction=None)
    ) == ("unknown_task", "unknown")
    assert resolve_demo_instruction(env) == ("Static goal", "task_program")


def test_legacy_instruction_is_available_with_dataset_manager_disabled() -> None:
    from embodichain.lab.gym.envs.demo import resolve_demo_instruction

    env = SimpleNamespace(
        cfg=SimpleNamespace(
            dataset={"lerobot": {"params": {"instruction": {"lang": "Legacy goal"}}}},
            filter_dataset_saving=True,
        )
    )
    assert resolve_demo_instruction(env) == ("Legacy goal", "legacy_recorder")


def test_conflicting_legacy_recorders_require_one_task_owned_goal() -> None:
    from embodichain.lab.gym.envs.demo import resolve_demo_instruction

    env = SimpleNamespace(
        cfg=SimpleNamespace(
            dataset={
                "first": {"params": {"instruction": {"lang": "First goal"}}},
                "second": {"params": {"instruction": {"lang": "Second goal"}}},
            }
        )
    )
    with pytest.raises(ValueError, match="disagree"):
        resolve_demo_instruction(env)
    env.cfg.task_instruction = "Authoritative goal"
    assert resolve_demo_instruction(env) == ("Authoritative goal", "task")


@pytest.mark.parametrize(
    "instruction", ["", "  ", True, 7, {"lang": "Not a canonical string"}]
)
def test_explicit_episode_instruction_rejects_invalid_language(instruction) -> None:
    from embodichain.lab.gym.envs.demo import resolve_demo_instruction

    with pytest.raises(ValueError, match="non-empty"):
        resolve_demo_instruction(SimpleNamespace(), instruction=instruction)


class _LanguageSnapshotEnv(_SegmentedEnv):
    def __init__(self) -> None:
        super().__init__()
        self.cfg = SimpleNamespace(task_instruction="Original task", task_program=None)
        self.begin_snapshot = None

    def _begin_demo_episode_recording(self, **kwargs):
        self.begin_snapshot = self._demo_instruction_snapshot

    def create_demo_segments(self, **kwargs):
        yield DemoSegment(actions=(1, 2), name="unannotated")
        yield DemoSegment(actions=(3,), name="place", instruction="Place the object")

    def step(self, action):
        self.cfg.task_instruction = "Changed after execution began"
        return super().step(action)


def test_execution_freezes_language_and_marks_segment_fallbacks() -> None:
    env = _LanguageSnapshotEnv()
    result = execute_demo_episode(env)
    assert result.instruction == "Original task"
    assert result.instruction_source == "task"
    assert env.begin_snapshot == ("Original task", "task")
    assert result.segments[0].instruction == "Original task"
    assert result.segments[0].instruction_source == "task_fallback"
    assert result.segments[1].instruction_source == "segment"
    assert result.to_metadata()["instruction"] == "Original task"
    assert result.to_metadata()["segments"][0]["instruction_source"] == "task_fallback"
    assert env._demo_instruction_snapshot is None


def test_dynamic_episode_instruction_and_online_batch_share_one_snapshot() -> None:
    from embodichain.data_pipeline.engine.data import _populate_language_indices
    from embodichain.data_pipeline.engine.language import SharedLanguageRegistry

    env = _LanguageSnapshotEnv()
    selected = SimpleNamespace(instruction="Selected dynamic task")
    result = execute_demo_episode(env, task_program=selected)
    assert result.instruction == "Selected dynamic task"
    registry = SharedLanguageRegistry()
    batch = TensorDict(
        {
            "task_index": torch.full((1, 3), -1),
            "subtask_index": torch.full((1, 3), -1),
            "valid": torch.ones(1, 3, dtype=torch.bool),
        },
        batch_size=[1, 3],
    )
    _populate_language_indices(batch, result, registry)
    assert registry.resolve(batch["task_index"]) == [["Selected dynamic task"] * 3]
    assert registry.resolve(batch["subtask_index"], kind="subtask") == [
        ["Selected dynamic task", "Selected dynamic task", "Place the object"]
    ]


def test_begin_hook_failure_restores_outer_language_snapshot() -> None:
    env = _LanguageSnapshotEnv()
    previous = ("Outer task", "episode")
    env._demo_instruction_snapshot = previous
    env._begin_demo_episode_recording = Mock(side_effect=RuntimeError("begin failed"))
    with pytest.raises(RuntimeError, match="begin failed"):
        execute_demo_episode(env, instruction="Inner task")
    assert env._demo_instruction_snapshot == previous
    assert not env._demo_no_auto_reset


class _ProgramFallbackEnv(_LanguageSnapshotEnv):
    def create_demo_segments(self, **kwargs):
        yield DemoSegment(
            actions=(1, 2, 3),
            instruction="Program default",
            instruction_source="task_fallback",
        )


def test_explicit_episode_goal_replaces_program_fallback_segment_language() -> None:
    env = _ProgramFallbackEnv()
    result = execute_demo_episode(env, instruction="Explicit episode goal")
    assert result.instruction == "Explicit episode goal"
    assert result.segments[0].instruction == "Explicit episode goal"
    assert result.segments[0].instruction_source == "task_fallback"


def test_unknown_dynamic_snapshot_is_not_relabeled_by_metadata_retrieval() -> None:
    env = SimpleNamespace(
        cfg=SimpleNamespace(task_program=SimpleNamespace(instruction="Static goal")),
        _demo_episode_metadata=[
            {
                "instruction": "unknown_task",
                "instruction_source": "unknown",
                "segments": [],
            }
        ],
        _demo_steps=torch.tensor([0]),
        rollout_buffer=None,
    )
    env.episode_context = EpisodeContext(1)
    metadata = EmbodiedEnv.get_demo_episode_metadata(env, 0)
    assert metadata["instruction"] == "unknown_task"
    assert metadata["instruction_source"] == "unknown"


def test_close_incomplete_execution_cleans_runtime_before_sim_without_stepping():
    env = _CloseEnvStub()
    order = []
    env._active_task_program_bridge = SimpleNamespace(is_complete=False)
    env.discard = lambda: order.append("discard")
    env.dataset_manager.finalize = lambda: order.append("finalize")
    env._task_program_adapter = SimpleNamespace(close=lambda: order.append("runtime"))
    env._profiler.report = lambda: order.append("report")
    env.sim.close = lambda: order.append("sim close")
    env.step = lambda *args: pytest.fail(
        "close must not step physics or issue commands"
    )
    EmbodiedEnv.close(env, exit_process=False)
    EmbodiedEnv.close(env, exit_process=False)
    assert order == ["discard", "finalize", "runtime", "report", "sim close"]
    assert env._active_task_program_bridge.is_complete is False


def test_rgb_rollout_storage_keeps_native_stereo_observations() -> None:
    from embodichain.lab.gym.utils.gym_utils import init_rollout_buffer_from_config

    cfg = {
        "physics": "default",
        "env": {},
        "sensor": [
            {
                "uid": "eyes",
                "sensor_type": "StereoCamera",
                "width": 3,
                "height": 2,
                "enable_mask": True,
            }
        ],
    }
    buffer = init_rollout_buffer_from_config(cfg, 5, 2, 7, camera_color_channels=3)
    obs = buffer["obs"][:, 0].clone()
    for n, key in enumerate(("color", "color_right")):
        image = torch.arange(48, dtype=torch.uint8).reshape(2, 2, 3, 4) + n
        obs["sensor", "eyes", key] = image
    env = _RolloutWriterStub()
    env.get_obs = lambda: obs
    env._clear_expert_rollout_rows = MethodType(
        EmbodiedEnv._clear_expert_rollout_rows, env
    )
    env._infer_rollout_buffer_mode = MethodType(
        EmbodiedEnv._infer_rollout_buffer_mode, env
    )
    EmbodiedEnv.set_rollout_buffer(env, buffer)
    for key in ("color", "color_right"):
        rgba = obs["sensor", "eyes", key]
        assert rgba.shape[-1] == 4
        torch.testing.assert_close(
            buffer["obs", "sensor", "eyes", key][:, 0], rgba[..., :3]
        )
    assert buffer["obs", "sensor", "eyes", "mask_right"].shape == (2, 5, 2, 3)


def test_expert_rollout_keeps_terminal_observation_in_shared_backing_storage():
    env = _RolloutWriterStub()
    full = _make_rollout_buffer(2, 6)
    env._rollout_storage = TensorDict({"policy": full}, batch_size=[2])
    env._expert_obs_buffer = full["obs"]
    env.rollout_buffer = full[:, :5]
    env.rollout_steps[:] = 4
    final = TensorDict(
        {"state": torch.tensor([[7.0, 8.0], [9.0, 10.0]])}, batch_size=[2]
    )
    EmbodiedEnv._write_episode_rollout_step(
        env,
        obs=final,
        action=torch.ones(2, 2),
        rewards=torch.ones(2),
        terminateds=torch.ones(2, dtype=torch.bool),
        truncateds=torch.zeros(2, dtype=torch.bool),
    )
    assert env.rollout_steps.tolist() == [5, 5]
    assert env.rollout_buffer.shape == (2, 5)
    torch.testing.assert_close(full["obs", "state"][:, 5], final["state"])
    assert env.rollout_buffer["valid"][:, 4].all()
    assert not full["valid"][:, 5].any()
    assert (
        env.rollout_buffer["obs", "state"].untyped_storage().data_ptr()
        == full["obs", "state"].untyped_storage().data_ptr()
    )


def test_expert_rollout_exposes_raw_observation_views_from_the_same_store():
    from embodichain.lab.gym.envs.managers import ObservationManager
    from embodichain.lab.gym.envs.managers.observation_types import (
        ObservationDescriptor,
        ObservationSample,
        ObservationFrame,
    )

    env = _RolloutWriterStub()
    env.episode_context._begin_episode([0, 1])
    env.episode_context._finish_initialization([0, 1])
    full = _make_rollout_buffer(2, 6)
    env._rollout_storage = TensorDict({"policy": full}, batch_size=[2])
    env._expert_obs_buffer = full["obs"]
    env.rollout_buffer = full[:, :5]
    env._rollout_buffer_mode = "expert"
    env.observation_manager = ObservationManager({}, env)
    env.observation_manager._env._rollout_storage = env._rollout_storage
    if env.observation_manager._env._rollout_storage is None:
        env.observation_manager._env._rollout_storage = TensorDict(
            {},
            batch_size=[len(env.observation_manager._env.episode_context.episode_ids)],
        )
    _init_raw_rollout(
        env.observation_manager._env._rollout_storage,
        env.observation_manager._env.episode_context,
        **dict(fields={}, actions=torch.zeros(2, 5, 2)),
    )
    env.observation_manager.bind_rollout_storage(
        env.observation_manager._env._rollout_storage
    )
    descriptor = ObservationDescriptor(
        "probe", "value", "sensor", "scalar", ("unit",), (1,), torch.float32
    )
    frame = ObservationFrame(
        None,
        {
            "probe": ObservationSample(
                descriptor,
                torch.tensor([[4.0], [5.0]]),
                torch.ones(2, dtype=torch.bool),
                (None, None),
            )
        },
        env.episode_context.episode_ids,
        0,
        episode_owner=env.episode_context,
    )
    EmbodiedEnv._record_initial_observation(env, frame, torch.tensor([0, 1]))
    assert env.rollout_buffer.shape == (2, 5)
    assert (
        env.rollout_buffer["raw_obs", "probe"].untyped_storage().data_ptr()
        == env._rollout_storage["raw_obs", "probe"].untyped_storage().data_ptr()
    )
    torch.testing.assert_close(
        env.rollout_buffer["raw_obs", "probe"][:, 0], frame.fields["probe"].values
    )
    assert env.rollout_buffer["raw_valid", "probe"][:, 0].all()


def _append_fixture(env, frame, action):
    from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv

    env._traj_raw_action = action
    EmbodiedEnv._write_trajectory_step(env, frame)


def test_qualification_separates_final_bounds_from_always_sampled_health() -> None:
    initial = torch.tensor([[0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]]).repeat(2, 1)
    env = SimpleNamespace(
        num_envs=2,
        device=torch.device("cpu"),
        step_dt=1.0,
        pose=initial.clone(),
        score=torch.zeros(2, 1),
        health=torch.ones(2, 1),
    )
    env.sim = SimpleNamespace(
        get_rigid_object=lambda uid: SimpleNamespace(get_local_pose=lambda: env.pose)
    )
    env.cfg = SimpleNamespace(
        observations=SimpleNamespace(
            score=SimpleNamespace(func=lambda host, obs: host.score, params={}),
            health=SimpleNamespace(func=lambda host, obs: host.health, params={}),
        )
    )
    qualification = DemoQualification(
        env,
        {
            "object_motion": {
                "uid": "payload",
                "min_lift_m": 0.05,
                "min_tilt_deg": 45.0,
                "max_return_error_m": 0.03,
            },
            "observations": {
                "score": {"min": [0.5]},
                "health": {"min": [1.0], "when": "always"},
            },
        },
    )
    tilted = initial.clone()
    tilted[:, 2] += 0.12
    tilted[:, 3] = torch.sin(torch.deg2rad(torch.tensor(35.0)))
    tilted[:, 6] = torch.cos(torch.deg2rad(torch.tensor(35.0)))
    qualification.start()
    env.pose.copy_(tilted)
    env.health[1] = 0
    qualification.after_step()
    env.pose.copy_(initial)
    env.score.fill_(1.0)
    env.health.fill_(1.0)
    qualification.after_step()
    report = qualification.finish([0])
    assert report["accepted"]
    assert report["accepted_rows"] == [True, False]
    assert report["object_motion"]["max_tilt_deg"] == pytest.approx([70.0, 70.0])
    assert report["samples"][0]["observations"]["score"] == [[0.0], [0.0]]
    # A fresh attempt neither inherits the failed health sample nor motion peaks.
    qualification.start()
    assert not qualification.finish([0, 1])["accepted"]
    env.pose.copy_(tilted)
    qualification.after_step()
    env.pose.copy_(initial)
    qualification.after_step()
    assert qualification.finish([0, 1])["accepted_rows"] == [True, True]


@pytest.mark.parametrize(
    "bounds",
    [
        {"min": [0.0], "unknown": True},
        {"min": [1.0], "max": [0.0]},
        {"min": [float("nan")]},
    ],
)
def test_qualification_rejects_invalid_observation_bounds(bounds) -> None:
    env = SimpleNamespace(num_envs=1, device=torch.device("cpu"), step_dt=0.1)
    with pytest.raises(ValueError):
        DemoQualification(env, {"observations": {"metric": bounds}})


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("when", ["always", "final"])
def test_qualification_preserves_inclusive_floating_boundaries(dtype, when) -> None:
    env = SimpleNamespace(num_envs=1, device=torch.device("cpu"), step_dt=0.1)
    env.cfg = SimpleNamespace(
        observations=SimpleNamespace(
            positive=SimpleNamespace(
                func=lambda host, obs: torch.tensor([[0.1]], dtype=dtype), params={}
            ),
            negative=SimpleNamespace(
                func=lambda host, obs: torch.tensor([[-0.1]], dtype=dtype), params={}
            ),
        )
    )
    qualification = DemoQualification(
        env,
        {
            "observations": {
                "positive": {"min": [0.1], "when": when},
                "negative": {"max": [-0.1], "when": when},
            }
        },
    )
    qualification.start()
    assert qualification.finish([0])["accepted"]


@pytest.mark.parametrize("dtype", [torch.int64, torch.bool])
@pytest.mark.parametrize("minimum,accepted", [(1.0, True), (1.1, False)])
def test_qualification_keeps_unbounded_limits_for_discrete_values(
    dtype, minimum, accepted
) -> None:
    env = SimpleNamespace(num_envs=1, device=torch.device("cpu"), step_dt=0.1)
    env.cfg = SimpleNamespace(
        observations=SimpleNamespace(
            flag=SimpleNamespace(
                func=lambda host, obs: torch.tensor([[1]], dtype=dtype), params={}
            ),
        )
    )
    qualification = DemoQualification(
        env, {"observations": {"flag": {"min": [minimum]}}}
    )
    qualification.start()
    assert qualification.finish([0])["accepted"] is accepted


def test_qualification_reports_unsupported_policy_input_dependencies() -> None:
    env = SimpleNamespace(num_envs=1, device=torch.device("cpu"), step_dt=0.1)
    env.cfg = SimpleNamespace(
        observations=SimpleNamespace(
            derived=SimpleNamespace(
                func=lambda host, obs: obs["robot"]["qpos"], params={}
            ),
        )
    )
    qualification = DemoQualification(
        env, {"observations": {"derived": {"min": [0.0]}}}
    )
    with pytest.raises(ValueError, match="raw data directly from env") as failure:
        qualification.start()
    assert isinstance(failure.value.__cause__, KeyError)
