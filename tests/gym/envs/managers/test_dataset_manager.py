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

from embodichain.lab.gym.envs.episode_context import EpisodeContext

import json
import threading
from collections import deque
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv
from embodichain.lab.gym.envs.managers.cfg import DatasetFunctorCfg, EventCfg
from embodichain.lab.gym.envs.managers.dataset_manager import DatasetManager
from embodichain.lab.gym.envs.managers.record import (
    record_camera_data,
    record_camera_data_async,
)
from embodichain.lab.gym.utils.profiler import EnvProfiler


class DatasetManagerStub:
    """Minimal dataset manager used to exercise episode selection."""

    available_modes = ["save"]

    def __init__(self, save_failed_episodes: bool) -> None:
        self.save_failed_episodes = save_failed_episodes
        self.saved_env_ids: torch.Tensor | None = None

    def apply(self, mode: str, env_ids: torch.Tensor) -> None:
        assert mode == "save"
        self.saved_env_ids = env_ids.clone()


def make_env_for_episode_selection(
    *, save_failed_episodes: bool, successful_env_ids: list[int]
) -> tuple[SimpleNamespace, DatasetManagerStub]:
    num_envs = 3
    success_status = torch.zeros(num_envs, dtype=torch.bool)
    success_status[successful_env_ids] = True
    manager = DatasetManagerStub(save_failed_episodes)
    env = SimpleNamespace(
        num_envs=num_envs,
        dataset_manager=manager,
        episode_success_status=success_status,
        _task_success=torch.zeros(num_envs, dtype=torch.bool),
        # _initialize_episode opens profiler sections around each manager call;
        # a disabled EnvProfiler is a no-op so the stub can exercise the save
        # logic without a real BaseEnv (which would need a sim).
        _profiler=EnvProfiler(None, torch.device("cpu")),
        cfg=SimpleNamespace(
            events=None,
            observations=None,
            rewards=None,
            dataset=None,
        ),
        event_manager=None,
        observation_manager=None,
        reward_manager=None,
        rollout_buffer=None,
    )
    env.episode_context = EpisodeContext(num_envs)
    env.episode_context._begin_episode(list(range(num_envs)))
    env.episode_context._finish_initialization(list(range(num_envs)))
    return env, manager


def reset_recording_rows(env, env_ids=None, **kwargs):
    rows = env.episode_context._ids(env_ids)
    EmbodiedEnv._before_episode_reset(env, env_ids=rows, **kwargs)
    env.episode_context._begin_episode(rows)
    EmbodiedEnv._initialize_episode(env, env_ids=env_ids, **kwargs)
    env.episode_context._finish_initialization(rows)


def test_save_failed_episodes_reads_typed_functor_config() -> None:
    def recorder(env, env_ids) -> None:
        pass

    manager = DatasetManager.__new__(DatasetManager)
    manager._mode_functor_cfgs = {
        "save": [
            DatasetFunctorCfg(
                func=recorder,
                save_failed_episodes=True,
            )
        ]
    }

    assert manager.save_failed_episodes is True


def test_save_failed_episodes_defaults_to_false() -> None:
    def recorder(env, env_ids) -> None:
        pass

    functor_cfg = DatasetFunctorCfg(func=recorder)

    assert functor_cfg.save_failed_episodes is False


def test_apply_forwards_only_functor_params() -> None:
    calls = []

    def recorder(env, env_ids, *, use_videos: bool) -> None:
        calls.append((env, env_ids, use_videos))

    env = object()
    env_ids = torch.tensor([0])
    manager = DatasetManager.__new__(DatasetManager)
    manager._env = env
    manager._mode_functor_names = {"save": ["recorder"]}
    manager._mode_functor_cfgs = {
        "save": [
            DatasetFunctorCfg(
                func=recorder,
                save_failed_episodes=True,
                params={"use_videos": True},
            )
        ]
    }

    manager.apply(mode="save", env_ids=env_ids)

    assert calls == [(env, env_ids, True)]


def test_inject_robot_metadata_uses_selected_embodiment() -> None:
    recorder_type = type("LeRobotRecorder", (), {})
    functor_cfg = DatasetFunctorCfg(
        func=recorder_type,
        params={"instruction": {"lang": "pick"}},
    )
    manager = DatasetManager.__new__(DatasetManager)
    manager._env = SimpleNamespace(
        robot=SimpleNamespace(cfg=SimpleNamespace(robot_type="panda"))
    )
    manager._mode_functor_cfgs = {"save": [functor_cfg]}

    manager._inject_robot_metadata()

    assert functor_cfg.params["robot_meta"] == {"robot_type": "panda"}


def test_inject_robot_metadata_preserves_explicit_robot_type() -> None:
    recorder_type = type("AsyncLeRobotRecorder", (), {})
    functor_cfg = DatasetFunctorCfg(
        func=recorder_type,
        params={"robot_meta": {"robot_type": "custom"}},
    )
    manager = DatasetManager.__new__(DatasetManager)
    manager._env = SimpleNamespace(
        robot=SimpleNamespace(cfg=SimpleNamespace(robot_type="panda"))
    )
    manager._mode_functor_cfgs = {"save": [functor_cfg]}

    manager._inject_robot_metadata()

    assert functor_cfg.params["robot_meta"] == {"robot_type": "custom"}


def test_validate_policy_action_forwards_to_descriptor_recorders() -> None:
    """Live policy validation reaches each recorder before manager processing."""
    validator = MagicMock()
    recorder = SimpleNamespace(validate_policy_action=validator)
    manager = DatasetManager.__new__(DatasetManager)
    manager._mode_functor_cfgs = {
        "save": [SimpleNamespace(func=recorder), SimpleNamespace(func=object())]
    }
    action = torch.zeros(2, 3)

    manager.validate_policy_action(action)

    validator.assert_called_once_with(action)


def make_manager_for_finalize(*named_functors) -> DatasetManager:
    """Create a manager lifecycle fixture without constructing a simulator."""
    manager = DatasetManager.__new__(DatasetManager)
    manager._mode_functor_names = {"save": [name for name, _ in named_functors]}
    manager._mode_functor_cfgs = {
        "save": [SimpleNamespace(func=functor) for _, functor in named_functors]
    }
    manager._finalize_lock = threading.Lock()
    manager._finalized = False
    manager._finalize_result = None
    manager._finalize_error = None
    return manager


def test_finalize_is_idempotent_after_success() -> None:
    """Repeated manager finalization returns the cached path without re-closing."""
    first = SimpleNamespace(finalize=MagicMock(return_value="/dataset/first"))
    second = SimpleNamespace(finalize=MagicMock(return_value="/dataset/second"))
    manager = make_manager_for_finalize(("first", first), ("second", second))

    assert manager.close() == "/dataset/first"
    assert manager.finalize() == "/dataset/first"
    first.finalize.assert_called_once_with()
    second.finalize.assert_called_once_with()


def test_finalize_aggregates_errors_and_attempts_every_functor() -> None:
    """One broken recorder cannot prevent the remaining recorders from closing."""
    first = SimpleNamespace(
        finalize=MagicMock(side_effect=OSError("first disk failure"))
    )
    successful = SimpleNamespace(finalize=MagicMock(return_value="/dataset/good"))
    third = SimpleNamespace(
        finalize=MagicMock(side_effect=RuntimeError("third writer failure"))
    )
    manager = make_manager_for_finalize(
        ("first", first), ("successful", successful), ("third", third)
    )

    with pytest.raises(RuntimeError) as error_info:
        manager.finalize()

    message = str(error_info.value)
    assert "2 dataset functor(s)" in message
    assert "first: first disk failure" in message
    assert "third: third writer failure" in message
    first.finalize.assert_called_once_with()
    successful.finalize.assert_called_once_with()
    third.finalize.assert_called_once_with()

    with pytest.raises(RuntimeError, match="2 dataset functor"):
        manager.finalize()
    first.finalize.assert_called_once_with()
    successful.finalize.assert_called_once_with()
    third.finalize.assert_called_once_with()


@pytest.mark.parametrize("action_manager_state", ["missing", "disabled", "configured"])
def test_initialize_episode_limits_successes_to_reset_envs(
    action_manager_state: str,
) -> None:
    env, manager = make_env_for_episode_selection(
        save_failed_episodes=False,
        successful_env_ids=[0, 1],
    )
    if action_manager_state == "disabled":
        env.action_manager = None
    elif action_manager_state == "configured":
        env.action_manager = SimpleNamespace(reset=MagicMock())

    reset_recording_rows(env, env_ids=[1, 2])

    assert torch.equal(manager.saved_env_ids, torch.tensor([1]))
    if action_manager_state == "configured":
        env.action_manager.reset.assert_called_once_with(env_ids=[1, 2])


def test_initialize_episode_saves_failed_reset_envs_when_enabled() -> None:
    env, manager = make_env_for_episode_selection(
        save_failed_episodes=True,
        successful_env_ids=[1],
    )

    reset_recording_rows(env, env_ids=[1, 2])

    assert torch.equal(manager.saved_env_ids, torch.tensor([1, 2]))


def test_reset_does_not_create_unused_demo_metadata() -> None:
    env, _ = make_env_for_episode_selection(
        save_failed_episodes=False, successful_env_ids=[]
    )
    env.dataset_manager = None
    env._demo_metadata_initialized = False
    env._demo_episode_metadata = [{}, {}, {}]
    env._new_demo_episode_metadata = MagicMock(return_value={"episode_uuid": "new"})

    EmbodiedEnv._initialize_episode(env, env_ids=[1, 2], save_data=False)

    env._new_demo_episode_metadata.assert_not_called()
    assert env._demo_episode_metadata == [{}, {}, {}]


def test_reset_refreshes_only_selected_recording_metadata() -> None:
    env, _ = make_env_for_episode_selection(
        save_failed_episodes=False, successful_env_ids=[]
    )
    env.dataset_manager = None
    env._demo_metadata_initialized = True
    env._demo_episode_metadata = [{"episode_uuid": str(row)} for row in range(3)]
    env._new_demo_episode_metadata = lambda row: {"episode_uuid": f"next-{row}"}

    EmbodiedEnv._initialize_episode(env, env_ids=[1], save_data=False)

    assert env._demo_episode_metadata == [
        {"episode_uuid": "0"},
        {"episode_uuid": "next-1"},
        {"episode_uuid": "2"},
    ]


@pytest.mark.parametrize("recorded", [False, True])
def test_initialize_episode_preserves_unselected_action_histories(
    recorded: bool,
) -> None:
    """Lazy histories remain absent; populated histories clear selected rows."""
    env, _ = make_env_for_episode_selection(
        save_failed_episodes=False, successful_env_ids=[]
    )
    env.dataset_manager = None
    env._raw_action_history = [["raw-0"], ["raw-1"], ["raw-2"]] if recorded else None
    env._expert_controller_qpos_history = (
        [["qpos-0"], ["qpos-1"], ["qpos-2"]] if recorded else None
    )
    EmbodiedEnv._initialize_episode(env, env_ids=torch.tensor([2, 0]), save_data=False)
    if recorded:
        assert env._raw_action_history == [[], ["raw-1"], []]
        assert env._expert_controller_qpos_history == [[], ["qpos-1"], []]
    else:
        assert env._raw_action_history is None
        assert env._expert_controller_qpos_history is None


def test_initialize_episode_saves_row_with_accepted_segment_fragment() -> None:
    """Fragment eligibility is independent of whole-episode success."""
    env, manager = make_env_for_episode_selection(
        save_failed_episodes=False,
        successful_env_ids=[],
    )
    env._demo_episode_metadata = [
        {"output_mode": "continuous", "segments": []},
        {
            "output_mode": "segment_fragments",
            "save_failed_fragments": False,
            "segments": [{"start_step": 0, "end_step": 2, "success": True}],
        },
        {"output_mode": "continuous", "segments": []},
    ]
    env._new_demo_episode_metadata = lambda env_id: {
        "output_mode": "continuous",
        "env_id": env_id,
        "segments": [],
    }

    reset_recording_rows(env, env_ids=[1, 2])

    assert torch.equal(manager.saved_env_ids, torch.tensor([1]))


def test_initialize_episode_commits_only_explicit_vector_rows() -> None:
    """An explicit commit subset persists only requested dataset rows."""
    env, manager = make_env_for_episode_selection(
        save_failed_episodes=False,
        successful_env_ids=[],
    )
    recorder = record_camera_data.__new__(record_camera_data)
    recorder._num_envs = 3
    recorder._frames_list = [[object()], [], []]
    recorder.save_and_clear = MagicMock()
    env.cfg.events = object()
    env.event_manager = SimpleNamespace(
        _mode_functor_cfgs={"interval": [SimpleNamespace(func=recorder)]},
        reset=MagicMock(),
        available_modes=[],
    )
    env._traj_buffer = object()
    env._traj_steps = torch.tensor([3, 2, 1])
    env.cfg.trajectory_auto_save = True
    env._save_trajectory_for_env = MagicMock()

    reset_recording_rows(
        env,
        env_ids=[0, 1, 2],
        save_data=False,
        commit_env_ids=[1],
    )

    assert torch.equal(manager.saved_env_ids, torch.tensor([1]))
    recorder.save_and_clear.assert_not_called()
    assert recorder._frames_list[0] == []
    env._save_trajectory_for_env.assert_not_called()
    assert env._traj_steps.tolist() == [0, 0, 0]


def test_discard_reset_does_not_auto_save_trajectory() -> None:
    """save_data=False clears trajectory state without writing a file."""
    env, _ = make_env_for_episode_selection(
        save_failed_episodes=False,
        successful_env_ids=[],
    )
    env._traj_buffer = object()
    env._traj_steps = torch.tensor([3, 2, 1])
    env.cfg.trajectory_auto_save = True
    env._save_trajectory_for_env = MagicMock()

    reset_recording_rows(env, env_ids=[0], save_data=False)

    env._save_trajectory_for_env.assert_not_called()
    assert env._traj_steps.tolist() == [0, 2, 1]


def test_committed_trajectory_write_failure_preserves_buffer_and_raises() -> None:
    """A failed trajectory commit is visible and its live cursor is not cleared."""
    env, _ = make_env_for_episode_selection(
        save_failed_episodes=False,
        successful_env_ids=[],
    )
    env._traj_buffer = object()
    env._traj_steps = torch.tensor([3, 2, 1])
    env.cfg.trajectory_auto_save = True
    env._save_trajectory_for_env = MagicMock(side_effect=OSError("disk full"))

    with pytest.raises(OSError, match="disk full"):
        reset_recording_rows(env, env_ids=[0], save_data=True)

    assert env._traj_steps.tolist() == [3, 2, 1]


def test_discard_reset_clears_camera_frames_without_saving() -> None:
    """save_data=False drops video frames through the recorder abort hook."""
    env, _ = make_env_for_episode_selection(
        save_failed_episodes=False,
        successful_env_ids=[],
    )
    recorder = record_camera_data.__new__(record_camera_data)
    recorder._num_envs = 3
    recorder._frames_list = [[object()], [], []]
    recorder.save_and_clear = MagicMock()
    env.cfg.events = object()
    env.event_manager = SimpleNamespace(
        _mode_functor_cfgs={"interval": [SimpleNamespace(func=recorder)]},
        reset=MagicMock(),
        available_modes=[],
    )

    reset_recording_rows(env, env_ids=[0], save_data=False)

    recorder.save_and_clear.assert_not_called()
    assert recorder._frames_list[0] == []


@pytest.mark.parametrize("late_attachment", [False, True])
def test_camera_commit_rechecks_dataset_callback_eligibility(
    tmp_path, monkeypatch, late_attachment: bool
) -> None:
    """Camera commits retain live eligibility and own metadata before reset."""
    from embodichain.lab.gym.envs.managers import record

    env, manager = make_env_for_episode_selection(
        save_failed_episodes=True, successful_env_ids=[]
    )
    rgb = torch.arange(3, dtype=torch.uint8).reshape(3, 1, 1, 1).expand(3, 2, 2, 4)
    camera = SimpleNamespace(
        group_ids=(1,), update=lambda **kwargs: None, get_data=lambda: {"color": rgb}
    )
    env.device = torch.device("cpu")
    env.sim = SimpleNamespace(
        add_sensor=lambda **kwargs: camera, render_camera_group=lambda groups: None
    )
    env.add_camera_group_id = lambda group: None
    env.add_events = MethodType(EmbodiedEnv.add_events, env)

    def write_video(frames, directory, name, fps):
        assert np.all(frames[0] == 0)
        (Path(directory) / (name + ".mp4")).write_bytes(b"video")

    monkeypatch.setattr(record, "images_to_video", write_video)

    def attach_camera():
        env.add_events(
            {
                "camera": EventCfg(
                    func=record_camera_data,
                    mode="interval",
                    params={"name": "camera", "save_path": str(tmp_path)},
                )
            }
        )
        recorder = env.event_manager.get_functor_cfg("camera").func
        recorder(env, None, name="camera")

    if not late_attachment:
        attach_camera()
    with env.episode_context.check("initial", [1]) as finish:
        finish(accepted=False)

    def save_and_reject(mode, env_ids):
        assert env_ids.tolist() == [2, 0]
        if late_attachment:
            attach_camera()
        with env.episode_context.check("dataset", [0, 2]) as finish:
            finish(accepted=[True, False], metadata={"receipt": "saved"})

    manager.apply = save_and_reject
    EmbodiedEnv._before_episode_reset(env, [2, 0, 1])
    recorder = env.event_manager.get_functor_cfg("camera").func
    assert recorder._receipts == {(0, 0, "recording"): 1}
    assert not any(recorder._frames_list)
    recorder.finalize()

    env.episode_context._begin_episode([0, 1, 2])
    env.episode_context._finish_initialization([0, 1, 2])
    sidecars = list(tmp_path.rglob("*.json"))
    assert len(sidecars) == 1
    metadata = json.loads(sidecars[0].read_text())["episode_context"]
    assert metadata["env_id"] == 0
    assert metadata["episode"] == 0
    assert metadata["recordable"] is True
    assert metadata["sources"]["dataset"] == {
        "accepted": True,
        "metadata": {"receipt": "saved"},
    }
    assert len(list(tmp_path.rglob("*.mp4"))) == 1


def test_pending_discard_attempts_every_camera_and_clears_trajectory() -> None:
    """One camera failure cannot skip later durability barriers or live cleanup."""
    first = record_camera_data.__new__(record_camera_data)
    first.discard_and_clear = MagicMock(side_effect=OSError("camera one failed"))
    first.finalize = MagicMock(side_effect=OSError("camera one flush failed"))
    second = record_camera_data.__new__(record_camera_data)
    second.discard_and_clear = MagicMock()
    second.finalize = MagicMock()
    env = SimpleNamespace(
        cfg=SimpleNamespace(events=True),
        event_manager=SimpleNamespace(
            _mode_functor_cfgs={
                "interval": [
                    SimpleNamespace(func=first),
                    SimpleNamespace(func=second),
                ]
            }
        ),
        _traj_steps=torch.tensor([3, 2]),
        rollout_buffer=None,
    )

    with pytest.raises(RuntimeError, match="camera one failed"):
        EmbodiedEnv._discard_pending_recordings(env)

    first.finalize.assert_called_once_with()
    second.discard_and_clear.assert_called_once_with()
    second.finalize.assert_called_once_with()
    assert env._traj_steps.tolist() == [0, 0]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("state", ["uninitialized", "pending", "rejected"])
def test_direct_dataset_recorder_cannot_bypass_context(
    asynchronous: bool, state: str
) -> None:
    from embodichain.lab.gym.envs.managers.datasets import LeRobotRecorder
    from embodichain.lab.gym.envs.managers.async_datasets import AsyncLeRobotRecorder

    context = EpisodeContext(2)
    env = SimpleNamespace(episode_context=context)
    recorder_type = AsyncLeRobotRecorder if asynchronous else LeRobotRecorder
    recorder = recorder_type.__new__(recorder_type)
    if state != "uninitialized":
        context._begin_episode([0, 1])
        context._finish_initialization([0, 1])
    if state == "rejected":
        with context.check("validation") as finish:
            finish(accepted=False)
    if state == "pending":
        with context.check("validation") as finish:
            # No writer or queue exists: an ineligible direct call must return
            # before accessing the storage boundary.
            recorder(env, None)
            finish(accepted=True)
    else:
        recorder(env, None)


def test_automatic_and_manual_reset_report_ownership():
    env, manager = make_env_for_episode_selection(
        save_failed_episodes=True, successful_env_ids=[2, 0]
    )
    rows = torch.tensor([2, 0])
    env._elapsed_steps = torch.ones(3, dtype=torch.long)
    env._demo_episode_metadata = [
        {"episode_outcome": {"identity": {"row": i}, "persistence": None}}
        for i in range(3)
    ]

    def record_receipts(*, mode, env_ids):
        assert mode == "save"
        return {row: [f"episode-{row}"] for row in env_ids.tolist()}

    manager.apply = record_receipts
    info = {"success": False}
    published = EmbodiedEnv._seal_step_outcomes(
        env, rows, env.episode_success_status, ~env.episode_success_status, info
    )
    consumed = EmbodiedEnv._before_episode_reset(env, rows, _step_outcomes=published)
    assert list(consumed) == [2, 0]
    for row in (2, 0):
        assert consumed[row] is info["terminal_outcomes"][row]
        assert consumed[row]["persistence"] == {
            "dataset_selected": True,
            "dataset": [f"episode-{row}"],
            "trajectory": None,
        }
    manual = EmbodiedEnv._before_episode_reset(env, rows)
    for row in (2, 0):
        assert manual[row] == consumed[row]
        consumed[row]["identity"]["row"] = -1
        assert manual[row]["identity"]["row"] == row
        assert env._demo_episode_metadata[row]["episode_outcome"]["persistence"] is None
    assert env._demo_episode_metadata[1]["episode_outcome"]["identity"]["row"] == 1
