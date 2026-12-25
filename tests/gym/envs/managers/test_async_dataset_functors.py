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

"""Tests for the asynchronous LeRobot recorder."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pytest
import torch
from tensordict import TensorDict

from embodichain.lab.gym.envs.managers.action_types import (
    ActionDescriptor,
    ActionTermDescriptor,
)

# Skip all tests if LeRobot is not available.
try:
    from embodichain.lab.gym.envs.managers.async_datasets import (
        AsyncLeRobotRecorder,
        LEROBOT_AVAILABLE,
    )

    from embodichain.lab.gym.envs.managers.datasets import LeRobotRecorder
    from embodichain.data.enum import LeRobotKey

except ImportError:
    LEROBOT_AVAILABLE = False
    AsyncLeRobotRecorder = None  # type: ignore[assignment]
    LeRobotKey = None  # type: ignore[assignment]


class _MockRobot:
    def __init__(self, num_joints: int = 6):
        self.num_joints = num_joints
        self.joint_names = [f"joint_{i}" for i in range(num_joints)]


class _MockDataset:
    """Minimal LeRobotDataset stand-in that records save calls."""

    def __init__(self):
        self._save_root = TemporaryDirectory(prefix="test_async_recorder-")
        self.save_path = self._save_root.name
        self.image_writer = None
        self.meta = Mock()
        self.meta.info = {"fps": 30}
        self.add_frame_calls: list[dict] = []
        self.save_episode_calls: int = 0
        self.finalize_calls: int = 0

    def add_frame(self, frame):
        self.add_frame_calls.append(frame)

    def save_episode(self, *args, **kwargs):
        self.save_episode_calls += 1

    def stop_image_writer(self):
        pass

    def finalize(self):
        self.finalize_calls += 1


class _MockEnv:
    """Mock env with a rollout buffer for async recorder tests."""

    def __init__(self, num_envs: int = 2, num_joints: int = 6, steps: int = 5):
        self.num_envs = num_envs
        self.device = torch.device("cpu")
        self.step_dt = 1.0 / 30.0
        self.active_joint_ids = list(range(num_joints))
        self.robot = _MockRobot(num_joints)
        self.has_sensors = False
        # single_observation_space: only robot (+ empty sensor) so _build_features
        # does not try to resolve camera sensors.
        self.single_observation_space = {
            "robot": {"qpos": Mock(), "qvel": Mock(), "qf": Mock()},
            "sensor": {},
        }
        self.observation_manager = Mock()
        self.observation_manager.active_functors = {"add": []}

        # Rollout buffer shaped [num_envs, steps] of per-frame obs/actions,
        # matching the real init_rollout_buffer_from_gym_space layout so that
        # rollout_buffer["obs"][env_id, :step] yields a [step] TensorDict.
        obs = TensorDict(
            {
                "robot": {
                    "qpos": torch.zeros(num_envs, steps, num_joints),
                    "qvel": torch.zeros(num_envs, steps, num_joints),
                    "qf": torch.zeros(num_envs, steps, num_joints),
                },
                "sensor": {},
            },
            batch_size=[num_envs, steps],
        )
        actions = torch.zeros(num_envs, steps, num_joints)
        episode_step = torch.arange(steps).repeat(num_envs, 1)
        self.rollout_buffer = TensorDict(
            {
                "obs": obs,
                "actions": actions,
                "valid": torch.ones(num_envs, steps, dtype=torch.bool),
                "episode_step": episode_step,
                "segment_id": torch.zeros(num_envs, steps, dtype=torch.long),
                "segment_step": episode_step.clone(),
                "segment_start": episode_step == 0,
                "segment_end": torch.zeros(num_envs, steps, dtype=torch.bool),
                "segment_accepted": torch.ones(num_envs, steps, dtype=torch.bool),
                "segment_attempt_id": torch.zeros(num_envs, steps, dtype=torch.long),
                "continuity_id": torch.zeros(num_envs, steps, dtype=torch.long),
                "terminated": torch.zeros(num_envs, steps, dtype=torch.bool),
                "truncated": torch.zeros(num_envs, steps, dtype=torch.bool),
            },
            batch_size=[num_envs, steps],
        )
        self.current_rollout_step = steps
        self.episode_metadata = {
            "segments": [
                {
                    "start_step": 0,
                    "end_step": steps,
                    "instruction": "original segment task",
                }
            ]
        }

    def get_demo_episode_metadata(self, env_id: int):
        return self.episode_metadata


def _policy_descriptors() -> tuple[ActionDescriptor, ActionDescriptor]:
    """Return the canonical EEF plus parallel-gripper policy layout."""
    arm = ActionDescriptor(
        "arm_action",
        0,
        6,
        ActionTermDescriptor(
            "eef_pose",
            6,
            ("x", "y", "z", "roll", "pitch", "yaw"),
            ("m", "m", "m", "rad", "rad", "rad"),
            None,
            tuple(f"joint_{index}" for index in range(6)),
            {"frame": "arena"},
        ),
    )
    gripper = ActionDescriptor(
        "gripper_action",
        6,
        7,
        ActionTermDescriptor(
            "parallel_gripper",
            1,
            ("gripper",),
            ("normalized",),
            "minus_one_to_one",
            ("finger_joint",),
            {},
        ),
    )
    return arm, gripper


def _make_recorder(
    env: _MockEnv,
    mock_dataset: _MockDataset,
    *,
    action_contract: dict[str, object] | None = None,
    async_queue_maxsize: int | None = None,
) -> AsyncLeRobotRecorder:
    """Build an AsyncLeRobotRecorder with the LeRobotDataset.create patched out."""
    from embodichain.lab.gym.envs.managers.cfg import DatasetFunctorCfg

    params = {
        "save_path": mock_dataset.save_path,
        "robot_meta": {"robot_type": "test"},
        "instruction": {"lang": "test"},
        "extra": {"scene_type": "s", "task_description": "t"},
        "use_videos": False,
        "image_writer_threads": 0,
    }
    if action_contract is not None:
        params["action_contract"] = action_contract
    if async_queue_maxsize is not None:
        params["async_queue_maxsize"] = async_queue_maxsize
    cfg = DatasetFunctorCfg(func=AsyncLeRobotRecorder, params=params)
    with patch("embodichain.lab.gym.envs.managers.datasets.LeRobotDataset") as mock_cls:
        mock_cls.create.return_value = mock_dataset
        return AsyncLeRobotRecorder(cfg, env)


@pytest.mark.skipif(not LEROBOT_AVAILABLE, reason="LeRobot not installed")
class TestAsyncLeRobotRecorder:
    """Tests for AsyncLeRobotRecorder enqueue/drain behavior."""

    def test_configures_bounded_queue_and_reports_stats(self):
        """A positive queue limit enables backpressure without changing drain order."""
        env = _MockEnv(num_envs=1, steps=1)
        recorder = _make_recorder(env, _MockDataset(), async_queue_maxsize=1)
        try:
            assert recorder._save_queue.maxsize == 1
            stats = recorder.async_stats
            assert stats["queue_maxsize"] == 1
            assert stats["queue_size"] == 0
            assert stats["queue_peak"] == 0
            assert stats["backpressure_events"] == 0
        finally:
            recorder.finalize()

    def test_rejects_negative_queue_limit(self):
        """Negative queue limits fail before starting a background worker."""
        env = _MockEnv(num_envs=1, steps=1)
        with pytest.raises(ValueError, match="async_queue_maxsize"):
            _make_recorder(env, _MockDataset(), async_queue_maxsize=-1)

    def test_bounded_queue_blocks_until_worker_catches_up(self):
        """A full queue blocks the producer and records the backpressure time."""
        env = _MockEnv(num_envs=3, steps=1)
        recorder = _make_recorder(env, _MockDataset(), async_queue_maxsize=1)
        worker_entered = threading.Event()
        release_worker = threading.Event()

        def persist_payload(*args, **kwargs):
            worker_entered.set()
            assert release_worker.wait(timeout=2.0)
            return True

        recorder._persist_episode_payload = Mock(side_effect=persist_payload)
        enqueue_done = threading.Event()

        def enqueue_payloads() -> None:
            recorder(env, env_ids=torch.tensor([0, 1, 2]))
            enqueue_done.set()

        enqueue_thread = threading.Thread(target=enqueue_payloads)
        enqueue_thread.start()

        try:
            assert worker_entered.wait(timeout=2.0)
            assert not enqueue_done.wait(timeout=0.05)
        finally:
            release_worker.set()
            enqueue_thread.join(timeout=2.0)
            env.current_rollout_step = 0
            recorder.finalize()

        assert enqueue_done.is_set()
        stats = recorder.async_stats
        assert stats["queue_maxsize"] == 1
        assert stats["queue_peak"] == 1
        assert stats["backpressure_events"] >= 1
        assert stats["backpressure_s"] > 0.0

    def test_call_accepts_construction_only_kwargs(self):
        """``__call__`` must accept image_writer_threads/processes (regression).

        DatasetManager.apply passes ``**functor_cfg.params`` to ``__call__``;
        construction-only params must not raise TypeError.
        """
        env = _MockEnv(num_envs=1, steps=1)
        mock_ds = _MockDataset()
        recorder = _make_recorder(env, mock_ds)
        try:
            # Should not raise even though these params are unused at call time.
            recorder(
                env,
                env_ids=torch.tensor([0]),
                save_path="/tmp/x",
                robot_meta={},
                instruction=None,
                extra={},
                use_videos=False,
                image_writer_threads=4,
                image_writer_processes=0,
            )
        finally:
            recorder.finalize()

    def test_call_enqueues_without_blocking(self):
        """``__call__`` returns without saving; the worker saves later."""
        env = _MockEnv(num_envs=2, steps=4)
        mock_ds = _MockDataset()
        recorder = _make_recorder(env, mock_ds)

        receipt = recorder(env, env_ids=torch.tensor([0, 1]))
        assert receipt.status == "queued"
        assert set(receipt.episode_uuids) == {0, 1}
        assert receipt.episode_uuids[0] != receipt.episode_uuids[1]
        # In the real flow env.reset() clears current_rollout_step after the
        # save; mirror that so super().finalize() does not re-save the buffer.
        env.current_rollout_step = 0

        recorder.finalize()

        # 2 envs x 4 steps = 8 frames, 2 episodes.
        assert mock_ds.save_episode_calls == 2
        assert len(mock_ds.add_frame_calls) == 8

    @pytest.mark.parametrize("with_contract", [False, True])
    def test_call_enqueues_each_accepted_segment_as_independent_fragment(
        self, with_contract
    ):
        env = _MockEnv(num_envs=1, steps=4)
        env.rollout_buffer["segment_id"][0] = torch.tensor([0, 0, 1, 1])
        env.rollout_buffer["segment_step"][0] = torch.tensor([0, 1, 0, 1])
        env.rollout_buffer["segment_start"][0] = torch.tensor(
            [True, False, True, False]
        )
        env.rollout_buffer["segment_end"][0] = torch.tensor([False, True, False, True])
        env.rollout_buffer["segment_accepted"][0] = torch.tensor(
            [True, True, False, False]
        )
        env.episode_metadata = {
            "output_mode": "segment_fragments",
            "save_failed_fragments": False,
            "episode_index": 4,
            "attempt_id": 0,
            "program_run_id": "4:0",
            "segments": [
                {
                    "segment_id": 0,
                    "start_step": 0,
                    "end_step": 2,
                    "success": True,
                    "instruction": "pick task",
                    "metadata": {},
                },
                {
                    "segment_id": 1,
                    "start_step": 2,
                    "end_step": 4,
                    "success": False,
                    "instruction": "place task",
                    "metadata": {},
                },
            ],
        }
        mock_ds = _MockDataset()
        recorder = _make_recorder(
            env,
            mock_ds,
            action_contract=(
                {"version": 1, "representation": "joint_position"}
                if with_contract
                else None
            ),
        )

        recorder(env, env_ids=torch.tensor([0]))
        env.current_rollout_step = 0
        recorder.finalize()

        assert mock_ds.save_episode_calls == 1
        assert len(mock_ds.add_frame_calls) == 2
        assert {frame["task"] for frame in mock_ds.add_frame_calls} == {"test"}
        assert mock_ds.meta.subtasks.index.tolist() == ["pick task"]
        assert all(
            frame["subtask_index"].tolist() == [0] for frame in mock_ds.add_frame_calls
        )
        assert all(
            frame["annotation.segment_accepted"].tolist() == [1]
            for frame in mock_ds.add_frame_calls
        )

    def test_duplicate_fragment_enqueue_is_idempotent(self):
        """The worker writes one stable fragment id at most once."""
        env = _MockEnv(num_envs=1, steps=2)
        env.episode_metadata = {
            "output_mode": "segment_fragments",
            "save_failed_fragments": False,
            "episode_index": 4,
            "attempt_id": 0,
            "program_run_id": "4:0",
            "segments": [
                {
                    "segment_id": 0,
                    "start_step": 0,
                    "end_step": 2,
                    "success": True,
                    "instruction": "pick task",
                    "metadata": {},
                }
            ],
        }
        recorder = _make_recorder(env, _MockDataset())
        recorder._save_single_episode = Mock(return_value=True)

        recorder(env, env_ids=torch.tensor([0]))
        recorder(env, env_ids=torch.tensor([0]))
        env.current_rollout_step = 0
        recorder.finalize()

        recorder._save_single_episode.assert_called_once()

    def test_worker_operates_on_clone_not_live_buffer(self):
        """Mutating the rollout buffer after __call__ must not corrupt the save.

        This is the core correctness guarantee: the slice is cloned in the
        caller thread so the worker is immune to buffer reuse on reset.
        """
        env = _MockEnv(num_envs=1, steps=3)
        env.episode_metadata["instruction"] = "Dynamic episode task"
        env.episode_metadata["instruction_source"] = "episode"
        mock_ds = _MockDataset()
        recorder = _make_recorder(env, mock_ds)

        recorder(env, env_ids=torch.tensor([0]))
        env.current_rollout_step = 0  # mirror post-save reset

        # Corrupt the live buffer after enqueue (simulates reset reuse).
        env.rollout_buffer["obs"][0, :3] = 999.0
        env.rollout_buffer["actions"][0, :3] = 999.0
        env.rollout_buffer["segment_id"][0, :3] = 999
        env.episode_metadata["segments"][0]["instruction"] = "corrupted"
        env.episode_metadata["instruction"] = "corrupted task"

        recorder.finalize()

        # Saved frames should be the originals (zeros), not 999.
        for frame in mock_ds.add_frame_calls:
            assert (frame[LeRobotKey.OBS_STATE.value] == 0).all()
            assert (frame[LeRobotKey.ACTION.value] == 0).all()
            assert frame["annotation.segment_id"].tolist() == [0]
            assert frame["task"] == "Dynamic episode task"
            assert frame["subtask_index"].tolist() == [0]
        assert mock_ds.meta.subtasks.index.tolist() == ["original segment task"]
        assert mock_ds.add_frame_calls[-1]["annotation.segment_end"].tolist() == [1]

    def test_policy_history_is_cloned_before_async_persistence(self) -> None:
        """Async persistence owns descriptor-ordered policy rows at enqueue."""
        env = _MockEnv(num_envs=1, num_joints=7, steps=3)
        source = torch.tensor(
            [
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -1.0],
                [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 0.0],
                [2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 1.0],
            ]
        )
        expected = source.clone()
        env.get_raw_action_history = Mock(return_value=source)
        env.action_manager = Mock()
        env.action_manager.descriptors = _policy_descriptors()
        env.action_manager.get_term.return_value = Mock(_scale=torch.tensor(1.0))
        mock_ds = _MockDataset()
        recorder = _make_recorder(
            env,
            mock_ds,
            action_contract={
                "version": 1,
                "representation": "eef_pose_parallel_gripper",
                "record_eef_observation": False,
            },
        )

        recorder(env, env_ids=torch.tensor([0]))
        env.current_rollout_step = 0
        source.fill_(9.0)
        recorder.finalize()

        saved = torch.stack(
            [frame[LeRobotKey.ACTION.value] for frame in mock_ds.add_frame_calls]
        )
        torch.testing.assert_close(saved, expected)

    def test_invalid_policy_action_never_enters_async_queue(self) -> None:
        """Descriptor validation fails in the caller before enqueue or execution."""
        env = _MockEnv(num_envs=1, num_joints=7, steps=1)
        invalid = torch.tensor([[0.0, 0, 0, 0, 0, 0, 1.1]])
        env.get_raw_action_history = Mock(return_value=invalid)
        env.action_manager = Mock()
        env.action_manager.descriptors = _policy_descriptors()
        env.action_manager.get_term.return_value = Mock(_scale=torch.tensor(1.0))
        recorder = _make_recorder(
            env,
            _MockDataset(),
            action_contract={
                "version": 1,
                "representation": "eef_pose_parallel_gripper",
                "record_eef_observation": False,
            },
        )

        with pytest.raises(ValueError, match=r"within \[-1, 1\]"):
            recorder(env, env_ids=torch.tensor([0]))

        assert recorder._save_queue.empty()
        env.current_rollout_step = 0
        recorder.finalize()

    def test_finalize_drains_and_finalizes_dataset(self):
        """finalize() must drain the worker then call dataset.finalize()."""
        env = _MockEnv(num_envs=1, steps=2)
        mock_ds = _MockDataset()
        recorder = _make_recorder(env, mock_ds)

        recorder(env, env_ids=torch.tensor([0]))
        env.current_rollout_step = 0  # mirror post-save reset

        first_path = recorder.finalize()
        second_path = recorder.close()

        assert mock_ds.save_episode_calls == 1
        assert mock_ds.finalize_calls == 1
        assert first_path == second_path == recorder.dataset_path

    def test_finalize_does_not_enqueue_uncommitted_live_rollout(self):
        """A rollout not explicitly passed to the recorder is discarded on close."""
        env = _MockEnv(num_envs=1, steps=2)
        mock_ds = _MockDataset()
        recorder = _make_recorder(env, mock_ds)

        recorder.finalize()

        assert mock_ds.save_episode_calls == 0
        assert mock_ds.finalize_calls == 1

    def test_call_skips_empty_rollout(self):
        """An initial reset must not enqueue a zero-frame episode."""
        env = _MockEnv(num_envs=1, steps=0)
        mock_ds = _MockDataset()
        recorder = _make_recorder(env, mock_ds)
        recorder._save_single_episode = Mock()

        recorder(env, env_ids=torch.tensor([0]))
        recorder.finalize()

        recorder._save_single_episode.assert_not_called()
        assert mock_ds.save_episode_calls == 0

    def test_finalize_aggregates_background_failures_after_draining(self):
        """All queued commits run and their failures surface at the barrier."""
        env = _MockEnv(num_envs=2, steps=2)
        mock_ds = _MockDataset()
        recorder = _make_recorder(env, mock_ds)

        def fail_save(env_id, *args, **kwargs):
            if env_id == 0:
                return False
            raise OSError("disk unavailable")

        recorder._save_single_episode = Mock(side_effect=fail_save)
        recorder(env, env_ids=torch.tensor([0, 1]))

        with pytest.raises(RuntimeError) as error_info:
            recorder.finalize()

        message = str(error_info.value)
        assert "2 committed episode(s)" in message
        assert "env 0" in message
        assert "env 1" in message
        assert "disk unavailable" in message
        assert recorder._save_single_episode.call_count == 2
        assert mock_ds.finalize_calls == 1

        with pytest.raises(RuntimeError, match="2 committed episode"):
            recorder.close()
        assert recorder._save_single_episode.call_count == 2
        assert mock_ds.finalize_calls == 1

    def test_call_after_finalize_is_rejected(self):
        """No commit may be queued behind the shutdown sentinel."""
        env = _MockEnv(num_envs=1, steps=1)
        recorder = _make_recorder(env, _MockDataset())
        recorder.finalize()

        with pytest.raises(RuntimeError, match="already finalized"):
            recorder(env, env_ids=torch.tensor([0]))


@pytest.mark.skipif(not LEROBOT_AVAILABLE, reason="LeRobot not installed")
@pytest.mark.parametrize("synchronous", [True, False])
def test_calibration_follows_interleaved_episode_snapshots(
    tmp_path: Path, synchronous: bool
) -> None:
    """The sidecar must match the frozen actions even after buffer and sample reuse."""
    import pyarrow.parquet as pq
    from embodichain.lab.gym.envs.managers.cfg import DatasetFunctorCfg

    env = _MockEnv(num_envs=2, steps=2)
    recorder_type = LeRobotRecorder if synchronous else AsyncLeRobotRecorder
    cfg = DatasetFunctorCfg(
        func=recorder_type,
        params={
            "save_path": str(tmp_path),
            "instruction": {"lang": "reach"},
            "robot_meta": {"robot_type": "multi"},
            "extra": {"calibration": {"sample_id": "stale"}},
            "image_writer_threads": 0,
        },
    )
    recorder = recorder_type(cfg, env)
    release = threading.Event()
    persist = recorder._persist_episode_payload

    def delayed_save(*args, **kwargs) -> bool:
        assert release.wait(timeout=10)
        return persist(*args, **kwargs)

    if not synchronous:
        recorder._persist_episode_payload = delayed_save
    env.episode_metadata["calibration"] = {}
    try:
        for sample, row in enumerate((1, 0, 1), start=1):
            length = 1 if sample == 1 else 2
            env.rollout_buffer["valid"][row, 1] = length == 2
            env.episode_metadata["segments"][0]["end_step"] = length
            env.rollout_buffer["actions"][row].fill_(sample)
            live = env.episode_metadata["calibration"]
            live.update(sample_id=str(sample), env_id=row, draw=[float(sample)])
            recorder(env, env_ids=torch.tensor([row]))
            live["draw"][0] = -1.0
            env.rollout_buffer["actions"][row].zero_()
    finally:
        release.set()
        recorder.finalize()
    path = recorder.dataset_full_path / "meta/embodichain_episodes.jsonl"
    episodes = [
        json.loads(line)["calibration"] for line in path.read_text().splitlines()
    ]
    assert episodes == [
        {"sample_id": str(i), "env_id": row, "draw": [float(i)]}
        for i, row in enumerate((1, 0, 1), start=1)
    ]
    frames = pq.read_table(
        recorder.dataset_full_path / "data",
        columns=["episode_index", LeRobotKey.ACTION.value],
    ).sort_by("episode_index")
    assert frames["episode_index"].to_pylist() == [0, 1, 1, 2, 2]
    assert [a[0] for a in frames[LeRobotKey.ACTION.value].to_pylist()] == [
        1.0,
        2.0,
        2.0,
        3.0,
        3.0,
    ]
