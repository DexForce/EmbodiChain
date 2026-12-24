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

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
import warnings

import pytest
import torch
from tensordict import TensorDict

from embodichain.lab.gym.envs import BaseEnv

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize("num_envs", [1, 4])
def test_proprioception_selects_joints_without_adding_batch_dims(num_envs: int) -> None:
    """Joint selection changes features, preserving one batch entry per environment."""
    joint_values = torch.arange(6, dtype=torch.float32).repeat(num_envs, 1)
    env_offsets = torch.arange(num_envs, dtype=torch.float32).unsqueeze(1) * 10
    field_offsets = {"qpos": 0, "qvel": 100, "qf": 200}
    proprioception = TensorDict(
        {
            key: joint_values + env_offsets + offset
            for key, offset in field_offsets.items()
        },
        batch_size=[num_envs],
        device="cpu",
    )
    env = BaseEnv.__new__(BaseEnv)
    env._num_envs = num_envs
    env.sim = SimpleNamespace(device=torch.device("cpu"))
    env._profiler = SimpleNamespace(section=lambda name: nullcontext())
    env.robot = SimpleNamespace(get_proprioception=Mock(return_value=proprioception))
    env._get_sensor_obs = Mock(return_value={})

    # Repeat a selection, then change its order/content without changing its width.
    for joint_ids in ([5, 0, 2], [5, 0, 2], [1, 4, 3]):
        env.active_joint_ids = joint_ids
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            obs = env.get_obs()

        assert obs.batch_size == torch.Size([num_envs])
        assert obs["robot"].batch_size == torch.Size([num_envs])
        for key, offset in field_offsets.items():
            expected = (
                torch.tensor(joint_ids, dtype=torch.float32) + env_offsets + offset
            )
            torch.testing.assert_close(obs["robot", key], expected)
            torch.testing.assert_close(
                proprioception[key], joint_values + env_offsets + offset
            )
        assert proprioception.batch_size == torch.Size([num_envs])


class _CountingEnv(BaseEnv):
    """Use the production step and acquisition paths with a two-row frame clock."""

    def __init__(self):
        self._num_envs = 2
        self.active_joint_ids = [0]
        self._elapsed_steps = torch.zeros(2, dtype=torch.long)
        self.max_episode_steps = 30
        self.cfg = SimpleNamespace(ignore_terminations=False)
        self.episode_context = SimpleNamespace(episode_ids=(0, 0))
        self.clock = torch.zeros(2, 1)
        self.robot = SimpleNamespace(
            get_proprioception=lambda: TensorDict({"qpos": self.clock}, [2])
        )
        self.sim = SimpleNamespace(
            device=torch.device("cpu"),
            render_frame=nullcontext,
            render_camera_group=Mock(),
        )
        self._camera_group_ids = [1]
        self.camera = SimpleNamespace(
            update=Mock(),
            get_data=Mock(side_effect=lambda: self.clock.clone()),
            requires_substep_update=False,
        )
        self.sensors = {"camera": self.camera}
        self._profiler = SimpleNamespace(section=lambda *args, **kwargs: nullcontext())
        self.finish = torch.tensor([False, False])
        self.require_camera = False

    def _can_skip_step_sensors(self):
        return not self.require_camera

    def _advance_physics(self):
        self.clock += 1

    def reset(self, *, seed=None, options=None):
        rows = (options or {}).get("reset_ids", slice(None))
        self.clock[rows] = 0
        self._elapsed_steps[rows] = 0
        return self.get_obs(), {}

    def get_reward(self, obs, action, info):
        if self.require_camera:
            return obs["sensor", "camera"].flatten()
        return super().get_reward(obs, action, info)

    def get_info(self):
        return {"success": self.finish.clone()}


def test_one_step_request_consumes_only_requested_camera_frames():
    import gymnasium as gym
    from embodichain.lab.gym.envs import StepObservationWrapper

    raw = _CountingEnv()
    env = StepObservationWrapper(gym.wrappers.OrderEnforcing(raw))
    env.request_step_observation("proprio")
    with pytest.raises(gym.error.ResetNeeded):
        env.step(None)
    assert "sensor" in env.reset()[0]
    assert "sensor" in env.step(None)[0]

    env.request_step_observation("proprio")
    before = raw.camera.get_data.call_count
    obs = env.step(None)[0]
    assert set(obs.keys()) == {"robot"} and obs.batch_size == torch.Size([2])
    assert (
        raw.camera.get_data.call_count
        == raw.sim.render_camera_group.call_count
        == before
    )
    assert torch.all(env.step(None)[0]["sensor", "camera"] == 3)

    env.request_step_observation("proprio")
    assert "sensor" in env.reset()[0]
    assert "sensor" in env.step(None)[0]

    env.request_step_observation("proprio")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            raw, "_advance_physics", Mock(side_effect=RuntimeError("physics"))
        )
        with pytest.raises(RuntimeError, match="physics"):
            env.step(None)
    assert "sensor" in env.step(None)[0]

    raw.require_camera = True
    env.request_step_observation("proprio")
    obs, reward, *_ = env.step(None)
    assert set(obs.keys()) == {"robot"}
    torch.testing.assert_close(reward, torch.tensor([3.0, 3.0]))


def test_proprio_request_preserves_terminal_rows_at_inner_and_outer_deadlines():
    import gymnasium as gym
    from embodichain.lab.gym.envs import StepObservationWrapper

    raw = _CountingEnv()
    pixels = torch.empty_like(raw.clock)

    def image():
        # A capture can depend on the whole batch and reuse its storage.
        return pixels.copy_(raw.clock + 10 * raw.clock[:1])

    raw.camera.get_data.side_effect = image
    env = StepObservationWrapper(gym.wrappers.TimeLimit(raw, max_episode_steps=2))
    env.reset()
    raw.finish[0] = True
    env.request_step_observation("proprio")
    obs, _, _, _, info = env.step(None)
    assert set(obs.keys()) == {"robot"}
    assert obs["robot", "qpos"].flatten().tolist() == [0, 1]
    assert info["terminal_env_ids"].tolist() == [0]
    assert info["terminal_observation"]["sensor", "camera"].tolist() == [[11]]

    # Gym now times out both rows; the host resets the successful first row.
    env.request_step_observation("proprio")
    obs, _, terminated, truncated, info = env.step(None)
    assert bool(truncated) and terminated.tolist() == [True, False]
    assert info["terminal_observation_mask"].tolist() == [False, True]
    assert info["terminal_env_ids"].tolist() == [0, 1]
    assert pixels.tolist() == [[0], [2]]
    assert info["terminal_observation"]["sensor", "camera"].tolist() == [[11], [12]]
    assert obs["robot", "qpos"].flatten().tolist() == [0, 2]


def test_unknown_wrapper_receives_fresh_sensor_frame_before_policy_projection():
    import gymnasium as gym
    from embodichain.lab.gym.envs import StepObservationWrapper

    class ImageConsumer(gym.Wrapper):
        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            info["recorded"] = obs["sensor", "camera"].clone()
            return obs["robot", "qpos"], reward, terminated, truncated, info

    env = StepObservationWrapper(ImageConsumer(_CountingEnv()))
    env.reset()
    env.request_step_observation("proprio")
    obs, _, _, _, info = env.step(None)
    assert set(obs.keys()) == {"robot"}
    assert info["recorded"].tolist() == [[1], [1]]


def test_auto_reset_skips_discarded_get_info_and_preserves_terminal_outcomes():
    from embodichain.lab.gym.envs.episode_context import EpisodeContext

    class _BaseResetEnv(_CountingEnv):
        def __init__(self):
            super().__init__()
            self.episode_context = EpisodeContext(2, device="cpu")
            self._detached_uids_for_reset = []
            self.sim = SimpleNamespace(
                device=torch.device("cpu"),
                render_frame=lambda **kwargs: nullcontext(),
                render_camera_group=Mock(),
                reset_objects_state=Mock(),
            )
            self.camera = SimpleNamespace(
                uid="cam",
                update=Mock(),
                reset=Mock(),
                get_data=Mock(side_effect=lambda: self.clock.clone()),
                requires_substep_update=False,
            )
            self.sensors = {"camera": self.camera}

        reset = BaseEnv.reset

        def _initialize_episode(self, env_ids=None, **kwargs):
            rows = slice(None) if env_ids is None else env_ids
            self.clock[rows] = 0

    raw = _BaseResetEnv()
    get_info_calls = 0
    orig_get_info = raw.get_info

    def counting_get_info(**kwargs):
        nonlocal get_info_calls
        get_info_calls += 1
        return orig_get_info()

    raw.get_info = counting_get_info
    raw._before_episode_reset = lambda ids, **kwargs: {
        int(i): {"episode": int(i)} for i in ids.tolist()
    }

    # Explicit reset must still call get_info and populate episode_context.
    _, reset_info = raw.reset()
    assert get_info_calls == 1
    assert "success" in reset_info and "episode_context" in reset_info

    # Auto-reset inside step() calls get_info once (for step), not a second time for reset,
    # while still propagating reset_episode_outcomes into info["terminal_outcomes"].
    get_info_calls = 0
    raw.finish[0] = True
    _, _, _, _, step_info = raw.step(None)
    assert get_info_calls == 1
    assert step_info["terminal_outcomes"] == {0: {"episode": 0}}
    assert step_info["terminal_env_ids"].tolist() == [0]


def test_get_sensor_obs_fast_returns_when_no_sensors_or_camera_groups():
    env = BaseEnv.__new__(BaseEnv)
    env._num_envs = 3
    env.sim = SimpleNamespace(
        device=torch.device("cpu"),
        render_camera_group=Mock(),
        render_frame=Mock(),
    )
    env.sensors = {}
    env._camera_group_ids = []
    env._profiler = SimpleNamespace(section=lambda name: nullcontext())

    obs = env._get_sensor_obs()

    assert isinstance(obs, TensorDict)
    assert obs.batch_size == torch.Size([3])
    assert len(obs.keys()) == 0
    env.sim.render_camera_group.assert_not_called()
    env.sim.render_frame.assert_not_called()
