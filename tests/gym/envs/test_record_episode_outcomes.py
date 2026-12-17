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

"""Contract tests for explicit ``cfg.record_episode_outcomes`` control."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import fields
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from tensordict import TensorDict

from embodichain.data_pipeline.recording import stable_config_hash
from embodichain.lab.gym.envs.base_env import BaseEnv, EnvCfg
from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv, EmbodiedEnvCfg
from embodichain.lab.gym.envs.episode_context import EpisodeContext
from embodichain.lab.gym.envs.managers.observation_types import ObservationFrame
from embodichain.lab.gym.envs.managers.record import record_camera_data
from embodichain.lab.gym.utils.profiler import EnvProfilerCfg


@pytest.mark.parametrize("config_type", [EnvCfg, EmbodiedEnvCfg])
def test_default_record_episode_outcomes_preserves_legacy_config_hash(
    config_type,
) -> None:
    cfg = config_type()
    previous = {
        item.name: getattr(cfg, item.name)
        for item in fields(cfg)
        if item.name not in ("record_episode_outcomes", "differentiation")
    }
    assert stable_config_hash(cfg) == stable_config_hash(previous)
    if isinstance(cfg, EmbodiedEnvCfg):
        from embodichain.lab.differentiation import DifferentiationCfg

        cfg.differentiation = DifferentiationCfg(mode="kinematics")
        assert stable_config_hash(cfg) == stable_config_hash(
            {**previous, "differentiation": cfg.differentiation}
        )
        cfg.differentiation = None
    for value in (True, False):
        cfg.record_episode_outcomes = value
        assert stable_config_hash(cfg) == stable_config_hash(
            {**previous, "record_episode_outcomes": value}
        )


@pytest.mark.parametrize("config_type", [EnvCfg, EmbodiedEnvCfg])
def test_positional_profiler_remains_compatible(config_type) -> None:
    profiler = EnvProfilerCfg(enable_time=True)
    cfg = config_type(1, EnvCfg().sim_cfg, None, 4, None, False, 300, True, profiler)
    assert cfg.profiler.enable_time is True
    assert cfg.record_episode_outcomes is None


def test_record_episode_outcomes_type_validation() -> None:
    assert BaseEnv._cfg_record_episode_outcomes(EnvCfg()) is True
    assert (
        BaseEnv._cfg_record_episode_outcomes(EnvCfg(record_episode_outcomes=True))
        is True
    )
    assert (
        BaseEnv._cfg_record_episode_outcomes(EnvCfg(record_episode_outcomes=False))
        is False
    )
    for invalid in (0, 1, "false", []):
        with pytest.raises(TypeError, match="record_episode_outcomes"):
            BaseEnv._cfg_record_episode_outcomes(
                SimpleNamespace(record_episode_outcomes=invalid)
            )


def _check_no_report_policy(
    *,
    create_adapter: bool = False,
    record_trajectory: bool = False,
    init_rollout_buffer: bool = False,
    camera_recorder: bool = False,
) -> None:
    event_manager = None
    events = {}
    if camera_recorder:
        rec = object.__new__(record_camera_data)
        event_manager = SimpleNamespace(
            _mode_functor_cfgs={"interval": [SimpleNamespace(func=rec)]}
        )
        events = {"cam": True}
    env = SimpleNamespace(
        cfg=SimpleNamespace(
            record_episode_outcomes=False,
            init_rollout_buffer=init_rollout_buffer,
            record_trajectory=record_trajectory,
            events=events,
        ),
        event_manager=event_manager,
    )
    EmbodiedEnv._validate_record_episode_outcomes_policy(
        env, create_dataset=False, create_adapter=create_adapter
    )


def test_pure_training_config_allows_disabled_outcomes_and_rejects_recorders() -> None:
    _check_no_report_policy()

    for kwargs in (
        dict(create_adapter=True),
        dict(record_trajectory=True),
        dict(init_rollout_buffer=True),
        dict(camera_recorder=True),
    ):
        with pytest.raises(ValueError, match="record_episode_outcomes=False"):
            _check_no_report_policy(**kwargs)


def test_disabled_outcomes_reject_external_rollout_buffer_before_binding() -> None:
    env = _HarnessEnv(False)
    rollout = TensorDict({}, batch_size=[env.num_envs, 2])
    with pytest.raises(ValueError, match="record_episode_outcomes=False"):
        env.set_rollout_buffer(rollout)
    assert env.rollout_buffer is None


class _HarnessEnv(EmbodiedEnv):
    """Minimal deterministic EmbodiedEnv for step/reset outcome parity tests."""

    def __init__(self, record_episode_outcomes: bool | None) -> None:
        self.cfg = EmbodiedEnvCfg(
            num_envs=4,
            seed=17,
            episode_context_in_info=False,
            record_episode_outcomes=record_episode_outcomes,
        )
        self._num_envs = 4
        self._device = torch.device("cpu")
        self._elapsed_steps = torch.tensor([5, 5, 5, 5], dtype=torch.long)
        self._demo_steps = torch.tensor([5, 5, 5, 5], dtype=torch.long)
        self.rollout_steps = torch.zeros(4, dtype=torch.long)
        self.rollout_buffer = None
        self.dataset_manager = None
        self._traj_buffer = None
        self._traj_steps = None
        self._task_program_adapter = None
        self.event_manager = None
        self.action_manager = None
        self.reward_manager = None
        self.termination_manager = None
        self._physical_replay = None
        self._episode_measurement_plan = None
        self._episode_measurements = None
        self._demo_active_segment_ids = torch.zeros(4, dtype=torch.long)
        self._demo_active_mask = torch.ones(4, dtype=torch.bool)
        self._demo_segment_participants = torch.ones(4, dtype=torch.bool)
        self._demo_active_segment_start_steps = torch.zeros(4, dtype=torch.long)
        self._demo_active_rollout_start_steps = torch.zeros(4, dtype=torch.long)
        self._demo_metadata_initialized = False
        self._demo_episode_metadata = [{} for _ in range(4)]
        self._sealed_final_observations = {}
        self._detached_uids_for_reset = []
        self.sensors = {}
        self.sim = SimpleNamespace(
            reset_objects_state=lambda **kwargs: None,
            render_frame=lambda **kwargs: nullcontext(),
            physics_backend="default",
        )
        self._profiler = SimpleNamespace(section=lambda *a, **kw: nullcontext())
        self.episode_context = EpisodeContext(4, device=self._device)
        self.episode_context._begin_episode(torch.arange(4))
        self.episode_context._finish_initialization(torch.arange(4))
        self.episode_success_status = torch.tensor([True, True, True, True])
        self._rng = torch.Generator().manual_seed(1234)
        self._obs_state = torch.arange(4 * 6, dtype=torch.float32).reshape(4, 6)
        self.seal_calls = 0

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def device(self) -> torch.device:
        return self._device

    def _preprocess_action(self, action):
        return action

    def _postprocess_action(self, action):
        return action

    def _step_action(self, action):
        return action

    def _advance_physics(self) -> None:
        pass

    def _update_sim_state(self, **kwargs) -> None:
        self._obs_state = self._obs_state + torch.rand(
            self._obs_state.shape, generator=self._rng
        )

    def _update_physical_objective(self) -> None:
        pass

    def _after_observation(self, observation_frame: ObservationFrame) -> None:
        pass

    def get_info(self, **kwargs) -> dict[str, Any]:
        return {"success": torch.tensor([False, True, False, True])}

    def _capture_observation(self, **kwargs) -> ObservationFrame:
        snap = self._obs_state.clone()
        return ObservationFrame(
            {"policy": snap}, {}, self.episode_context.episode_ids, -1
        )

    def compute_task_state(self, **kwargs) -> dict[str, Any]:
        return {"success": torch.tensor([False, True, False, True])}

    def get_reward(self, obs, action, info) -> torch.Tensor:
        return self._obs_state.sum(dim=-1)

    def _extend_reward(self, rewards, obs, action, info):
        return rewards

    def is_task_success(self, **kwargs) -> torch.Tensor:
        return torch.tensor([False, True, False, True])

    def _get_termination_flags(self, obs, info):
        # Row 0: terminated (fall), Row 1: truncated (timeout),
        # Row 2: both terminated & truncated, Row 3: ongoing.
        terminated = torch.tensor([True, False, True, False])
        truncated = torch.tensor([False, True, True, False])
        return terminated, truncated

    def _hook_after_sim_step(self, **kwargs) -> None:
        pass

    def _reset_physical_objective(self, env_ids: torch.Tensor) -> None:
        pass

    def _after_episode_reset(self, obs, env_ids: torch.Tensor) -> None:
        pass

    def _record_initial_observation(self, obs_frame, env_ids: torch.Tensor) -> None:
        pass

    def _initialize_episode(self, env_ids=None, **kwargs) -> None:
        super()._initialize_episode(env_ids, **kwargs)
        ids = self.episode_context._ids(env_ids)
        self._obs_state[ids] = torch.rand(
            (len(ids), self._obs_state.shape[1]), generator=self._rng
        )

    def _seal_episode_outcome(self, *args, **kwargs):
        self.seal_calls += 1
        return super()._seal_episode_outcome(*args, **kwargs)


@pytest.mark.parametrize("replace_ids", [False, True])
@pytest.mark.parametrize("inference", [False, True])
def test_reset_override_records_the_selected_row_order(replace_ids, inference):
    class ReorderedResetEnv(_HarnessEnv):
        def reset(self, seed=None, options=None):
            ids = options["reset_ids"]
            if replace_ids:
                options["reset_ids"] = ids.flip(0)
            else:
                ids.copy_(ids.flip(0))
            return super().reset(seed=seed, options=options)

        def _initialize_episode(self, env_ids=None, **kwargs):
            super()._initialize_episode(env_ids, **kwargs)
            with self.episode_context.check("reset/row", env_ids) as finish:
                finish(accepted=[False, True, True])

    env = ReorderedResetEnv(None)
    with torch.inference_mode(inference):
        env.step(torch.zeros(4, 2))
    # Rows [2, 1, 0] were reset. The first row in that order failed its check.
    assert env.episode_context.filter_recordable().tolist() == [0, 1, 3]


def test_disabled_outcomes_skips_step_and_reset_sealing_while_preserving_rl_tensors() -> (
    None
):
    default_env = _HarnessEnv(record_episode_outcomes=None)
    fast_env = _HarnessEnv(record_episode_outcomes=False)

    action = torch.zeros(4, 2)
    obs_d, rew_d, term_d, trunc_d, info_d = default_env.step(action)
    obs_f, rew_f, term_f, trunc_f, info_f = fast_env.step(action)

    # Default path emits structured reports for all 3 completed rows (0, 1, 2).
    assert default_env.seal_calls == 3
    assert set(info_d["terminal_outcomes"].keys()) == {0, 1, 2}

    # Disabled path performs zero outcome sealing across BOTH step and reset.
    assert fast_env.seal_calls == 0
    assert "terminal_outcomes" not in info_f
    assert "reset_episode_outcomes" not in info_f

    # RL tensor contracts and RNG progression match bit-for-bit.
    assert torch.equal(obs_f["policy"], obs_d["policy"])
    assert torch.equal(rew_f, rew_d)
    assert torch.equal(term_f, term_d)
    assert torch.equal(trunc_f, trunc_d)
    assert torch.equal(info_f["terminal_env_ids"], info_d["terminal_env_ids"])
    assert torch.equal(
        info_f["terminal_observation_mask"], info_d["terminal_observation_mask"]
    )
    assert torch.equal(
        info_f["terminal_observation"]["policy"],
        info_d["terminal_observation"]["policy"],
    )
    assert torch.equal(fast_env._rng.get_state(), default_env._rng.get_state())

    # Finished rows (0, 1, 2) had episode_success_status cleared; ongoing row 3 kept True.
    assert torch.equal(
        fast_env.episode_success_status, torch.tensor([False, False, False, True])
    )
    assert torch.equal(fast_env._demo_steps, torch.tensor([0, 0, 0, 5]))

    # Manual reset with _demo_steps > 0 on row 3 still skips sealing & omits reset_episode_outcomes.
    _, manual_info = fast_env.reset(options={"reset_ids": torch.tensor([3])})
    assert fast_env.seal_calls == 0
    assert "reset_episode_outcomes" not in manual_info
    assert torch.equal(
        fast_env.episode_success_status, torch.tensor([False, False, False, False])
    )
