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

"""Tests for segmented differentiable training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn
from gymnasium.spaces import Box

from embodichain.learning.rl import (
    DifferentiableRolloutSpec,
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
    stratified_rollout_value,
)
from embodichain.learning.rl.algo import (
    APG,
    APGActorCritic,
    APGActorCriticCfg,
    APGCfg,
)
from embodichain.learning.rl.policies import ActorCritic, ActorOnly
from embodichain.learning.rl.utils import LRSchedulerCfg, OptimizerCfg


class _QuadraticActionEnv:
    def __init__(self, num_envs: int = 2) -> None:
        self.num_envs = num_envs
        self.device = torch.device("cpu")
        self.single_observation_space = Box(-float("inf"), float("inf"), (1,))
        self.single_action_space = Box(-float("inf"), float("inf"), (1,))
        self._state = torch.ones((num_envs, 1))
        self.detach_calls = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del seed, options
        self._state = torch.ones((self.num_envs, 1))
        return self._state, {}

    def step(self, action: torch.Tensor) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, Any],
    ]:
        reward = -action.square().sum(dim=-1)
        done = torch.zeros(self.num_envs, dtype=torch.bool)
        return self._state, reward, done, done.clone(), {}

    def detach_state(self) -> torch.Tensor:
        self.detach_calls += 1
        self._state = self._state.detach()
        return self._state

    def close(self) -> None:
        return None


class _ScheduledCompleteRolloutEnv(_QuadraticActionEnv):
    def __init__(self, num_envs: int = 2) -> None:
        super().__init__(num_envs)
        self.prepared_indices: list[int] = []
        self.reset_calls = 0
        self.current_waypoint_count = 1

    def prepare_differentiable_rollout(
        self,
        rollout_index: int,
    ) -> DifferentiableRolloutSpec:
        self.prepared_indices.append(rollout_index)
        self.current_waypoint_count = stratified_rollout_value(rollout_index, 1, 3)
        return DifferentiableRolloutSpec(
            num_steps=2 * self.current_waypoint_count,
            objective_scale=1.0 / self.current_waypoint_count,
            metadata={"waypoint_count": float(self.current_waypoint_count)},
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        self.reset_calls += 1
        return super().reset(seed=seed, options=options)


class _EpisodeStatsEnv(_QuadraticActionEnv):
    def __init__(self, device: str = "cpu") -> None:
        super().__init__(num_envs=3)
        self.device = torch.device(device)
        self.horizons = torch.tensor([2, 3, 5], device=self.device)
        self.steps = 0
        self.fail_at = None

    def reset(self, *, seed=None, options=None):
        self.steps = 0
        super().reset(seed=seed, options=options)
        self._state = self._state.to(self.device)
        return self._state, {}

    def step(self, action):
        if self.steps + 1 == self.fail_at:
            raise RuntimeError("collection interrupted")
        self.steps += 1
        reward = (
            torch.tensor([1.0, 10.0, 100.0], device=self.device) + action.sum(-1) * 0.0
        )
        done = self.steps % self.horizons == 0
        return self._state, reward, done, torch.zeros_like(done), {}

    def capture_checkpoint_state(self):
        return (self._state,), {"steps": self.steps}

    def restore_checkpoint_state(self, state_tensors, metadata):
        (self._state,) = state_tensors
        self.steps = int(metadata["steps"])
        return self._state


def _make_components(
    ent_coef: float = 0.0,
) -> tuple[_QuadraticActionEnv, ActorOnly, APG]:
    env = _QuadraticActionEnv()
    actor = nn.Linear(1, 1, bias=False)
    nn.init.constant_(actor.weight, 0.5)
    policy = ActorOnly(1, 1, env.device, actor=actor)
    algorithm = APG(
        APGCfg(
            device="cpu",
            optimizer=OptimizerCfg(learning_rate=0.05),
            max_grad_norm=10.0,
            ent_coef=ent_coef,
        ),
        policy,
    )
    return env, policy, algorithm


class _ActorWithExtraState(nn.Linear):
    def __init__(self) -> None:
        super().__init__(1, 1, bias=False)
        self.calibration = "initial"

    def get_extra_state(self) -> dict[str, str]:
        return {"calibration": self.calibration}

    def set_extra_state(self, state: dict[str, str]) -> None:
        self.calibration = state["calibration"]


def test_resume_preserves_module_extra_state(tmp_path: Path) -> None:
    env = _QuadraticActionEnv()
    actor = _ActorWithExtraState()
    policy = ActorOnly(1, 1, env.device, actor=actor)
    algorithm = APG(APGCfg(device="cpu"), policy)
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(segment_length=2), env, policy, algorithm
    )
    trainer.train(total_updates=1)
    actor.calibration = "calibrated"
    path = trainer.save_checkpoint(tmp_path / "extra-state.pt")
    actor.calibration = "changed"
    trainer.load_checkpoint(path)
    assert actor.calibration == "calibrated"
    trainer.train(total_updates=2)
    assert trainer.num_updates == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"rollout_mode": "complete"},
        {"segment_length": 1},
        {"update_horizon": 4},
        {"deterministic_actions": True},
        {"clip_actions_to_space": True},
        {"action_adjoint_max_norm": 1.0},
    ],
)
def test_resume_rejects_changed_apg_semantics(tmp_path: Path, changes: dict) -> None:
    env, policy, algorithm = _make_components()
    original = DifferentiableTrainer(
        DifferentiableTrainerCfg(segment_length=2), env, policy, algorithm
    )
    original.train(total_updates=1)
    path = original.save_checkpoint(tmp_path / "original.pt")
    env, policy, algorithm = _make_components()
    cfg = {"segment_length": 2, **changes}
    restored = DifferentiableTrainer(
        DifferentiableTrainerCfg(**cfg), env, policy, algorithm
    )
    initial = policy.actor.weight.detach().clone()
    with pytest.raises(ValueError, match="trainer_config"):
        restored.load_checkpoint(path)
    torch.testing.assert_close(policy.actor.weight, initial)
    assert restored.num_updates == 0


@pytest.mark.parametrize("update_horizon", [1, 8])
def test_scheduled_resume_checks_actual_updates(
    tmp_path: Path, update_horizon: int
) -> None:
    def make() -> DifferentiableTrainer:
        env = _ScheduledCompleteRolloutEnv()
        policy = ActorOnly(1, 1, env.device, actor=nn.Linear(1, 1, bias=False))
        algorithm = APG(
            APGCfg(
                device="cpu",
                lr_scheduler=LRSchedulerCfg(name="linear", kwargs={"total_iters": 2}),
            ),
            policy,
        )
        return DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="complete",
                update_horizon=update_horizon,
                deterministic_actions=True,
            ),
            env,
            policy,
            algorithm,
        )

    original = make()
    original.train(total_updates=1)
    path = original.save_checkpoint(tmp_path / "scheduled.pt")
    original.train(total_timesteps=12)
    restored = make()
    restored.load_checkpoint(path)
    restored.train(total_timesteps=12)
    assert restored.num_updates == original.num_updates == 2
    assert restored.global_step == original.global_step == 12
    for key, value in original.policy.state_dict().items():
        torch.testing.assert_close(
            restored.policy.state_dict()[key], value, rtol=0, atol=0
        )
    with pytest.raises(ValueError, match="resume-scheduler restart"):
        restored.train(total_timesteps=20)
    assert restored.num_updates == 2


def test_complete_resume_rejects_changed_gradient_accumulation(tmp_path: Path) -> None:
    env, policy, algorithm = _make_components()
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="complete", update_horizon=2, gradient_accumulation_steps=2
        ),
        env,
        policy,
        algorithm,
    )
    trainer.train(total_updates=1)
    path = trainer.save_checkpoint(tmp_path / "complete.pt")
    env, policy, algorithm = _make_components()
    restored = DifferentiableTrainer(
        DifferentiableTrainerCfg(rollout_mode="complete", update_horizon=2),
        env,
        policy,
        algorithm,
    )
    with pytest.raises(ValueError, match="trainer_config.gradient_accumulation_steps"):
        restored.load_checkpoint(path)


def test_resume_rejects_missing_apg_configuration(tmp_path: Path) -> None:
    env, policy, algorithm = _make_components()
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(segment_length=2), env, policy, algorithm
    )
    trainer.train(total_updates=1)
    path = trainer.save_checkpoint(tmp_path / "older-v2.pt")
    payload = torch.load(path, weights_only=True)
    payload["metadata"].pop("trainer_config")
    torch.save(payload, path)
    with pytest.raises(ValueError, match="trainer_config"):
        trainer.load_checkpoint(path)
    trainer.train(total_updates=2)
    assert trainer.num_updates == 2


def test_trainer_updates_policy_and_detaches_each_segment(monkeypatch) -> None:
    env, policy, algorithm = _make_components()
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            segment_length=2,
            deterministic_actions=True,
        ),
        env,
        policy,
        algorithm,
        writer=MagicMock(),
    )
    # History and output sinks must use one throughput snapshot per update.
    ticks = iter(range(100, 200))
    monkeypatch.setattr(
        "embodichain.learning.rl.differentiable_trainer.time.time", lambda: next(ticks)
    )
    initial_weight = policy.actor.weight.detach().abs().item()
    policy.eval()

    summary = trainer.train(total_timesteps=8)

    assert policy.training
    assert policy.actor.weight.detach().abs().item() < initial_weight
    assert summary["global_step"] == 8
    assert summary["num_updates"] == 2
    assert env.detach_calls == 2
    logged_sps = [
        call.args[1]
        for call in trainer.writer.add_scalar.call_args_list
        if call.args[0] == "charts/SPS"
    ]
    assert logged_sps == [entry["charts/SPS"] for entry in summary["train_history"]]
    assert [
        call.args[1]
        for call in trainer.writer.add_scalar.call_args_list
        if call.args[0] == "train/num_successful_updates"
    ] == [1, 2]


@pytest.mark.parametrize(
    "rollout_mode", ["segmented", "complete", "checkpointed_bptt", "ahac"]
)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_episode_statistics_preserve_completion_order_and_bounded_history(
    rollout_mode: str,
    device: str,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    env = _EpisodeStatsEnv(device)
    policy = ActorOnly(1, 1, env.device, actor=nn.Linear(1, 1))
    is_complete_like = rollout_mode in {"complete", "checkpointed_bptt"}
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode=rollout_mode,
            segment_length=56 if rollout_mode == "checkpointed_bptt" else 112,
            update_horizon=112 if is_complete_like else 224,
            gradient_accumulation_steps=2,
            deterministic_actions=True,
        ),
        env,
        policy,
        APG(APGCfg(device=device), policy),
    )
    trainer.update_once()

    # Complete-mode microbatches reset the environment at control 112. Statistics
    # retain their existing unfinished totals across that explicit reset.
    expected = []
    returns, lengths = [0.0] * 3, [0] * 3
    for control in range(1, 225):
        env_step = (control - 1) % 112 + 1 if is_complete_like else control
        for row, (reward, horizon) in enumerate(((1.0, 2), (10.0, 3), (100.0, 5))):
            returns[row] += reward
            lengths[row] += 1
            if env_step % horizon == 0:
                expected.append((returns[row], float(lengths[row])))
                returns[row], lengths[row] = 0.0, 0
    assert len(expected) > 100
    assert list(zip(trainer.ret_window, trainer.len_window)) == expected[-100:]
    torch.testing.assert_close(
        trainer._episode_return, torch.tensor(returns, device=device)
    )
    torch.testing.assert_close(
        trainer._episode_length, torch.tensor(lengths, device=device)
    )
    assert not trainer._episode_return.requires_grad


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_episode_statistics_survive_collection_failure_without_replaying_records(
    device,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    env = _EpisodeStatsEnv(device)
    policy = ActorOnly(1, 1, env.device, actor=nn.Linear(1, 1))
    algorithm = APG(APGCfg(device=device), policy)
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(segment_length=8, deterministic_actions=True),
        env,
        policy,
        algorithm,
    )
    trainer.collector.reset()
    # Packing int64 lengths with FP32 returns must not round through FP32.
    initial_length = 2**24 + 3
    trainer._episode_length.fill_(initial_length)
    env.fail_at = 4
    with pytest.raises(RuntimeError, match="collection interrupted"):
        trainer.update_once()
    assert list(trainer.ret_window) == [2.0, 30.0]
    assert list(trainer.len_window) == [
        float(initial_length + 2),
        float(initial_length + 3),
    ]
    assert all(parameter.grad is None for parameter in policy.parameters())

    env.fail_at = None
    trainer.update_once(num_steps=2)
    assert list(trainer.ret_window) == [2.0, 30.0, 2.0, 500.0]
    assert list(trainer.len_window) == [
        float(initial_length + 2),
        float(initial_length + 3),
        2.0,
        float(initial_length + 5),
    ]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_episode_statistics_keep_custom_step_callback_observable(
    monkeypatch, device: str
) -> None:
    env = _EpisodeStatsEnv(device)
    policy = ActorOnly(1, 1, env.device, actor=nn.Linear(1, 1))
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(segment_length=3, deterministic_actions=True),
        env,
        policy,
        APG(APGCfg(device=device), policy),
    )
    callback = trainer._on_step
    observed = []

    def on_step(transition):
        callback(transition)
        observed.append(list(trainer.ret_window))

    monkeypatch.setattr(trainer, "_on_step", on_step)
    trainer.update_once()
    assert observed == [[], [2.0], [2.0, 30.0]]


def test_complete_rollout_mode_resets_each_scheduled_microbatch() -> None:
    env = _ScheduledCompleteRolloutEnv()
    actor = nn.Linear(1, 1, bias=False)
    nn.init.constant_(actor.weight, 0.5)
    policy = ActorOnly(1, 1, env.device, actor=actor)
    algorithm = APG(
        APGCfg(
            device="cpu",
            optimizer=OptimizerCfg(learning_rate=0.05),
            max_grad_norm=10.0,
        ),
        policy,
    )
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="complete",
            update_horizon=6,
            gradient_accumulation_steps=3,
            deterministic_actions=True,
            clip_actions_to_space=True,
            rollout_seed=17,
        ),
        env,
        policy,
        algorithm,
    )

    summary = trainer.train(total_timesteps=24)

    assert summary["num_updates"] == 1
    assert summary["global_step"] == 24
    assert env.prepared_indices == [0, 1, 2]
    assert env.reset_calls == 3
    assert env.detach_calls == 3
    assert summary["last_train_metrics"][
        "train/rollout_waypoint_count_mean"
    ] == pytest.approx(2.0)


def test_complete_rollout_mode_honors_exact_optimizer_update_budget() -> None:
    env = _ScheduledCompleteRolloutEnv()
    actor = nn.Linear(1, 1, bias=False)
    policy = ActorOnly(1, 1, env.device, actor=actor)
    algorithm = APG(APGCfg(device="cpu", max_grad_norm=10.0), policy)
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="complete",
            update_horizon=6,
            deterministic_actions=True,
        ),
        env,
        policy,
        algorithm,
    )

    summary = trainer.train(total_updates=2)

    assert summary["num_updates"] == 2
    assert env.prepared_indices == [0, 1]
    assert summary["global_step"] == 12


def test_stratified_rollout_value_balances_and_rotates_cycles() -> None:
    first = [stratified_rollout_value(index, 1, 3) for index in range(3)]
    second = [stratified_rollout_value(index, 1, 3) for index in range(3, 6)]

    assert first == [1, 2, 3]
    assert second == [2, 3, 1]


def test_update_horizon_keeps_optimizer_budget_fixed_across_segment_lengths() -> None:
    short_env, short_policy, short_algorithm = _make_components(ent_coef=0.2)
    short_trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            segment_length=2,
            update_horizon=4,
            deterministic_actions=True,
        ),
        short_env,
        short_policy,
        short_algorithm,
    )
    long_env, long_policy, long_algorithm = _make_components(ent_coef=0.2)
    long_trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            segment_length=4,
            update_horizon=4,
            deterministic_actions=True,
        ),
        long_env,
        long_policy,
        long_algorithm,
    )

    short_summary = short_trainer.train(total_timesteps=8)
    long_summary = long_trainer.train(total_timesteps=8)

    assert short_summary["num_updates"] == long_summary["num_updates"] == 1
    assert short_env.detach_calls == 2
    assert long_env.detach_calls == 1
    assert short_summary["last_train_metrics"]["train/objective"] == pytest.approx(
        long_summary["last_train_metrics"]["train/objective"],
        rel=1e-6,
    )
    assert short_summary["last_train_metrics"]["train/entropy"] == pytest.approx(
        long_summary["last_train_metrics"]["train/entropy"],
        rel=1e-6,
    )
    assert torch.allclose(short_policy.actor.weight, long_policy.actor.weight)
    assert torch.allclose(short_policy.log_std, long_policy.log_std)


def test_update_horizon_must_be_divisible_by_segment_length() -> None:
    env, policy, algorithm = _make_components()

    with pytest.raises(ValueError, match="must be divisible"):
        DifferentiableTrainer(
            DifferentiableTrainerCfg(
                segment_length=3,
                update_horizon=4,
            ),
            env,
            policy,
            algorithm,
        )


def test_apg_training_converges_on_quadratic_action_objective() -> None:
    env, policy, algorithm = _make_components()
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            segment_length=2,
            deterministic_actions=True,
        ),
        env,
        policy,
        algorithm,
    )
    observation = torch.ones((env.num_envs, 1))
    initial_action = policy.actor(observation).detach()
    initial_objective = -initial_action.square().sum(dim=-1).mean().item()

    summary = trainer.train(total_timesteps=40)

    final_action = policy.actor(observation).detach()
    final_objective = -final_action.square().sum(dim=-1).mean().item()
    assert final_objective > initial_objective
    assert final_action.abs().max().item() < 0.1
    assert summary["num_updates"] == 10
    assert all(
        entry["train/skipped_update"] == 0.0 for entry in summary["train_history"]
    )


def test_seeded_evaluation_does_not_rewind_training_rng(tmp_path: Path) -> None:
    import random
    import numpy as np

    class EvalEnv(_EpisodeStatsEnv):
        def reset(self, *, seed=None, options=None):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            return super().reset(seed=seed, options=options)

    def train(evaluate):
        random.seed(316)
        np.random.seed(316)
        torch.manual_seed(316)
        env, policy, algorithm = _make_components()
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                segment_length=2,
                eval_frequency_steps=4,
                eval_seed=11,
                num_eval_episodes=1,
                checkpoint_dir=str(tmp_path),
            ),
            env,
            policy,
            algorithm,
            eval_env=EvalEnv() if evaluate else None,
        )
        result = trainer.train(total_updates=3)
        assert bool(result["eval_history"]) == evaluate
        return policy.state_dict(), random.random(), np.random.rand(), torch.rand(4)

    torch.testing.assert_close(train(True), train(False), rtol=0, atol=0)


def test_checkpoint_restores_policy_optimizer_and_counters(tmp_path: Path) -> None:
    from copy import deepcopy

    env, policy, algorithm = _make_components()
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            segment_length=2,
            deterministic_actions=True,
        ),
        env,
        policy,
        algorithm,
    )
    trainer.train(total_timesteps=4)
    checkpoint_path = trainer.save_checkpoint(tmp_path / "apg.pt")

    restored_env, restored_policy, restored_algorithm = _make_components()
    restored = DifferentiableTrainer(
        trainer.cfg,
        restored_env,
        restored_policy,
        restored_algorithm,
    )
    # In-memory orchestration can carry episode statistics across update boundaries.
    state = trainer.state_dict()
    before = deepcopy(restored_policy.state_dict())
    restored.validate_state_dict(state)
    with pytest.raises(ValueError, match="episode_length"):
        restored.load_state_dict(dict(state, episode_length=torch.zeros(1)))
    torch.testing.assert_close(restored_policy.state_dict(), before)
    assert restored.num_updates == 0 and not restored_algorithm.optimizer.state
    restored.load_state_dict(state)
    for name in ("episode_return", "episode_length", "policy"):
        torch.testing.assert_close(restored.state_dict()[name], state[name])
    assert torch.all(state["episode_length"] > 0)
    # A file resume starts fresh episodes even on a trainer with live statistics.
    restored.load_checkpoint(checkpoint_path)

    assert not restored.state_dict()["episode_length"].any()
    assert torch.equal(restored_policy.actor.weight, policy.actor.weight)
    assert restored.global_step == trainer.global_step
    assert restored.num_updates == trainer.num_updates
    assert restored_algorithm.optimizer.state_dict()["state"]


def test_checkpoint_restores_lr_scheduler_state(tmp_path: Path) -> None:
    env = _QuadraticActionEnv()
    actor = nn.Linear(1, 1, bias=False)
    nn.init.constant_(actor.weight, 0.5)
    policy = ActorOnly(1, 1, env.device, actor=actor)
    algorithm = APG(
        APGCfg(
            device="cpu",
            optimizer=OptimizerCfg(learning_rate=0.1),
            lr_scheduler=LRSchedulerCfg(name="linear"),
            max_grad_norm=10.0,
        ),
        policy,
    )
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            segment_length=2,
            update_horizon=2,
            deterministic_actions=True,
        ),
        env,
        policy,
        algorithm,
    )
    trainer.train(total_timesteps=8)
    lr_before = algorithm.current_learning_rate()
    assert algorithm.lr_scheduler is not None
    scheduler_state = algorithm.lr_scheduler.state_dict()
    checkpoint_path = trainer.save_checkpoint(tmp_path / "apg_sched.pt")

    restored_env = _QuadraticActionEnv()
    restored_actor = nn.Linear(1, 1, bias=False)
    restored_policy = ActorOnly(1, 1, restored_env.device, actor=restored_actor)
    restored_algorithm = APG(
        APGCfg(
            device="cpu",
            optimizer=OptimizerCfg(learning_rate=0.1),
            lr_scheduler=LRSchedulerCfg(name="linear"),
            max_grad_norm=10.0,
        ),
        restored_policy,
    )
    restored = DifferentiableTrainer(
        trainer.cfg,
        restored_env,
        restored_policy,
        restored_algorithm,
    )
    restored.load_checkpoint(checkpoint_path)

    assert restored_algorithm.lr_scheduler is not None
    assert restored_algorithm.current_learning_rate() == pytest.approx(lr_before)
    assert (
        restored_algorithm.lr_scheduler.state_dict()["last_epoch"]
        == scheduler_state["last_epoch"]
    )


def test_checkpoint_load_requires_weights_only_support(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env, policy, algorithm = _make_components()
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(),
        env,
        policy,
        algorithm,
    )
    checkpoint_path = trainer.save_checkpoint(tmp_path / "apg.pt")
    torch_load = torch.load
    calls: list[bool] = []

    def compatible_load(*args: Any, **kwargs: Any) -> Any:
        if "weights_only" in kwargs:
            calls.append(True)
            raise TypeError("weights_only is unsupported")
        calls.append(False)
        return torch_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", compatible_load)

    with pytest.raises(TypeError, match="weights_only"):
        trainer.load_checkpoint(checkpoint_path)

    assert calls == [True]


@pytest.mark.parametrize("rollout_mode", ["segmented", "complete"])
@pytest.mark.parametrize("normalize", [False, True])
def test_checkpoint_continues_apg_updates_and_rollout_schedule(
    tmp_path: Path,
    rollout_mode: str,
    normalize: bool,
) -> None:
    from copy import deepcopy

    def components(directory: Path) -> DifferentiableTrainer:
        env = (
            _ScheduledCompleteRolloutEnv()
            if rollout_mode == "complete"
            else _QuadraticActionEnv()
        )
        policy = ActorOnly(1, 1, env.device, actor=nn.Linear(1, 1, bias=False))
        algorithm = APG(
            APGCfg(
                device="cpu",
                optimizer=OptimizerCfg(learning_rate=0.05),
                lr_scheduler=LRSchedulerCfg(name="linear", kwargs={"total_iters": 4}),
                max_grad_norm=10.0,
            ),
            policy,
        )
        return DifferentiableTrainer(
            DifferentiableTrainerCfg(
                segment_length=2,
                update_horizon=4,
                rollout_mode=rollout_mode,
                deterministic_actions=True,
                gradient_accumulation_steps=2,
                normalize_observations=normalize,
                checkpoint_dir=str(directory),
            ),
            env,
            policy,
            algorithm,
        )

    torch.manual_seed(17)
    original = components(tmp_path / "original")
    original.train(total_updates=2)
    path = original.save_checkpoint()
    saved_index = original._rollout_index
    original.train(total_updates=4)
    expected_policy = deepcopy(original.policy.state_dict())
    expected_optimizer = deepcopy(original.algorithm.optimizer.state_dict())

    restored = components(tmp_path / "restored")
    restored.load_checkpoint(path)
    assert restored._rollout_index == saved_index
    restored.train(total_updates=4)
    assert restored.num_updates == 4
    assert restored.global_step == original.global_step
    assert restored._rollout_index == original._rollout_index
    for key, value in expected_policy.items():
        torch.testing.assert_close(
            restored.policy.state_dict()[key], value, rtol=0, atol=0
        )
    for key, state in expected_optimizer["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(
                restored.algorithm.optimizer.state_dict()["state"][key][name],
                value,
                rtol=0,
                atol=0,
            )
    assert (
        restored.algorithm.lr_scheduler.state_dict()
        == original.algorithm.lr_scheduler.state_dict()
    )
    if normalize:
        torch.testing.assert_close(
            restored.observation_normalizer.mean, original.observation_normalizer.mean
        )
        assert (
            restored.observation_normalizer.count
            == original.observation_normalizer.count
        )
    if rollout_mode == "complete":
        assert restored.env.prepared_indices[0] == saved_index


def test_old_apg_checkpoint_schema_is_rejected(tmp_path: Path) -> None:
    env, policy, algorithm = _make_components()
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(segment_length=2), env, policy, algorithm
    )
    path = trainer.save_checkpoint(tmp_path / "unsupported.pt")
    payload = torch.load(path, weights_only=True)
    payload["schema_version"] = 1
    torch.save(payload, path)
    with pytest.raises(ValueError, match="Unsupported checkpoint schema"):
        trainer.load_checkpoint(path)
    assert trainer.num_updates == 0


def test_variable_horizon_requires_update_budget_for_implicit_lr_curve() -> None:
    env = _ScheduledCompleteRolloutEnv()
    policy = ActorOnly(1, 1, env.device, actor=nn.Linear(1, 1, bias=False))
    algorithm = APG(
        APGCfg(device="cpu", lr_scheduler=LRSchedulerCfg(name="linear")),
        policy,
    )
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(rollout_mode="complete", update_horizon=4),
        env,
        policy,
        algorithm,
    )
    trainer.train(total_timesteps=0)
    assert trainer.num_updates == 0
    with pytest.raises(
        ValueError, match="total_updates or an explicit scheduler horizon"
    ):
        trainer.train(total_timesteps=8)
    assert trainer.num_updates == 0


@pytest.mark.parametrize("rollout_mode", ["segmented", "complete"])
@pytest.mark.parametrize("algo_name", ["apg", "apg_actor_critic"])
def test_consumed_rollouts_are_released_before_further_collection_or_fitting(
    monkeypatch, rollout_mode, algo_name
):
    import weakref

    env = _QuadraticActionEnv()
    if algo_name == "apg":
        policy = ActorOnly(1, 1, env.device, actor=nn.Linear(1, 1))
        algorithm = APG(APGCfg(device="cpu"), policy)
    else:
        policy = ActorCritic(
            1, 1, env.device, actor=nn.Linear(1, 1), critic=nn.Linear(1, 1)
        )
        algorithm = APGActorCritic(
            APGActorCriticCfg(device="cpu", critic_epochs=1, critic_minibatches=1),
            policy,
        )
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode=rollout_mode,
            segment_length=2,
            update_horizon=4,
            gradient_accumulation_steps=2,
            deterministic_actions=True,
        ),
        env,
        policy,
        algorithm,
    )
    completed = []
    collect = trainer.collector.collect
    finish = algorithm.finish_update

    def collect_after_release(*args, **kwargs):
        assert all(reference() is None for reference in completed)
        rollout = collect(*args, **kwargs)
        completed.append(weakref.ref(rollout))
        return rollout

    def finish_after_release():
        assert all(reference() is None for reference in completed)
        return finish()

    monkeypatch.setattr(trainer.collector, "collect", collect_after_release)
    monkeypatch.setattr(algorithm, "finish_update", finish_after_release)
    trainer.update_once()
    assert len(completed) == 2


def test_differentiable_trainer_cfg_roundtrip_and_yaml_null_handling(
    tmp_path: Path,
) -> None:
    from embodichain.learning.rl.adversarial_dr import AdversarialDRCfg
    from embodichain.learning.rl.train import (
        _differentiable_config,
        _train_differentiable,
    )

    cfg = DifferentiableTrainerCfg(
        rollout_mode="ahac",
        adversarial_dr=AdversarialDRCfg(seed=7, adv_warmup_updates=2),
        bptt_options={"min_segment_length": 2},
    )
    restored = DifferentiableTrainerCfg(**cfg.to_dict())
    assert isinstance(restored.adversarial_dr, AdversarialDRCfg)
    assert restored.adversarial_dr.seed == 7
    assert restored.bptt_options == {"min_segment_length": 2}

    with pytest.raises(TypeError, match="adversarial_dr"):
        DifferentiableTrainerCfg(adversarial_dr=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bptt_options"):
        DifferentiableTrainerCfg(bptt_options=[1, 2])  # type: ignore[arg-type]

    decoded = _differentiable_config(
        {"segment_length": 4, "update_horizon": None, "adversarial_dr": None},
        seed=0,
        checkpoint_dir=tmp_path,
        exp_name="exp",
        eval_freq=0,
        eval_seed=1,
        use_wandb=False,
    )
    assert decoded.update_horizon == 4
    with pytest.raises(TypeError, match="adversarial_dr"):
        _differentiable_config(
            {"adversarial_dr": True}, 0, tmp_path, "exp", 0, 1, False
        )
    with pytest.raises(TypeError, match="bptt_options"):
        _differentiable_config(
            {"bptt_options": [1, 2]}, 0, tmp_path, "exp", 0, 1, False
        )

    calls: list[dict[str, int]] = []

    class _StubTrainer:
        def train(self, **kwargs):
            calls.append(kwargs)

    _train_differentiable(_StubTrainer(), {"total_timesteps": None}, 5)  # type: ignore[arg-type]
    assert calls == [{"total_updates": 5}]


def test_differentiable_trainer_random_initial_episode_progress() -> None:
    """Segmented training can stagger elapsed_steps once on reset and rejects full rollouts."""
    import gymnasium as gym
    import numpy as np

    from embodichain.learning.rl.train import _differentiable_config

    class _StaggeredEnv:
        num_envs = 16
        device = torch.device("cpu")
        max_episode_steps = 100
        single_observation_space = gym.spaces.Box(-10.0, 10.0, (1,), dtype=np.float32)
        single_action_space = gym.spaces.Box(-2.0, 2.0, (1,), dtype=np.float32)

        def __init__(self) -> None:
            self.elapsed_steps = torch.zeros(self.num_envs, dtype=torch.long)
            self._state = torch.zeros((self.num_envs, 1), dtype=torch.float32)

        def reset(self, *, seed: int | None = None):
            del seed
            self.elapsed_steps.zero_()
            self._state = torch.ones((self.num_envs, 1), dtype=torch.float32)
            return self._state, {}

        def detach_state(self) -> torch.Tensor:
            self._state = self._state.detach()
            return self._state

        def step(self, action: torch.Tensor):
            self._state = self._state + 0.1 * action
            self.elapsed_steps += 1
            truncated = self.elapsed_steps >= self.max_episode_steps
            terminated = torch.zeros_like(truncated)
            reward = -self._state.square().squeeze(-1)
            info: dict[str, Any] = {}
            if bool(truncated.any()):
                info["terminal_observation"] = self._state.clone()
                self._state = torch.where(
                    truncated.unsqueeze(-1), torch.ones_like(self._state), self._state
                )
                self.elapsed_steps = torch.where(
                    truncated, torch.zeros_like(self.elapsed_steps), self.elapsed_steps
                )
            return self._state, reward, terminated, truncated, info

    env = _StaggeredEnv()
    policy = ActorCritic(
        1, 1, env.device, actor=nn.Linear(1, 1), critic=nn.Linear(1, 1)
    )
    algo = APGActorCritic(
        APGActorCriticCfg(device="cpu", critic_epochs=1, critic_minibatches=1),
        policy,
    )
    with pytest.raises(ValueError, match="random_initial_episode_progress"):
        DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="complete",
                update_horizon=4,
                random_initial_episode_progress=True,
            ),
            env,
            policy,
            algo,
        )

    torch.manual_seed(0)
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="segmented",
            segment_length=2,
            update_horizon=2,
            deterministic_actions=True,
            random_initial_episode_progress=True,
        ),
        env,
        policy,
        algo,
    )
    trainer.update_once()
    assert int(env.elapsed_steps.unique().numel()) > 1

    decoded = _differentiable_config(
        {"segment_length": 4, "random_initial_episode_progress": True},
        seed=0,
        checkpoint_dir="",
        exp_name="exp",
        eval_freq=0,
        eval_seed=1,
        use_wandb=False,
    )
    assert decoded.random_initial_episode_progress is True
