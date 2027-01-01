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

"""Pathwise derivatives, bootstrap boundaries and actor/critic isolation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch import nn
from tensordict import TensorDict
from gymnasium.spaces import Box

from embodichain.learning.rl.algo import (
    APGActorCritic,
    APGActorCriticCfg,
    HybridAPGActorCritic,
    HybridAPGActorCriticCfg,
    build_algo,
    differentiable_lambda_returns,
    get_registered_algo_names,
)
from embodichain.learning.rl.collector import DifferentiableCollector
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.rl.policies import ActorCritic
from embodichain.learning.rl.utils import OptimizerCfg


class LinearEnv:
    num_envs = 1
    device = torch.device("cpu")
    single_observation_space = Box(-1000, 1000, (1,))
    single_action_space = Box(-1000, 1000, (1,))

    def __init__(
        self,
        boundary: str = "none",
        grouped: bool = False,
        soft: bool = True,
        terminal_snapshot: bool = True,
    ):
        self.boundary, self.grouped, self.soft = boundary, grouped, soft
        self.terminal_snapshot = terminal_snapshot
        self.reset()

    def obs(self):
        return (
            TensorDict({"actor": self.state, "critic": self.state * 2}, [1])
            if self.grouped
            else self.state
        )

    def reset(self, *, seed=None):
        self.state = torch.ones(1, 1, dtype=torch.float64)
        self.steps = 0
        return self.obs(), {}

    def step(self, action):
        self.state = self.state + action
        self.steps += 1
        reward = -self.state[:, 0].square()
        terminated = torch.tensor([self.boundary == "terminated" and self.steps == 1])
        truncated = torch.tensor([self.boundary == "truncated" and self.steps == 1])
        info = {
            "terminal_observation": self.obs(),
            "continuation": (
                self.state[:, 0].sigmoid()
                if self.soft
                else torch.ones(1, dtype=torch.float64)
            ),
        }
        if not self.terminal_snapshot:
            info.pop("terminal_observation")
        if bool((terminated | truncated).any()):
            self.state = torch.full_like(self.state, 100)
        return self.obs(), reward, terminated, truncated, info

    def detach_state(self):
        self.state = self.state.detach()
        return self.obs()


def policy(grouped=False):
    actor, critic = nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False)
    nn.init.constant_(actor.weight, 0.2)
    nn.init.constant_(critic.weight, 2)
    return ActorCritic(
        1,
        1,
        torch.device("cpu"),
        actor,
        critic,
        critic_obs_dim=1 if grouped else None,
        actor_obs_groups=("actor",) if grouped else None,
        critic_obs_groups=("critic",) if grouped else None,
    ).double()


def algorithm(p):
    return APGActorCritic(
        APGActorCriticCfg(
            gamma=0.9,
            gae_lambda=0.7,
            normalize_return=False,
            optimizer=OptimizerCfg(name="sgd", learning_rate=0.001),
            critic_optimizer=OptimizerCfg(name="adam", learning_rate=0.001),
            critic_epochs=1,
            critic_minibatches=1,
            max_grad_norm=1e6,
            critic_max_grad_norm=1e6,
        ),
        p,
    )


def objective(weight):
    # Independent three-step scalar dynamics, reward and terminal-value formula.
    s1, s2, s3 = (1 + weight), (1 + weight) ** 2, (1 + weight) ** 3
    c1, c2, c3 = (
        torch.tensor(s, dtype=torch.float64).sigmoid().item() for s in (s1, s2, s3)
    )
    return (
        -(s1**2)
        - 0.9 * c1 * s2**2
        - 0.9**2 * c1 * c2 * s3**2
        + 0.9**3 * c1 * c2 * c3 * 2 * s3
    )


@pytest.mark.parametrize("terminal_snapshot", [False, True])
def test_pathwise_gradient_includes_soft_continuation_and_terminal_value(
    terminal_snapshot,
):
    p = policy()
    algo = algorithm(p)
    rollout = DifferentiableCollector(
        LinearEnv(terminal_snapshot=terminal_snapshot), p, torch.device("cpu")
    ).collect(3, deterministic=True)
    algo.begin_update()
    algo.accumulate_complete_rollout(rollout)
    eps = 1e-5
    expected = -(objective(0.2 + eps) - objective(0.2 - eps)) / (2 * eps)
    assert p.actor.weight.grad.item() == pytest.approx(expected, rel=1e-7)
    assert p.critic.weight.grad is None
    before = p.actor.weight.detach().clone()
    critic_before = p.critic.weight.detach().clone()
    metrics = algo.finish_update()
    assert metrics["objective"] == pytest.approx(objective(0.2), rel=1e-7)
    torch.testing.assert_close(p.actor.weight, before - 0.001 * expected)
    assert not torch.equal(p.critic.weight, critic_before)
    assert p.actor.weight.grad.item() == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize(
    "boundary,expected", [("terminated", -1.44), ("truncated", 0.72)]
)
def test_complete_rollout_stops_at_done_and_truncation_uses_pre_reset_value(
    boundary, expected
):
    p = policy()
    algo = algorithm(p)
    env = LinearEnv(boundary=boundary, soft=False)
    rollout = DifferentiableCollector(env, p, env.device).collect(3, deterministic=True)
    assert rollout.transitions[0].terminal_critic_observation.item() == pytest.approx(
        1.2
    )
    assert rollout.transitions[0].next_observation.item() == 100
    algo.begin_update()
    algo.accumulate_complete_rollout(rollout)
    metrics = algo.finish_update()
    assert metrics["objective"] == pytest.approx(expected, abs=1e-7)
    assert metrics["critic_weight_mean"] == pytest.approx(1 / 3)


def test_lambda_targets_distinguish_termination_truncation_and_rollout_end():
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    values = torch.tensor([[10.0], [20.0], [30.0]])
    done = torch.tensor([[False], [True], [False]])
    continuation = torch.ones_like(values)
    result = differentiable_lambda_returns(
        rewards, values, continuation, done, gamma=0.5, gae_lambda=0.5
    )
    torch.testing.assert_close(result, torch.tensor([[6.5], [12.0], [18.0]]))
    continuation[1] = 0
    result = differentiable_lambda_returns(
        rewards, values, continuation, done, gamma=0.5, gae_lambda=0.5
    )
    torch.testing.assert_close(result, torch.tensor([[4.0], [2.0], [18.0]]))


def test_grouped_observations_and_detach_preserve_state_values():
    env, p = LinearEnv(grouped=True), policy(grouped=True)
    collector = DifferentiableCollector(env, p, env.device)
    rollout = collector.collect(2, deterministic=True)
    assert rollout.transitions[0].observation.item() == 1
    assert rollout.transitions[0].critic_observation.item() == 2
    assert rollout.transitions[-1].next_critic_observation.item() == pytest.approx(2.88)
    before = env.state.clone()
    collector.detach_state()
    torch.testing.assert_close(env.state, before)
    assert env.state.grad_fn is None
    assert env.steps == 2
    algorithm(p).update(rollout)


def test_validity_masks_stop_reward_bootstrap_and_critic_weights():
    p = policy()
    algo = algorithm(p)
    rollout = DifferentiableCollector(
        LinearEnv(soft=False), p, torch.device("cpu")
    ).collect(3, deterministic=True)
    steps = list(rollout.transitions)
    steps[0] = replace(steps[0], next_valid=torch.zeros(1))
    steps[1] = replace(steps[1], valid=torch.zeros(1), next_valid=torch.zeros(1))
    steps[2] = replace(steps[2], valid=torch.zeros(1), next_valid=torch.zeros(1))
    algo.begin_update()
    algo.accumulate_complete_rollout(replace(rollout, transitions=tuple(steps)))
    metrics = algo.finish_update()
    assert metrics["objective"] == 0
    assert metrics["critic_target_mean"] == 0
    assert metrics["critic_weight_mean"] == pytest.approx(1 / 3)
    assert p.actor.weight.grad.item() == 0


def test_truncation_without_terminal_observation_is_rejected():
    p = policy()
    algo = algorithm(p)
    rollout = DifferentiableCollector(
        LinearEnv(boundary="truncated"), p, torch.device("cpu")
    ).collect(1, deterministic=True)
    rollout = replace(
        rollout,
        transitions=(
            replace(rollout.transitions[0], terminal_critic_observation=None),
        ),
    )
    with pytest.raises(ValueError, match="pre-reset"):
        algo.update(rollout)


def test_registered_trainer_checkpoint_restores_both_adam_updates(tmp_path):
    def build():
        p = policy()
        algo = build_algo(
            "apg_actor_critic",
            {
                "optimizer": {"name": "adam", "learning_rate": 0.001},
                "critic_optimizer": {"name": "adam", "learning_rate": 0.001},
                "critic_epochs": 1,
                "critic_minibatches": 1,
            },
            p,
            torch.device("cpu"),
        )
        return DifferentiableTrainer(
            DifferentiableTrainerCfg(segment_length=3, deterministic_actions=True),
            LinearEnv(),
            p,
            algo,
        )

    trainer = build()
    assert trainer.update_once()["critic_updates"] == 1
    assert trainer.num_updates == len(trainer.train_history) == 1
    assert trainer.global_step == 3
    checkpoint = trainer.save_checkpoint(tmp_path / "actor_critic.pt")
    restored = build()
    before = deepcopy(restored.policy.state_dict())
    for name in ("optimizer", "critic_optimizer"):
        bad = deepcopy(trainer.state_dict())
        next(iter(bad["algorithm"][name]["state"].values()))["step"] = None
        with pytest.raises(ValueError, match="step"):
            restored.load_state_dict(bad)
        torch.testing.assert_close(restored.policy.state_dict(), before)
        assert not restored.algorithm.optimizer.state
        assert not restored.algorithm.critic_optimizer.state
    restored.load_checkpoint(checkpoint)
    assert restored.num_updates == 1 and restored.global_step == 3
    for name in ("optimizer", "critic_optimizer"):
        expected = getattr(trainer.algorithm, name).state_dict()
        actual = getattr(restored.algorithm, name).state_dict()
        assert actual["state"]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for current in (trainer, restored):
        # Checkpoints resume learning from a fresh environment rollout.
        current.collector.reset()
        torch.manual_seed(4)
        metrics = current.update_once()
        assert current.num_updates == 2 and current.global_step == 6
        assert metrics["critic_updates"] == 1 and metrics["skipped_update"] == 0
    for x, y in zip(trainer.policy.parameters(), restored.policy.parameters()):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_apg_rejects_actor_and_critic_with_a_shared_trunk() -> None:
    shared = nn.Linear(1, 3)
    p = ActorCritic(
        1,
        1,
        torch.device("cpu"),
        nn.Sequential(shared, nn.Linear(3, 1)),
        nn.Sequential(shared, nn.Linear(3, 1)),
    )
    with pytest.raises(ValueError, match="disjoint"):
        algorithm(p)


def test_rollout_context_freezes_critic_statistics_and_restores_training_mode():
    class CountingCritic(nn.Linear):
        def __init__(self):
            super().__init__(1, 1, bias=False)
            self.register_buffer("calls_in_training", torch.zeros(()))
            self.calls = 0

        def forward(self, value):
            self.calls += 1
            if self.training:
                self.calls_in_training.add_(1)
            return super().forward(value)

    p = policy()
    p.critic = CountingCritic().double()
    algo = algorithm(p)
    collector = DifferentiableCollector(LinearEnv(), p, torch.device("cpu"))
    with algo.rollout_context():
        rollout = collector.collect(3, deterministic=True)
    assert p.critic.training
    assert p.critic.calls == 3
    assert p.critic.calls_in_training == 0
    algo.begin_update()
    algo.accumulate_complete_rollout(rollout)
    assert p.critic.calls_in_training == 0
    assert p.critic.weight.grad is None
    algo.finish_update()
    assert p.critic.calls_in_training == 1


def test_critic_normalization_refreshes_targets_after_actor_backward():
    p = policy()
    # A known value transform makes old/new-stat targets distinguishable.
    p.register_buffer("value_scale", torch.ones((), dtype=torch.float64))
    original_value = p.get_value
    observed = []
    fitting_inputs = []

    def get_value(fields):
        if p.critic.training:
            fitting_inputs.append(fields["critic_obs"].detach().clone())
        output = original_value(fields)
        output["value"] = output["value"] * p.value_scale
        return output

    def update_normalization(inputs):
        assert not inputs.requires_grad
        assert p.actor.weight.grad is not None
        assert p.critic.weight.grad is None
        observed.append(inputs.clone())
        p.value_scale.fill_(2)
        # Callback-owned samples must stay separate from critic fitting inputs.
        inputs.fill_(1000)

    p.get_value = get_value
    p.update_critic_normalization = update_normalization
    algo = algorithm(p)
    algo.cfg.update_critic_normalization = True
    rollout = DifferentiableCollector(LinearEnv(soft=False), p, p.device).collect(
        3, deterministic=True
    )
    algo.begin_update()
    algo.accumulate_complete_rollout(rollout)
    actor_grad = p.actor.weight.grad.clone()
    states = torch.tensor([1.2, 1.44, 1.728], dtype=torch.float64)
    target2 = -states[2] ** 2 + 0.9 * 4 * states[2]
    target1 = -states[1] ** 2 + 0.9 * (0.3 * 4 * states[1] + 0.7 * target2)
    target0 = -states[0] ** 2 + 0.9 * (0.3 * 4 * states[0] + 0.7 * target1)
    metrics = algo.finish_update()
    assert metrics["critic_target_mean"] == pytest.approx(
        float((target0 + target1 + target2) / 3)
    )
    torch.testing.assert_close(
        observed[0].flatten(), torch.cat((torch.ones(1), states))
    )
    torch.testing.assert_close(
        torch.cat(fitting_inputs).flatten().sort().values,
        torch.tensor([1.0, 1.2, 1.44], dtype=torch.float64),
    )
    torch.testing.assert_close(p.actor.weight.grad, actor_grad)


@pytest.mark.parametrize(
    "boundary,complete,expected",
    [
        ("terminated", True, [1.0]),
        ("truncated", True, [1.0, 1.2]),
        ("reference_end", True, [1.0]),
        ("truncated", False, [1.0, 100.0, 120.0, 1.2, 144.0]),
    ],
)
def test_critic_statistics_exclude_invalid_states_and_include_bootstrap(
    boundary, complete, expected
):
    p = policy()
    samples = []
    p.update_critic_normalization = lambda inputs: samples.append(inputs.clone())
    algo = algorithm(p)
    algo.cfg.update_critic_normalization = True
    rollout = DifferentiableCollector(
        LinearEnv(boundary=boundary, soft=False), p, p.device
    ).collect(3, deterministic=True)
    if boundary == "reference_end":
        steps = tuple(
            replace(
                step, valid=torch.tensor([i == 0]), next_valid=torch.tensor([False])
            )
            for i, step in enumerate(rollout.transitions)
        )
        rollout = replace(rollout, transitions=steps)
    algo.begin_update()
    if complete:
        algo.accumulate_complete_rollout(rollout)
    else:
        algo.accumulate_segment(rollout)
    algo.finish_update()
    torch.testing.assert_close(
        samples[0].flatten(), torch.tensor(expected, dtype=torch.float64)
    )


@pytest.mark.parametrize("boundary", ["terminated", "invalid"])
def test_critic_minibatches_exclude_zero_weight_rows(boundary):
    # The same single valid transition must produce the same Adam state even
    # when a complete rollout includes two more unusable states.
    results = []
    for horizon in (1, 3):
        p = policy()
        algo = algorithm(p)
        algo.cfg.critic_minibatches = 3
        rollout = DifferentiableCollector(
            LinearEnv(boundary="terminated", soft=False), p, p.device
        ).collect(horizon, deterministic=True)
        if boundary == "invalid":
            rollout = replace(
                rollout,
                transitions=tuple(
                    replace(
                        step,
                        valid=torch.tensor([i == 0]),
                        next_valid=torch.tensor([False]),
                    )
                    for i, step in enumerate(rollout.transitions)
                ),
            )
        algo.begin_update()
        algo.accumulate_complete_rollout(rollout)
        metrics = algo.finish_update()
        assert metrics["critic_updates"] == 1
        results.append((p.critic.state_dict(), algo.critic_optimizer.state_dict()))
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)


def test_all_zero_critic_weights_preserve_existing_adam_momentum():
    p = policy()
    algo = algorithm(p)
    algo.cfg.critic_minibatches = 3
    for invalid in (False, True):
        rollout = DifferentiableCollector(LinearEnv(), p, p.device).collect(
            3, deterministic=True
        )
        if invalid:
            rollout = replace(
                rollout,
                transitions=tuple(
                    replace(
                        step,
                        valid=torch.tensor([False]),
                        next_valid=torch.tensor([False]),
                    )
                    for step in rollout.transitions
                ),
            )
        algo.begin_update()
        algo.accumulate_complete_rollout(rollout)
        metrics = algo.finish_update()
        current = (p.critic.state_dict(), algo.critic_optimizer.state_dict())
        if invalid:
            assert metrics["critic_updates"] == 0
            torch.testing.assert_close(current, previous, rtol=0, atol=0)
        else:
            assert metrics["critic_updates"] == 3
            previous = deepcopy(current)


def _target_trainer(*, use_cuda_graph: bool = False, **overrides):
    p = policy()
    algo = build_algo(
        "apg_actor_critic",
        {
            "gamma": 0.9,
            "gae_lambda": 0.7,
            "optimizer": {"name": "adam", "learning_rate": 0.001},
            "critic_optimizer": {"name": "adam", "learning_rate": 0.01},
            "critic_epochs": 1,
            "critic_minibatches": 1,
            **overrides,
        },
        p,
        torch.device("cpu"),
    )
    return DifferentiableTrainer(
        DifferentiableTrainerCfg(
            segment_length=3,
            deterministic_actions=True,
            use_cuda_graph=use_cuda_graph,
        ),
        LinearEnv(soft=False),
        p,
        algo,
    )


def test_target_critic_supplies_bootstrap_and_targets_then_tracks_the_critic():
    trainer = _target_trainer(target_critic_alpha=0.25)
    algo, critic = trainer.algorithm, trainer.policy.critic
    # Weights assigned after construction reach the target at the first update.
    with torch.no_grad():
        critic.weight.fill_(3.0)
    trainer.update_once()
    fitted = critic.weight.detach().clone()
    assert not torch.equal(fitted, torch.full_like(fitted, 3.0))
    torch.testing.assert_close(
        algo._target_critic.weight, 0.25 * 3.0 + 0.75 * fitted, rtol=1e-12, atol=0
    )

    with torch.no_grad():
        algo._target_critic.weight.zero_()
    state = torch.tensor([[2.0]], dtype=torch.float64)
    assert float(algo._bootstrap_value(state)) == 0.0
    assert float(algo._value(state).detach()) != 0.0
    trainer.collector.reset()
    actor = float(trainer.policy.actor.weight.detach())
    metrics = trainer.update_once()
    # A zero target leaves reward-only lambda returns for the three states.
    rewards = [-((1 + actor) ** (2 * step)) for step in (1, 2, 3)]
    third = rewards[2]
    second = rewards[1] + 0.9 * 0.7 * third
    first = rewards[0] + 0.9 * 0.7 * second
    assert metrics["critic_target_mean"] == pytest.approx((first + second + third) / 3)


def test_critic_learning_rate_follows_the_actor_schedule():
    trainer = _target_trainer(
        schedule_critic_learning_rate=True,
        lr_scheduler={"name": "cosine", "kwargs": {"T_max": 4, "eta_min": 0.0001}},
    )
    algo = trainer.algorithm
    for _ in range(3):
        trainer.collector.reset()
        trainer.update_once()
        factor = algo.optimizer.param_groups[0]["lr"] / 0.001
        assert factor < 1.0
        # The critic fit of an update uses the factor the actor step just produced.
        assert algo.critic_optimizer.param_groups[0]["lr"] == pytest.approx(
            0.01 * factor
        )
    unscheduled = _target_trainer(
        lr_scheduler={"name": "cosine", "kwargs": {"T_max": 4, "eta_min": 0.0001}}
    )
    unscheduled.update_once()
    assert unscheduled.algorithm.critic_optimizer.param_groups[0]["lr"] == 0.01


def test_target_critic_checkpoint_round_trip_and_legacy_checkpoint(tmp_path):
    trainer = _target_trainer(target_critic_alpha=0.9)
    trainer.update_once()
    saved = trainer.save_checkpoint(tmp_path / "target.pt")
    restored = _target_trainer(target_critic_alpha=0.9)
    restored.load_checkpoint(saved)
    restored.algorithm.sync_target_critic()
    torch.testing.assert_close(
        restored.algorithm._target_critic.weight,
        trainer.algorithm._target_critic.weight,
        rtol=0,
        atol=0,
    )
    assert not torch.equal(
        restored.algorithm._target_critic.weight, restored.policy.critic.weight
    )

    # Algorithm state written without a target starts from the restored critic.
    state = trainer.algorithm.state_dict()
    state.pop("target_critic")
    upgraded = _target_trainer(target_critic_alpha=0.9)
    upgraded.policy.load_state_dict(trainer.policy.state_dict())
    upgraded.algorithm.load_state_dict(state)
    upgraded.algorithm.sync_target_critic()
    torch.testing.assert_close(
        upgraded.algorithm._target_critic.weight,
        trainer.policy.critic.weight,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "option", [{"target_critic_alpha": 0.9}, {"schedule_critic_learning_rate": True}]
)
def test_captured_update_accepts_target_critic_and_critic_lr_schedule(option):
    # LinearEnv is on CPU, so construction reaches the CUDA-device check rather
    # than rejecting target_critic_alpha or schedule_critic_learning_rate.
    with pytest.raises(ValueError, match="requires a CUDA environment"):
        _target_trainer(use_cuda_graph=True, **option)


@pytest.mark.parametrize("alpha", [-0.1, 1.0])
def test_target_critic_alpha_outside_unit_interval_is_rejected(alpha):
    with pytest.raises(ValueError, match="target_critic_alpha"):
        _target_trainer(target_critic_alpha=alpha)


class _BatchedToyEnv:
    def __init__(
        self,
        *,
        num_envs: int = 8,
        episode_length: int = 8,
        device: str = "cpu",
        step_bonus: bool = False,
    ) -> None:
        self.num_envs = num_envs
        self.episode_length = episode_length
        self.device = torch.device(device)
        self.step_bonus = step_bonus
        self.single_observation_space = Box(-10.0, 10.0, (1,))
        self.single_action_space = Box(-1.0, 1.0, (1,))
        self.state = torch.ones((num_envs, 1), dtype=torch.float32, device=self.device)
        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=self.device)

    def reset(self, *, seed=None):
        del seed
        self.state = torch.ones(
            (self.num_envs, 1), dtype=torch.float32, device=self.device
        )
        self.step_count = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        return self.state, {}

    def detach_state(self):
        self.state = self.state.detach()
        return self.state

    def capture_checkpoint_state(self):
        return (self.state.detach().clone(), self.step_count.detach().clone()), {}

    def restore_checkpoint_state(self, tensors, meta):
        del meta
        self.state = tensors[0]
        self.step_count = tensors[1]
        return self.state

    def step(self, action):
        self.state = self.state + 0.1 * action
        self.step_count = self.step_count + 1
        reward = -self.state[:, 0].square()
        if self.step_bonus:
            reward = reward + (action.detach().squeeze(-1) > 0.0).to(reward.dtype) * 2.0
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        truncated = self.step_count >= self.episode_length
        term_obs = self.state
        self.state = torch.where(
            truncated.unsqueeze(-1),
            torch.ones_like(self.state),
            self.state,
        )
        self.step_count = torch.where(
            truncated, torch.zeros_like(self.step_count), self.step_count
        )
        return (
            self.state,
            reward,
            terminated,
            truncated,
            {"terminal_observation": term_obs},
        )


def test_apg_actor_critic_cfg_stays_pure_first_order_and_hybrid_is_registered():
    """Verify APGActorCriticCfg carries no PPO hybrid knobs and hybrid_apg is registered."""
    from dataclasses import fields

    pure_fields = {f.name for f in fields(APGActorCriticCfg)}
    assert not any(name.startswith("ppo_") for name in pure_fields)
    assert "fo_stop_update" not in pure_fields
    assert "fo_actor_coef" not in pure_fields
    assert "critic_follow_ppo_lr" not in pure_fields

    assert "hybrid_apg" in get_registered_algo_names()
    policy = ActorCritic(
        1,
        1,
        torch.device("cpu"),
        torch.nn.Linear(1, 1),
        torch.nn.Linear(1, 1),
        initial_action_std=0.5,
    )
    algo = build_algo(
        "hybrid_apg",
        {"ppo_actor_coef": 1.0, "fo_actor_coef": 1.0, "ppo_epochs": 2},
        policy,
        torch.device("cpu"),
    )
    assert isinstance(algo, HybridAPGActorCritic)
    assert isinstance(algo, APGActorCritic)
    assert algo.uses_ppo_actor is True


def test_hybrid_fo_zo_ppo_updates_actor_and_round_trips_checkpoint(tmp_path):
    def _make_trainer():
        env = _BatchedToyEnv(num_envs=8, episode_length=8, step_bonus=True)
        policy = ActorCritic(
            1,
            1,
            torch.device("cpu"),
            torch.nn.Linear(1, 1),
            torch.nn.Linear(1, 1),
            initial_action_std=0.5,
        )
        algo = HybridAPGActorCritic(
            HybridAPGActorCriticCfg(
                device="cpu",
                optimizer=OptimizerCfg(name="adam", learning_rate=1e-3),
                critic_optimizer=OptimizerCfg(name="adam", learning_rate=5e-3),
                critic_epochs=2,
                critic_minibatches=2,
                target_critic_alpha=0.2,
                fo_actor_coef=1.0,
                ppo_actor_coef=1.0,
                ppo_clip_coef=0.2,
                ppo_epochs=2,
                ppo_minibatches=2,
                ppo_ent_coef=0.01,
                ppo_actor_lr=2e-3,
                ppo_desired_kl=0.02,
            ),
            policy,
        )
        return DifferentiableTrainer(
            env=env,
            policy=policy,
            algorithm=algo,
            cfg=DifferentiableTrainerCfg(
                segment_length=4,
                clip_actions_to_space=True,
                normalize_observations=True,
            ),
        )

    trainer = _make_trainer()
    metrics = trainer.update_once()
    assert metrics["ppo_updates"] == 4.0
    assert metrics["ppo_skipped_updates"] == 0.0
    assert "ppo_kl" in metrics and metrics["ppo_kl"] >= 0.0
    assert trainer.algorithm.ppo_actor_optimizer is not None

    saved = trainer.save_checkpoint(tmp_path / "hybrid.pt")
    restored = _make_trainer()
    restored.load_checkpoint(saved)
    assert restored.algorithm.ppo_actor_optimizer is not None
    assert len(restored.algorithm.ppo_actor_optimizer.state) > 0


def test_hybrid_zo_only_skips_fo_step_and_updates_via_ppo():
    env = _BatchedToyEnv(num_envs=8, episode_length=8)
    policy = ActorCritic(
        1,
        1,
        torch.device("cpu"),
        torch.nn.Linear(1, 1),
        torch.nn.Linear(1, 1),
        initial_action_std=0.5,
    )
    algo = HybridAPGActorCritic(
        HybridAPGActorCriticCfg(
            device="cpu",
            optimizer=OptimizerCfg(name="adam", learning_rate=1e-3),
            critic_optimizer=OptimizerCfg(name="adam", learning_rate=5e-3),
            critic_epochs=2,
            critic_minibatches=2,
            fo_actor_coef=0.0,
            ppo_actor_coef=1.0,
            ppo_epochs=2,
            ppo_minibatches=2,
        ),
        policy,
    )
    trainer = DifferentiableTrainer(
        env=env,
        policy=policy,
        algorithm=algo,
        cfg=DifferentiableTrainerCfg(segment_length=4),
    )
    before = policy.actor.weight.detach().clone()
    metrics = trainer.update_once()
    assert metrics["ppo_updates"] == 4.0
    assert len(algo.optimizer.state) == 0
    assert not torch.equal(policy.actor.weight, before)


@pytest.mark.gpu
def test_hybrid_fo_zo_cuda_graph_updates_multiple_steps():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    env = _BatchedToyEnv(num_envs=16, episode_length=8, device="cuda", step_bonus=True)
    policy = ActorCritic(
        1,
        1,
        torch.device("cuda"),
        torch.nn.Linear(1, 1),
        torch.nn.Linear(1, 1),
        initial_action_std=0.5,
    )
    algo = HybridAPGActorCritic(
        HybridAPGActorCriticCfg(
            device="cuda",
            optimizer=OptimizerCfg(name="adam", learning_rate=1e-3),
            critic_optimizer=OptimizerCfg(name="adam", learning_rate=5e-3),
            critic_epochs=2,
            critic_minibatches=2,
            target_critic_alpha=0.2,
            fo_actor_coef=1.0,
            ppo_actor_coef=1.0,
            ppo_epochs=2,
            ppo_minibatches=2,
            ppo_actor_lr=2e-3,
            ppo_desired_kl=0.02,
        ),
        policy,
    )
    trainer = DifferentiableTrainer(
        env=env,
        policy=policy,
        algorithm=algo,
        cfg=DifferentiableTrainerCfg(
            segment_length=4,
            use_cuda_graph=True,
            clip_actions_to_space=True,
            normalize_observations=True,
        ),
    )
    for _ in range(3):
        metrics = trainer.update_once()
        assert metrics["cuda_graph_replayed"] == 1.0
        assert metrics["ppo_updates"] == 4.0
        assert metrics["critic_updates"] == 4.0


def test_fo_kl_hard_limit_backtracking_and_rejection():
    """Verify PR #1397-style KL backtracking halves or rejects oversized FO steps."""
    policy = ActorCritic(
        1,
        1,
        torch.device("cpu"),
        torch.nn.Linear(1, 1),
        torch.nn.Linear(1, 1),
        initial_action_std=0.2,
    )
    with pytest.raises(ValueError, match="fo_kl_hard_limit"):
        APGActorCritic(APGActorCriticCfg(fo_kl_hard_limit=0.0), policy)
    with pytest.raises(ValueError, match="fo_kl_backtrack_attempts"):
        APGActorCritic(APGActorCriticCfg(fo_kl_backtrack_attempts=0), policy)

    # 1. Oversized FO step backtracks to a halved scale strictly within fo_kl_hard_limit.
    env_bt = _BatchedToyEnv(num_envs=8, episode_length=8, device="cpu", step_bonus=True)
    torch.manual_seed(7)
    pol_bt = ActorCritic(
        1,
        1,
        torch.device("cpu"),
        torch.nn.Linear(1, 1),
        torch.nn.Linear(1, 1),
        initial_action_std=0.1,
    )
    algo_bt = APGActorCritic(
        APGActorCriticCfg(
            optimizer=OptimizerCfg(name="adam", learning_rate=0.5),
            critic_optimizer=OptimizerCfg(name="adam", learning_rate=1e-3),
            critic_epochs=1,
            critic_minibatches=1,
            fo_desired_kl=0.005,
            fo_kl_hard_limit=0.01,
            fo_kl_backtrack_attempts=10,
        ),
        pol_bt,
    )
    trainer_bt = DifferentiableTrainer(
        env=env_bt,
        policy=pol_bt,
        algorithm=algo_bt,
        cfg=DifferentiableTrainerCfg(segment_length=4),
    )
    m_bt = trainer_bt.update_once()
    assert 0.0 < m_bt["fo_kl_backtrack_scale"] < 1.0
    assert m_bt["fo_kl_rejected"] == 0.0
    assert m_bt["fo_kl"] <= 0.01 + 1e-9
    assert algo_bt.current_learning_rate() < 0.5

    # 2. Impossibly tight limit rejects and restores actor weights & Adam state.
    env_rej = _BatchedToyEnv(
        num_envs=8, episode_length=8, device="cpu", step_bonus=True
    )
    torch.manual_seed(7)
    pol_rej = ActorCritic(
        1,
        1,
        torch.device("cpu"),
        torch.nn.Linear(1, 1),
        torch.nn.Linear(1, 1),
        initial_action_std=0.05,
    )
    algo_rej = APGActorCritic(
        APGActorCriticCfg(
            optimizer=OptimizerCfg(name="adam", learning_rate=1.0),
            critic_optimizer=OptimizerCfg(name="adam", learning_rate=1e-3),
            critic_epochs=1,
            critic_minibatches=1,
            fo_kl_hard_limit=1e-8,
            fo_kl_backtrack_attempts=2,
        ),
        pol_rej,
    )
    trainer_rej = DifferentiableTrainer(
        env=env_rej,
        policy=pol_rej,
        algorithm=algo_rej,
        cfg=DifferentiableTrainerCfg(segment_length=4),
    )
    before_w = pol_rej.actor.weight.detach().clone()
    before_b = pol_rej.actor.bias.detach().clone()
    m_rej = trainer_rej.update_once()
    assert m_rej["fo_kl_rejected"] == 1.0
    assert m_rej["fo_kl_backtrack_scale"] == 0.0
    assert torch.equal(pol_rej.actor.weight, before_w)
    assert torch.equal(pol_rej.actor.bias, before_b)
    assert len(algo_rej.optimizer.state) == 0
    assert algo_rej.current_learning_rate() == pytest.approx(0.5)


@pytest.mark.gpu
def test_fo_kl_hard_limit_cuda_graph_pure_and_hybrid_gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    for ppo_coef in (0.0, 1.0):
        env = _BatchedToyEnv(
            num_envs=16, episode_length=8, device="cuda", step_bonus=True
        )
        torch.manual_seed(9)
        policy = ActorCritic(
            1,
            1,
            torch.device("cuda"),
            torch.nn.Linear(1, 1),
            torch.nn.Linear(1, 1),
            initial_action_std=0.1,
        )
        algo = (
            APGActorCritic(
                APGActorCriticCfg(
                    device="cuda",
                    optimizer=OptimizerCfg(name="adam", learning_rate=0.5),
                    critic_optimizer=OptimizerCfg(name="adam", learning_rate=5e-3),
                    critic_epochs=2,
                    critic_minibatches=2,
                    fo_desired_kl=0.005,
                    fo_kl_hard_limit=0.01,
                    fo_kl_backtrack_attempts=10,
                ),
                policy,
            )
            if ppo_coef == 0.0
            else HybridAPGActorCritic(
                HybridAPGActorCriticCfg(
                    device="cuda",
                    optimizer=OptimizerCfg(name="adam", learning_rate=0.5),
                    critic_optimizer=OptimizerCfg(name="adam", learning_rate=5e-3),
                    critic_epochs=2,
                    critic_minibatches=2,
                    fo_actor_coef=1.0,
                    ppo_actor_coef=ppo_coef,
                    ppo_epochs=2,
                    ppo_minibatches=2,
                    ppo_actor_lr=1e-3,
                    fo_desired_kl=0.005,
                    fo_kl_hard_limit=0.01,
                    fo_kl_backtrack_attempts=10,
                ),
                policy,
            )
        )
        trainer = DifferentiableTrainer(
            env=env,
            policy=policy,
            algorithm=algo,
            cfg=DifferentiableTrainerCfg(
                segment_length=4,
                use_cuda_graph=True,
                normalize_observations=True,
                bptt_options={"warmup_steps": 1, "graph_chunk_steps": 2},
            ),
        )
        for _ in range(2):
            m = trainer.update_once()
            assert m["cuda_graph_replayed"] == 1.0
            assert m["fo_kl"] <= 0.01 + 1e-6
            assert 0.0 <= m["fo_kl_backtrack_scale"] <= 1.0


def test_base_apg_fo_kl_hard_limit_backtracking_and_rejection():
    from embodichain.learning.rl.algo.apg import APG, APGCfg
    from embodichain.learning.rl.policies import ActorOnly

    # 1. Backtracking scales a large pure-APG step into the KL trust region.
    env_bt = _BatchedToyEnv(num_envs=8, episode_length=8, device="cpu", step_bonus=True)
    torch.manual_seed(3)
    pol_bt = ActorOnly(1, 1, torch.device("cpu"), torch.nn.Linear(1, 1))
    with torch.no_grad():
        pol_bt.log_std.fill_(float(torch.tensor(0.1).log()))
    algo_bt = APG(
        APGCfg(
            optimizer=OptimizerCfg(name="adam", learning_rate=0.5),
            fo_desired_kl=0.005,
            fo_kl_hard_limit=0.01,
            fo_kl_backtrack_attempts=10,
        ),
        pol_bt,
    )
    trainer_bt = DifferentiableTrainer(
        env=env_bt,
        policy=pol_bt,
        algorithm=algo_bt,
        cfg=DifferentiableTrainerCfg(segment_length=4),
    )
    m_bt = trainer_bt.update_once()
    assert 0.0 < m_bt["fo_kl_backtrack_scale"] < 1.0
    assert m_bt["fo_kl_rejected"] == 0.0
    assert m_bt["fo_kl"] <= 0.01 + 1e-9
    assert algo_bt.current_learning_rate() < 0.5

    # 2. Tight limit rejects and restores pure-APG actor weights & optimizer state.
    env_rej = _BatchedToyEnv(
        num_envs=8, episode_length=8, device="cpu", step_bonus=True
    )
    torch.manual_seed(7)
    pol_rej = ActorOnly(1, 1, torch.device("cpu"), torch.nn.Linear(1, 1))
    with torch.no_grad():
        pol_rej.log_std.fill_(float(torch.tensor(0.05).log()))
    algo_rej = APG(
        APGCfg(
            optimizer=OptimizerCfg(name="adam", learning_rate=1.0),
            fo_kl_hard_limit=1e-8,
            fo_kl_backtrack_attempts=2,
        ),
        pol_rej,
    )
    trainer_rej = DifferentiableTrainer(
        env=env_rej,
        policy=pol_rej,
        algorithm=algo_rej,
        cfg=DifferentiableTrainerCfg(segment_length=4),
    )
    before_w = pol_rej.actor.weight.detach().clone()
    before_b = pol_rej.actor.bias.detach().clone()
    m_rej = trainer_rej.update_once()
    assert m_rej["fo_kl_rejected"] == 1.0
    assert m_rej["fo_kl_backtrack_scale"] == 0.0
    assert torch.equal(pol_rej.actor.weight, before_w)
    assert torch.equal(pol_rej.actor.bias, before_b)
    assert len(algo_rej.optimizer.state) == 0
    assert algo_rej.current_learning_rate() == pytest.approx(0.5)


@pytest.mark.gpu
def test_base_apg_fo_kl_hard_limit_cuda_graph_gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from embodichain.learning.rl.algo.apg import APG, APGCfg
    from embodichain.learning.rl.policies import ActorOnly

    env = _BatchedToyEnv(num_envs=16, episode_length=8, device="cuda", step_bonus=True)
    torch.manual_seed(9)
    policy = ActorOnly(1, 1, torch.device("cuda"), torch.nn.Linear(1, 1))
    with torch.no_grad():
        policy.log_std.fill_(float(torch.tensor(0.1).log()))
    algo = APG(
        APGCfg(
            device="cuda",
            optimizer=OptimizerCfg(name="adam", learning_rate=0.5),
            fo_desired_kl=0.005,
            fo_kl_hard_limit=0.01,
            fo_kl_backtrack_attempts=10,
        ),
        policy,
    )
    trainer = DifferentiableTrainer(
        env=env,
        policy=policy,
        algorithm=algo,
        cfg=DifferentiableTrainerCfg(
            segment_length=4,
            use_cuda_graph=True,
            normalize_observations=True,
            bptt_options={"warmup_steps": 1, "graph_chunk_steps": 2},
        ),
    )
    for _ in range(2):
        m = trainer.update_once()
        assert m["cuda_graph_replayed"] == 1.0
        assert m["fo_kl"] <= 0.01 + 1e-6
        assert 0.0 <= m["fo_kl_backtrack_scale"] <= 1.0


@pytest.mark.skipif(
    not hasattr(torch.optim, "Muon"), reason="Requires PyTorch >= 2.10 Muon"
)
def test_apg_muon_fo_kl_preserves_group_ratios_and_anneals_kl_target() -> None:
    from copy import deepcopy
    from embodichain.learning.optim import HiddenMuon
    from embodichain.learning.rl.algo.apg import APG, APGCfg
    from embodichain.learning.rl.algo.apg_actor_critic import (
        APGActorCritic,
        APGActorCriticCfg,
    )
    from embodichain.learning.rl.algo.hybrid_apg import (
        HybridAPGActorCritic,
        HybridAPGActorCriticCfg,
    )
    from embodichain.learning.rl.policies import ActorCritic

    with pytest.raises(ValueError, match="fo_desired_kl_final requires fo_desired_kl"):
        APG(
            APGCfg(device="cpu", fo_desired_kl_final=0.025),
            ActorCritic(
                obs_dim=4,
                action_dim=2,
                device=torch.device("cpu"),
                actor=torch.nn.Sequential(
                    torch.nn.Linear(4, 8),
                    torch.nn.ELU(),
                    torch.nn.Linear(8, 8),
                    torch.nn.ELU(),
                    torch.nn.Linear(8, 2),
                ),
                critic=torch.nn.Sequential(
                    torch.nn.Linear(4, 8),
                    torch.nn.ELU(),
                    torch.nn.Linear(8, 1),
                ),
            ),
        )

    def _make_ac() -> ActorCritic:
        return ActorCritic(
            obs_dim=4,
            action_dim=2,
            device=torch.device("cpu"),
            actor=torch.nn.Sequential(
                torch.nn.Linear(4, 8),
                torch.nn.ELU(),
                torch.nn.Linear(8, 8),
                torch.nn.ELU(),
                torch.nn.Linear(8, 2),
            ),
            critic=torch.nn.Sequential(
                torch.nn.Linear(4, 8),
                torch.nn.ELU(),
                torch.nn.Linear(8, 8),
                torch.nn.ELU(),
                torch.nn.Linear(8, 1),
            ),
        )

    policy = _make_ac()
    algo = APGActorCritic(
        APGActorCriticCfg(
            device="cpu",
            optimizer=OptimizerCfg(
                name="muon",
                learning_rate=0.01,
                kwargs={"adam_lr": 0.002, "include_input_layer": True},
            ),
            critic_optimizer=OptimizerCfg(
                name="muon",
                learning_rate=0.005,
                kwargs={"adam_lr": 0.001, "include_input_layer": True},
            ),
            fo_desired_kl=0.25,
            fo_desired_kl_final=0.025,
            fo_kl_hard_limit=0.60,
            schedule_critic_learning_rate=True,
        ),
        policy,
    )
    assert isinstance(algo.optimizer, HiddenMuon)
    assert isinstance(algo.critic_optimizer, HiddenMuon)
    assert [g["lr"] for g in algo.optimizer.param_groups] == pytest.approx(
        [0.01, 0.002]
    )

    # Bind cosine FO KL annealing over 10 updates and check endpoints + checkpoint restore.
    algo.bind_schedule(total_updates=10)
    assert algo.current_fo_desired_kl() == pytest.approx(0.25)
    algo._fo_kl_updates_completed = 5
    assert algo.current_fo_desired_kl() == pytest.approx(0.1375)
    algo._fo_kl_updates_completed = 10
    assert algo.current_fo_desired_kl() == pytest.approx(0.025)

    saved = deepcopy(algo.state_dict())
    algo2 = APGActorCritic(deepcopy(algo.cfg), _make_ac())
    algo2.load_state_dict(saved)
    assert algo2.current_fo_desired_kl() == pytest.approx(0.025)
    algo2.load_state_dict(saved, resume_scheduler="restart")
    algo2.bind_schedule(total_updates=4)
    assert algo2.current_fo_desired_kl() == pytest.approx(0.25)

    # FO KL LR adaptation preserves the 5x muon/adam ratio on both actor and synced critic.
    algo._adapt_fo_learning_rate_from_kl(kl_val=1.0)
    assert [g["lr"] for g in algo.optimizer.param_groups] == pytest.approx(
        [0.01 / 1.5, 0.002 / 1.5]
    )
    algo.sync_critic_learning_rate()
    assert [g["lr"] for g in algo.critic_optimizer.param_groups] == pytest.approx(
        [0.005 / 1.5, 0.001 / 1.5]
    )

    # HybridAPGActorCritic also constructs its PPO actor optimizer with modules= for muon.
    hybrid = HybridAPGActorCritic(
        HybridAPGActorCriticCfg(
            device="cpu",
            optimizer=OptimizerCfg(
                name="muon",
                learning_rate=0.01,
                kwargs={"adam_lr": 0.002, "include_input_layer": True},
            ),
            ppo_actor_coef=1.0,
            ppo_actor_lr=0.005,
        ),
        _make_ac(),
    )
    assert isinstance(hybrid.ppo_actor_optimizer, HiddenMuon)
    assert [g["lr"] for g in hybrid.ppo_actor_optimizer.param_groups] == pytest.approx(
        [0.005, 0.002]
    )


def test_action_adjoint_dropped_rows_and_preserve_rng_keys_validation() -> None:
    from embodichain.learning.rl.bptt import TruncatedBPTTStrategy
    from embodichain.learning.rl.gradients import BatchedGradientNormStats

    stats = BatchedGradientNormStats(device="cpu")
    stats.rows.fill_(8.0)
    stats.finite_rows.fill_(6.0)
    stats.nonfinite_rows.fill_(2.0)
    stats.dropped_rows.fill_(2.0)
    stats.clipped_rows.fill_(1.0)
    stats.norm_sum.fill_(12.0)
    stats.norm_max.fill_(4.0)
    m = stats.metrics()
    assert m["action_adjoint_dropped_rows"] == 2.0

    with pytest.raises(ValueError, match="preserve_rng_keys"):
        TruncatedBPTTStrategy(use_cuda_graph=False, preserve_rng_keys=("rng",))
    strat = TruncatedBPTTStrategy(use_cuda_graph=True, preserve_rng_keys=("rng_a",))
    assert strat.preserve_rng_keys == frozenset({"rng_a"})
