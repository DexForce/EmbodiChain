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
    build_algo,
    differentiable_lambda_returns,
)
from embodichain.learning.rl.bptt import (
    DifferentiableRolloutChunk,
    TruncatedBPTTStrategy,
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


def algorithm(
    p,
    *,
    value_upper_bound=None,
    critic_target_tau=0.0,
    reward_gamma=None,
    normalize_return=False,
):
    return APGActorCritic(
        APGActorCriticCfg(
            gamma=0.9,
            gae_lambda=0.7,
            reward_gamma=reward_gamma,
            normalize_return=normalize_return,
            value_upper_bound=value_upper_bound,
            critic_target_tau=critic_target_tau,
            optimizer=OptimizerCfg(name="sgd", learning_rate=0.001),
            critic_optimizer=OptimizerCfg(name="adam", learning_rate=0.001),
            critic_epochs=1,
            critic_minibatches=1,
            max_grad_norm=1e6,
            critic_max_grad_norm=1e6,
        ),
        p,
    )


def objective(weight, reward_gamma):
    # Independent three-step scalar dynamics, reward and terminal-value formula.
    s1, s2, s3 = (1 + weight), (1 + weight) ** 2, (1 + weight) ** 3
    c1, c2, c3 = (
        torch.tensor(s, dtype=torch.float64).sigmoid().item() for s in (s1, s2, s3)
    )
    return (
        -(s1**2)
        - reward_gamma * c1 * s2**2
        - reward_gamma**2 * c1 * c2 * s3**2
        + 0.9**3 * c1 * c2 * c3 * 2 * s3
    )


@pytest.mark.parametrize(
    "terminal_snapshot,reward_gamma,normalize",
    [
        (False, None, False),
        (True, None, False),
        (True, 1.02, False),
        (True, 1.02, True),
    ],
)
@pytest.mark.parametrize("fixed", [False, True])
def test_pathwise_gradient_includes_soft_continuation_and_terminal_value(
    terminal_snapshot, reward_gamma, normalize, fixed
):
    p = policy()
    algo = algorithm(p, reward_gamma=reward_gamma, normalize_return=normalize)
    rollout = DifferentiableCollector(
        LinearEnv(terminal_snapshot=terminal_snapshot), p, torch.device("cpu")
    ).collect(3, deterministic=True)
    algo.begin_update()
    if fixed:
        result = algo.fixed_backward(rollout)
    else:
        algo.accumulate_complete_rollout(rollout)

    def expected_return(weight):
        gamma = 0.9 if reward_gamma is None else reward_gamma
        return objective(weight, gamma) / (3 if normalize else 1)

    eps = 1e-5
    expected = -(expected_return(0.2 + eps) - expected_return(0.2 - eps)) / (2 * eps)
    assert p.actor.weight.grad.item() == pytest.approx(expected, rel=1e-7)
    assert p.critic.weight.grad is None
    if fixed:
        # Publishing the graph result schedules CUDA-only critic work.
        assert result.metrics[1].item() == pytest.approx(expected_return(0.2), rel=1e-7)
        algo.cancel_update()
        return
    before = p.actor.weight.detach().clone()
    critic_before = p.critic.weight.detach().clone()
    metrics = algo.finish_update()
    assert metrics["objective"] == pytest.approx(expected_return(0.2), rel=1e-7)
    torch.testing.assert_close(p.actor.weight, before - 0.001 * expected)
    assert not torch.equal(p.critic.weight, critic_before)
    assert p.actor.weight.grad.item() == pytest.approx(expected, rel=1e-7)


def test_reward_gamma_restarts_at_truncation_without_changing_critic_targets():
    p = policy()
    algo = algorithm(p, reward_gamma=1.02)
    rollout = DifferentiableCollector(
        LinearEnv(boundary="truncated", soft=False), p, p.device
    ).collect(3, deterministic=True)
    rollout.transitions[-1].info["actor_cost"] = torch.tensor([3.0])
    metrics = algo.update(rollout)
    # The first episode truncates at 1.2, then the reset at 100 leads to
    # states 120 and 144. The second episode's first reward has unit weight.
    first = -(1.2**2) + 0.9 * 2.4
    expected = first - 120**2 - 1.02 * (144**2 + 3) + 0.9**2 * 288
    assert metrics["objective"] == pytest.approx(expected)
    tail = -(144**2) + 0.9 * 288
    middle = -(120**2) + 0.9 * (0.3 * 240 + 0.7 * tail)
    assert metrics["critic_target_mean"] == pytest.approx((first + middle + tail) / 3)


def test_independent_reward_gamma_rejects_ambiguous_discount_prefix():
    p = policy()
    algo = algorithm(p, reward_gamma=1.02)
    rollout = DifferentiableCollector(LinearEnv(), p, p.device).collect(
        1, deterministic=True
    )
    algo.begin_update()
    with pytest.raises(ValueError, match="initial_discount"):
        algo.accumulate(
            DifferentiableRolloutChunk(rollout, initial_discount=torch.tensor([0.9]))
        )
    algo.cancel_update()


def test_segmented_graph_rejects_an_independent_reward_gamma_before_capture():
    p = policy()
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(segment_length=3),
        LinearEnv(),
        p,
        algorithm(p, reward_gamma=1.02),
    )
    strategy = TruncatedBPTTStrategy(use_cuda_graph=True)
    with pytest.raises(ValueError, match="reward_gamma"):
        strategy.run_update(trainer)


@pytest.mark.parametrize("reward_gamma", [-0.1, float("inf"), float("nan")])
def test_reward_gamma_must_be_finite_and_nonnegative(reward_gamma):
    with pytest.raises(ValueError, match="reward_gamma"):
        algorithm(policy(), reward_gamma=reward_gamma)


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


def test_actor_cost_changes_pathwise_gradient_but_not_critic_fit() -> None:
    def update(cost: float) -> tuple[float, dict, torch.Tensor]:
        p = policy()
        algo = algorithm(p)
        rollout = DifferentiableCollector(
            LinearEnv(soft=False), p, torch.device("cpu")
        ).collect(1, deterministic=True)
        step = rollout.transitions[0]
        step.info["actor_cost"] = cost * step.action.squeeze(-1)
        algo.begin_update()
        algo.accumulate_complete_rollout(rollout)
        gradient = p.actor.weight.grad.item()
        return gradient, algo.finish_update(), p.critic.weight.detach()

    grad, metrics, critic = update(0.0)
    penalized, result, fitted = update(3.0)
    assert penalized == pytest.approx(grad + 3.0)
    assert result["objective"] == pytest.approx(metrics["objective"] - 0.6)
    assert result["critic_target_mean"] == metrics["critic_target_mean"]
    torch.testing.assert_close(fitted, critic, rtol=0, atol=0)


@pytest.mark.parametrize(
    "bound,bonus,objective_value,target,actor_grad",
    [
        (3.0, 0.0, 0.72, 0.72, 0.6),
        (1.5, 0.0, -0.09, -0.09, 2.4),
        (1.5, 2.0, 1.91, 1.5, 2.4),
    ],
)
def test_value_bound_caps_bootstraps_and_targets_but_keeps_critic_gradient(
    bound, bonus, objective_value, target, actor_grad
):
    # s'=1.2, r=-1.44+bonus, V(s')=2.4. A capped bootstrap has zero
    # derivative, but the reward and the critic prediction V(s)=2 still train.
    p = policy()
    algo = algorithm(p, value_upper_bound=bound)
    rollout = DifferentiableCollector(LinearEnv(soft=False), p, p.device).collect(
        1, deterministic=True
    )
    step = rollout.transitions[0]
    rollout = replace(rollout, transitions=(replace(step, reward=step.reward + bonus),))
    algo.begin_update()
    algo.accumulate_complete_rollout(rollout)
    assert p.actor.weight.grad.item() == pytest.approx(actor_grad)
    metrics = algo.finish_update()
    assert metrics["objective"] == pytest.approx(objective_value)
    assert metrics["critic_target_mean"] == pytest.approx(target)
    assert metrics["critic_loss"] == pytest.approx((2.0 - target) ** 2)
    assert p.critic.weight.item() < 2.0


@pytest.mark.parametrize("bound", [float("nan"), float("inf")])
def test_value_bound_must_be_finite(bound):
    with pytest.raises(ValueError, match="value_upper_bound"):
        algorithm(policy(), value_upper_bound=bound)


def test_polyak_targets_keep_live_actor_gradients_and_resume():
    def update(p, algo):
        rollout = DifferentiableCollector(LinearEnv(soft=False), p, p.device).collect(
            1, deterministic=True
        )
        algo.begin_update()
        algo.accumulate_complete_rollout(rollout)
        return algo.finish_update()

    p = policy()
    algo = algorithm(p, critic_target_tau=0.25)
    with torch.no_grad():
        p.critic.weight.fill_(4.0)
    metrics = update(p, algo)
    # The actor sees the current value and derivative. The detached lambda
    # target uses the initial critic until the first optimizer step commits.
    assert metrics["objective"] == pytest.approx(-(1.2**2) + 0.9 * 4.0 * 1.2)
    assert p.actor.weight.item() == pytest.approx(0.2 + 0.001 * (-2.4 + 0.9 * 4.0))
    target = -(1.2**2) + 0.9 * 2.0 * 1.2
    assert metrics["critic_target_mean"] == pytest.approx(target)
    assert metrics["critic_loss"] == pytest.approx((4.0 - target) ** 2)

    saved = algo.state_dict()
    restored = policy()
    restored.load_state_dict(p.state_dict())
    with pytest.raises(ValueError, match="critic target"):
        algorithm(restored).validate_state_dict(saved)
    resumed = algorithm(restored, critic_target_tau=0.25)
    resumed.load_state_dict(saved)
    slow = 2.0 + 0.25 * (p.critic.weight.item() - 2.0)
    s = 1.0 + p.actor.weight.item()
    assert update(restored, resumed)["critic_target_mean"] == pytest.approx(
        -(s**2) + 0.9 * slow * s
    )


def test_validity_masks_stop_reward_bootstrap_and_critic_weights():
    p = policy()
    algo = algorithm(p)
    rollout = DifferentiableCollector(
        LinearEnv(soft=False), p, torch.device("cpu")
    ).collect(3, deterministic=True)
    steps = list(rollout.transitions)
    steps[0].info["actor_cost"] = steps[0].action.squeeze(-1)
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


def test_actor_spike_guard_uses_prior_preclip_norms_after_value_clipping() -> None:
    p = policy()
    algo = APGActorCritic(
        APGActorCriticCfg(
            device="cpu",
            critic_epochs=1,
            critic_minibatches=1,
            max_grad_norm=1.0,
            actor_grad_value_clip=0.1,
            actor_spike_scale=2.0,
            actor_spike_window=2,
        ),
        p,
    )

    def step(norm: float) -> float | None:
        batch = DifferentiableCollector(LinearEnv(), p, torch.device("cpu")).collect(
            1, deterministic=True
        )
        algo.begin_update()
        algo.accumulate_complete_rollout(batch)
        # Inject a known raw norm at the same boundary used by graph replay.
        p.actor.weight.grad.fill_(norm)
        metrics = algo.finish_update()
        if metrics["skipped_update"]:
            return None
        assert metrics["grad_norm"] == pytest.approx(norm)
        return p.actor.weight.grad.item()

    assert step(1.0) == pytest.approx(0.1)
    assert step(8.0) == pytest.approx(0.1)  # window still warming
    saved = algo.state_dict()
    # The lower median of [1,8] is 1. Apply 2/10 to the capped gradient.
    assert step(10.0) == pytest.approx(0.02)
    assert step(float("inf")) is None
    # The skipped update replaces 8 by the previous median, leaving [10,8].
    assert step(20.0) == pytest.approx(0.08)
    # The replacement must advance the ring, leaving [8,20] instead of [10,20].
    assert step(32.0) == pytest.approx(0.05)
    algo.load_state_dict(saved)
    assert step(10.0) == pytest.approx(0.02)
    with pytest.raises(ValueError, match="spike configuration"):
        algorithm(policy()).validate_state_dict(saved)
    saved["actor_spikes"]["norms"][0] = float("nan")
    with pytest.raises(ValueError, match="spike history"):
        algo.load_state_dict(saved)


@pytest.mark.parametrize("scale,window", [(float("nan"), 2), (-1.0, 2), (2.0, 0)])
def test_actor_spike_guard_requires_finite_scale_and_positive_window(
    scale: float, window: int
) -> None:
    with pytest.raises(ValueError, match="actor_spike"):
        APGActorCritic(
            APGActorCriticCfg(actor_spike_scale=scale, actor_spike_window=window),
            policy(),
        )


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
    algo = algorithm(p, critic_target_tau=0.25)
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
        current = (
            p.critic.state_dict(),
            algo.critic_optimizer.state_dict(),
            algo.state_dict()["critic_target"],
        )
        if invalid:
            assert metrics["critic_updates"] == 0
            torch.testing.assert_close(current, previous, rtol=0, atol=0)
        else:
            assert metrics["critic_updates"] == 3
            previous = deepcopy(current)
