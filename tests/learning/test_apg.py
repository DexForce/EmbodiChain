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

"""Tests for analytic policy-gradient optimization."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
import torch
from gymnasium.spaces import Box
from tensordict import TensorDict
from torch import nn
from differentiable_env_support import LinearDifferentiableEnv

from embodichain.learning.rl.algo import (
    APG,
    APGCfg,
    APGActorCritic,
    APGActorCriticCfg,
    build_algo,
    complete_discounted_return,
    get_registered_algo_names,
    segmented_discounted_return,
)
from embodichain.learning.rl.collector import (
    DifferentiableCollector,
    DifferentiableRollout,
    DifferentiableTransition,
)
from embodichain.learning.rl.gradients import (
    BatchedGradientNormStats,
    clip_batched_gradient_norm,
)
from embodichain.learning.rl.policies import ActorCritic, ActorOnly
from embodichain.learning.rl.utils import LRSchedulerCfg, OptimizerCfg


class _LinearDifferentiableEnv:
    def __init__(self) -> None:
        self.num_envs = 1
        self.device = torch.device("cpu")
        self.single_observation_space = Box(-float("inf"), float("inf"), (1,))
        self.single_action_space = Box(-float("inf"), float("inf"), (1,))
        self._state = torch.ones((1, 1))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del seed, options
        self._state = torch.ones((1, 1))
        return self._state, {}

    def step(self, action: torch.Tensor) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, Any],
    ]:
        self._state = self._state + action
        reward = -self._state.square().sum(dim=-1)
        done = torch.zeros(1, dtype=torch.bool)
        return self._state, reward, done, done.clone(), {}

    def detach_state(self) -> torch.Tensor:
        self._state = self._state.detach()
        return self._state


class _NonFiniteRewardEnv(_LinearDifferentiableEnv):
    def step(self, action: torch.Tensor) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, Any],
    ]:
        state, reward, terminated, truncated, info = super().step(action)
        return state, reward * float("nan"), terminated, truncated, info


def _make_policy(weight: float = 0.25) -> ActorOnly:
    actor = nn.Linear(1, 1, bias=False)
    nn.init.constant_(actor.weight, weight)
    return ActorOnly(
        obs_dim=1,
        action_dim=1,
        device=torch.device("cpu"),
        actor=actor,
    )


def _objective_at(weight: float) -> float:
    env = _LinearDifferentiableEnv()
    policy = _make_policy(weight)
    rollout = DifferentiableCollector(env, policy, env.device).collect(
        num_steps=3,
        deterministic=True,
    )
    return segmented_discounted_return(rollout, gamma=0.9).mean().detach().item()


def test_apg_is_registered_with_differentiable_rollout_kind() -> None:
    assert "apg" in get_registered_algo_names()
    algorithm = build_algo("apg", {}, _make_policy(), torch.device("cpu"))
    assert algorithm.rollout_kind.value == "differentiable"
    with pytest.raises(ValueError, match="do not support distributed"):
        build_algo(
            "apg",
            {},
            _make_policy(),
            torch.device("cpu"),
            distributed=True,
        )


def test_segmented_discounted_return_restarts_discount_after_done() -> None:
    observation = torch.zeros((1, 1))
    transitions = []
    for reward, done in ((1.0, True), (2.0, False), (4.0, False)):
        transitions.append(
            DifferentiableTransition(
                observation=observation,
                policy_output=TensorDict(
                    {"action": torch.zeros((1, 1))},
                    batch_size=[1],
                ),
                reward=torch.tensor([reward]),
                terminated=torch.tensor([done]),
                truncated=torch.tensor([False]),
                next_observation=observation,
                info={},
            )
        )
    rollout = DifferentiableRollout(observation, tuple(transitions))

    returns = segmented_discounted_return(rollout, gamma=0.5)

    assert torch.equal(returns, torch.tensor([5.0]))


def test_complete_discounted_return_stops_after_first_done() -> None:
    observation = torch.zeros((1, 1))
    transitions = []
    rewards = torch.tensor([1.0, 100.0, 4.0, 100.0], requires_grad=True)
    for index, reward in enumerate(rewards):
        transitions.append(
            DifferentiableTransition(
                observation=observation,
                policy_output=TensorDict(
                    {"action": torch.zeros((1, 1))},
                    batch_size=[1],
                ),
                reward=reward.unsqueeze(0),
                valid=torch.tensor([index != 1]),
                terminated=torch.tensor([index == 2]),
                truncated=torch.tensor([False]),
                next_observation=observation,
                info={},
            )
        )

    returns = complete_discounted_return(
        DifferentiableRollout(observation, tuple(transitions)),
        gamma=0.5,
    )

    # An invalid reward consumes time but does not end the episode.
    assert torch.equal(returns, torch.tensor([2.0]))
    returns.sum().backward()
    torch.testing.assert_close(rewards.grad, torch.tensor([1.0, 0.0, 0.25, 0.0]))


def test_complete_bootstrap_keeps_value_gradient_and_masks_finished_rows() -> None:
    policy = _make_policy()
    with torch.no_grad():
        policy.actor.weight.fill_(2.0)
    algorithm = APG(APGCfg(device="cpu", gamma=0.5, max_grad_norm=100.0), policy)
    observation = torch.zeros((3, 1))
    transitions = tuple(
        DifferentiableTransition(
            observation=observation,
            policy_output=TensorDict({}, batch_size=[3]),
            reward=policy.actor.weight.sum() * torch.zeros(3),
            terminated=torch.tensor([False, index == 0, False]),
            truncated=torch.tensor([False, False, index == 1]),
            next_observation=observation,
            info={},
        )
        for index in range(2)
    )
    rollout = DifferentiableRollout(observation, transitions)
    terminal_value = policy.actor.weight.sum() * torch.tensor([2.0, 3.0, 4.0])
    # Only the first row bootstraps: .5**2 * (2*w) = 1 at w=2.
    torch.testing.assert_close(
        complete_discounted_return(rollout, 0.5, terminal_value=terminal_value),
        torch.tensor([1.0, 0.0, 0.0]),
    )
    algorithm.begin_update()
    algorithm.accumulate_complete_rollout(rollout, terminal_value=terminal_value)
    # Loss is -(.5**2 * 2*w)/3, hence d(loss)/dw = -1/6.
    torch.testing.assert_close(policy.actor.weight.grad, torch.tensor([[-1.0 / 6.0]]))
    metrics = algorithm.finish_update()
    assert metrics["objective"] == pytest.approx(1.0 / 3.0)


def test_complete_bootstrap_rejects_broadcast_value_rows() -> None:
    rollout = DifferentiableCollector(
        _LinearDifferentiableEnv(), _make_policy(), torch.device("cpu")
    ).collect(2)
    with pytest.raises(ValueError, match="one value per environment"):
        complete_discounted_return(rollout, 0.99, terminal_value=torch.zeros((1, 1)))


@pytest.mark.parametrize(
    ("batch", "normalize", "accumulation", "expected"),
    [
        (1, None, 1.0, 5.0),
        (8, None, 1.0, 5.0),
        (1, None, 0.25, 1.25),
        (1, True, 1.0, 2.5),
        (8, False, 1.0, 5.0),
        (8, True, 0.25, 0.625),
    ],
)
def test_action_clipping_precedes_loss_reductions(
    batch: int, normalize: bool | None, accumulation: float, expected: float
) -> None:
    """At zero action the two per-world adjoints are 4 and 2. Only 4 clips to 3."""
    env = LinearDifferentiableEnv(batch)
    actor = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(actor.weight)
    if normalize is None:
        policy = ActorOnly(1, 1, env.device, actor)
        algo = APG(APGCfg(device="cpu", gamma=1.0, ent_coef=0.0), policy)
    else:
        critic = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(critic.weight)
        policy = ActorCritic(1, 1, env.device, actor, critic)
        algo = APGActorCritic(
            APGActorCriticCfg(
                device="cpu", gamma=1.0, ent_coef=0.0, normalize_return=normalize
            ),
            policy,
        )
    roll = DifferentiableCollector(
        env, policy, env.device, action_adjoint_max_norm=3.0
    ).collect(num_steps=2, deterministic=True)
    algo.begin_update()
    algo.accumulate_complete_rollout(roll, accumulation_scale=accumulation)
    assert (
        roll.action_gradient_stats.metrics()["action_adjoint_clipped_fraction"] == 0.5
    )
    torch.testing.assert_close(actor.weight.grad, torch.tensor([[expected]]))


def test_action_adjoint_clip_is_per_environment_and_overflow_safe() -> None:
    gradient = torch.tensor(
        [[3.0, 4.0], [0.3, 0.4], [2.0e30, 2.0e30], [float("inf"), 0.0]]
    )
    stats = BatchedGradientNormStats("cpu")

    clipped = clip_batched_gradient_norm(gradient, 1.0, stats)

    torch.testing.assert_close(clipped[0], torch.tensor([0.6, 0.8]))
    torch.testing.assert_close(clipped[1], gradient[1])
    torch.testing.assert_close(
        clipped[2],
        torch.full((2,), 2.0**-0.5),
        rtol=1.0e-5,
        atol=1.0e-6,
    )
    torch.testing.assert_close(clipped[3], torch.zeros(2))
    assert torch.isfinite(clipped).all()
    assert stats.rows == 4
    assert stats.finite_rows == 3
    assert stats.clipped_rows == 2
    assert stats.nonfinite_rows == 1
    assert stats.dropped_rows == 1
    # A float32 norm may overflow even though both input elements are usable.
    clipped = clip_batched_gradient_norm(torch.tensor([[3e38, 3e38]]), 1.0, stats)
    torch.testing.assert_close(clipped, torch.full((1, 2), 2.0**-0.5))
    assert stats.dropped_rows == 1


def test_action_adjoint_quantile_clip_bounds_rows_by_batch_quantile() -> None:
    gradient = torch.tensor(
        [[1.0, 0.0], [0.0, 2.0], [3.0, 0.0], [0.0, 40.0], [float("nan"), 0.0]]
    )
    stats = BatchedGradientNormStats("cpu")

    clipped = clip_batched_gradient_norm(gradient, 0.0, stats, quantile=0.5)

    # Usable norms are 1, 2, 3 and 40; the 0.5 quantile rank selects 2.
    torch.testing.assert_close(clipped[:2], gradient[:2])
    torch.testing.assert_close(clipped[2], torch.tensor([2.0, 0.0]))
    torch.testing.assert_close(clipped[3], torch.tensor([0.0, 2.0]))
    torch.testing.assert_close(clipped[4], torch.zeros(2))
    assert stats.clipped_rows == 2
    assert stats.dropped_rows == 1

    # A fixed limit below the quantile still applies.
    clipped = clip_batched_gradient_norm(gradient, 1.5, quantile=0.5)
    torch.testing.assert_close(clipped[3], torch.tensor([0.0, 1.5]))
    # Both limits off leaves the gradient untouched, as before.
    assert clip_batched_gradient_norm(gradient, 0.0) is gradient
    with pytest.raises(ValueError, match="quantile"):
        clip_batched_gradient_norm(gradient, 1.0, quantile=1.0)


def test_action_adjoint_clip_row_loss_scale_decouples_units_and_prevents_underflow() -> (
    None
):
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="row_loss_scale"):
            BatchedGradientNormStats("cpu", row_loss_scale=bad)
        with pytest.raises(ValueError, match="row_loss_scale"):
            clip_batched_gradient_norm(
                torch.ones((2, 2)),
                1.0,
                row_loss_scale=bad,
            )

    scale = 1.0 / 4096.0
    unscaled = torch.tensor([[3.0, 4.0], [0.3, 0.4]])
    scaled_grad = unscaled * scale
    stats = BatchedGradientNormStats("cpu", row_loss_scale=scale)
    clipped = clip_batched_gradient_norm(scaled_grad, 1.0, stats)

    torch.testing.assert_close(clipped[0], torch.tensor([0.6, 0.8]) * scale)
    torch.testing.assert_close(clipped[1], scaled_grad[1])
    metrics = stats.metrics()
    assert metrics["action_adjoint_preclip_mean_norm"] == pytest.approx(2.75)
    assert metrics["action_adjoint_preclip_max_norm"] == pytest.approx(5.0)
    assert metrics["action_adjoint_clipped_fraction"] == pytest.approx(0.5)

    # Explicit keyword overrides stats.row_loss_scale and remains safe when
    # effective_limit / max_abs would underflow float32 subnormals.
    extreme = clip_batched_gradient_norm(
        torch.tensor([[3.0e38, 3.0e38]], dtype=torch.float32),
        1.0,
        row_loss_scale=1.0e-8,
    )
    assert torch.isfinite(extreme).all()
    torch.testing.assert_close(
        extreme,
        torch.full((1, 2), (2.0**-0.5) * 1.0e-8, dtype=torch.float32),
        rtol=1.0e-5,
        atol=1.0e-13,
    )

    # Half-precision gradients keep finite values without dividing by zero.
    fp16 = clip_batched_gradient_norm(
        torch.tensor([[1.0e-4, 0.0]], dtype=torch.float16),
        1.0,
    )
    assert torch.isfinite(fp16).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_action_adjoint_metrics_preserve_python_reduction_across_segments(
    device,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    policy = nn.Linear(1, 1, device=device)
    algorithm = APG(APGCfg(device=device), policy)
    algorithm.begin_update()
    for gradients in (
        [[1e8, 0.0], [float("nan"), 0.0]],
        [[1.0, 0.0], [0.0, 0.0]],
        [[1.0, 0.0], [0.0, 0.0]],
    ):
        stats = BatchedGradientNormStats(device)
        clip_batched_gradient_norm(torch.tensor(gradients, device=device), 10.0, stats)
        rollout = _single_reward_rollout(policy.weight.sum() + policy.bias.sum())
        algorithm.accumulate_segment(
            DifferentiableRollout(
                rollout.initial_observation, rollout.transitions, stats
            )
        )
    metrics = algorithm.finish_update()

    # A device-side FP32 sum would lose both unit contributions after 1e8.
    assert metrics["action_adjoint_preclip_mean_norm"] == (100_000_000 + 1 + 1) / 5
    assert metrics["action_adjoint_preclip_max_norm"] == 100_000_000
    assert metrics["action_adjoint_clipped_fraction"] == 1 / 6
    assert metrics["action_adjoint_nonfinite_fraction"] == 1 / 6
    assert metrics["action_adjoint_dropped_rows"] == 1


def test_complete_rollout_objective_scale_equalizes_sequence_lengths() -> None:
    policy = _make_policy()
    algorithm = APG(APGCfg(device="cpu", max_grad_norm=100.0), policy)
    observation = torch.zeros((4, 1))
    waypoint_counts = torch.tensor([1.0, 2.0, 4.0, 8.0])
    transition = DifferentiableTransition(
        observation=observation,
        policy_output=TensorDict(
            {"action": policy.actor.weight.sum() * torch.ones((4, 1))},
            batch_size=[4],
        ),
        reward=30.0 * waypoint_counts + policy.actor.weight.sum() * 0.0,
        terminated=torch.zeros(4, dtype=torch.bool),
        truncated=torch.zeros(4, dtype=torch.bool),
        next_observation=observation,
        info={},
    )
    rollout = DifferentiableRollout(observation, (transition,))

    algorithm.begin_update()
    algorithm.accumulate_complete_rollout(
        rollout,
        objective_scale=waypoint_counts.reciprocal(),
    )
    metrics = algorithm.finish_update()

    assert metrics["objective"] == pytest.approx(30.0)


def test_apg_skips_gradient_above_preclip_safety_limit() -> None:
    policy = _make_policy()
    algorithm = APG(
        APGCfg(
            device="cpu",
            max_grad_norm=1.0,
            max_grad_norm_before_clip=0.01,
        ),
        policy,
    )
    initial_weight = policy.actor.weight.detach().clone()
    rollout = DifferentiableCollector(
        _LinearDifferentiableEnv(),
        policy,
        torch.device("cpu"),
    ).collect(num_steps=2, deterministic=True)

    metrics = algorithm.update(rollout)

    assert metrics["skipped_update"] == 1.0
    assert metrics["skipped_excessive_gradient"] == 1.0
    assert torch.equal(policy.actor.weight, initial_weight)


@pytest.mark.parametrize("complete", [False, True])
def test_apg_entropy_uses_reward_discount_and_done_reset_semantics(
    complete: bool,
) -> None:
    policy = _make_policy()
    observation = torch.zeros((1, 1))
    transitions = []
    entropy_steps = (
        ((None, False), (2.0, True), (4.0, False))
        if complete
        else ((1.0, True), (2.0, False), (4.0, False))
    )
    for entropy, done in entropy_steps:
        policy_output = TensorDict({"action": torch.zeros((1, 1))}, batch_size=[1])
        if entropy is not None:
            policy_output["entropy"] = torch.tensor([entropy]) + policy.log_std[0]
        transitions.append(
            DifferentiableTransition(
                observation=observation,
                policy_output=policy_output,
                reward=policy.actor.weight.sum().reshape(1) * 0.0,
                terminated=torch.tensor([done]),
                truncated=torch.tensor([False]),
                next_observation=observation,
                info={},
            )
        )
    rollout = DifferentiableRollout(observation, tuple(transitions))
    algorithm = APG(
        APGCfg(device="cpu", gamma=0.5, ent_coef=0.1),
        policy,
    )

    if complete:
        algorithm.begin_update()
        algorithm.accumulate_complete_rollout(rollout)
        metrics = algorithm.finish_update()
    else:
        metrics = algorithm.update(rollout)

    assert metrics["entropy"] == pytest.approx(1.0 if complete else 5.0)
    assert policy.log_std.grad.item() == pytest.approx(-0.05 if complete else -0.25)


def test_apg_gradient_matches_central_finite_difference() -> None:
    env = _LinearDifferentiableEnv()
    policy = _make_policy()
    rollout = DifferentiableCollector(env, policy, env.device).collect(
        num_steps=3,
        deterministic=True,
    )
    objective = segmented_discounted_return(rollout, gamma=0.9).mean()
    analytic_gradient = torch.autograd.grad(objective, policy.actor.weight)[0].item()

    epsilon = 1e-4
    finite_difference = (
        _objective_at(0.25 + epsilon) - _objective_at(0.25 - epsilon)
    ) / (2.0 * epsilon)

    assert analytic_gradient == pytest.approx(finite_difference, rel=2e-3, abs=2e-3)


def test_apg_update_improves_deterministic_objective() -> None:
    env = _LinearDifferentiableEnv()
    policy = _make_policy()
    algorithm = APG(
        APGCfg(
            device="cpu",
            optimizer=OptimizerCfg(learning_rate=0.05),
            gamma=0.9,
            max_grad_norm=100.0,
        ),
        policy,
    )
    collector = DifferentiableCollector(env, policy, env.device)
    initial_objective = _objective_at(policy.actor.weight.detach().item())

    metrics = algorithm.update(collector.collect(num_steps=3, deterministic=True))
    updated_objective = _objective_at(policy.actor.weight.detach().item())

    assert metrics["skipped_update"] == 0.0
    assert metrics["grad_norm"] > 0.0
    assert updated_objective > initial_objective


def test_apg_skips_nonfinite_update_without_changing_policy() -> None:
    env = _NonFiniteRewardEnv()
    policy = _make_policy()
    algorithm = APG(APGCfg(device="cpu"), policy)
    initial_weight = policy.actor.weight.detach().clone()

    metrics = algorithm.update(
        DifferentiableCollector(env, policy, env.device).collect(
            num_steps=1,
            deterministic=True,
        )
    )

    assert metrics["skipped_update"] == 1.0
    assert torch.equal(policy.actor.weight, initial_weight)


def _single_reward_rollout(reward: torch.Tensor) -> DifferentiableRollout:
    observation = reward.detach().reshape(1, 1)
    done = torch.zeros(1, dtype=torch.bool, device=reward.device)
    transition = DifferentiableTransition(
        observation=observation,
        policy_output=TensorDict({}, batch_size=[1], device=reward.device),
        reward=reward.reshape(1),
        terminated=done,
        truncated=done,
        next_observation=observation,
        info={},
    )
    return DifferentiableRollout(observation, (transition,))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_apg_invalid_window_still_backpropagates_and_clears_later_segments(
    device: str,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    policy = nn.Linear(1, 1, device=device, dtype=torch.float64)
    # Preserve float64 reporting precision while checking multiple parameter grads.
    reward_value = 1.0 + 2.0**-40 + 0.125
    with torch.no_grad():
        policy.weight.fill_(1.0 + 2.0**-40)
        policy.bias.fill_(0.125)
    policy.register_parameter(
        "unused", nn.Parameter(torch.zeros((), device=device, dtype=torch.float64))
    )
    initial_parameters = [
        parameter.detach().clone() for parameter in policy.parameters()
    ]
    algorithm = APG(APGCfg(device=device, gamma=1.0), policy)
    backward_calls = 0

    def poison_second_gradient(gradient: torch.Tensor) -> torch.Tensor:
        nonlocal backward_calls
        backward_calls += 1
        return gradient * float("nan") if backward_calls == 2 else gradient

    policy.weight.register_hook(poison_second_gradient)
    algorithm.begin_update()
    for index in range(3):
        rollout = _single_reward_rollout(policy.weight.sum() + policy.bias.sum())
        algorithm.accumulate_segment(rollout)
        assert backward_calls == index + 1
        if index == 0:
            torch.testing.assert_close(
                policy.weight.grad, -torch.ones_like(policy.weight)
            )
        else:
            assert all(parameter.grad is None for parameter in policy.parameters())
    metrics = algorithm.finish_update()

    assert metrics["skipped_update"] == 1.0
    assert metrics["objective"] == 3 * reward_value
    assert metrics["loss"] == -3 * reward_value
    assert metrics["entropy"] == 0.0
    for parameter, initial in zip(policy.parameters(), initial_parameters):
        assert torch.equal(parameter, initial)


@pytest.mark.parametrize("failure", ["loss", "gradient"])
def test_apg_strict_nonfinite_failure_preserves_backward_boundary(failure: str) -> None:
    policy = nn.Linear(1, 1)
    algorithm = APG(APGCfg(device="cpu", skip_nonfinite_updates=False), policy)
    backward_calls = 0

    def invalid_gradient(gradient: torch.Tensor) -> torch.Tensor:
        nonlocal backward_calls
        backward_calls += 1
        return gradient * float("nan")

    handle = policy.weight.register_hook(invalid_gradient)
    reward = policy.weight.sum() + policy.bias.sum()
    if failure == "loss":
        reward = reward * float("nan")
    error = "non-finite loss" if failure == "loss" else "non-finite policy gradient"
    with pytest.raises(FloatingPointError, match=error):
        algorithm.update(_single_reward_rollout(reward))
    assert backward_calls == (failure == "gradient")
    assert all(parameter.grad is None for parameter in policy.parameters())

    handle.remove()
    metrics = algorithm.update(
        _single_reward_rollout(policy.weight.sum() + policy.bias.sum())
    )
    assert metrics["skipped_update"] == 0.0


def test_apg_optimizer_is_configurable() -> None:
    policy = _make_policy()
    algorithm = APG(
        APGCfg(
            device="cpu",
            optimizer=OptimizerCfg(
                name="adamw",
                learning_rate=3e-4,
                kwargs={"weight_decay": 1e-4},
            ),
        ),
        policy,
    )

    assert isinstance(algorithm.optimizer, torch.optim.AdamW)
    assert algorithm.optimizer.defaults["weight_decay"] == pytest.approx(1e-4)


def test_apg_rejects_unknown_optimizer() -> None:
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        APG(
            APGCfg(
                device="cpu",
                optimizer=OptimizerCfg(name="not-an-optimizer"),
            ),
            _make_policy(),
        )


def test_apg_linear_scheduler_decays_on_valid_updates_only() -> None:
    env = _LinearDifferentiableEnv()
    policy = _make_policy()
    algorithm = APG(
        APGCfg(
            device="cpu",
            optimizer=OptimizerCfg(learning_rate=0.1),
            lr_scheduler=LRSchedulerCfg(name="linear"),
            gamma=0.9,
            max_grad_norm=100.0,
        ),
        policy,
    )
    algorithm.bind_schedule(total_updates=4)
    collector = DifferentiableCollector(env, policy, env.device)
    initial_lr = algorithm.current_learning_rate()

    algorithm.update(collector.collect(num_steps=2, deterministic=True))
    after_valid = algorithm.current_learning_rate()
    assert after_valid < initial_lr

    skip_env = _NonFiniteRewardEnv()
    lr_before_skip = algorithm.current_learning_rate()
    skip_metrics = algorithm.update(
        DifferentiableCollector(skip_env, policy, env.device).collect(
            num_steps=1,
            deterministic=True,
        )
    )
    assert skip_metrics["skipped_update"] == 1.0
    assert algorithm.current_learning_rate() == pytest.approx(lr_before_skip)
