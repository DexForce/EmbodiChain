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

"""Tests verifying orthogonal decoupling of BPTT strategies and APG / APG-AC."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from gymnasium.spaces import Box

from embodichain.learning.rl import (
    BPTTStrategy,
    DifferentiableRolloutChunk,
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
    EpisodeBoundaryMode,
    FullBPTTStrategy,
    TruncatedBPTTStrategy,
    build_bptt_strategy,
    get_registered_bptt_strategy_names,
    normalize_rollout_mode,
)
from embodichain.learning.rl.algo import (
    APG,
    APGActorCritic,
    APGActorCriticCfg,
    APGCfg,
    segmented_discounted_return,
)
from embodichain.learning.rl.collector import (
    DifferentiableCollector,
    DifferentiableRollout,
    DifferentiableTransition,
)
from embodichain.learning.rl.policies import ActorCritic, ActorOnly
from embodichain.learning.rl.utils import OptimizerCfg


class _DifferentiableLinearControlEnv:
    """Simple scalar closed-loop differentiable env supporting truncation."""

    def __init__(
        self,
        *,
        num_envs: int = 2,
        max_episode_steps: int = 8,
        dtype: torch.dtype = torch.float32,
        truncate_at_horizon: bool = True,
    ) -> None:
        self.num_envs = num_envs
        self.device = torch.device("cpu")
        self.dtype = dtype
        self.max_episode_steps = max_episode_steps
        self.truncate_at_horizon = truncate_at_horizon
        self.single_observation_space = Box(-1000.0, 1000.0, (1,))
        self.single_action_space = Box(-1000.0, 1000.0, (1,))
        self.reset_calls = 0
        self.detach_calls = 0
        self._state = torch.ones((num_envs, 1), dtype=dtype)
        self._step = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del seed, options
        self.reset_calls += 1
        self._state = torch.ones((self.num_envs, 1), dtype=self.dtype)
        self._step = 0
        return self._state, {}

    def step(
        self,
        action: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, Any],
    ]:
        self._state = self._state + action
        self._step += 1
        reward = -self._state[:, 0].square()
        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        is_truncated = self.truncate_at_horizon and self._step >= self.max_episode_steps
        truncated = torch.full((self.num_envs,), is_truncated, dtype=torch.bool)
        info: dict[str, Any] = {"terminal_observation": self._state}
        if is_truncated:
            self._state = torch.ones((self.num_envs, 1), dtype=self.dtype)
            self._step = 0
        return self._state, reward, terminated, truncated, info

    def detach_state(self) -> torch.Tensor:
        self.detach_calls += 1
        self._state = self._state.detach()
        return self._state

    def close(self) -> None:
        return None


def _build_policy_and_algo(
    algo_name: str,
    *,
    actor_weight: float = 0.25,
    critic_weight: float = -1.5,
    lr: float = 0.05,
    gamma: float = 0.9,
    dtype: torch.dtype = torch.float32,
    normalize_return: bool = True,
) -> tuple[torch.nn.Module, APG]:
    actor = nn.Linear(1, 1, bias=False)
    nn.init.constant_(actor.weight, actor_weight)
    if algo_name == "apg":
        policy: torch.nn.Module = ActorOnly(
            obs_dim=1,
            action_dim=1,
            device=torch.device("cpu"),
            actor=actor,
        ).to(dtype=dtype)
        algo: APG = APG(
            APGCfg(
                device="cpu",
                optimizer=OptimizerCfg(name="sgd", learning_rate=lr),
                gamma=gamma,
                max_grad_norm=1e6,
            ),
            policy,
        )
        return policy, algo
    if algo_name == "apg_actor_critic":
        critic = nn.Linear(1, 1, bias=False)
        nn.init.constant_(critic.weight, critic_weight)
        policy = ActorCritic(
            obs_dim=1,
            action_dim=1,
            device=torch.device("cpu"),
            actor=actor,
            critic=critic,
        ).to(dtype=dtype)
        algo = APGActorCritic(
            APGActorCriticCfg(
                device="cpu",
                optimizer=OptimizerCfg(name="sgd", learning_rate=lr),
                critic_optimizer=OptimizerCfg(name="adam", learning_rate=0.05),
                critic_epochs=2,
                critic_minibatches=1,
                gamma=gamma,
                gae_lambda=0.8,
                max_grad_norm=1e6,
                critic_max_grad_norm=1e6,
                normalize_return=normalize_return,
            ),
            policy,
        )
        return policy, algo
    raise ValueError(f"Unexpected algo_name: {algo_name}")


def _eval_episode_return(policy: torch.nn.Module, horizon: int = 6) -> float:
    env = _DifferentiableLinearControlEnv(num_envs=1, max_episode_steps=horizon)
    collector = DifferentiableCollector(env, policy, env.device)
    collector.reset()
    with torch.no_grad():
        rollout = collector.collect(horizon, deterministic=True)
    return float(rollout.rewards.sum(dim=0).mean().item())


def test_bptt_strategy_registry_and_aliases() -> None:
    names = get_registered_bptt_strategy_names()
    assert "segmented" in names
    assert "complete" in names

    assert normalize_rollout_mode("segmented") == "segmented"
    assert normalize_rollout_mode("truncated_bptt") == "segmented"
    assert normalize_rollout_mode("  Truncated_BPTT ") == "segmented"
    assert normalize_rollout_mode("complete") == "complete"
    assert normalize_rollout_mode("full_bptt") == "complete"

    assert isinstance(build_bptt_strategy("truncated_bptt"), TruncatedBPTTStrategy)
    assert isinstance(build_bptt_strategy("full_bptt"), FullBPTTStrategy)

    with pytest.raises(ValueError, match="Unsupported rollout_mode"):
        build_bptt_strategy("unknown_bptt_mode")


@pytest.mark.parametrize("rollout_mode", ["full_bptt", "truncated_bptt"])
@pytest.mark.parametrize("algo_name", ["apg", "apg_actor_critic"])
def test_2x2_orthogonal_matrix_converges(
    rollout_mode: str,
    algo_name: str,
) -> None:
    """Verify all 4 cells: Full/Truncated BPTT x APG/APG-AC (incl. SHAC)."""
    env = _DifferentiableLinearControlEnv(num_envs=4, max_episode_steps=6)
    policy, algo = _build_policy_and_algo(algo_name, lr=0.05)
    algo.cfg.max_grad_norm = 2.0
    initial_return = _eval_episode_return(policy, horizon=6)
    critic_before = (
        policy.critic.weight.detach().clone()
        if isinstance(algo, APGActorCritic)
        else None
    )

    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode=rollout_mode,
            segment_length=2,
            update_horizon=4 if rollout_mode == "truncated_bptt" else 6,
            gradient_accumulation_steps=2 if rollout_mode == "full_bptt" else 1,
            deterministic_actions=True,
        ),
        env,
        policy,
        algo,
    )
    assert trainer.bptt_strategy.canonical_mode == (
        "complete" if rollout_mode == "full_bptt" else "segmented"
    )

    summary = trainer.train(total_updates=12)
    final_return = _eval_episode_return(policy, horizon=6)

    assert summary["num_updates"] == 12
    assert all(
        entry["train/skipped_update"] == 0.0 for entry in summary["train_history"]
    )
    assert final_return > initial_return
    if rollout_mode == "full_bptt":
        assert env.reset_calls == 24
        assert env.detach_calls == 24
    else:
        assert env.reset_calls == 1
        assert env.detach_calls == 24
    if isinstance(algo, APGActorCritic):
        assert critic_before is not None
        assert not torch.equal(policy.critic.weight, critic_before)
        assert summary["last_train_metrics"]["train/critic_updates"] > 0.0


@pytest.mark.parametrize("rollout_mode", ["full_bptt", "truncated_bptt"])
@pytest.mark.parametrize("algo_name", ["apg", "apg_actor_critic"])
def test_2x2_matrix_gradients_match_finite_difference(
    rollout_mode: str,
    algo_name: str,
) -> None:
    """Check analytical gradients against central finite differences in float64."""
    gamma = 0.9
    w0 = 0.2
    critic_w = 2.0

    def closed_form_objective(weight: float) -> float:
        s1 = 1.0 + weight
        s2 = s1 * (1.0 + weight)
        s3 = s2 * (1.0 + weight)
        if rollout_mode == "full_bptt" and algo_name == "apg":
            # 3-step complete rollout, no bootstrap.
            return -(s1**2) - gamma * (s2**2) - (gamma**2) * (s3**2)
        if rollout_mode == "full_bptt" and algo_name == "apg_actor_critic":
            # 3-step complete rollout + terminal critic value V(s3) = critic_w * s3.
            return (
                -(s1**2)
                - gamma * (s2**2)
                - (gamma**2) * (s3**2)
                + (gamma**3) * critic_w * s3
            )
        if rollout_mode == "truncated_bptt" and algo_name == "apg":
            # 2 segments of length 2 (update_horizon=4), detached at s2,
            # carrying discount gamma**2 into segment 2.
            s2_det = (1.0 + w0) ** 2
            s3_seg2 = s2_det * (1.0 + weight)
            s4_seg2 = s3_seg2 * (1.0 + weight)
            seg1 = -(s1**2) - gamma * (s2**2)
            seg2 = (gamma**2) * (-(s3_seg2**2) - gamma * (s4_seg2**2))
            return seg1 + seg2
        # SHAC: truncated_bptt (segment_length=2) x apg_actor_critic.
        # Segment 1 bootstraps V(s2); Segment 2 starts from detached s2 and
        # bootstraps V(s4_seg2).
        s2_det = (1.0 + w0) ** 2
        s3_seg2 = s2_det * (1.0 + weight)
        s4_seg2 = s3_seg2 * (1.0 + weight)
        seg1 = -(s1**2) - gamma * (s2**2) + (gamma**2) * critic_w * s2
        seg2 = -(s3_seg2**2) - gamma * (s4_seg2**2) + (gamma**2) * critic_w * s4_seg2
        return seg1 + seg2

    env = _DifferentiableLinearControlEnv(
        num_envs=1,
        max_episode_steps=10,
        dtype=torch.float64,
        truncate_at_horizon=False,
    )
    policy, algo = _build_policy_and_algo(
        algo_name,
        actor_weight=w0,
        critic_weight=critic_w,
        lr=0.0,
        gamma=gamma,
        dtype=torch.float64,
        normalize_return=False,
    )
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode=rollout_mode,
            segment_length=2,
            update_horizon=4 if rollout_mode == "truncated_bptt" else 3,
            deterministic_actions=True,
        ),
        env,
        policy,
        algo,
    )
    metrics = trainer.update_once()

    eps = 1e-6
    expected_dloss_dw = -(
        closed_form_objective(w0 + eps) - closed_form_objective(w0 - eps)
    ) / (2.0 * eps)
    assert metrics["objective"] == pytest.approx(closed_form_objective(w0), rel=1e-7)
    assert policy.actor.weight.grad is not None
    assert policy.actor.weight.grad.item() == pytest.approx(expected_dloss_dw, rel=1e-6)


@pytest.mark.parametrize("algo_name", ["apg", "apg_actor_critic"])
@pytest.mark.parametrize(
    "boundary,legacy_method",
    [
        (EpisodeBoundaryMode.RESTART, "accumulate_segment"),
        (EpisodeBoundaryMode.STOP, "accumulate_complete_rollout"),
    ],
)
def test_unified_accumulate_matches_legacy_facades_bit_for_bit(
    algo_name: str,
    boundary: EpisodeBoundaryMode,
    legacy_method: str,
) -> None:
    def run(use_unified: bool) -> tuple[torch.Tensor, dict[str, float]]:
        torch.manual_seed(11)
        env = _DifferentiableLinearControlEnv(
            num_envs=2, max_episode_steps=2, dtype=torch.float64
        )
        policy, algo = _build_policy_and_algo(algo_name, dtype=torch.float64, lr=0.01)
        collector = DifferentiableCollector(env, policy, env.device)
        collector.reset()
        with algo.rollout_context():
            rollout = collector.collect(3, deterministic=True)
        algo.begin_update()
        if use_unified:
            algo.accumulate(
                DifferentiableRolloutChunk(
                    rollout=rollout,
                    episode_boundary=boundary,
                    carry_discount=(boundary is EpisodeBoundaryMode.RESTART),
                )
            )
        else:
            getattr(algo, legacy_method)(rollout)
        grad = policy.actor.weight.grad.detach().clone()
        metrics = algo.finish_update()
        return grad, metrics

    unified_grad, unified_metrics = run(True)
    legacy_grad, legacy_metrics = run(False)

    torch.testing.assert_close(unified_grad, legacy_grad, rtol=0, atol=0)
    for key in ("loss", "objective", "entropy", "grad_norm"):
        assert unified_metrics[key] == pytest.approx(legacy_metrics[key], rel=0, abs=0)


def test_apg_actor_critic_rejects_external_terminal_value() -> None:
    env = _DifferentiableLinearControlEnv(num_envs=1)
    policy, algo = _build_policy_and_algo("apg_actor_critic")
    rollout = DifferentiableCollector(env, policy, env.device).collect(
        2, deterministic=True
    )
    algo.begin_update()
    with pytest.raises(
        ValueError, match="computes terminal values from its own critic"
    ):
        algo.accumulate(
            DifferentiableRolloutChunk(
                rollout=rollout,
                episode_boundary=EpisodeBoundaryMode.RESTART,
                terminal_value=torch.zeros(1),
            )
        )
    algo.cancel_update()


def test_apg_restart_chunk_supports_optional_terminal_value() -> None:
    env = _DifferentiableLinearControlEnv(
        num_envs=2,
        max_episode_steps=10,
        truncate_at_horizon=False,
        dtype=torch.float64,
    )
    policy, algo = _build_policy_and_algo("apg", gamma=0.5, dtype=torch.float64)
    w0 = float(policy.actor.weight.item())
    rollout = DifferentiableCollector(env, policy, env.device).collect(
        2, deterministic=True
    )
    # Mark env 1 as done on the final step so only env 0 bootstraps.
    last = rollout.transitions[-1]
    masked_last = DifferentiableTransition(
        observation=last.observation,
        policy_output=last.policy_output,
        reward=last.reward,
        terminated=torch.tensor([False, True]),
        truncated=last.truncated,
        next_observation=last.next_observation,
        info=last.info,
    )
    masked_rollout = DifferentiableRollout(
        initial_observation=rollout.initial_observation,
        transitions=(*rollout.transitions[:-1], masked_last),
    )

    # Compare against an independent analytical baseline without terminal_value.
    baseline_returns = segmented_discounted_return(masked_rollout, gamma=0.5)
    tv_coeffs = torch.tensor([2.0, 4.0], dtype=torch.float64)
    terminal_value = policy.actor.weight.sum() * tv_coeffs
    expected_objective = float(
        (
            baseline_returns
            + (0.5**2) * torch.tensor([2.0 * w0, 0.0], dtype=torch.float64)
        )
        .mean()
        .item()
    )
    # Analytical d(-objective)/dw = d(-baseline_mean)/dw - (gamma^2 * 2.0) / 2.
    baseline_grad = torch.autograd.grad(
        -baseline_returns.mean(), policy.actor.weight, retain_graph=True
    )[0].item()
    expected_grad = baseline_grad - (0.5**2) * 2.0 / 2.0

    algo.begin_update()
    algo.accumulate(
        DifferentiableRolloutChunk(
            rollout=masked_rollout,
            episode_boundary=EpisodeBoundaryMode.RESTART,
            carry_discount=False,
            terminal_value=terminal_value,
        )
    )
    grad_before_step = float(policy.actor.weight.grad.item())
    metrics = algo.finish_update()
    assert metrics["skipped_update"] == 0.0
    assert metrics["objective"] == pytest.approx(expected_objective, rel=1e-10)
    assert grad_before_step == pytest.approx(expected_grad, rel=1e-10)


@pytest.mark.parametrize(
    "saved_mode,restored_mode,algo_name",
    [
        ("segmented", "truncated_bptt", "apg"),
        ("segmented", "truncated_bptt", "apg_actor_critic"),
        ("complete", "full_bptt", "apg"),
        ("complete", "full_bptt", "apg_actor_critic"),
    ],
)
def test_checkpoint_schema_v2_cross_loads_between_canonical_and_alias_modes(
    tmp_path: Path,
    saved_mode: str,
    restored_mode: str,
    algo_name: str,
) -> None:
    def make_trainer(mode: str) -> DifferentiableTrainer:
        env = _DifferentiableLinearControlEnv(num_envs=2, max_episode_steps=4)
        policy, algo = _build_policy_and_algo(algo_name, lr=0.02)
        return DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode=mode,
                segment_length=2,
                update_horizon=4,
                deterministic_actions=True,
                checkpoint_dir=str(tmp_path / mode),
            ),
            env,
            policy,
            algo,
        )

    torch.manual_seed(5)
    original = make_trainer(saved_mode)
    original.train(total_updates=1)
    ckpt_path = original.save_checkpoint(tmp_path / f"{saved_mode}_{algo_name}.pt")

    restored = make_trainer(restored_mode)
    restored.load_checkpoint(ckpt_path)

    for current in (original, restored):
        current.collector.reset()
        torch.manual_seed(99)
        current.update_once()

    for p_orig, p_rest in zip(
        original.policy.parameters(), restored.policy.parameters(), strict=True
    ):
        torch.testing.assert_close(p_rest, p_orig, rtol=0, atol=0)

    # Switching across distinct canonical modes must still fail validation.
    wrong_mode = "full_bptt" if restored_mode == "truncated_bptt" else "truncated_bptt"
    mismatched = make_trainer(wrong_mode)
    before = deepcopy(mismatched.policy.state_dict())
    with pytest.raises(ValueError, match="trainer_config.rollout_mode"):
        mismatched.load_checkpoint(ckpt_path)
    for key, tensor in before.items():
        torch.testing.assert_close(mismatched.policy.state_dict()[key], tensor)


@pytest.mark.parametrize("algo_name", ["apg", "apg_actor_critic"])
def test_nonfinite_loss_still_invokes_backward_for_tape_release(
    algo_name: str,
) -> None:
    backward_calls = 0

    class _TapeReleaseOp(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, action: torch.Tensor) -> torch.Tensor:
            return action * float("nan")

        @staticmethod
        def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
            nonlocal backward_calls
            backward_calls += 1
            return grad_output

    class _NaNEnv(_DifferentiableLinearControlEnv):
        def step(self, action: torch.Tensor):
            obs, _, terminated, truncated, info = super().step(action)
            reward = _TapeReleaseOp.apply(action).sum(dim=-1)
            return obs, reward, terminated, truncated, info

    env = _NaNEnv(num_envs=1)
    policy, algo = _build_policy_and_algo(algo_name)
    initial_weight = policy.actor.weight.detach().clone()
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="truncated_bptt",
            segment_length=2,
            update_horizon=2,
            deterministic_actions=True,
        ),
        env,
        policy,
        algo,
    )
    metrics = trainer.update_once()
    assert backward_calls == 2
    assert metrics["skipped_update"] == 1.0
    torch.testing.assert_close(policy.actor.weight, initial_weight)


class _CustomTwoPhaseBPTTStrategy(BPTTStrategy):
    """Example third BPTT strategy injected without modifying APG / APG-AC."""

    canonical_mode = "custom_two_phase"
    prefers_update_budget = False

    def __init__(self) -> None:
        self.chunk_lengths: list[int] = []

    def steps_per_update(self, cfg, env, update_horizon: int) -> int:
        del cfg
        return update_horizon * env.num_envs

    def checkpoint_trainer_config(
        self, cfg, env, update_horizon: int
    ) -> dict[str, Any]:
        del env
        return {
            "rollout_mode": self.canonical_mode,
            "deterministic_actions": cfg.deterministic_actions,
            "clip_actions_to_space": cfg.clip_actions_to_space,
            "action_adjoint_max_norm": cfg.action_adjoint_max_norm,
            "update_horizon": update_horizon,
        }

    def run_update(
        self,
        trainer: DifferentiableTrainer,
        *,
        update_steps: int | None = None,
    ) -> tuple[int, dict[str, float]]:
        total = trainer.update_horizon if update_steps is None else update_steps
        first = max(1, total // 2)
        second = max(0, total - first)
        collected = 0
        trainer.algorithm.begin_update()
        try:
            for length in (first, second):
                if length == 0:
                    continue
                self.chunk_lengths.append(length)
                with trainer.algorithm.rollout_context():
                    rollout = trainer.collector.collect(
                        length,
                        deterministic=trainer.cfg.deterministic_actions,
                        on_step_callback=trainer._on_step,
                    )
                chunk = DifferentiableRolloutChunk(
                    rollout=rollout,
                    episode_boundary=EpisodeBoundaryMode.RESTART,
                    carry_discount=True,
                    accumulation_scale=0.5 if second > 0 else 1.0,
                )
                trainer.algorithm.accumulate(chunk)
                trainer._update_observation_normalizer(rollout)
                trainer.collector.detach_state()
                collected += rollout.num_steps
                del chunk, rollout
            return collected, trainer.algorithm.finish_update()
        except Exception:
            trainer.algorithm.cancel_update()
            raise


@pytest.mark.parametrize("algo_name", ["apg", "apg_actor_critic"])
def test_custom_third_bptt_strategy_works_with_both_algorithms(
    tmp_path: Path,
    algo_name: str,
) -> None:
    def make_trainer() -> tuple[DifferentiableTrainer, _CustomTwoPhaseBPTTStrategy]:
        strategy = _CustomTwoPhaseBPTTStrategy()
        env = _DifferentiableLinearControlEnv(num_envs=2, max_episode_steps=6)
        policy, algo = _build_policy_and_algo(algo_name, lr=0.03)
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                segment_length=2,
                update_horizon=4,
                deterministic_actions=True,
                checkpoint_dir=str(tmp_path),
            ),
            env,
            policy,
            algo,
            bptt_strategy=strategy,
        )
        return trainer, strategy

    trainer, strategy = make_trainer()
    summary = trainer.train(total_updates=3)
    assert summary["num_updates"] == 3
    assert strategy.chunk_lengths == [2, 2, 2, 2, 2, 2]
    ckpt_path = trainer.save_checkpoint(tmp_path / f"custom_{algo_name}.pt")

    restored, _ = make_trainer()
    restored.load_checkpoint(ckpt_path)
    assert restored.num_updates == 3
    assert restored.global_step == trainer.global_step
