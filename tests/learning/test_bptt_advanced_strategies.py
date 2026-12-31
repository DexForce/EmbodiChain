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

"""Tests for CheckpointedBPTTStrategy and AdaptiveTruncatedBPTTStrategy (AHAC)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any
import weakref

import pytest
import torch
import torch.nn as nn
from gymnasium.spaces import Box

from embodichain.learning.rl import (
    AdaptiveTruncatedBPTTStrategy,
    CheckpointedBPTTStrategy,
    CheckpointedDifferentiableEnvProtocol,
    DifferentiableRolloutSpec,
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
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
    HybridAPGActorCritic,
    HybridAPGActorCriticCfg,
)
from embodichain.learning.rl.policies import ActorCritic, ActorOnly
from embodichain.learning.rl.utils import OptimizerCfg


class _CheckpointedControlEnv:
    """Multi-env nonlinear differentiable env supporting checkpoint capture/restore."""

    def __init__(
        self,
        *,
        num_envs: int = 3,
        dtype: torch.dtype = torch.float64,
        terminate_env0_at: int | None = None,
        truncate_env1_at: int | None = None,
        transition_weights: bool = False,
    ) -> None:
        self.num_envs = num_envs
        self.device = torch.device("cpu")
        self.dtype = dtype
        self.terminate_env0_at = terminate_env0_at
        self.truncate_env1_at = truncate_env1_at
        self.transition_weights = transition_weights
        self.single_observation_space = Box(-1000.0, 1000.0, (2,))
        self.single_action_space = Box(-1000.0, 1000.0, (2,))
        self._pos = torch.zeros((num_envs, 1), dtype=dtype)
        self._vel = torch.zeros((num_envs, 1), dtype=dtype)
        self._step = 0
        self.detach_calls = 0

    def _obs(self) -> torch.Tensor:
        return torch.cat((self._pos, self._vel), dim=-1)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del seed, options
        base = torch.arange(1, self.num_envs + 1, dtype=self.dtype).unsqueeze(-1) * 0.3
        self._pos = base.clone()
        self._vel = -0.1 * base.clone()
        self._step = 0
        return self._obs(), {}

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
        # Mildly nonlinear coupled dynamics so cross-step state adjoints are nontrivial.
        new_vel = 0.85 * self._vel + 0.25 * action[:, :1] - 0.1 * torch.sin(self._pos)
        new_pos = self._pos + 0.3 * new_vel + 0.05 * action[:, 1:2]
        self._pos = new_pos
        self._vel = new_vel
        self._step += 1

        reward = -(self._pos[:, 0].square() + 0.2 * self._vel[:, 0].square())
        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        if self.terminate_env0_at is not None and self._step == self.terminate_env0_at:
            terminated[0] = True
        if (
            self.truncate_env1_at is not None
            and self.num_envs > 1
            and self._step == self.truncate_env1_at
        ):
            truncated[1] = True

        pre_reset_obs = self._obs()
        info: dict[str, Any] = {"terminal_observation": pre_reset_obs}
        if self.transition_weights:
            info["continuation"] = torch.sigmoid(0.5 - self._pos[:, 0].square())
            # A one-step gap at a block boundary and an invalid suffix.
            # Leave the rewards nonzero so a missed mask is observable.
            for key, step in (("valid", self._step), ("next_valid", self._step + 1)):
                mask = torch.ones_like(terminated)
                mask[0] = step != 3
                mask[-1] = step < 8
                info[key] = mask

        done = terminated | truncated
        if bool(done.any()):
            reset_pos = torch.full_like(self._pos, 5.0)
            reset_vel = torch.zeros_like(self._vel)
            mask = done.unsqueeze(-1)
            self._pos = torch.where(mask, reset_pos, self._pos)
            self._vel = torch.where(mask, reset_vel, self._vel)

        return self._obs(), reward, terminated, truncated, info

    def detach_state(self) -> torch.Tensor:
        self.detach_calls += 1
        self._pos = self._pos.detach()
        self._vel = self._vel.detach()
        return self._obs()

    def capture_checkpoint_state(self) -> tuple[tuple[torch.Tensor, ...], Any]:
        return (self._pos, self._vel), {"step": self._step}

    def restore_checkpoint_state(
        self,
        state_tensors: tuple[torch.Tensor, ...],
        metadata: Any,
    ) -> torch.Tensor:
        self._pos, self._vel = state_tensors
        self._step = int(metadata["step"])
        return self._obs()

    def close(self) -> None:
        return None


class _ScheduledCheckpointedEnv(_CheckpointedControlEnv):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.prepared_indices: list[int] = []

    def prepare_differentiable_rollout(
        self,
        rollout_index: int,
    ) -> DifferentiableRolloutSpec:
        self.prepared_indices.append(rollout_index)
        horizon = 5 if rollout_index % 2 == 0 else 7
        return DifferentiableRolloutSpec(
            num_steps=horizon,
            objective_scale=1.0 / horizon,
            metadata={"horizon": float(horizon)},
        )


class _NonCheckpointableEnv:
    num_envs = 1
    device = torch.device("cpu")
    single_observation_space = Box(-10.0, 10.0, (1,))
    single_action_space = Box(-10.0, 10.0, (1,))

    def reset(self, *, seed=None, options=None):
        del seed, options
        self._s = torch.ones((1, 1))
        return self._s, {}

    def step(self, action):
        self._s = self._s + action
        done = torch.zeros(1, dtype=torch.bool)
        return self._s, -self._s[:, 0].square(), done, done.clone(), {}

    def detach_state(self):
        self._s = self._s.detach()
        return self._s

    def close(self) -> None:
        return None


class _StiffContactEnv:
    """Env with a stiff contact discontinuity signaling bptt_cut / contact_impulse."""

    def __init__(
        self,
        *,
        num_envs: int = 2,
        impact_step: int = 3,
        impact_gain: float = 1.0,
        emit_flag: bool = True,
        emit_impulse: bool = False,
        impulse_value: float = 50.0,
    ) -> None:
        self.num_envs = num_envs
        self.device = torch.device("cpu")
        self.single_observation_space = Box(-1000.0, 1000.0, (1,))
        self.single_action_space = Box(-1000.0, 1000.0, (1,))
        self.impact_step = impact_step
        self.impact_gain = impact_gain
        self.emit_flag = emit_flag
        self.emit_impulse = emit_impulse
        self.impulse_value = impulse_value
        self._state = torch.ones((num_envs, 1))
        self._step = 0
        self.detach_calls = 0

    def reset(self, *, seed=None, options=None):
        del seed, options
        self._state = torch.ones((self.num_envs, 1))
        self._step = 0
        return self._state, {}

    def step(self, action: torch.Tensor):
        self._step += 1
        is_impact = (self._step % self.impact_step) == 0
        # On impact step, amplify sensitivity to previous state (stiff contact).
        if is_impact:
            self._state = (
                self._state * self.impact_gain
                - self._state.detach() * (self.impact_gain - 1.0)
                + action
            )
        else:
            self._state = 0.9 * self._state + 0.2 * action
        reward = -self._state[:, 0].square()
        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        info: dict[str, Any] = {"terminal_observation": self._state}
        if self.emit_flag:
            info["bptt_cut"] = torch.full((self.num_envs,), is_impact, dtype=torch.bool)
        if self.emit_impulse:
            info["contact_impulse"] = torch.full(
                (self.num_envs,),
                self.impulse_value if is_impact else 0.1,
            )
        return self._state, reward, terminated, truncated, info

    def detach_state(self) -> torch.Tensor:
        self.detach_calls += 1
        self._state = self._state.detach()
        return self._state

    def close(self) -> None:
        return None


def _make_policy_and_algo(
    algo_name: str,
    *,
    obs_dim: int = 2,
    act_dim: int = 2,
    dtype: torch.dtype = torch.float64,
    normalize_return: bool = True,
    ent_coef: float = 0.05,
    lr: float = 0.02,
    max_grad_norm: float = 100.0,
    max_grad_norm_before_clip: float = 0.0,
) -> tuple[torch.nn.Module, APG]:
    torch.manual_seed(123)
    actor = nn.Sequential(nn.Linear(obs_dim, 4), nn.Tanh(), nn.Linear(4, act_dim))
    if algo_name == "apg":
        policy: torch.nn.Module = ActorOnly(
            obs_dim, act_dim, torch.device("cpu"), actor=actor
        ).to(dtype=dtype)
        algo: APG = APG(
            APGCfg(
                device="cpu",
                optimizer=OptimizerCfg(name="adam", learning_rate=lr),
                gamma=0.95,
                ent_coef=ent_coef,
                max_grad_norm=max_grad_norm,
                max_grad_norm_before_clip=max_grad_norm_before_clip,
            ),
            policy,
        )
        return policy, algo
    critic = nn.Sequential(nn.Linear(obs_dim, 4), nn.Tanh(), nn.Linear(4, 1))
    policy = ActorCritic(
        obs_dim, act_dim, torch.device("cpu"), actor=actor, critic=critic
    ).to(dtype=dtype)
    algo = APGActorCritic(
        APGActorCriticCfg(
            device="cpu",
            optimizer=OptimizerCfg(name="adam", learning_rate=lr),
            critic_optimizer=OptimizerCfg(name="adam", learning_rate=0.01),
            critic_epochs=2,
            critic_minibatches=2,
            gamma=0.95,
            gae_lambda=0.85,
            ent_coef=ent_coef,
            max_grad_norm=max_grad_norm,
            max_grad_norm_before_clip=max_grad_norm_before_clip,
            critic_max_grad_norm=100.0,
            normalize_return=normalize_return,
        ),
        policy,
    )
    return policy, algo


def test_override_can_promote_an_alias_without_hiding_a_canonical_mode(
    monkeypatch,
) -> None:
    from embodichain.learning.rl import bptt

    for key in ("_BPTT_STRATEGY_REGISTRY", "_BPTT_STRATEGY_ALIASES"):
        monkeypatch.setattr(bptt, key, getattr(bptt, key).copy())

    class Custom(bptt.FullBPTTStrategy):
        canonical_mode = "ahac"

    with pytest.raises(ValueError, match="already registered"):
        bptt.register_bptt_strategy(
            "ahac", Custom, aliases=("complete",), override=True
        )
    assert normalize_rollout_mode("ahac") == "adaptive_truncated_bptt"
    bptt.register_bptt_strategy("ahac", Custom, override=True)
    assert isinstance(build_bptt_strategy("ahac"), Custom)
    assert isinstance(
        build_bptt_strategy("adaptive_truncated_bptt"), AdaptiveTruncatedBPTTStrategy
    )


def test_advanced_strategies_are_registered_with_aliases() -> None:
    from types import SimpleNamespace
    import gymnasium as gym
    from embodichain.learning.rl import (
        AdversarialDRCfg,
        DifferentiationSpec,
        TruncatedBPTTStrategy,
    )

    names = get_registered_bptt_strategy_names()
    assert names == [
        "adaptive_truncated_bptt",
        "checkpointed_bptt",
        "complete",
        "segmented",
    ]
    assert normalize_rollout_mode("checkpointed") == "checkpointed_bptt"
    assert normalize_rollout_mode("ahac") == "adaptive_truncated_bptt"
    assert normalize_rollout_mode("truncated_bptt") == "segmented"
    assert isinstance(build_bptt_strategy("checkpointed"), CheckpointedBPTTStrategy)
    assert isinstance(build_bptt_strategy("ahac"), AdaptiveTruncatedBPTTStrategy)

    eager = build_bptt_strategy("segmented")
    assert isinstance(eager, TruncatedBPTTStrategy)
    assert eager.use_cuda_graph is False

    cg = build_bptt_strategy("segmented", use_cuda_graph=True, warmup_steps=3)
    assert isinstance(cg, TruncatedBPTTStrategy)
    assert cg.use_cuda_graph is True
    assert cg.warmup_steps == 3

    # Eager and CUDA-Graph modes share identical segmented checkpoint semantics.
    cfg_eager = DifferentiableTrainerCfg(
        rollout_mode="segmented", segment_length=8, update_horizon=8
    )
    cfg_cg = DifferentiableTrainerCfg(
        rollout_mode="segmented",
        use_cuda_graph=True,
        segment_length=8,
        update_horizon=8,
    )
    assert eager.checkpoint_trainer_config(
        cfg_eager, SimpleNamespace(), 8
    ) == cg.checkpoint_trainer_config(cfg_cg, SimpleNamespace(), 8)

    # load_state_dict must invalidate captured CUDA graphs on resume.
    assert cg._cuda_graph_runner is not None
    cg._cuda_graph_runner._graph = SimpleNamespace()  # type: ignore[assignment]
    cg._cuda_graph_runner._critic_graph = SimpleNamespace()  # type: ignore[assignment]
    cg.load_state_dict({}, cfg_cg)
    assert cg._cuda_graph_runner._graph is None
    assert cg._cuda_graph_runner._critic_graph is None

    with pytest.raises(ValueError, match="use_cuda_graph=True"):
        TruncatedBPTTStrategy(use_cuda_graph=False, warmup_steps=3)

    with pytest.raises(ValueError, match="update_horizon == segment_length"):
        cg.validate_config(
            DifferentiableTrainerCfg(
                rollout_mode="segmented",
                use_cuda_graph=True,
                segment_length=8,
                update_horizon=16,
            ),
            16,
        )

    with pytest.raises(ValueError, match="adversarial_dr"):
        cg.validate_config(
            DifferentiableTrainerCfg(
                rollout_mode="segmented",
                use_cuda_graph=True,
                segment_length=8,
                update_horizon=8,
                adversarial_dr=AdversarialDRCfg(enabled=True),
            ),
            8,
        )
    cpu_env = SimpleNamespace(
        device=torch.device("cpu"),
        capture_checkpoint_state=lambda: ((), {}),
        restore_checkpoint_state=lambda t, m: None,
        single_observation_space=gym.spaces.Box(-1.0, 1.0, shape=(4,)),
    )
    with pytest.raises(ValueError, match="CUDA"):
        cg.validate_env(cpu_env)
    no_replay_env = SimpleNamespace(
        device=torch.device("cuda:0"),
        capture_checkpoint_state=lambda: ((), {}),
        restore_checkpoint_state=lambda t, m: None,
        differentiation_spec=DifferentiationSpec(
            "dynamics", "same_step", 0.01, checkpoint_replay=False
        ),
        single_observation_space=gym.spaces.Box(-1.0, 1.0, shape=(4,)),
    )
    with pytest.raises(ValueError, match="checkpoint_replay"):
        cg.validate_env(no_replay_env)
    dict_obs_env = SimpleNamespace(
        device=torch.device("cuda:0"),
        capture_checkpoint_state=lambda: ((), {}),
        restore_checkpoint_state=lambda t, m: None,
        differentiation_spec=DifferentiationSpec(
            "dynamics", "same_step", 0.01, checkpoint_replay=True
        ),
        single_observation_space=gym.spaces.Dict(
            {"a": gym.spaces.Box(-1.0, 1.0, shape=(4,))}
        ),
    )
    with pytest.raises(ValueError, match="1-D Box"):
        cg.validate_env(dict_obs_env)

    # Unsupported strategies fail fast when use_cuda_graph=True is requested.
    env = _CheckpointedControlEnv(num_envs=2, dtype=torch.float32)
    policy, algo = _make_policy_and_algo("apg", dtype=torch.float32)
    with pytest.raises(ValueError, match="does not support use_cuda_graph=True"):
        DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="complete",
                use_cuda_graph=True,
                segment_length=4,
                update_horizon=4,
            ),
            env,
            policy,
            algo,
        )
    with pytest.raises(ValueError, match="Conflicting use_cuda_graph"):
        DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="segmented",
                use_cuda_graph=True,
                bptt_options={"use_cuda_graph": False},
                segment_length=4,
                update_horizon=4,
            ),
            env,
            policy,
            algo,
        )


@pytest.mark.parametrize("algo_name", ["apg", "apg_actor_critic"])
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("normalize_obs", [False, True])
def test_checkpointed_bptt_matches_full_bptt_to_machine_precision(
    algo_name: str,
    deterministic: bool,
    normalize_obs: bool,
) -> None:
    """Verify exact gradient, actor, critic, and normalizer parity across 2 updates."""

    def run(mode: str):
        env = _CheckpointedControlEnv(
            num_envs=3,
            dtype=torch.float64,
            terminate_env0_at=4,
            truncate_env1_at=6,
            transition_weights=True,
        )
        assert isinstance(env, CheckpointedDifferentiableEnvProtocol)
        policy, algo = _make_policy_and_algo(
            algo_name,
            dtype=torch.float64,
            normalize_return=True,
            ent_coef=0.05,
        )
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode=mode,
                segment_length=3,
                update_horizon=10,
                gradient_accumulation_steps=2,
                deterministic_actions=deterministic,
                normalize_observations=normalize_obs,
                rollout_seed=7,
            ),
            env,
            policy,
            algo,
        )
        torch.manual_seed(2026)
        m1 = trainer.update_once()
        m2 = trainer.update_once()
        return trainer, (m1, m2)

    full_trainer, full_metrics = run("full_bptt")
    ckpt_trainer, ckpt_metrics = run("checkpointed_bptt")

    assert ckpt_metrics[0]["bptt_checkpoint_blocks"] == 8.0
    assert ckpt_trainer.global_step == full_trainer.global_step == 120
    assert ckpt_trainer.num_updates == full_trainer.num_updates == 2

    for fm, cm in zip(full_metrics, ckpt_metrics, strict=True):
        for key in ("loss", "objective", "entropy", "grad_norm"):
            assert cm[key] == pytest.approx(fm[key], rel=1e-10, abs=1e-10)
        if algo_name == "apg_actor_critic":
            for key in ("critic_loss", "critic_target_mean", "critic_weight_mean"):
                assert cm[key] == pytest.approx(fm[key], rel=1e-10, abs=1e-10)

    for p_full, p_ckpt in zip(
        full_trainer.policy.parameters(),
        ckpt_trainer.policy.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(p_ckpt, p_full, rtol=1e-10, atol=1e-10)

    if normalize_obs:
        assert full_trainer.observation_normalizer is not None
        assert ckpt_trainer.observation_normalizer is not None
        torch.testing.assert_close(
            ckpt_trainer.observation_normalizer.mean,
            full_trainer.observation_normalizer.mean,
            rtol=1e-10,
            atol=1e-10,
        )
        assert (
            ckpt_trainer.observation_normalizer.count
            == full_trainer.observation_normalizer.count
        )
    assert list(ckpt_trainer.ret_window) == list(full_trainer.ret_window)
    assert list(ckpt_trainer.len_window) == list(full_trainer.len_window)


@pytest.mark.parametrize("algo_name", ["apg", "apg_actor_critic"])
def test_checkpointed_bptt_sparse_terminal_reward_without_entropy_matches_full_bptt(
    algo_name: str,
) -> None:
    """Zero detached block-0 reward + missing entropy still backpropagates boundary adjoints."""

    class _TerminalRewardOnlyEnv(_CheckpointedControlEnv):
        def step(self, action: torch.Tensor):
            obs, reward, term, trunc, info = super().step(action)
            if self._step < 4:
                reward = torch.zeros(self.num_envs, dtype=self.dtype)
            return obs, reward, term, trunc, info

    class _NoEntropyActorOnly(ActorOnly):
        def get_action(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
            out = super().get_action(*args, **kwargs)
            out.pop("entropy", None)
            return out

    class _NoEntropyActorCritic(ActorCritic):
        def get_action(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
            out = super().get_action(*args, **kwargs)
            out.pop("entropy", None)
            return out

    def run(mode: str):
        torch.manual_seed(31)
        env = _TerminalRewardOnlyEnv(num_envs=2, dtype=torch.float64)
        actor = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 2))
        if algo_name == "apg":
            policy: torch.nn.Module = _NoEntropyActorOnly(
                2, 2, torch.device("cpu"), actor=actor
            ).to(dtype=torch.float64)
            algo: APG = APG(
                APGCfg(
                    device="cpu",
                    optimizer=OptimizerCfg(name="sgd", learning_rate=0.05),
                    gamma=0.95,
                    ent_coef=0.05,
                    max_grad_norm=100.0,
                ),
                policy,
            )
        else:
            critic = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))
            policy = _NoEntropyActorCritic(
                2, 2, torch.device("cpu"), actor=actor, critic=critic
            ).to(dtype=torch.float64)
            algo = APGActorCritic(
                APGActorCriticCfg(
                    device="cpu",
                    optimizer=OptimizerCfg(name="sgd", learning_rate=0.05),
                    critic_optimizer=OptimizerCfg(name="adam", learning_rate=0.01),
                    critic_epochs=1,
                    critic_minibatches=1,
                    gamma=0.95,
                    ent_coef=0.05,
                    max_grad_norm=100.0,
                    critic_max_grad_norm=100.0,
                ),
                policy,
            )
        before = [p.detach().clone() for p in policy.actor.parameters()]
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode=mode,
                segment_length=2,
                update_horizon=4,
                deterministic_actions=True,
            ),
            env,
            policy,
            algo,
        )
        metrics = trainer.update_once()
        after = [p.detach().clone() for p in policy.actor.parameters()]
        return metrics, before, after

    m_full, before_full, after_full = run("complete")
    m_ckpt, _, after_ckpt = run("checkpointed_bptt")
    assert m_full["skipped_update"] == 0.0
    assert m_ckpt["skipped_update"] == 0.0
    assert m_ckpt["grad_norm"] > 0.0
    assert m_ckpt["grad_norm"] == pytest.approx(
        m_full["grad_norm"], rel=1e-10, abs=1e-10
    )
    assert any(
        not torch.equal(b, a) for b, a in zip(before_full, after_ckpt, strict=True)
    )
    for pf, pc in zip(after_full, after_ckpt, strict=True):
        torch.testing.assert_close(pc, pf, rtol=1e-10, atol=1e-10)


def test_checkpointed_bptt_critic_obs_normalizer_matches_full_bptt() -> None:
    """Multi-block critic_obs_normalizer updates match complete BPTT across done/valid masks."""

    def run(mode: str):
        torch.manual_seed(123)
        env = _CheckpointedControlEnv(
            num_envs=3,
            dtype=torch.float64,
            terminate_env0_at=4,
            truncate_env1_at=6,
            transition_weights=True,
        )
        actor = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 2))
        critic = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))
        policy = ActorCritic(
            2,
            2,
            torch.device("cpu"),
            actor=actor,
            critic=critic,
            critic_obs_normalization=True,
        ).to(dtype=torch.float64)
        policy.update_critic_normalization = policy.critic_obs_normalizer.update  # type: ignore[attr-defined]
        algo = APGActorCritic(
            APGActorCriticCfg(
                device="cpu",
                optimizer=OptimizerCfg(name="adam", learning_rate=0.02),
                critic_optimizer=OptimizerCfg(name="adam", learning_rate=0.01),
                critic_epochs=2,
                critic_minibatches=2,
                gamma=0.95,
                gae_lambda=0.85,
                max_grad_norm=100.0,
                critic_max_grad_norm=100.0,
                update_critic_normalization=True,
            ),
            policy,
        )
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode=mode,
                segment_length=3,
                update_horizon=10,
                gradient_accumulation_steps=2,
                deterministic_actions=True,
                rollout_seed=7,
            ),
            env,
            policy,
            algo,
        )
        torch.manual_seed(2026)
        metrics = (trainer.update_once(), trainer.update_once())
        return policy, metrics

    full_policy, full_metrics = run("complete")
    ckpt_policy, ckpt_metrics = run("checkpointed_bptt")
    assert int(ckpt_policy.critic_obs_normalizer.count) > 0
    assert int(ckpt_policy.critic_obs_normalizer.count) == int(
        full_policy.critic_obs_normalizer.count
    )
    torch.testing.assert_close(
        ckpt_policy.critic_obs_normalizer.mean,
        full_policy.critic_obs_normalizer.mean,
        rtol=1e-10,
        atol=1e-10,
    )
    torch.testing.assert_close(
        ckpt_policy.critic_obs_normalizer.variance,
        full_policy.critic_obs_normalizer.variance,
        rtol=1e-10,
        atol=1e-10,
    )
    for fm, cm in zip(full_metrics, ckpt_metrics, strict=True):
        for key in ("loss", "grad_norm", "critic_loss"):
            assert cm[key] == pytest.approx(fm[key], rel=1e-10, abs=1e-10)
    for pf, pc in zip(full_policy.parameters(), ckpt_policy.parameters(), strict=True):
        torch.testing.assert_close(pc, pf, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("algo_name", ["apg", "apg_actor_critic"])
def test_checkpointed_bptt_caps_live_graph_length_and_releases_rollouts(
    monkeypatch: pytest.MonkeyPatch,
    algo_name: str,
) -> None:
    env = _CheckpointedControlEnv(num_envs=2, dtype=torch.float32)
    policy, algo = _make_policy_and_algo(algo_name, dtype=torch.float32)
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="checkpointed_bptt",
            segment_length=3,
            update_horizon=12,
            deterministic_actions=True,
        ),
        env,
        policy,
        algo,
    )
    refs: list[weakref.ReferenceType[Any]] = []
    observed_chunk_lengths: list[int] = []
    orig_collect = trainer.collector.collect
    orig_finish = algo.finish_update

    def tracked_collect(num_steps: int, *args: Any, **kwargs: Any):
        assert all(ref() is None for ref in refs)
        observed_chunk_lengths.append(num_steps)
        rollout = orig_collect(num_steps, *args, **kwargs)
        refs.append(weakref.ref(rollout))
        return rollout

    def tracked_finish():
        assert all(ref() is None for ref in refs)
        if isinstance(algo, APGActorCritic):
            # No replay chunk may be retained alongside the fitting tensors.
            refs.extend(
                weakref.ref(value)
                for batch in algo._critic_batches
                for value in (batch.inputs, batch.successors)
            )
            hook_calls = 0

            def check_released(*args):
                nonlocal hook_calls
                hook_calls += 1
                assert all(ref() is None for ref in refs)

            algo.critic_optimizer.register_step_pre_hook(check_released)
            result = orig_finish()
            assert hook_calls > 0
            return result
        return orig_finish()

    monkeypatch.setattr(trainer.collector, "collect", tracked_collect)
    monkeypatch.setattr(algo, "finish_update", tracked_finish)
    trainer.update_once()

    assert len(observed_chunk_lengths) == 8
    assert max(observed_chunk_lengths) == 3


@pytest.mark.parametrize("kind", ["batchnorm", "spectral_norm"])
def test_replay_restores_each_blocks_policy_buffers(kind: str) -> None:
    def train(mode):
        torch.manual_seed(7)
        actor = (
            nn.Sequential(nn.BatchNorm1d(2), nn.Linear(2, 2))
            if kind == "batchnorm"
            else nn.utils.spectral_norm(nn.Linear(2, 2))
        )
        policy = ActorOnly(2, 2, torch.device("cpu"), actor=actor).double()
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode=mode,
                update_horizon=5,
                segment_length=2,
                deterministic_actions=True,
            ),
            _CheckpointedControlEnv(),
            policy,
            APG(APGCfg(device="cpu", gamma=0.95), policy),
        )
        metrics = trainer.update_once()
        return (
            metrics,
            actor.state_dict(),
            actor.eval()(torch.ones(3, 2, dtype=torch.double)),
        )

    full, replay = train("complete"), train("checkpointed")
    for key in ("objective", "grad_norm"):
        assert replay[0][key] == pytest.approx(full[0][key], abs=1e-10)
    torch.testing.assert_close(replay[1:], full[1:], atol=1e-9, rtol=1e-9)


def test_checkpointed_bptt_rejects_non_checkpointable_env() -> None:
    env = _NonCheckpointableEnv()
    policy, algo = _make_policy_and_algo(
        "apg", obs_dim=1, act_dim=1, dtype=torch.float32
    )
    with pytest.raises(TypeError, match="CheckpointedDifferentiableEnvProtocol"):
        DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="checkpointed_bptt",
                segment_length=2,
                update_horizon=6,
            ),
            env,
            policy,
            algo,
        )


def test_checkpointed_bptt_supports_scheduled_env_and_checkpoint_resume(
    tmp_path: Path,
) -> None:
    def build():
        env = _ScheduledCheckpointedEnv(num_envs=2, dtype=torch.float64)
        policy, algo = _make_policy_and_algo("apg_actor_critic", dtype=torch.float64)
        return DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="checkpointed_bptt",
                segment_length=3,
                update_horizon=5,
                gradient_accumulation_steps=2,
                deterministic_actions=True,
                checkpoint_dir=str(tmp_path),
            ),
            env,
            policy,
            algo,
        )

    orig = build()
    orig.train(total_updates=1)
    assert orig.env.prepared_indices == [0, 1]
    assert orig.global_step == (5 + 7) * 2
    ckpt_path = orig.save_checkpoint(tmp_path / "ckpt_bptt.pt")
    orig.train(total_updates=2)

    restored = build()
    restored.load_checkpoint(ckpt_path)
    restored.train(total_updates=2)
    assert restored.global_step == orig.global_step
    for p1, p2 in zip(
        orig.policy.parameters(), restored.policy.parameters(), strict=True
    ):
        torch.testing.assert_close(p2, p1, rtol=0, atol=0)


@pytest.mark.parametrize("algo_name", ["apg", "apg_actor_critic"])
def test_ahac_cuts_chunks_on_contact_flag_and_impulse_threshold(
    algo_name: str,
) -> None:
    env_flag = _StiffContactEnv(impact_step=3, emit_flag=True, emit_impulse=False)
    policy, algo = _make_policy_and_algo(
        algo_name, obs_dim=1, act_dim=1, dtype=torch.float32
    )
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="ahac",
            segment_length=6,
            update_horizon=9,
            deterministic_actions=True,
        ),
        env_flag,
        policy,
        algo,
        bptt_strategy=AdaptiveTruncatedBPTTStrategy(min_segment_length=2),
    )
    metrics = trainer.update_once()
    assert metrics["bptt_event_cuts"] == 3.0
    assert metrics["bptt_num_chunks"] == 3.0
    assert metrics["bptt_mean_chunk_length"] == pytest.approx(3.0)
    assert env_flag.detach_calls == 3

    env_imp = _StiffContactEnv(
        impact_step=2, emit_flag=False, emit_impulse=True, impulse_value=25.0
    )
    policy2, algo2 = _make_policy_and_algo(
        algo_name, obs_dim=1, act_dim=1, dtype=torch.float32
    )
    trainer2 = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="adaptive_truncated_bptt",
            segment_length=6,
            update_horizon=6,
            deterministic_actions=True,
        ),
        env_imp,
        policy2,
        algo2,
        bptt_strategy=AdaptiveTruncatedBPTTStrategy(
            min_segment_length=1,
            contact_threshold=10.0,
        ),
    )
    metrics2 = trainer2.update_once()
    assert metrics2["bptt_event_cuts"] == 3.0
    assert metrics2["bptt_num_chunks"] == 3.0
    assert metrics2["bptt_mean_chunk_length"] == pytest.approx(2.0)

    # Verify min_segment_length suppresses earlier step-1 contact cuts until step 2.
    env_early = _StiffContactEnv(impact_step=1, emit_flag=True, emit_impulse=False)
    policy3, algo3 = _make_policy_and_algo(
        algo_name, obs_dim=1, act_dim=1, dtype=torch.float32
    )
    trainer3 = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="ahac",
            segment_length=6,
            update_horizon=6,
            deterministic_actions=True,
        ),
        env_early,
        policy3,
        algo3,
        bptt_strategy=AdaptiveTruncatedBPTTStrategy(min_segment_length=2),
    )
    metrics3 = trainer3.update_once()
    assert metrics3["bptt_event_cuts"] == 3.0
    assert metrics3["bptt_num_chunks"] == 3.0
    assert metrics3["bptt_mean_chunk_length"] == pytest.approx(2.0)


@pytest.mark.parametrize("impulse", [torch.tensor([float("nan"), 100.0]), float("nan")])
def test_ahac_cuts_on_undefined_impulses(impulse) -> None:
    class Contact(_StiffContactEnv):
        def step(self, action):
            result = super().step(action)
            if self._step == 2:
                result[-1]["contact_impulse"] = impulse
            return result

    policy, algo = _make_policy_and_algo(
        "apg", obs_dim=1, act_dim=1, dtype=torch.float32
    )
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="ahac",
            segment_length=4,
            bptt_options={"contact_threshold": 10.0},
        ),
        Contact(emit_flag=False),
        policy,
        algo,
    )
    metrics = trainer.update_once()
    assert metrics["bptt_event_cuts"] == 1
    assert metrics["bptt_num_chunks"] == 2


@pytest.mark.parametrize("algo_name", ["apg", "apg_actor_critic"])
@pytest.mark.parametrize("bad_rows", [1, 2])
def test_ahac_drops_only_invalid_adjoint_rows(
    algo_name: str, bad_rows: int, tmp_path: Path
) -> None:
    class Contact(_StiffContactEnv):
        bad = False

        def step(self, action):
            if self.bad:
                action = action.clone()
                action.register_hook(
                    lambda g: torch.cat(
                        (torch.full_like(g[:bad_rows], torch.nan), g[bad_rows:])
                    )
                )
            return super().step(action)

    env = Contact(impact_step=99, emit_flag=False)
    policy, algo = _make_policy_and_algo(
        algo_name, obs_dim=1, act_dim=1, dtype=torch.float32, ent_coef=0.0
    )
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="ahac",
            segment_length=4,
            action_adjoint_max_norm=1e4,
            deterministic_actions=True,
        ),
        env,
        policy,
        algo,
    )
    trainer.update_once()  # populate Adam momentum
    before = nn.utils.parameters_to_vector(policy.actor.parameters()).detach()
    env.bad = True
    metrics = trainer.update_once()
    after = nn.utils.parameters_to_vector(policy.actor.parameters()).detach()
    assert metrics["action_adjoint_nonfinite_fraction"] == bad_rows / 2
    assert metrics["bptt_current_segment_length"] == 2
    assert metrics["skipped_update"] == (bad_rows == 2)
    assert torch.equal(before, after) == (bad_rows == 2)
    assert (trainer.global_step, trainer.num_updates) == (16, 2)
    if bad_rows == 2:
        path = trainer.save_checkpoint(tmp_path / "skipped.pt")
        env.bad = False
        trainer.update_once()
        trainer.load_checkpoint(path)
        assert trainer.get_summary()["num_successful_updates"] == 1
        assert trainer.get_summary()["num_skipped_updates"] == 1
        env.bad = True
        algo.cfg.skip_nonfinite_updates = False
        with pytest.raises(FloatingPointError, match="non-finite action adjoints"):
            trainer.update_once()


def test_ahac_avoids_stiff_contact_gradient_explosion_vs_fixed_tbptt() -> None:
    """Cutting right before/at stiff contact prevents Jacobian explosion across steps."""

    def build(use_ahac: bool) -> DifferentiableTrainer:
        env = _StiffContactEnv(
            num_envs=2, impact_step=2, impact_gain=25.0, emit_flag=True
        )
        policy, algo = _make_policy_and_algo(
            "apg_actor_critic",
            obs_dim=1,
            act_dim=1,
            dtype=torch.float32,
            max_grad_norm=10.0,
            max_grad_norm_before_clip=200.0,
        )
        return DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="ahac" if use_ahac else "truncated_bptt",
                segment_length=6,
                update_horizon=6,
                deterministic_actions=True,
            ),
            env,
            policy,
            algo,
        )

    fixed_metrics = build(use_ahac=False).update_once()
    ahac_metrics = build(use_ahac=True).update_once()

    assert fixed_metrics["skipped_update"] == 1.0
    assert fixed_metrics["skipped_excessive_gradient"] == 1.0
    assert ahac_metrics["bptt_event_cuts"] == 3.0
    assert ahac_metrics["skipped_update"] == 0.0
    assert ahac_metrics["critic_updates"] > 0.0


def test_ahac_closed_loop_horizon_shrinks_on_instability_and_recovers(
    tmp_path: Path,
) -> None:
    env = _StiffContactEnv(impact_step=99, emit_flag=False)
    policy, algo = _make_policy_and_algo(
        "apg_actor_critic",
        obs_dim=1,
        act_dim=1,
        dtype=torch.float32,
        max_grad_norm=10.0,
        max_grad_norm_before_clip=1e-6,
    )
    strategy = AdaptiveTruncatedBPTTStrategy(
        min_segment_length=2,
        shrink_factor=0.5,
        growth_step=1,
    )
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="ahac",
            segment_length=8,
            update_horizon=8,
            deterministic_actions=True,
            checkpoint_dir=str(tmp_path),
        ),
        env,
        policy,
        algo,
        bptt_strategy=strategy,
    )

    m1 = trainer.update_once()
    assert m1["skipped_update"] == 1.0
    assert strategy.current_segment_length == 4
    assert m1["bptt_current_segment_length"] == 4.0

    algo.cfg.max_grad_norm_before_clip = 0.0
    m2 = trainer.update_once()
    assert m2["skipped_update"] == 0.0
    assert m2["bptt_num_chunks"] == 2.0
    assert strategy.current_segment_length == 5
    assert m2["bptt_current_segment_length"] == 5.0

    ckpt = trainer.save_checkpoint(tmp_path / "ahac.pt")
    env2 = _StiffContactEnv(impact_step=99, emit_flag=False)
    policy2, algo2 = _make_policy_and_algo(
        "apg_actor_critic",
        obs_dim=1,
        act_dim=1,
        dtype=torch.float32,
        max_grad_norm=10.0,
    )
    restored = DifferentiableTrainer(
        trainer.cfg,
        env2,
        policy2,
        algo2,
        bptt_strategy=AdaptiveTruncatedBPTTStrategy(min_segment_length=2),
    )
    restored.load_checkpoint(ckpt)
    assert restored.num_updates == 2
    assert restored.bptt_strategy.current_segment_length == 5
    resumed = restored.update_once()
    assert resumed["bptt_num_chunks"] == 2
    assert resumed["bptt_current_segment_length"] == 6

    for key, changed in {
        "min_segment_length": 3,
        "contact_metric_key": "force",
        "shrink_factor": 0.25,
        "growth_step": 2,
        "max_clipped_fraction": 0.1,
    }.items():
        options = {"min_segment_length": 2, key: changed}
        mismatched = DifferentiableTrainer(
            trainer.cfg,
            env2,
            policy2,
            algo2,
            bptt_strategy=AdaptiveTruncatedBPTTStrategy(**options),
        )
        with pytest.raises(ValueError, match=rf"trainer_config\.{key}"):
            mismatched.load_checkpoint(ckpt)


def test_ahac_actor_critic_shrink_and_contact_cut_do_not_amplify_gradients() -> None:
    """Shrinking horizon or cutting on contacts must not inflate APG-AC gradients."""

    class _ConstantDynamicsCutEnv(_StiffContactEnv):
        def __init__(self, *, cut_step: int | None = None) -> None:
            super().__init__(
                num_envs=4, impact_step=99, impact_gain=1.0, emit_flag=False
            )
            self._cut_step = cut_step

        def step(self, action: torch.Tensor):
            obs, reward, term, trunc, info = super().step(action)
            if self._cut_step is not None:
                info["bptt_cut"] = torch.full(
                    (self.num_envs,), self._step == self._cut_step, dtype=torch.bool
                )
            return obs, reward, term, trunc, info

    def run_ahac(
        cap: int, *, cut_step: int | None = None
    ) -> tuple[float, float, float]:
        torch.manual_seed(0)
        env = _ConstantDynamicsCutEnv(cut_step=cut_step)
        actor = nn.Linear(1, 1, bias=False)
        critic = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            actor.weight.fill_(0.2)
            critic.weight.fill_(-5.0)
        policy = ActorCritic(1, 1, env.device, actor=actor, critic=critic)
        algo = APGActorCritic(
            APGActorCriticCfg(
                device="cpu",
                gamma=0.99,
                normalize_return=True,
                critic_epochs=1,
                critic_minibatches=1,
            ),
            policy,
        )
        strategy = AdaptiveTruncatedBPTTStrategy(min_segment_length=1)
        strategy._current_segment_length = cap
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="ahac",
                segment_length=16,
                update_horizon=16,
                deterministic_actions=True,
            ),
            env,
            policy,
            algo,
            bptt_strategy=strategy,
        )
        metrics = trainer.update_once()
        return metrics["objective"], metrics["grad_norm"], metrics["bptt_event_cuts"]

    obj_16, grad_16, _ = run_ahac(16)
    obj_4, grad_4, _ = run_ahac(4)
    obj_1, grad_1, _ = run_ahac(1)
    assert abs(obj_1) < 2.0 * abs(obj_16)
    assert grad_16 * 0.25 <= grad_4 <= grad_16 * 1.15
    assert grad_16 * 0.1 <= grad_1 <= grad_16 * 1.15

    # Contact cut at step 1 -> chunk lengths 1 and 15 on the exact same trajectory.
    obj_cut, grad_cut, cuts = run_ahac(16, cut_step=1)
    assert cuts == 1.0
    assert abs(obj_cut) < 2.0 * abs(obj_16)
    assert grad_16 * 0.5 <= grad_cut <= grad_16 * 1.15

    # Independent 2-parameter oracle: obs=[1,0] on step 1, [0,1] on steps 2..16,
    # reward = action, critic = 0, gamma = 1, normalize_return = True.
    # True gradient is (-1/16, -15/16) regardless of shrink cap or [1, 15] contact cut,
    # and entropy gradients + logged loss consistency must stay invariant too.
    class _TwoRegimeCutEnv:
        num_envs = 2
        device = torch.device("cpu")
        single_observation_space = Box(-10.0, 10.0, (2,))
        single_action_space = Box(-10.0, 10.0, (1,))

        def __init__(self, *, cut_step: int | None = None) -> None:
            self._cut_step = cut_step
            self._step = 0

        def _obs(self) -> torch.Tensor:
            vec = [1.0, 0.0] if self._step == 0 else [0.0, 1.0]
            return (
                torch.tensor(vec, dtype=torch.float64).expand(self.num_envs, 2).clone()
            )

        def reset(self, *, seed=None, options=None):
            del seed, options
            self._step = 0
            return self._obs(), {}

        def step(self, action: torch.Tensor):
            self._step += 1
            reward = action[:, 0]
            done = torch.zeros(self.num_envs, dtype=torch.bool)
            obs = self._obs()
            info: dict[str, Any] = {"terminal_observation": obs}
            if self._cut_step is not None:
                info["bptt_cut"] = torch.full(
                    (self.num_envs,), self._step == self._cut_step, dtype=torch.bool
                )
            return obs, reward, done, done.clone(), info

        def detach_state(self) -> torch.Tensor:
            return self._obs()

        def close(self) -> None:
            return None

    def run_oracle(
        cap: int,
        *,
        cut_step: int | None = None,
        ent_coef: float = 0.0,
        deterministic: bool = True,
    ) -> tuple[torch.Tensor, float | None, dict[str, float]]:
        torch.manual_seed(17)
        env = _TwoRegimeCutEnv(cut_step=cut_step)
        actor = nn.Linear(2, 1, bias=False)
        critic = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            actor.weight.copy_(torch.tensor([[0.3, -0.4]]))
            critic.weight.zero_()
        policy = ActorCritic(2, 1, env.device, actor=actor, critic=critic).to(
            dtype=torch.float64
        )
        algo = APGActorCritic(
            APGActorCriticCfg(
                device="cpu",
                optimizer=OptimizerCfg(name="sgd", learning_rate=0.0),
                gamma=1.0,
                ent_coef=ent_coef,
                normalize_return=True,
                critic_epochs=1,
                critic_minibatches=1,
                max_grad_norm=1e6,
            ),
            policy,
        )
        strategy = AdaptiveTruncatedBPTTStrategy(min_segment_length=1)
        strategy._current_segment_length = cap
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="ahac",
                segment_length=16,
                update_horizon=16,
                deterministic_actions=deterministic,
            ),
            env,
            policy,
            algo,
            bptt_strategy=strategy,
        )
        metrics = trainer.update_once()
        assert policy.actor.weight.grad is not None
        std_grad = (
            None if policy.log_std.grad is None else float(policy.log_std.grad.item())
        )
        return policy.actor.weight.grad.detach().clone(), std_grad, metrics

    expected_w_grad = torch.tensor([[-1.0 / 16.0, -15.0 / 16.0]], dtype=torch.float64)
    for cap, cut_step in ((16, None), (16, 1), (4, None), (1, None)):
        w_grad, _, m = run_oracle(cap, cut_step=cut_step)
        torch.testing.assert_close(w_grad, expected_w_grad, rtol=1e-10, atol=1e-10)
        assert m["loss"] == pytest.approx(-m["objective"], rel=1e-10, abs=1e-10)

    # With ent_coef > 0, entropy gradient and logged loss must also remain invariant.
    _, std_grad_16, m_ent_16 = run_oracle(16, ent_coef=0.5, deterministic=False)
    assert std_grad_16 is not None and abs(std_grad_16) > 0.1
    for cap, cut_step in ((16, 1), (4, None), (1, None)):
        _, std_grad, m_ent = run_oracle(
            cap, cut_step=cut_step, ent_coef=0.5, deterministic=False
        )
        assert std_grad == pytest.approx(std_grad_16, rel=1e-8, abs=1e-8)
        assert m_ent["entropy"] == pytest.approx(
            m_ent_16["entropy"], rel=1e-8, abs=1e-8
        )
        assert m_ent["loss"] == pytest.approx(
            -m_ent["objective"] - 0.5 * m_ent["entropy"], rel=1e-8, abs=1e-8
        )


def test_ahac_shrinks_on_high_clipped_fraction_and_validates_init_and_state(
    tmp_path: Path,
) -> None:
    # 1. Init validation rejects NaN/Inf/bool contact_threshold and non-int steps.
    for bad_kw in (
        {"contact_threshold": float("nan")},
        {"contact_threshold": float("inf")},
        {"contact_threshold": True},
        {"min_segment_length": 1.9},
        {"min_segment_length": True},
        {"growth_step": 0.5},
        {"growth_step": True},
        {"shrink_factor": True},
        {"max_clipped_fraction": float("nan")},
    ):
        with pytest.raises(ValueError):
            AdaptiveTruncatedBPTTStrategy(**bad_kw)  # type: ignore[arg-type]

    # 2. Finite action adjoints exceeding max_clipped_fraction shrink segment cap.
    env = _StiffContactEnv(num_envs=2, impact_step=99, emit_flag=False)
    policy, algo = _make_policy_and_algo(
        "apg_actor_critic", obs_dim=1, act_dim=1, dtype=torch.float32
    )
    strategy = AdaptiveTruncatedBPTTStrategy(
        min_segment_length=2, shrink_factor=0.5, max_clipped_fraction=0.25
    )
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="ahac",
            segment_length=8,
            update_horizon=8,
            action_adjoint_max_norm=1e-6,
            deterministic_actions=True,
            checkpoint_dir=str(tmp_path),
        ),
        env,
        policy,
        algo,
        bptt_strategy=strategy,
    )
    metrics = trainer.update_once()
    assert metrics["skipped_update"] == 0.0
    assert metrics["action_adjoint_clipped_fraction"] > 0.25
    assert strategy.current_segment_length == 4

    # 3. Checkpoint validation rejects None/extra-key/out-of-range bptt_state and
    # reports rollout_mode incompatibility before strategy state errors.
    ckpt_path = trainer.save_checkpoint(tmp_path / "ahac.pt")
    for mutated in (
        None,
        {"segment_length": 4, "extra": 1},
        {"segment_length": 99},
    ):
        payload = torch.load(ckpt_path, weights_only=True)
        payload["bptt_state"] = mutated
        bad_path = tmp_path / "bad_ahac.pt"
        torch.save(payload, bad_path)
        with pytest.raises(ValueError, match="Invalid adaptive segment length"):
            trainer.load_checkpoint(bad_path)

    # Cross-strategy resume reports rollout_mode mismatch rather than state error.
    seg_trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="segmented",
            segment_length=8,
            update_horizon=8,
            action_adjoint_max_norm=1e-6,
            deterministic_actions=True,
        ),
        _StiffContactEnv(num_envs=2, impact_step=99, emit_flag=False),
        *_make_policy_and_algo(
            "apg_actor_critic", obs_dim=1, act_dim=1, dtype=torch.float32
        ),
    )
    with pytest.raises(ValueError, match="trainer_config.rollout_mode"):
        seg_trainer.load_checkpoint(ckpt_path)

    # Stateless strategy rejects bptt_state=None (no fail-open).
    seg_trainer.update_once()
    seg_ckpt = seg_trainer.save_checkpoint(tmp_path / "seg.pt")
    seg_payload = torch.load(seg_ckpt, weights_only=True)
    seg_payload["bptt_state"] = None
    torch.save(seg_payload, seg_ckpt)
    with pytest.raises(ValueError, match="expected a mapping"):
        seg_trainer.load_checkpoint(seg_ckpt)


@pytest.mark.parametrize("algo_name", ["apg", "apg_actor_critic"])
def test_checkpointed_bptt_mixed_row_nonfinite_adjoint_matches_full_bptt(
    algo_name: str,
) -> None:
    """Per-row NaN state adjoints isolate row 0 identically in full and checkpointed BPTT."""

    class _MixedNaNStateEnv(_CheckpointedControlEnv):
        def step(self, action: torch.Tensor):
            obs, reward, term, trunc, info = super().step(action)
            if self._step == 3 and obs.requires_grad:

                def _poison_row0(grad: torch.Tensor) -> torch.Tensor:
                    out = grad.clone()
                    out[0] = float("nan")
                    return out

                obs.register_hook(_poison_row0)
            return obs, reward, term, trunc, info

    def run(mode: str):
        torch.manual_seed(13)
        env = _MixedNaNStateEnv(num_envs=2, dtype=torch.float32)
        policy, algo = _make_policy_and_algo(
            algo_name, obs_dim=2, act_dim=2, dtype=torch.float32
        )
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode=mode,
                segment_length=2,
                update_horizon=4,
                action_adjoint_max_norm=10.0,
                deterministic_actions=True,
            ),
            env,
            policy,
            algo,
        )
        metrics = trainer.update_once()
        params = [p.detach().clone() for p in policy.actor.parameters()]
        return metrics, params

    m_full, p_full = run("complete")
    m_ckpt, p_ckpt = run("checkpointed_bptt")
    assert m_full["skipped_update"] == 0.0
    assert m_ckpt["skipped_update"] == 0.0
    assert m_ckpt["grad_norm"] == pytest.approx(m_full["grad_norm"], rel=1e-5, abs=1e-6)
    for pf, pc in zip(p_full, p_ckpt, strict=True):
        torch.testing.assert_close(pc, pf, rtol=1e-5, atol=1e-6)


def test_checkpointed_bptt_releases_custom_autograd_ctx_each_block() -> None:
    """Custom autograd.Function ctx objects stay bounded at <= segment_length and 0 at finish."""
    ctx_refs: list[weakref.ReferenceType[Any]] = []

    class _TrackedOp(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any, pos: torch.Tensor, vel: torch.Tensor, a: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            ctx.payload = pos.detach().clone()
            ctx_refs.append(weakref.ref(ctx))
            new_vel = 0.85 * vel + 0.25 * a[:, :1]
            new_pos = pos + 0.3 * new_vel + 0.05 * a[:, 1:2]
            return new_pos, new_vel

        @staticmethod
        def backward(
            ctx: Any, grad_pos: torch.Tensor, grad_vel: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            g_vel_total = grad_vel + 0.3 * grad_pos
            g_a0 = 0.25 * g_vel_total
            g_a1 = 0.05 * grad_pos
            return grad_pos, 0.85 * g_vel_total, torch.cat([g_a0, g_a1], dim=-1)

    class _TrackedEnv(_CheckpointedControlEnv):
        def step(self, action: torch.Tensor):
            self._step += 1
            self._pos, self._vel = _TrackedOp.apply(self._pos, self._vel, action)
            reward = -(self._pos[:, 0].square() + 0.2 * self._vel[:, 0].square())
            done = torch.zeros(self.num_envs, dtype=torch.bool)
            return self._obs(), reward, done, done, {}

    env = _TrackedEnv(num_envs=2, dtype=torch.float32)
    policy, algo = _make_policy_and_algo(
        "apg_actor_critic", obs_dim=2, act_dim=2, dtype=torch.float32
    )
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="checkpointed_bptt",
            segment_length=3,
            update_horizon=12,
            normalize_observations=True,
            deterministic_actions=True,
        ),
        env,
        policy,
        algo,
    )
    orig_collect = trainer.collector.collect
    orig_finish = algo.finish_update
    max_live_ctx = 0
    live_at_finish = -1

    def wrapped_collect(num_steps: int, *args: Any, **kwargs: Any):
        nonlocal max_live_ctx
        res = orig_collect(num_steps, *args, **kwargs)
        live = sum(ref() is not None for ref in ctx_refs)
        max_live_ctx = max(max_live_ctx, live)
        return res

    def wrapped_finish():
        nonlocal live_at_finish
        live_at_finish = sum(ref() is not None for ref in ctx_refs)
        return orig_finish()

    trainer.collector.collect = wrapped_collect  # type: ignore[method-assign]
    algo.finish_update = wrapped_finish  # type: ignore[method-assign]
    trainer.update_once()
    assert max_live_ctx <= 3
    assert live_at_finish == 0


@pytest.mark.parametrize(
    "rollout_mode",
    ["segmented", "complete", "checkpointed_bptt", "ahac"],
)
def test_bptt_strategies_cancel_update_on_keyboard_interrupt(
    rollout_mode: str,
) -> None:
    class _InterruptEnv(_CheckpointedControlEnv):
        armed = True

        def step(self, action: torch.Tensor):
            if self.armed:
                self.armed = False
                raise KeyboardInterrupt("simulated interrupt")
            return super().step(action)

    env = _InterruptEnv(num_envs=2, dtype=torch.float32)
    policy, algo = _make_policy_and_algo(
        "apg_actor_critic", obs_dim=2, act_dim=2, dtype=torch.float32
    )
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode=rollout_mode,
            segment_length=2,
            update_horizon=4,
            deterministic_actions=True,
        ),
        env,
        policy,
        algo,
    )
    with pytest.raises(KeyboardInterrupt):
        trainer.update_once()
    assert not algo._update_active
    metrics = trainer.update_once()
    assert metrics["skipped_update"] == 0.0


def test_checkpointed_bptt_pass2_interrupt_restores_buffers_and_recovers() -> None:
    """Interrupting Pass 2 replay restores Pass-1 buffers/state and cancels cleanly."""

    class _Pass2InterruptEnv(_CheckpointedControlEnv):
        armed = True

        def step(self, action: torch.Tensor):
            if self.armed and torch.is_grad_enabled() and self._step == 1:
                self.armed = False
                raise KeyboardInterrupt("simulated pass-2 interrupt")
            return super().step(action)

    torch.manual_seed(9)
    bn = nn.BatchNorm1d(2)
    actor = nn.Sequential(bn, nn.Linear(2, 2))
    policy = ActorOnly(2, 2, torch.device("cpu"), actor=actor).double()
    algo = APG(APGCfg(device="cpu", gamma=0.95), policy)
    env = _Pass2InterruptEnv(num_envs=3, dtype=torch.float64)
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="checkpointed_bptt",
            segment_length=2,
            update_horizon=4,
            deterministic_actions=True,
        ),
        env,
        policy,
        algo,
    )
    mean_before = bn.running_mean.detach().clone()
    with pytest.raises(KeyboardInterrupt, match="simulated pass-2 interrupt"):
        trainer.update_once()
    assert not algo._update_active
    assert env._step == 4
    # Pass-1's post-sweep BatchNorm buffers were restored rather than block-0's initial zero mean.
    assert not torch.allclose(bn.running_mean, mean_before)
    assert all(p.grad is None for p in policy.parameters())
    metrics = trainer.update_once()
    assert metrics["skipped_update"] == 0.0


class _TiledCheckpointedControlEnv:
    """Deterministic CUDA-graph-safe env tiling a 2-world pair for invariance checks."""

    def __init__(
        self,
        *,
        num_envs: int,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        assert num_envs % 2 == 0
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.dtype = dtype
        self.single_observation_space = Box(-1000.0, 1000.0, (2,))
        self.single_action_space = Box(-1000.0, 1000.0, (2,))
        self._pos = torch.zeros((num_envs, 1), device=self.device, dtype=dtype)
        self._vel = torch.zeros((num_envs, 1), device=self.device, dtype=dtype)
        # Alternating mild/high gains ensure 0 < clipped_fraction < 1.
        pair_gain = torch.tensor(
            [[0.5], [8.0]], device=self.device, dtype=dtype
        ).repeat(num_envs // 2, 1)
        self._gain = pair_gain
        self._zeros_done = torch.zeros(num_envs, device=self.device, dtype=torch.bool)

    def _obs(self) -> torch.Tensor:
        return torch.cat((self._pos, self._vel), dim=-1)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del seed, options
        pair_pos = torch.tensor([[0.2], [1.2]], device=self.device, dtype=self.dtype)
        self._pos = pair_pos.repeat(self.num_envs // 2, 1)
        self._vel = -0.1 * self._pos
        return self._obs(), {}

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
        new_vel = (
            0.85 * self._vel + self._gain * action[:, :1] - 0.1 * torch.sin(self._pos)
        )
        new_pos = self._pos + 0.3 * new_vel + 0.2 * self._gain * action[:, 1:2]
        self._pos = new_pos
        self._vel = new_vel
        reward = -(self._pos[:, 0].square() + 0.2 * self._vel[:, 0].square())
        obs = self._obs()
        return (
            obs,
            reward,
            self._zeros_done,
            self._zeros_done,
            {"terminal_observation": obs},
        )

    def detach_state(self) -> torch.Tensor:
        self._pos = self._pos.detach()
        self._vel = self._vel.detach()
        return self._obs()

    def capture_checkpoint_state(self) -> tuple[tuple[torch.Tensor, ...], Any]:
        return (self._pos, self._vel), {}

    def restore_checkpoint_state(
        self,
        state_tensors: tuple[torch.Tensor, ...],
        metadata: Any,
    ) -> torch.Tensor:
        del metadata
        self._pos, self._vel = state_tensors
        return self._obs()

    def close(self) -> None:
        return None


def test_action_adjoint_clip_is_invariant_to_num_envs_return_norm_and_grad_accum() -> (
    None
):
    """Per-world action-adjoint clipping and metrics do not depend on B, H divisor, or grad accum."""

    def run_ac(
        *, num_envs: int, normalize_return: bool
    ) -> tuple[dict[str, float], list[torch.Tensor]]:
        env = _TiledCheckpointedControlEnv(num_envs=num_envs, dtype=torch.float64)
        policy, algo = _make_policy_and_algo(
            "apg_actor_critic",
            obs_dim=2,
            act_dim=2,
            dtype=torch.float64,
            normalize_return=normalize_return,
            ent_coef=0.0,
        )
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="segmented",
                segment_length=4,
                update_horizon=4,
                action_adjoint_max_norm=5.0,
                deterministic_actions=True,
            ),
            env,
            policy,
            algo,
        )
        metrics = trainer.update_once()
        return metrics, [p.detach().clone() for p in policy.actor.parameters()]

    m_b2_norm, p_b2_norm = run_ac(num_envs=2, normalize_return=True)
    m_b16_norm, p_b16_norm = run_ac(num_envs=16, normalize_return=True)
    m_b2_raw, _ = run_ac(num_envs=2, normalize_return=False)

    assert 0.0 < m_b2_norm["action_adjoint_clipped_fraction"] < 1.0
    for other in (m_b16_norm, m_b2_raw):
        assert other["action_adjoint_clipped_fraction"] == pytest.approx(
            m_b2_norm["action_adjoint_clipped_fraction"], rel=1e-6, abs=1e-8
        )
        assert other["action_adjoint_preclip_mean_norm"] == pytest.approx(
            m_b2_norm["action_adjoint_preclip_mean_norm"], rel=1e-6, abs=1e-8
        )
        assert other["action_adjoint_preclip_max_norm"] == pytest.approx(
            m_b2_norm["action_adjoint_preclip_max_norm"], rel=1e-6, abs=1e-8
        )
    assert m_b16_norm["grad_norm"] == pytest.approx(
        m_b2_norm["grad_norm"], rel=1e-6, abs=1e-8
    )
    for p2, p16 in zip(p_b2_norm, p_b16_norm, strict=True):
        torch.testing.assert_close(p16, p2, rtol=1e-6, atol=1e-8)

    def run_apg(
        *, num_envs: int, grad_accum: int
    ) -> tuple[dict[str, float], list[torch.Tensor]]:
        env = _TiledCheckpointedControlEnv(num_envs=num_envs, dtype=torch.float64)
        policy, algo = _make_policy_and_algo(
            "apg",
            obs_dim=2,
            act_dim=2,
            dtype=torch.float64,
            ent_coef=0.0,
        )
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="complete",
                update_horizon=4,
                gradient_accumulation_steps=grad_accum,
                action_adjoint_max_norm=5.0,
                deterministic_actions=True,
            ),
            env,
            policy,
            algo,
        )
        metrics = trainer.update_once()
        return metrics, [p.detach().clone() for p in policy.actor.parameters()]

    m_a2, p_a2 = run_apg(num_envs=2, grad_accum=1)
    m_a16, p_a16 = run_apg(num_envs=16, grad_accum=1)
    m_a2_acc2, p_a2_acc2 = run_apg(num_envs=2, grad_accum=2)

    assert 0.0 < m_a2["action_adjoint_clipped_fraction"] < 1.0
    for other_m, other_p in ((m_a16, p_a16), (m_a2_acc2, p_a2_acc2)):
        assert other_m["action_adjoint_clipped_fraction"] == pytest.approx(
            m_a2["action_adjoint_clipped_fraction"], rel=1e-6, abs=1e-8
        )
        assert other_m["action_adjoint_preclip_mean_norm"] == pytest.approx(
            m_a2["action_adjoint_preclip_mean_norm"], rel=1e-6, abs=1e-8
        )
        assert other_m["action_adjoint_preclip_max_norm"] == pytest.approx(
            m_a2["action_adjoint_preclip_max_norm"], rel=1e-6, abs=1e-8
        )
        assert other_m["grad_norm"] == pytest.approx(
            m_a2["grad_norm"], rel=1e-6, abs=1e-8
        )
        for p_ref, p_cur in zip(p_a2, other_p, strict=True):
            torch.testing.assert_close(p_cur, p_ref, rtol=1e-6, atol=1e-8)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable.")
@pytest.mark.parametrize(
    ("normalize_return", "max_norm", "quantile", "graph_chunk_steps"),
    [
        (True, 5.0, 0.0, None),
        (False, 5.0, 0.0, None),
        (True, 0.0, 0.5, None),
        (False, 10.0, 0.5, None),
        (True, 0.0, 0.5, 2),
    ],
)
def test_cuda_graph_tbptt_action_adjoint_clipping_matches_eager_gpu(
    normalize_return: bool,
    max_norm: float,
    quantile: float,
    graph_chunk_steps: int | None,
) -> None:
    """CUDA-Graph segmented TBPTT matches eager row-loss-scaled adjoint clipping and metrics."""

    def run(*, use_cuda_graph: bool) -> tuple[dict[str, float], list[torch.Tensor]]:
        device = torch.device("cuda:0")
        env = _TiledCheckpointedControlEnv(
            num_envs=8, device=device, dtype=torch.float32
        )
        torch.manual_seed(123)
        actor = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
        critic = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
        policy = ActorCritic(2, 2, device, actor=actor, critic=critic)
        algo = APGActorCritic(
            APGActorCriticCfg(
                device="cuda:0",
                optimizer=OptimizerCfg(name="adam", learning_rate=1.0e-3),
                critic_optimizer=OptimizerCfg(name="adam", learning_rate=2.0e-3),
                critic_epochs=2,
                critic_minibatches=2,
                gamma=0.95,
                gae_lambda=0.85,
                ent_coef=0.0,
                max_grad_norm=100.0,
                critic_max_grad_norm=100.0,
                normalize_return=normalize_return,
            ),
            policy,
        )
        bptt_opts: dict[str, object] | None = None
        if use_cuda_graph:
            bptt_opts = {"warmup_steps": 1}
            if graph_chunk_steps is not None:
                bptt_opts["graph_chunk_steps"] = graph_chunk_steps
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="segmented",
                use_cuda_graph=use_cuda_graph,
                segment_length=4,
                update_horizon=4,
                action_adjoint_max_norm=max_norm,
                action_adjoint_clip_quantile=quantile,
                deterministic_actions=True,
                bptt_options=bptt_opts,
            ),
            env,
            policy,
            algo,
        )
        metrics = trainer.update_once()
        return metrics, [p.detach().clone() for p in policy.actor.parameters()]

    m_eager, p_eager = run(use_cuda_graph=False)
    m_cg, p_cg = run(use_cuda_graph=True)

    assert m_cg["cuda_graph_replayed"] == 1.0
    assert 0.0 < m_eager["action_adjoint_clipped_fraction"] < 1.0
    assert m_cg["action_adjoint_clipped_fraction"] == pytest.approx(
        m_eager["action_adjoint_clipped_fraction"], rel=1e-5, abs=1e-6
    )
    assert m_cg["action_adjoint_preclip_mean_norm"] == pytest.approx(
        m_eager["action_adjoint_preclip_mean_norm"], rel=1e-4, abs=1e-5
    )
    assert m_cg["action_adjoint_preclip_max_norm"] == pytest.approx(
        m_eager["action_adjoint_preclip_max_norm"], rel=1e-4, abs=1e-5
    )
    assert m_cg["grad_norm"] == pytest.approx(m_eager["grad_norm"], rel=1e-4, abs=1e-5)
    for pe, pc in zip(p_eager, p_cg, strict=True):
        torch.testing.assert_close(pc, pe, rtol=1e-4, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable.")
def test_cuda_graph_tbptt_edge_case_parity_gpu() -> None:
    """Verify CUDA-Graph TBPTT parity for dropped adjoints, soft continuation, BatchNorm critic, and custom policy."""
    device = torch.device("cuda:0")

    # 1. All-dropped non-finite action adjoints skip actor optimizer step (preserving Adam momentum).
    class _PoisonableControlEnv(_TiledCheckpointedControlEnv):
        def __init__(self) -> None:
            super().__init__(num_envs=4, device=device, dtype=torch.float32)
            self.poison_flag = torch.zeros((), dtype=torch.bool, device=device)
            self._nan_scalar = torch.tensor(
                float("nan"), dtype=torch.float32, device=device
            )

        def step(self, action: torch.Tensor):
            if action.requires_grad:
                action = action.clone()
                action.register_hook(
                    lambda g: torch.where(self.poison_flag, self._nan_scalar, g)
                )
            return super().step(action)

    torch.manual_seed(71)
    env_p = _PoisonableControlEnv()
    policy_p = ActorCritic(
        2,
        2,
        device,
        actor=nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2)),
        critic=nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1)),
    )
    algo_p = APGActorCritic(
        APGActorCriticCfg(
            device="cuda:0",
            optimizer=OptimizerCfg(name="adam", learning_rate=1.0e-2),
            critic_optimizer=OptimizerCfg(name="adam", learning_rate=1.0e-2),
            critic_epochs=1,
            critic_minibatches=1,
            ent_coef=0.0,
            max_grad_norm=100.0,
            critic_max_grad_norm=100.0,
        ),
        policy_p,
    )
    trainer_p = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="segmented",
            use_cuda_graph=True,
            segment_length=4,
            update_horizon=4,
            action_adjoint_max_norm=1e4,
            deterministic_actions=True,
            bptt_options={"warmup_steps": 1},
        ),
        env_p,
        policy_p,
        algo_p,
    )
    m_ok = trainer_p.update_once()
    assert m_ok["cuda_graph_replayed"] == 1.0
    assert m_ok["skipped_update"] == 0.0
    actor_before = nn.utils.parameters_to_vector(policy_p.actor.parameters()).detach()
    critic_before = nn.utils.parameters_to_vector(policy_p.critic.parameters()).detach()

    env_p.poison_flag.fill_(True)
    m_drop = trainer_p.update_once()
    actor_after = nn.utils.parameters_to_vector(policy_p.actor.parameters()).detach()
    critic_after = nn.utils.parameters_to_vector(policy_p.critic.parameters()).detach()
    assert m_drop["skipped_update"] == 1.0
    assert m_drop["skipped_excessive_gradient"] == 0.0
    assert m_drop["action_adjoint_nonfinite_fraction"] == pytest.approx(1.0)
    assert torch.equal(actor_before, actor_after)
    assert torch.equal(critic_before, critic_after)

    algo_p.cfg.skip_nonfinite_updates = False
    with pytest.raises(FloatingPointError, match="non-finite action adjoints"):
        trainer_p.update_once()

    # 2. Soft continuation (< 1 and 0) weights critic identically to eager SHAC without `valid`.
    class _SoftContinuationEnv(_TiledCheckpointedControlEnv):
        def __init__(self) -> None:
            super().__init__(num_envs=4, device=device, dtype=torch.float32)
            self._soft = torch.tensor(
                [1.0, 0.5, 0.25, 0.0], dtype=torch.float32, device=device
            )

        def step(self, action: torch.Tensor):
            obs, rew, term, trunc, info = super().step(action)
            info["continuation"] = self._soft
            return obs, rew, term, trunc, info

    def run_soft(*, use_cuda_graph: bool):
        torch.manual_seed(72)
        env = _SoftContinuationEnv()
        policy = ActorCritic(
            2,
            2,
            device,
            actor=nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2)),
            critic=nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1)),
        )
        algo = APGActorCritic(
            APGActorCriticCfg(
                device="cuda:0",
                optimizer=OptimizerCfg(name="adam", learning_rate=1.0e-3),
                critic_optimizer=OptimizerCfg(name="adam", learning_rate=2.0e-3),
                critic_epochs=1,
                critic_minibatches=1,
                ent_coef=0.0,
                max_grad_norm=100.0,
                critic_max_grad_norm=100.0,
            ),
            policy,
        )
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="segmented",
                use_cuda_graph=use_cuda_graph,
                segment_length=4,
                update_horizon=4,
                deterministic_actions=True,
                bptt_options={"warmup_steps": 1} if use_cuda_graph else None,
            ),
            env,
            policy,
            algo,
        )
        metrics = trainer.update_once()
        return metrics, [p.detach().clone() for p in policy.critic.parameters()]

    ms_eager, cs_eager = run_soft(use_cuda_graph=False)
    ms_cg, cs_cg = run_soft(use_cuda_graph=True)
    assert ms_cg["cuda_graph_replayed"] == 1.0
    assert ms_eager["critic_weight_mean"] < 0.9
    assert ms_cg["critic_weight_mean"] == pytest.approx(
        ms_eager["critic_weight_mean"], rel=1e-5, abs=1e-6
    )
    assert ms_cg["critic_loss"] == pytest.approx(
        ms_eager["critic_loss"], rel=1e-4, abs=1e-5
    )
    for pe, pc in zip(cs_eager, cs_cg, strict=True):
        torch.testing.assert_close(pc, pe, rtol=1e-4, atol=1e-5)

    # 3. Captured critic freezes BatchNorm during target evaluation and restores training mode for regression.
    class _FlattenedBatchNorm1d(nn.Module):
        def __init__(self, features: int) -> None:
            super().__init__()
            self.bn = nn.BatchNorm1d(features)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(x.reshape(-1, x.shape[-1])).reshape_as(x)

    def run_bn_critic(*, use_cuda_graph: bool):
        torch.manual_seed(73)
        env = _TiledCheckpointedControlEnv(
            num_envs=4, device=device, dtype=torch.float32
        )
        bn_wrap = _FlattenedBatchNorm1d(8)
        bn = bn_wrap.bn
        with torch.no_grad():
            bn.running_mean.fill_(0.75)
            bn.running_var.fill_(2.5)
        policy = ActorCritic(
            2,
            2,
            device,
            actor=nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2)),
            critic=nn.Sequential(nn.Linear(2, 8), bn_wrap, nn.Tanh(), nn.Linear(8, 1)),
        )
        algo = APGActorCritic(
            APGActorCriticCfg(
                device="cuda:0",
                optimizer=OptimizerCfg(name="adam", learning_rate=1.0e-3),
                critic_optimizer=OptimizerCfg(name="adam", learning_rate=2.0e-3),
                critic_epochs=1,
                critic_minibatches=1,
                ent_coef=0.0,
                max_grad_norm=100.0,
                critic_max_grad_norm=100.0,
            ),
            policy,
        )
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="segmented",
                use_cuda_graph=use_cuda_graph,
                segment_length=4,
                update_horizon=4,
                deterministic_actions=True,
                bptt_options={"warmup_steps": 1} if use_cuda_graph else None,
            ),
            env,
            policy,
            algo,
        )
        metrics = trainer.update_once()
        if use_cuda_graph:
            assert trainer.bptt_strategy._cuda_graph_runner._critic_graph is not None
        return (
            metrics,
            bn.running_mean.detach().clone(),
            bn.running_var.detach().clone(),
            int(bn.num_batches_tracked.item()),
            [p.detach().clone() for p in policy.critic.parameters()],
        )

    mb_e, rm_e, rv_e, nbt_e, cb_e = run_bn_critic(use_cuda_graph=False)
    mb_c, rm_c, rv_c, nbt_c, cb_c = run_bn_critic(use_cuda_graph=True)
    assert nbt_c == nbt_e == 1
    assert mb_c["critic_target_mean"] == pytest.approx(
        mb_e["critic_target_mean"], rel=1e-4, abs=1e-5
    )
    torch.testing.assert_close(rm_c, rm_e, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(rv_c, rv_e, rtol=1e-4, atol=1e-5)
    for pe, pc in zip(cb_e, cb_c, strict=True):
        torch.testing.assert_close(pc, pe, rtol=1e-4, atol=1e-5)

    # 4. Custom policy overriding get_differentiable_action() is honored in CUDA Graph mode.
    class _ScaledTanhActorCritic(ActorCritic):
        def get_differentiable_action(self, tensordict, deterministic: bool = False):
            out = super().get_differentiable_action(
                tensordict, deterministic=deterministic
            )
            out["action"] = 0.25 * torch.tanh(out["action"])
            return out

    def run_custom_policy(*, use_cuda_graph: bool, scaled: bool):
        torch.manual_seed(74)
        env = _TiledCheckpointedControlEnv(
            num_envs=4, device=device, dtype=torch.float32
        )
        cls = _ScaledTanhActorCritic if scaled else ActorCritic
        policy = cls(
            2,
            2,
            device,
            actor=nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2)),
            critic=nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1)),
        )
        algo = APGActorCritic(
            APGActorCriticCfg(
                device="cuda:0",
                optimizer=OptimizerCfg(name="adam", learning_rate=1.0e-3),
                critic_optimizer=OptimizerCfg(name="adam", learning_rate=2.0e-3),
                critic_epochs=1,
                critic_minibatches=1,
                ent_coef=0.0,
                max_grad_norm=100.0,
                critic_max_grad_norm=100.0,
            ),
            policy,
        )
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="segmented",
                use_cuda_graph=use_cuda_graph,
                segment_length=4,
                update_horizon=4,
                deterministic_actions=True,
                bptt_options={"warmup_steps": 1} if use_cuda_graph else None,
            ),
            env,
            policy,
            algo,
        )
        metrics = trainer.update_once()
        return metrics, [p.detach().clone() for p in policy.actor.parameters()]

    mc_e, pc_e = run_custom_policy(use_cuda_graph=False, scaled=True)
    mc_g, pc_g = run_custom_policy(use_cuda_graph=True, scaled=True)
    mc_plain, _ = run_custom_policy(use_cuda_graph=True, scaled=False)
    assert mc_g["cuda_graph_replayed"] == 1.0
    assert mc_g["objective"] != pytest.approx(mc_plain["objective"], rel=1e-2)
    assert mc_g["objective"] == pytest.approx(mc_e["objective"], rel=1e-4, abs=1e-5)
    assert mc_g["grad_norm"] == pytest.approx(mc_e["grad_norm"], rel=1e-4, abs=1e-5)
    for pe, pc in zip(pc_e, pc_g, strict=True):
        torch.testing.assert_close(pc, pe, rtol=1e-4, atol=1e-5)


def test_truncated_bptt_graph_chunk_steps_validation() -> None:
    """Validate graph_chunk_steps constructor checks on TruncatedBPTTStrategy."""
    with pytest.raises(ValueError, match="require use_cuda_graph=True"):
        TruncatedBPTTStrategy(use_cuda_graph=False, graph_chunk_steps=4)
    for bad in (0, -2, True, False, 1.5, "4"):
        with pytest.raises(ValueError, match="graph_chunk_steps"):
            TruncatedBPTTStrategy(use_cuda_graph=True, graph_chunk_steps=bad)  # type: ignore[arg-type]
    strat = TruncatedBPTTStrategy(use_cuda_graph=True, graph_chunk_steps=4)
    assert strat.graph_chunk_steps == 4


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable.")
@pytest.mark.parametrize(
    ("horizon", "chunk_steps", "expected_chunks", "normalize_return"),
    [
        (6, 2, 3, True),
        (7, 3, 3, False),
        (6, 6, 0, True),
    ],
)
def test_cuda_graph_tbptt_chunked_matches_eager_and_monolithic_gpu(
    horizon: int,
    chunk_steps: int,
    expected_chunks: int,
    normalize_return: bool,
) -> None:
    """Chunked split-graph CUDA Graph TBPTT matches eager & monolithic CG across multiple updates."""
    device = torch.device("cuda:0")

    def run(*, use_cuda_graph: bool, graph_chunk_steps: int | None) -> tuple[
        list[dict[str, float]],
        list[torch.Tensor],
        list[torch.Tensor],
        tuple[int, int, bool],
    ]:
        env = _TiledCheckpointedControlEnv(
            num_envs=8, device=device, dtype=torch.float32
        )
        torch.manual_seed(321)
        actor = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
        critic = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
        policy = ActorCritic(2, 2, device, actor=actor, critic=critic)
        algo = APGActorCritic(
            APGActorCriticCfg(
                device="cuda:0",
                optimizer=OptimizerCfg(name="adam", learning_rate=1.0e-3),
                critic_optimizer=OptimizerCfg(name="adam", learning_rate=2.0e-3),
                critic_epochs=2,
                critic_minibatches=2,
                gamma=0.95,
                gae_lambda=0.85,
                ent_coef=0.02,
                max_grad_norm=100.0,
                critic_max_grad_norm=100.0,
                normalize_return=normalize_return,
            ),
            policy,
        )
        opts: dict[str, Any] | None = None
        if use_cuda_graph:
            opts = {"warmup_steps": 1}
            if graph_chunk_steps is not None:
                opts["graph_chunk_steps"] = graph_chunk_steps
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="segmented",
                use_cuda_graph=use_cuda_graph,
                segment_length=horizon,
                update_horizon=horizon,
                action_adjoint_max_norm=5.0,
                deterministic_actions=True,
                bptt_options=opts,
            ),
            env,
            policy,
            algo,
        )
        history = [trainer.update_once() for _ in range(4)]
        graph_shape = (0, 0, False)
        if use_cuda_graph:
            runner = trainer.bptt_strategy._cuda_graph_runner
            assert runner is not None
            graph_shape = (
                len(runner._fwd_graphs),
                len(runner._bwd_graphs),
                runner._graph is not None,
            )
        return (
            history,
            [p.detach().clone() for p in policy.actor.parameters()],
            [p.detach().clone() for p in policy.critic.parameters()],
            graph_shape,
        )

    h_eager, pa_e, pc_e, _ = run(use_cuda_graph=False, graph_chunk_steps=None)
    h_mono, pa_m, pc_m, mono_shape = run(use_cuda_graph=True, graph_chunk_steps=None)
    h_chunk, pa_c, pc_c, chunk_shape = run(
        use_cuda_graph=True, graph_chunk_steps=chunk_steps
    )

    assert mono_shape == (0, 0, True)
    if expected_chunks > 0:
        assert chunk_shape == (expected_chunks, expected_chunks, False)
    else:
        assert chunk_shape == (0, 0, True)

    for step_idx in range(4):
        assert h_chunk[step_idx]["cuda_graph_replayed"] == 1.0
        for key in (
            "loss",
            "objective",
            "entropy",
            "grad_norm",
            "action_adjoint_preclip_mean_norm",
            "action_adjoint_preclip_max_norm",
            "action_adjoint_clipped_fraction",
        ):
            assert h_chunk[step_idx][key] == pytest.approx(
                h_eager[step_idx][key], rel=1e-4, abs=1e-5
            ), f"step={step_idx} key={key} vs eager"
            assert h_chunk[step_idx][key] == pytest.approx(
                h_mono[step_idx][key], rel=1e-4, abs=1e-5
            ), f"step={step_idx} key={key} vs mono"

    for pe, pc in zip(pa_e, pa_c, strict=True):
        torch.testing.assert_close(pc, pe, rtol=1e-4, atol=1e-5)
    for pm, pc in zip(pa_m, pa_c, strict=True):
        torch.testing.assert_close(pc, pm, rtol=1e-4, atol=1e-5)
    for pe, pc in zip(pc_e, pc_c, strict=True):
        torch.testing.assert_close(pc, pe, rtol=1e-4, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable.")
def test_cuda_graph_tbptt_chunked_apg_and_hybrid_ppo_and_soft_cont_gpu() -> None:
    """Verify chunked CUDA Graph parity for plain APG, Hybrid FO+ZO PPO, and soft continuation."""
    device = torch.device("cuda:0")

    # 1. Plain APG (no critic) with chunk_steps=2 over H=6 for 3 updates.
    def run_apg(*, graph_chunk_steps: int | None, use_cuda_graph: bool):
        env = _TiledCheckpointedControlEnv(
            num_envs=6, device=device, dtype=torch.float32
        )
        torch.manual_seed(411)
        policy = ActorOnly(
            2,
            2,
            device,
            actor=nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2)),
        )
        algo = APG(
            APGCfg(
                device="cuda:0",
                optimizer=OptimizerCfg(name="adam", learning_rate=2.0e-3),
                gamma=0.95,
                ent_coef=0.01,
                max_grad_norm=100.0,
            ),
            policy,
        )
        opts = (
            {"warmup_steps": 1, "graph_chunk_steps": graph_chunk_steps}
            if use_cuda_graph
            else None
        )
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="segmented",
                use_cuda_graph=use_cuda_graph,
                segment_length=6,
                update_horizon=6,
                deterministic_actions=True,
                bptt_options=opts,
            ),
            env,
            policy,
            algo,
        )
        hist = [trainer.update_once() for _ in range(3)]
        return hist, [p.detach().clone() for p in policy.actor.parameters()]

    ha_e, pa_e = run_apg(graph_chunk_steps=None, use_cuda_graph=False)
    ha_c, pa_c = run_apg(graph_chunk_steps=2, use_cuda_graph=True)
    for idx in range(3):
        assert ha_c[idx]["cuda_graph_replayed"] == 1.0
        for key in ("loss", "objective", "grad_norm"):
            assert ha_c[idx][key] == pytest.approx(ha_e[idx][key], rel=1e-4, abs=1e-5)
    for pe, pc in zip(pa_e, pa_c, strict=True):
        torch.testing.assert_close(pc, pe, rtol=1e-4, atol=1e-5)

    # 2. Hybrid FO+ZO (ppo_actor_coef > 0, ppo_before_fo=True) with stochastic actions.
    def run_hybrid(*, graph_chunk_steps: int | None, use_cuda_graph: bool):
        env = _TiledCheckpointedControlEnv(
            num_envs=8, device=device, dtype=torch.float32
        )
        torch.manual_seed(412)
        torch.cuda.manual_seed_all(412)
        policy = ActorCritic(
            2,
            2,
            device,
            actor=nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2)),
            critic=nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1)),
        )
        algo = HybridAPGActorCritic(
            HybridAPGActorCriticCfg(
                device="cuda:0",
                optimizer=OptimizerCfg(name="adam", learning_rate=1.0e-3),
                critic_optimizer=OptimizerCfg(name="adam", learning_rate=2.0e-3),
                ppo_actor_coef=1.0,
                ppo_before_fo=True,
                ppo_epochs=2,
                ppo_minibatches=2,
                critic_epochs=2,
                critic_minibatches=2,
                gamma=0.95,
                gae_lambda=0.85,
                ent_coef=0.0,
                max_grad_norm=100.0,
                critic_max_grad_norm=100.0,
            ),
            policy,
        )
        opts = (
            {"warmup_steps": 1, "graph_chunk_steps": graph_chunk_steps}
            if use_cuda_graph
            else None
        )
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="segmented",
                use_cuda_graph=use_cuda_graph,
                segment_length=6,
                update_horizon=6,
                deterministic_actions=False,
                bptt_options=opts,
            ),
            env,
            policy,
            algo,
        )
        hist = [trainer.update_once() for _ in range(3)]
        return hist, [p.detach().clone() for p in policy.actor.parameters()]

    hh_m, ph_m = run_hybrid(graph_chunk_steps=None, use_cuda_graph=True)
    hh_c, ph_c = run_hybrid(graph_chunk_steps=2, use_cuda_graph=True)
    for idx in range(3):
        assert hh_c[idx]["cuda_graph_replayed"] == 1.0
        assert hh_c[idx]["ppo_updates"] > 0.0
        for key in ("loss", "objective", "grad_norm", "critic_loss"):
            assert hh_c[idx][key] == pytest.approx(hh_m[idx][key], rel=1e-4, abs=1e-5)
    for pm, pc in zip(ph_m, ph_c, strict=True):
        torch.testing.assert_close(pc, pm, rtol=1e-4, atol=1e-5)

    # 3. Soft continuation (differentiable weight relay across chunk boundaries!).
    class _DiffSoftContEnv(_TiledCheckpointedControlEnv):
        def step(self, action: torch.Tensor):
            obs, rew, term, trunc, info = super().step(action)
            # Differentiable soft continuation depending on state!
            info["continuation"] = torch.sigmoid(2.0 - obs[:, 0].abs())
            return obs, rew, term, trunc, info

    def run_diff_soft(*, graph_chunk_steps: int | None, use_cuda_graph: bool):
        env = _DiffSoftContEnv(num_envs=6, device=device, dtype=torch.float32)
        torch.manual_seed(413)
        policy = ActorCritic(
            2,
            2,
            device,
            actor=nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2)),
            critic=nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1)),
        )
        algo = APGActorCritic(
            APGActorCriticCfg(
                device="cuda:0",
                optimizer=OptimizerCfg(name="adam", learning_rate=1.0e-3),
                critic_optimizer=OptimizerCfg(name="adam", learning_rate=2.0e-3),
                critic_epochs=1,
                critic_minibatches=1,
                gamma=0.95,
                ent_coef=0.0,
                max_grad_norm=100.0,
                critic_max_grad_norm=100.0,
            ),
            policy,
        )
        opts = (
            {"warmup_steps": 1, "graph_chunk_steps": graph_chunk_steps}
            if use_cuda_graph
            else None
        )
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="segmented",
                use_cuda_graph=use_cuda_graph,
                segment_length=6,
                update_horizon=6,
                deterministic_actions=True,
                bptt_options=opts,
            ),
            env,
            policy,
            algo,
        )
        hist = [trainer.update_once() for _ in range(3)]
        return hist, [p.detach().clone() for p in policy.actor.parameters()]

    hs_e, ps_e = run_diff_soft(graph_chunk_steps=None, use_cuda_graph=False)
    hs_c, ps_c = run_diff_soft(graph_chunk_steps=2, use_cuda_graph=True)
    for idx in range(3):
        assert hs_c[idx]["cuda_graph_replayed"] == 1.0
        for key in ("loss", "objective", "grad_norm"):
            assert hs_c[idx][key] == pytest.approx(hs_e[idx][key], rel=1e-4, abs=1e-5)
    for pe, pc in zip(ps_e, ps_c, strict=True):
        torch.testing.assert_close(pc, pe, rtol=1e-4, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable.")
def test_split_graph_interior_checkpoint_replay_and_fo_stop_update_gpu() -> None:
    """Split-graph suppresses interior checkpoint side effects and skips backward after fo_stop_update."""
    from contextlib import contextmanager

    device = torch.device("cuda:0")

    class _SideEffectCheckpointEnv(_TiledCheckpointedControlEnv):
        def __init__(self) -> None:
            super().__init__(num_envs=4, device=device, dtype=torch.float32)
            self._replaying = False
            self.non_replay_captures = 0
            self.replay_captures = 0

        @contextmanager
        def checkpoint_replay(self):
            assert not self._replaying
            self._replaying = True
            try:
                yield
            finally:
                self._replaying = False

        def capture_checkpoint_state(self):
            if self._replaying:
                self.replay_captures += 1
            else:
                self.non_replay_captures += 1
            return super().capture_checkpoint_state()

    env = _SideEffectCheckpointEnv()
    torch.manual_seed(517)
    policy = ActorCritic(
        2,
        2,
        device,
        actor=nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2)),
        critic=nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1)),
    )
    algo = HybridAPGActorCritic(
        HybridAPGActorCriticCfg(
            device="cuda:0",
            optimizer=OptimizerCfg(name="adam", learning_rate=1.0e-3),
            critic_optimizer=OptimizerCfg(name="adam", learning_rate=2.0e-3),
            critic_epochs=1,
            critic_minibatches=1,
            gamma=0.95,
            ent_coef=0.0,
            max_grad_norm=100.0,
            critic_max_grad_norm=100.0,
            fo_actor_coef=1.0,
            ppo_actor_coef=1.0,
            ppo_epochs=1,
            ppo_minibatches=1,
            fo_stop_update=1,
        ),
        policy,
    )
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(
            rollout_mode="segmented",
            use_cuda_graph=True,
            segment_length=6,
            update_horizon=6,
            deterministic_actions=False,
            bptt_options={"warmup_steps": 1, "graph_chunk_steps": 2},
        ),
        env,
        policy,
        algo,
    )

    m0 = trainer.update_once()
    assert m0["cuda_graph_replayed"] == 1.0
    assert m0["grad_norm"] > 0.0
    # 3 chunks per rollout -> 2 interior chunks wrapped in checkpoint_replay
    # across warmup + capture (4 replay captures), never firing non-replay side effects.
    assert env.replay_captures == 4
    # Non-replay captures occur only for buffer allocation, warmup end, capture end,
    # and the non-managed pre-replay sync (4 total, vs 8 if interior chunks were not wrapped).
    assert env.non_replay_captures == 4

    runner = trainer.bptt_strategy._cuda_graph_runner
    assert runner is not None
    assert len(runner._bwd_graphs) == 3

    class _CountingGraph:
        def __init__(self, wrapped: torch.cuda.CUDAGraph) -> None:
            self._wrapped = wrapped
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1
            self._wrapped.replay()

    wrapped_bwd = tuple(_CountingGraph(bg) for bg in runner._bwd_graphs)
    runner._bwd_graphs = wrapped_bwd  # type: ignore[assignment]

    # Update #1 reaches fo_stop_update=1: backward graphs must NOT replay.
    m1 = trainer.update_once()
    assert m1["cuda_graph_replayed"] == 1.0
    assert m1["grad_norm"] == 0.0
    assert m1["ppo_updates"] > 0.0
    assert all(bg.replays == 0 for bg in wrapped_bwd)
