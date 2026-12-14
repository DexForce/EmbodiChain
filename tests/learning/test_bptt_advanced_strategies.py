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
    build_bptt_strategy,
    get_registered_bptt_strategy_names,
    normalize_rollout_mode,
)
from embodichain.learning.rl.algo import (
    APG,
    APGActorCritic,
    APGActorCriticCfg,
    APGCfg,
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
    names = get_registered_bptt_strategy_names()
    assert "checkpointed_bptt" in names
    assert "adaptive_truncated_bptt" in names
    assert normalize_rollout_mode("checkpointed") == "checkpointed_bptt"
    assert normalize_rollout_mode("ahac") == "adaptive_truncated_bptt"
    assert isinstance(build_bptt_strategy("checkpointed"), CheckpointedBPTTStrategy)
    assert isinstance(build_bptt_strategy("ahac"), AdaptiveTruncatedBPTTStrategy)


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

            def check_released(*args):
                assert all(ref() is None for ref in refs)

            algo.critic_optimizer.register_step_pre_hook(check_released)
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
