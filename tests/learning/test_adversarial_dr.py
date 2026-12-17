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

"""Unit tests for Grad-AdvDR, DifferentiablePhysicsParamsProtocol, and DiffMuJoCoCfg."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

from embodichain.learning.rl import (
    AdversarialDRCfg,
    DifferentiablePhysicsParamsProtocol,
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
    DiffMuJoCoCfg,
    DiffPhysicsParamSpec,
    GradAdvDRController,
)
from embodichain.learning.rl.algo import APG, APGCfg
from embodichain.learning.rl.policies import ActorOnly
from embodichain.learning.rl.utils import OptimizerCfg


class _SyntheticParamDiffEnv:
    """Minimal differentiable env with bounded physics parameters for Grad-AdvDR tests.

    Dynamics:
        s_{t+1} = 0.8 * s_t + 0.5 * a_t
        r_t = -((s_{t+1} - target)^2) - slope * phi_drag + 0.5 * phi_bonus

    Since APG minimizes loss = -sum(gamma^t r_t):
    - d(loss)/d(phi_drag)  = +slope > 0  -> adversary pushes phi_drag UP toward hi
    - d(loss)/d(phi_bonus) = -0.5   < 0  -> adversary pushes phi_bonus DOWN toward lo
    """

    def __init__(
        self,
        num_envs: int = 8,
        device: str = "cpu",
        *,
        slope: float = 2.0,
        max_steps: int = 16,
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.slope = float(slope)
        self.max_steps = int(max_steps)
        self.single_observation_space = gym.spaces.Box(
            low=-10.0, high=10.0, shape=(2,), dtype=np.float32
        )
        self.single_action_space = gym.spaces.Box(
            low=-2.0, high=2.0, shape=(1,), dtype=np.float32
        )
        self._state = torch.zeros((self.num_envs, 2), device=self.device)
        self._step_count = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._phi: dict[str, torch.Tensor] | None = None
        self._drag_bounds: tuple[float, float] = (0.2, 2.2)

    def physics_param_bounds(
        self,
    ) -> dict[str, tuple[torch.Tensor | float, torch.Tensor | float]]:
        return {
            "drag": self._drag_bounds,
            "bonus": (0.1, 1.1),
        }

    def default_physics_params(
        self, *, batched: bool = True
    ) -> dict[str, torch.Tensor]:
        if batched:
            return {
                "drag": torch.full((self.num_envs,), 1.0, device=self.device),
                "bonus": torch.full((self.num_envs,), 0.6, device=self.device),
            }
        return {
            "drag": torch.tensor(1.0, device=self.device),
            "bonus": torch.tensor(0.6, device=self.device),
        }

    def set_physics_params(self, params: Mapping[str, torch.Tensor] | None) -> None:
        self._phi = None if params is None else dict(params)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del options
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self._state = 0.2 * torch.randn(
            (self.num_envs, 2), device=self.device, generator=gen
        )
        self._step_count.zero_()
        return self._state, {}

    def detach_state(self) -> torch.Tensor:
        self._state = self._state.detach()
        return self._state

    def step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        a = action.reshape(self.num_envs, 1)
        next_x = 0.8 * self._state[:, 0:1] + 0.5 * a
        next_v = 0.5 * self._state[:, 1:2] + 0.2 * a
        next_state = torch.cat((next_x, next_v), dim=1)

        if self._phi is not None:
            drag = self._phi["drag"]
            bonus = self._phi["bonus"]
        else:
            defaults = self.default_physics_params(batched=True)
            drag = defaults["drag"]
            bonus = defaults["bonus"]

        reward = -(next_x.squeeze(-1) - 0.5).square() - self.slope * drag + 0.5 * bonus
        self._step_count += 1
        truncated = self._step_count >= self.max_steps
        terminated = torch.zeros_like(truncated)
        info: dict[str, Any] = {}
        if bool(truncated.any()):
            info["terminal_observation"] = next_state
            reset_state = torch.zeros_like(next_state)
            mask = truncated.unsqueeze(-1)
            next_state = torch.where(mask, reset_state, next_state)
            self._step_count = torch.where(
                truncated, torch.zeros_like(self._step_count), self._step_count
            )
        self._state = next_state
        return next_state, reward, terminated, truncated, info

    def close(self) -> None:
        return None


def _make_policy_and_apg(
    env: _SyntheticParamDiffEnv,
    *,
    lr: float = 1e-2,
) -> tuple[ActorOnly, APG]:
    actor = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1))
    policy = ActorOnly(2, 1, env.device, actor=actor)
    algo = APG(
        cfg=APGCfg(
            device=str(env.device),
            gamma=0.95,
            optimizer=OptimizerCfg(learning_rate=lr),
        ),
        policy=policy,
    )
    return policy, algo


def test_adversarial_dr_cfg_validation() -> None:
    cfg = AdversarialDRCfg()
    assert cfg.enabled is True
    assert cfg.update_mode == "sign"

    with pytest.raises(ValueError, match="adv_frac"):
        AdversarialDRCfg(adv_frac=0.0)
    with pytest.raises(ValueError, match="adv_frac"):
        AdversarialDRCfg(adv_frac=1.5)
    with pytest.raises(ValueError, match="adv_alpha"):
        AdversarialDRCfg(adv_alpha=0.0)
    with pytest.raises(ValueError, match="adv_warmup_updates"):
        AdversarialDRCfg(adv_warmup_updates=-1)
    with pytest.raises(ValueError, match="adv_interval"):
        AdversarialDRCfg(adv_interval=0)
    with pytest.raises(ValueError, match="adv_reseed_every_adv"):
        AdversarialDRCfg(adv_reseed_every_adv=-1)
    with pytest.raises(ValueError, match="adv_reseed_frac"):
        AdversarialDRCfg(adv_reseed_frac=0.0)
    with pytest.raises(ValueError, match="update_mode"):
        AdversarialDRCfg(update_mode="lbfgs")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="grad_eps"):
        AdversarialDRCfg(grad_eps=-1e-4)
    with pytest.raises(TypeError, match="seed"):
        AdversarialDRCfg(seed=True)  # type: ignore[arg-type]


def test_diff_mujoco_cfg_validation_and_lazy_import() -> None:
    specs = (
        DiffPhysicsParamSpec("body_mass", "pole", bounds=(0.2, 0.8), name="pole_mass"),
        DiffPhysicsParamSpec("geom_friction", "box_geom", bounds=(0.1, 1.0)),
    )
    rl = DiffMuJoCoCfg.for_rl(params=specs)
    assert rl.enabled is True
    assert rl.backward_precision == "fp32_refined"
    assert rl.refinement_steps == 1
    assert rl.check_residual is False
    assert [s.resolved_name for s in rl.params] == [
        "pole_mass",
        "geom_friction:box_geom",
    ]

    fast = DiffMuJoCoCfg.for_fast_rl(params=specs)
    assert fast.backward_precision == "fp32"
    assert fast.refinement_steps == 0

    ver = DiffMuJoCoCfg.for_verification(params=specs)
    assert ver.backward_precision == "fp64"
    assert ver.check_residual is True
    assert ver.use_forward_cuda_graph is False

    with pytest.raises(ValueError, match="Unknown physics parameter group"):
        DiffPhysicsParamSpec("bad_group", "pole")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Lower bound exceeds upper bound"):
        DiffPhysicsParamSpec("body_mass", "pole", bounds=(2.0, 1.0))
    with pytest.raises(ValueError, match="Duplicate"):
        DiffMuJoCoCfg(
            params=(
                DiffPhysicsParamSpec("body_mass", "pole", name="m"),
                DiffPhysicsParamSpec("body_mass", "cart", name="m"),
            )
        )
    with pytest.raises(ValueError, match="backward_precision"):
        DiffMuJoCoCfg(backward_precision="fp16")  # type: ignore[arg-type]

    # Presets return immutable config objects without importing simulator backends.
    assert isinstance(rl.params, tuple) and isinstance(ver.params, tuple)


@pytest.mark.parametrize("group,shape", [("body_mass", ()), ("pair_friction", (2,))])
def test_shared_parameters_reject_per_world_values_on_both_paths(group, shape) -> None:
    from types import SimpleNamespace
    from embodichain.lab._mujoco_parameters import DiffMuJoCoParamBinding

    dynamics = SimpleNamespace(
        param_spec=SimpleNamespace(
            index=lambda *args: 0, patch=lambda base, **groups: groups
        ),
        device="cpu",
        worlds=2,
        parameters=dict,
    )
    binding = DiffMuJoCoParamBinding(
        dynamics,
        DiffMuJoCoCfg(
            params=(DiffPhysicsParamSpec(group, 0, name="p", batched=False),)
        ),
    )
    for dims in (shape, (1, *shape)):
        leaf = torch.ones(dims, dtype=torch.float64, requires_grad=True)
        binding.set_physics_params({"p": leaf})
        active = binding.build_step_params()[group][0]
        override = binding.build_step_params({"p": leaf})[group][0]
        assert active.dtype == override.dtype == torch.float32
        (active.sum() + override.sum()).backward()
        torch.testing.assert_close(leaf.grad, torch.full_like(leaf, 2.0))
    for assign in (binding.set_physics_params, binding.build_step_params):
        with pytest.raises(ValueError, match="batched=False"):
            assign({"p": torch.ones(2, *shape)})


def test_grad_advdr_controller_requires_protocol() -> None:
    class _NotParamEnv:
        num_envs = 4
        device = torch.device("cpu")

    with pytest.raises(TypeError, match="DifferentiablePhysicsParamsProtocol"):
        GradAdvDRController(AdversarialDRCfg(), _NotParamEnv())  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-negative"):
        DiffPhysicsParamSpec("body_mass", -1)
    with pytest.raises(TypeError, match="booleans"):
        DiffPhysicsParamSpec("body_mass", 0, bounds=(False, True))

    roundtrip_cfg = DiffMuJoCoCfg(
        params=(
            DiffPhysicsParamSpec(
                "pair_friction", 0, bounds=((0.1, 0.2), (0.9, 1.0)), name="fric"
            ),
        ),
        trainable_param_groups=("body_mass", "actuator_kp"),
    )
    rebuilt = DiffMuJoCoCfg(**roundtrip_cfg.to_dict())
    assert rebuilt.params == roundtrip_cfg.params
    assert rebuilt.trainable_param_groups == ("body_mass", "actuator_kp")
    with pytest.raises(TypeError, match="list or tuple"):
        DiffMuJoCoCfg(trainable_param_groups={"body_mass"})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="list or tuple"):
        DiffMuJoCoCfg(trainable_param_groups=123)  # type: ignore[arg-type]


@pytest.mark.parametrize("update_mode", ["sign", "normalized"])
def test_grad_advdr_minimax_ascent_warmup_reseed_and_guards(update_mode: str) -> None:
    env = _SyntheticParamDiffEnv(num_envs=8, device="cpu", slope=2.0)
    assert isinstance(env, DifferentiablePhysicsParamsProtocol)

    cfg = AdversarialDRCfg(
        adv_frac=0.5,
        adv_alpha=0.25,
        adv_warmup_updates=2,
        adv_interval=1,
        adv_reseed_every_adv=0,
        update_mode=update_mode,  # type: ignore[arg-type]
        seed=42,
    )
    ctrl = GradAdvDRController(cfg, env)
    assert ctrl.n_adv == 4

    # 1. Warmup updates: uniform sampling only, no adversarial steps taken.
    for u in range(2):
        ctrl.before_update(u)
        assert env._phi is not None
        assert not env._phi["drag"].requires_grad
        telemetry = ctrl.after_update(u, {"skipped_update": 0.0})
        assert telemetry["adv_dr/steps_taken"] == 0.0
        assert telemetry["adv_dr/stepped"] == 0.0

    # 2. Skipped-update guard: even with valid grad, skipped_update=1.0 must not move phi.
    phi_before = ctrl.current_params()
    ctrl.before_update(2)
    assert env._phi is not None and env._phi["drag"].requires_grad
    loss = (2.0 * env._phi["drag"] - 0.5 * env._phi["bonus"]).sum()
    loss.backward()
    t_skip = ctrl.after_update(2, {"skipped_update": 1.0})
    assert t_skip["adv_dr/steps_taken"] == 0.0
    assert t_skip["adv_dr/stepped"] == 0.0
    torch.testing.assert_close(
        ctrl.current_params()["drag"][:4], phi_before["drag"][:4]
    )
    assert env._phi is not None and not env._phi["drag"].requires_grad

    # 3. Non-finite gradient guard: NaN grad must leave phi untouched & finite.
    ctrl.before_update(3)
    assert env._phi is not None
    env._phi["drag"].grad = torch.full_like(env._phi["drag"], float("nan"))
    env._phi["bonus"].grad = torch.full_like(env._phi["bonus"], float("inf"))
    t_nan = ctrl.after_update(3, {"skipped_update": 0.0})
    assert t_nan["adv_dr/stepped"] == 0.0
    assert torch.isfinite(ctrl.current_params()["drag"]).all()

    # 4. Valid minimax ascent steps push drag UP toward 2.2 and bonus DOWN toward 0.1.
    for u in range(4, 14):
        ctrl.before_update(u)
        assert env._phi is not None and env._phi["drag"].requires_grad
        loss = (2.0 * env._phi["drag"] - 0.5 * env._phi["bonus"]).sum()
        loss.backward()
        t_step = ctrl.after_update(u, {"skipped_update": 0.0})
        assert t_step["adv_dr/stepped"] == 1.0

    final_phi = ctrl.current_params()
    assert ctrl.adv_steps_taken == 10
    # Adversarial cohort saturates at minimax worst-case bounds!
    torch.testing.assert_close(
        final_phi["drag"][:4], torch.full((4,), 2.2), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        final_phi["bonus"][:4], torch.full((4,), 0.1), atol=1e-5, rtol=1e-5
    )
    # Anchor cohort stays strictly within bounds and is refreshed uniformly.
    assert (final_phi["drag"][4:] >= 0.2).all() and (final_phi["drag"][4:] <= 2.2).all()
    assert not torch.allclose(final_phi["drag"][4:], torch.full((4,), 2.2))

    # 5. Periodic re-seeding diversifies saturated adversarial worlds.
    reseed_cfg = AdversarialDRCfg(
        adv_frac=0.5,
        adv_alpha=0.5,
        adv_warmup_updates=0,
        adv_interval=1,
        adv_reseed_every_adv=3,
        adv_reseed_frac=0.5,
        seed=7,
    )
    reseed_ctrl = GradAdvDRController(reseed_cfg, env)
    for u in range(3):
        reseed_ctrl.before_update(u)
        assert env._phi is not None
        (2.0 * env._phi["drag"] - 0.5 * env._phi["bonus"]).sum().backward()
        reseed_ctrl.after_update(u, {"skipped_update": 0.0})
    after_reseed = reseed_ctrl.current_params()["drag"][:4]
    # Half of adversarial worlds were re-seeded uniformly away from the 2.2 ceiling.
    assert (after_reseed < 2.2).sum().item() >= 1


def test_learning_env_yaml_enables_grad_advdr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lightweight YAML run must apply the configured warmup and interval."""
    from embodichain.learning.rl.env import _LEARNING_ENV_REGISTRY
    from embodichain.learning.rl.train import train_from_config

    monkeypatch.setitem(_LEARNING_ENV_REGISTRY, "boundedtest", _SyntheticParamDiffEnv)
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "train.yaml"
    path.write_text(
        """trainer:
  learning_env: {name: BoundedTest}
  device: cpu
  num_envs: 4
  iterations: 3
  rollout_mode: ahac
  gradient_accumulation_steps: 2
  segment_length: 2
  adversarial_dr: {adv_warmup_updates: 1, adv_interval: 1, seed: 5}
policy:
  name: actor_only
  actor:
    type: mlp
    network_cfg: {hidden_sizes: [8], activation: tanh}
algorithm:
  name: apg
  cfg: {optimizer: {learning_rate: 0.001}}
""",
        encoding="utf-8",
    )
    summary = train_from_config(str(path))
    assert (summary["num_updates"], summary["global_step"]) == (3, 24)
    assert [m["train/adv_dr/steps_taken"] for m in summary["train_history"]] == [
        0,
        1,
        2,
    ]


def test_differentiable_trainer_orthogonal_grad_advdr_and_checkpoint(
    tmp_path: Path,
) -> None:
    # 1. Disabled path (default None): zero overhead, adversarial_dr is None.
    env_off = _SyntheticParamDiffEnv(num_envs=8, device="cpu")
    policy_off, algo_off = _make_policy_and_apg(env_off)
    trainer_off = DifferentiableTrainer(
        cfg=DifferentiableTrainerCfg(segment_length=4, rollout_mode="segmented"),
        env=env_off,
        policy=policy_off,
        algorithm=algo_off,
    )
    assert trainer_off.adversarial_dr is None
    res_off = trainer_off.train(total_updates=2)
    assert res_off["num_updates"] == 2
    assert "train/adv_dr/steps_taken" not in res_off["last_train_metrics"]

    # 2. Enabled Grad-AdvDR hooked orthogonally into DifferentiableTrainer.
    env = _SyntheticParamDiffEnv(num_envs=8, device="cpu", slope=2.0)
    policy, algo = _make_policy_and_apg(env)
    adv_cfg = AdversarialDRCfg(
        adv_frac=0.5,
        adv_alpha=0.25,
        adv_warmup_updates=1,
        adv_interval=1,
        adv_reseed_every_adv=0,
        seed=123,
    )
    trainer = DifferentiableTrainer(
        cfg=DifferentiableTrainerCfg(
            segment_length=4,
            rollout_mode="segmented",
            adversarial_dr=adv_cfg,
            checkpoint_dir=str(tmp_path),
        ),
        env=env,
        policy=policy,
        algorithm=algo,
    )
    assert trainer.adversarial_dr is not None
    summary = trainer.train(total_updates=8)
    assert summary["num_updates"] == 8
    last_m = summary["last_train_metrics"]
    assert last_m["train/adv_dr/steps_taken"] == 7.0
    # Minimax physics moved drag up near 2.2 and bonus down near 0.1!
    assert last_m["train/adv_dr/drag/mean"] > 1.95
    assert last_m["train/adv_dr/bonus/mean"] < 0.25

    # 3. Checkpoint save/load preserves GradAdvDRController state!
    ckpt_path = trainer.save_checkpoint(tmp_path / "advdr.pt")
    saved_phi = trainer.adversarial_dr.current_params()

    env2 = _SyntheticParamDiffEnv(num_envs=8, device="cpu", slope=2.0)
    policy2, algo2 = _make_policy_and_apg(env2)
    trainer2 = DifferentiableTrainer(
        cfg=DifferentiableTrainerCfg(
            segment_length=4,
            rollout_mode="segmented",
            adversarial_dr=adv_cfg,
            checkpoint_dir=str(tmp_path),
        ),
        env=env2,
        policy=policy2,
        algorithm=algo2,
    )
    trainer2.load_checkpoint(ckpt_path)
    assert trainer2.adversarial_dr is not None
    assert trainer2.adversarial_dr.adv_steps_taken == 7
    torch.testing.assert_close(
        trainer2.adversarial_dr.current_params()["drag"], saved_phi["drag"]
    )
    torch.testing.assert_close(
        trainer2.adversarial_dr.current_params()["bonus"], saved_phi["bonus"]
    )


@pytest.mark.parametrize(
    "error", ["worlds", "missing", "rng", "nan", "counter", "bounds"]
)
def test_invalid_adversarial_resume_does_not_mutate_trainer(
    tmp_path: Path, error: str
) -> None:
    from copy import deepcopy

    def build(worlds: int, *, drag_hi: float = 2.2) -> DifferentiableTrainer:
        env = _SyntheticParamDiffEnv(worlds)
        if drag_hi != 2.2:
            env._drag_bounds = (0.2, drag_hi)
        policy, algo = _make_policy_and_apg(env)
        return DifferentiableTrainer(
            DifferentiableTrainerCfg(
                segment_length=4,
                adversarial_dr=AdversarialDRCfg(seed=17, adv_warmup_updates=0),
            ),
            env,
            policy,
            algo,
        )

    source = build(8)
    source.update_once()
    path = source.save_checkpoint(tmp_path / "advdr.pt")
    payload = torch.load(path, weights_only=True)
    controller = payload["adversarial_dr"]
    if error == "missing":
        controller.clear()
    elif error == "rng":
        controller["rng_state"] = torch.zeros(1, dtype=torch.uint8)
    elif error == "nan":
        controller["phi"]["drag"][0] = torch.nan
    elif error == "counter":
        controller["adv_steps_taken"] = -1
    torch.save(payload, path)
    target = build(
        4 if error == "worlds" else 8,
        drag_hi=50.0 if error == "bounds" else 2.2,
    )

    def state():
        return deepcopy(
            (
                target.policy.state_dict(),
                target.algorithm.state_dict(),
                target.adversarial_dr.state_dict(),
                target.global_step,
                target.num_updates,
                torch.get_rng_state(),
            )
        )

    before = state()
    with pytest.raises(ValueError, match="adversarial"):
        target.load_checkpoint(path)
    torch.testing.assert_close(state(), before, atol=0, rtol=0)
    assert target.latest_checkpoint_path is None


def test_grad_advdr_normalized_heterogeneous_grads_interval_and_cancel() -> None:
    def single_step_delta(update_mode: str) -> torch.Tensor:
        env = _SyntheticParamDiffEnv(num_envs=8, device="cpu")
        cfg = AdversarialDRCfg(
            adv_frac=0.5,
            adv_alpha=0.1,
            adv_warmup_updates=0,
            adv_interval=2,
            adv_reseed_every_adv=0,
            update_mode=update_mode,  # type: ignore[arg-type]
            seed=11,
        )
        ctrl = GradAdvDRController(cfg, env)
        # Put all adversarial rows at midpoint so clamping does not hide step size.
        ctrl._phi["drag"][:4].fill_(1.2)
        before = ctrl.current_params()["drag"][:4].clone()

        # On-interval update 0: heterogeneous grads + one NaN row.
        ctrl.before_update(0)
        assert env._phi is not None and env._phi["drag"].requires_grad
        env._phi["drag"].grad = torch.tensor(
            [0.1, 1.0, 10.0, float("nan"), 0.0, 0.0, 0.0, 0.0]
        )
        env._phi["bonus"].grad = torch.zeros(8)
        t0 = ctrl.after_update(0, {"skipped_update": 0.0})
        assert t0["adv_dr/stepped"] == 1.0
        delta = ctrl.current_params()["drag"][:4] - before

        # Off-interval update 1 (adv_interval=2): params stay detached, no step.
        ctrl.before_update(1)
        assert env._phi is not None and not env._phi["drag"].requires_grad
        t1 = ctrl.after_update(1, {"skipped_update": 0.0})
        assert t1["adv_dr/stepped"] == 0.0

        # cancel_update() clears active leaves and resets env params to None.
        ctrl.before_update(2)
        assert env._phi is not None and env._phi["drag"].requires_grad
        ctrl.cancel_update()
        assert env._phi is None
        return delta

    delta_sign = single_step_delta("sign")
    delta_norm = single_step_delta("normalized")

    span = 2.0  # 2.2 - 0.2
    expected_sign = torch.tensor([0.1 * span, 0.1 * span, 0.1 * span, 0.0])
    rms = ((0.1**2 + 1.0**2 + 10.0**2) / 3.0) ** 0.5
    expected_norm = (
        0.1 * span * torch.tensor([0.1 / rms, 1.0 / rms, min(10.0 / rms, 1.0), 0.0])
    )
    torch.testing.assert_close(delta_sign, expected_sign, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(delta_norm, expected_norm, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(delta_sign[:3], delta_norm[:3])


def test_diff_mujoco_cfg_newton_guards_and_lazy_sim_import() -> None:
    """to_dexsim_newton_cfg disables Newton CUDA graph, rejects CPU/CHA, and stays lazy."""
    import os
    import subprocess
    import sys

    rl_cfg = DiffMuJoCoCfg.for_rl(
        params=(DiffPhysicsParamSpec("body_mass", 0, bounds=(0.5, 1.5), name="mass"),)
    )
    with pytest.raises(ValueError, match="DexUniCHA"):
        rl_cfg.to_dexsim_solver_cfg(kernel="cha")
    with pytest.raises(ValueError, match="CUDA"):
        rl_cfg.to_dexsim_newton_cfg(dt=0.01, num_substeps=1, device="cpu")

    newton_cfg = rl_cfg.to_dexsim_newton_cfg(
        dt=0.01,
        num_substeps=1,
        device="cuda:0",
        dexuni_kwargs={"mujoco_options": {"njmax": 100}},
    )
    assert newton_cfg.use_cuda_graph is False
    assert newton_cfg.solver_cfg.mujoco_options["njmax"] % 16 == 0
    assert newton_cfg.solver_cfg.mujoco_options["njmax"] >= 100

    # Importing DiffMuJoCoCfg and building a solver config must not import lab.sim.
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from embodichain.learning.rl.diff_mujoco import DiffMuJoCoCfg; "
                "DiffMuJoCoCfg.for_rl().to_dexsim_solver_cfg(); "
                "assert 'embodichain.lab.sim' not in sys.modules; "
                "assert 'embodichain.lab.sim.sim_manager' not in sys.modules"
            ),
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stdout + probe.stderr


def test_grad_advdr_multidim_pair_friction_and_binding_collision() -> None:
    """GradAdvDRController handles (num_envs, 2) params and binding rejects duplicate rows."""
    from types import SimpleNamespace
    from embodichain.lab._mujoco_parameters import DiffMuJoCoParamBinding

    dynamics = SimpleNamespace(
        param_spec=SimpleNamespace(
            index=lambda group, entity: 0, patch=lambda base, **groups: groups
        ),
        device="cpu",
        worlds=2,
        parameters=dict,
    )
    with pytest.raises(ValueError, match="Duplicate physics binding"):
        DiffMuJoCoParamBinding(
            dynamics,
            DiffMuJoCoCfg(
                params=(
                    DiffPhysicsParamSpec("body_mass", "body_a", name="m_a"),
                    DiffPhysicsParamSpec("body_mass", 0, name="m_b"),
                )
            ),
        )

    class _PairParamEnv(_SyntheticParamDiffEnv):
        def physics_param_bounds(self):
            return {
                "pair_scalar": (0.1, 0.9),
                "pair_vec": (
                    torch.tensor([0.2, 0.4], device=self.device),
                    torch.tensor([0.8, 1.2], device=self.device),
                ),
            }

        def default_physics_params(self, *, batched: bool = True):
            shape = (self.num_envs, 2) if batched else (2,)
            return {
                "pair_scalar": torch.full(shape, 0.5, device=self.device),
                "pair_vec": torch.full(shape, 0.5, device=self.device),
            }

    for update_mode in ("sign", "normalized"):
        env = _PairParamEnv(num_envs=4, device="cpu")
        ctrl = GradAdvDRController(
            AdversarialDRCfg(
                adv_frac=0.5,
                adv_alpha=0.2,
                adv_warmup_updates=0,
                adv_interval=1,
                adv_reseed_every_adv=0,
                update_mode=update_mode,  # type: ignore[arg-type]
                seed=21,
            ),
            env,
        )
        assert ctrl.current_params()["pair_scalar"].shape == (4, 2)
        assert ctrl.current_params()["pair_vec"].shape == (4, 2)
        ctrl.before_update(0)
        assert env._phi is not None
        loss = (
            env._phi["pair_scalar"][:, 0]
            - 2.0 * env._phi["pair_scalar"][:, 1]
            + 3.0 * env._phi["pair_vec"][:, 0]
            - env._phi["pair_vec"][:, 1]
        ).sum()
        loss.backward()
        telemetry = ctrl.after_update(0, {"skipped_update": 0.0})
        assert telemetry["adv_dr/stepped"] == 1.0
        state = ctrl.state_dict()
        ctrl2 = GradAdvDRController(ctrl.cfg, _PairParamEnv(num_envs=4, device="cpu"))
        ctrl2.load_state_dict(state)
        for key in ("pair_scalar", "pair_vec"):
            torch.testing.assert_close(
                ctrl2.current_params()[key], ctrl.current_params()[key], rtol=0, atol=0
            )


@pytest.mark.gpu
def test_checkpointed_bptt_compile_reduce_overhead_preserves_advdr_param_grads() -> (
    None
):
    """Checkpointed BPTT + reduce-overhead CUDA graphs preserves exact AdvDR param grads."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for reduce-overhead Grad-AdvDR regression test")
    from torch._inductor import cudagraph_trees

    class _CheckpointedParamEnv(_SyntheticParamDiffEnv):
        def capture_checkpoint_state(self) -> tuple[tuple[torch.Tensor, ...], Any]:
            return (self._state,), {"step_count": self._step_count.clone()}

        def restore_checkpoint_state(
            self,
            state_tensors: tuple[torch.Tensor, ...],
            metadata: Any,
        ) -> torch.Tensor:
            (self._state,) = state_tensors
            self._step_count = metadata["step_count"].clone()
            return self._state

        def step(self, action: torch.Tensor):
            a = action.reshape(self.num_envs, 1)
            if self._phi is not None:
                drag = self._phi["drag"]
                bonus = self._phi["bonus"]
            else:
                defaults = self.default_physics_params(batched=True)
                drag = defaults["drag"]
                bonus = defaults["bonus"]
            # Make drag and bonus couple through state dynamics across checkpoint blocks.
            next_x = (0.8 - 0.05 * drag.unsqueeze(-1)) * self._state[:, 0:1] + 0.5 * a
            next_v = 0.5 * self._state[:, 1:2] + (0.2 + 0.05 * bonus.unsqueeze(-1)) * a
            next_state = torch.cat((next_x, next_v), dim=1)
            reward = (
                -(next_x.squeeze(-1) - 0.5).square()
                - 0.2 * next_v.squeeze(-1).square()
                - 0.4 * drag
                + 0.3 * bonus
            )
            self._step_count += 1
            done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self._state = next_state
            return next_state, reward, done, done.clone(), {}

    def run(rollout_mode: str, *, compile_actor: bool):
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        env = _CheckpointedParamEnv(num_envs=8, device="cuda:0", max_steps=32)
        actor = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1)).to(
            env.device
        )
        policy = ActorOnly(2, 1, env.device, actor=actor)
        if compile_actor:
            policy.actor = torch.compile(
                policy.actor, mode="reduce-overhead", fullgraph=True
            )
        algo = APG(
            APGCfg(
                device="cuda:0",
                gamma=0.95,
                optimizer=OptimizerCfg(learning_rate=1e-2),
            ),
            policy,
        )
        adv_cfg = AdversarialDRCfg(
            adv_frac=0.5,
            adv_alpha=0.15,
            adv_warmup_updates=0,
            adv_interval=1,
            adv_reseed_every_adv=0,
            update_mode="normalized",
            seed=17,
        )
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode=rollout_mode,
                segment_length=2,
                update_horizon=5,
                deterministic_actions=True,
                rollout_seed=11,
                adversarial_dr=adv_cfg,
            ),
            env,
            policy,
            algo,
        )
        metrics = []
        for _ in range(2):
            if compile_actor:
                torch.compiler.cudagraph_mark_step_begin()
            metrics.append(trainer.update_once())
        assert trainer.adversarial_dr is not None
        return metrics, trainer.adversarial_dr.current_params()

    torch._dynamo.reset()
    cudagraph_trees.reset_cudagraph_trees()
    try:
        ref_metrics, ref_phi = run("complete", compile_actor=False)
        comp_metrics, comp_phi = run("checkpointed_bptt", compile_actor=True)
        for m_ref, m_comp in zip(ref_metrics, comp_metrics, strict=True):
            assert m_comp["skipped_update"] == 0.0
            assert m_comp["adv_dr/stepped"] == 1.0
            for key in ("loss", "grad_norm"):
                assert m_comp[key] == pytest.approx(m_ref[key], rel=1e-3, abs=1e-4)
        for key in ("drag", "bonus"):
            torch.testing.assert_close(
                comp_phi[key], ref_phi[key], rtol=1e-3, atol=1e-4
            )
    finally:
        cudagraph_trees.reset_cudagraph_trees()
        torch._dynamo.reset()
