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

"""End-to-end GPU integration tests: EmbodiChain differentiable MuJoCo + Grad-AdvDR -> DexSim adjoint."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

from embodichain.lab.differentiation import DiffPhysicsParamSpec
from embodichain.lab.sim.cfg.physics import _align_mujoco_adjoint_capacity
from embodichain.lab.sim.diff._mujoco_parameters import DiffMuJoCoParamBinding
from embodichain.learning.rl import (
    AdversarialDRCfg,
    DifferentiablePhysicsParamsProtocol,
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.rl.algo import APG, APGCfg
from embodichain.learning.rl.policies import ActorOnly
from embodichain.learning.rl.utils import OptimizerCfg

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable."),
]


def _build_adjoint_newton_cfg(
    adjoint_cfg: Any,
    *,
    dt: float = 0.01,
    num_substeps: int = 1,
    device: str = "cuda:0",
    sync_to_dexsim: bool = True,
    collision_pipeline_cfg: Any = None,
    request_body_acceleration: bool = True,
) -> Any:
    from dexsim.engine.newton_physics import DexUniSolverCfg, NewtonCfg

    solver = _align_mujoco_adjoint_capacity(
        DexUniSolverCfg(
            adjoint=adjoint_cfg,
            request_body_acceleration=request_body_acceleration,
        )
    )
    cfg = NewtonCfg(
        device=device,
        dt=float(dt),
        num_substeps=int(num_substeps),
        requires_grad=True,
        sync_to_dexsim=sync_to_dexsim,
        collision_pipeline_cfg=collision_pipeline_cfg,
        solver_cfg=solver,
    )
    cfg.use_cuda_graph = False
    return cfg


class _DiffCartpoleMuJoCoEnv:
    """Minimal differentiable MuJoCo cartpole env using native MuJoCoAdjointCfg + DiffMuJoCoParamBinding."""

    def __init__(
        self,
        num_envs: int,
        adjoint_cfg: Any,
        *,
        params: Sequence[DiffPhysicsParamSpec] = (),
        dt: float = 0.01,
        max_steps: int = 32,
        device: str = "cuda:0",
    ) -> None:
        import newton
        import warp as wp
        from dexsim.engine.newton_physics.newton_backend import NewtonBackend

        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.max_steps = int(max_steps)

        newton_cfg = _build_adjoint_newton_cfg(
            adjoint_cfg,
            dt=dt,
            num_substeps=1,
            device=device,
            sync_to_dexsim=False,
            collision_pipeline_cfg=None,
            request_body_acceleration=False,
        )
        assert not newton_cfg.use_cuda_graph
        self._backend = NewtonBackend(newton_cfg)

        for _ in range(self.num_envs):
            if self.num_envs > 1:
                self._backend.builder.begin_world()
            self._backend.builder.add_ground_plane(
                cfg=newton.ModelBuilder.ShapeConfig(mu=0.7)
            )
            cart = self._backend.builder.add_link(
                xform=wp.transform((0.0, 0.0, 1.2), wp.quat_identity()),
                mass=1.2,
                inertia=wp.mat33(0.05, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.05),
                label="cart",
            )
            self._backend.builder.add_shape_box(
                cart, hx=0.12, hy=0.08, hz=0.06, label="cart_geom"
            )
            pole = self._backend.builder.add_link(
                xform=wp.transform((0.0, 0.0, 1.2), wp.quat_identity()),
                mass=0.35,
                inertia=wp.mat33(0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.005),
                com=wp.vec3(0.0, 0.0, 0.3),
                label="pole",
            )
            self._backend.builder.add_shape_capsule(
                pole,
                xform=wp.transform((0.0, 0.0, 0.3), wp.quat_identity()),
                radius=0.03,
                half_height=0.3,
                label="pole_geom",
            )
            j_slider = self._backend.builder.add_joint_prismatic(
                parent=-1,
                child=cart,
                parent_xform=wp.transform((0.0, 0.0, 1.2), wp.quat_identity()),
                child_xform=wp.transform_identity(),
                axis=(1.0, 0.0, 0.0),
                target_ke=15.0,
                target_kd=1.5,
                armature=0.0,
                label="slider",
            )
            j_hinge = self._backend.builder.add_joint_revolute(
                parent=cart,
                child=pole,
                parent_xform=wp.transform_identity(),
                child_xform=wp.transform_identity(),
                axis=(0.0, 1.0, 0.0),
                target_ke=0.0,
                target_kd=0.0,
                armature=0.0,
                label="hinge",
            )
            self._backend.builder.add_articulation(
                [j_slider, j_hinge], label="cartpole"
            )
            if self.num_envs > 1:
                self._backend.builder.end_world()

        self._backend.finalize()
        self.mujoco_dynamics = self._backend.functional_dynamics
        self._param_binding = DiffMuJoCoParamBinding(
            self.mujoco_dynamics, SimpleNamespace(params=tuple(params))
        )

        self.single_observation_space = gym.spaces.Box(
            low=-10.0, high=10.0, shape=(4,), dtype=np.float32
        )
        self.single_action_space = gym.spaces.Box(
            low=-1.5, high=1.5, shape=(1,), dtype=np.float32
        )
        self._mj_state = self.mujoco_dynamics.default_mujoco_state()
        self._step_count = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

    def physics_param_bounds(
        self,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        return self._param_binding.physics_param_bounds()

    def default_physics_params(
        self,
        *,
        batched: bool = True,
    ) -> dict[str, torch.Tensor]:
        return self._param_binding.default_physics_params(batched=batched)

    def set_physics_params(
        self,
        params: Mapping[str, torch.Tensor] | None,
    ) -> None:
        self._param_binding.set_physics_params(params)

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
        state = self.mujoco_dynamics.default_mujoco_state()
        state[:, 1] = 0.15 * torch.randn(
            (self.num_envs,), device=self.device, generator=gen
        )
        self._mj_state = state
        self._step_count.zero_()
        return self._mj_state, {}

    def detach_state(self) -> torch.Tensor:
        self._mj_state = self._mj_state.detach()
        return self._mj_state

    def step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        target = action.reshape(self.num_envs, 1).clamp(-1.5, 1.5)
        next_state, _contacts = self.mujoco_dynamics.step_mujoco(
            self._mj_state,
            target=target,
            params=self._param_binding.build_step_params(),
        )
        # Keep pole upright (theta = next_state[:, 1]) and cart near 0.
        reward = (
            1.0
            - 2.0 * next_state[:, 1].square()
            - 0.2 * next_state[:, 0].square()
            - 0.05 * next_state[:, 3].square()
        )
        self._step_count += 1
        truncated = self._step_count >= self.max_steps
        terminated = torch.zeros_like(truncated)
        info: dict[str, Any] = {}
        if bool(truncated.any()):
            info["terminal_observation"] = next_state
            fresh = self.mujoco_dynamics.default_mujoco_state()
            fresh[:, 1] = 0.1
            next_state = torch.where(truncated.unsqueeze(-1), fresh, next_state)
            self._step_count = torch.where(
                truncated, torch.zeros_like(self._step_count), self._step_count
            )
        self._mj_state = next_state
        return next_state, reward, terminated, truncated, info

    def close(self) -> None:
        self._backend.close()


@pytest.mark.parametrize("precision", ["fp64", "fp32_refined", "fp32", "mixed"])
def test_diff_mujoco_env_precision_and_named_param_gradients(precision: str) -> None:
    from dexsim.engine.newton_physics import MuJoCoAdjointCfg

    adjoint_cfg = MuJoCoAdjointCfg.for_rl(
        precision=precision,  # type: ignore[arg-type]
        use_forward_cuda_graph=False,
        trainable_params=("body_mass", "actuator_kp"),
        params_batched=False,
    )
    params = (
        DiffPhysicsParamSpec("body_mass", "pole", bounds=(0.2, 0.8), name="pole_mass"),
        DiffPhysicsParamSpec(
            "dof_damping", "hinge", bounds=(0.05, 0.5), name="hinge_damp"
        ),
    )
    env = _DiffCartpoleMuJoCoEnv(num_envs=4, adjoint_cfg=adjoint_cfg, params=params)
    try:
        assert isinstance(env, DifferentiablePhysicsParamsProtocol)
        # Analytic adjoint does not allocate Warp tape .grad buffers on model.
        assert env._backend.model.requires_grad is False

        defaults = env.default_physics_params(batched=True)
        assert set(defaults) == {"pole_mass", "hinge_damp"}
        assert defaults["pole_mass"].shape == (4,)

        leaves = {
            k: v.detach().clone().requires_grad_(True) for k, v in defaults.items()
        }
        env.set_physics_params(leaves)
        init_state, _ = env.reset(seed=0)
        # Set non-zero initial positions and velocities across all 4 worlds so
        # cart mass, actuator kp, pole mass, and hinge damping all drive motion.
        init_state = init_state.clone()
        init_state[:, 0] = torch.tensor([0.4, -0.5, 0.35, -0.45], device=env.device)
        init_state[:, 2] = torch.tensor([0.3, -0.4, 0.25, -0.35], device=env.device)
        init_state[:, 3] = torch.tensor([0.5, -0.6, 0.4, -0.55], device=env.device)
        env._mj_state = init_state.clone()

        act0 = torch.tensor(
            [[1.1], [-0.9], [1.2], [-1.0]], device="cuda:0", requires_grad=True
        )
        act1 = torch.tensor(
            [[-0.8], [1.0], [-0.7], [0.9]], device="cuda:0", requires_grad=True
        )

        def eval_loss(
            a0: torch.Tensor,
            a1: torch.Tensor,
            params_map: dict[str, torch.Tensor],
            *,
            shared_overrides: dict[str, torch.Tensor] | None = None,
        ) -> torch.Tensor:
            env._mj_state = init_state.clone()
            env._step_count.zero_()
            env.set_physics_params(params_map)
            if shared_overrides is not None:
                # Temporary override on native trainable group tensors for FD.
                saved_native = {}
                groups = env.mujoco_dynamics.parameters()
                for gname, gval in shared_overrides.items():
                    saved_native[gname] = groups[gname].detach().clone()
                    groups[gname].data.copy_(gval)
                try:
                    _, r0, _, _, _ = env.step(a0)
                    s2, r1, _, _, _ = env.step(a1)
                finally:
                    for gname, orig in saved_native.items():
                        groups[gname].data.copy_(orig)
            else:
                _, r0, _, _, _ = env.step(a0)
                s2, r1, _, _, _ = env.step(a1)
            # Subtract the constant +1 reward baseline so float32 FD keeps full precision.
            return (1.0 - r0) + (1.0 - r1) + 0.1 * s2.square().sum(dim=-1)

        loss_vec = eval_loss(act0, act1, leaves)
        loss_vec.sum().backward()

        assert act0.grad is not None and torch.isfinite(act0.grad).all()
        assert leaves["pole_mass"].grad is not None
        assert torch.isfinite(leaves["pole_mass"].grad).all()
        assert leaves["hinge_damp"].grad is not None
        assert torch.isfinite(leaves["hinge_damp"].grad).all()

        # Central finite-difference oracle for all 4 worlds independently.
        tol = (
            dict(rtol=2e-3, atol=2e-4)
            if precision in ("fp64", "fp32_refined")
            else dict(rtol=3e-2, atol=1e-3)
        )
        with torch.no_grad():
            eps_a = 1e-3
            fd_act0 = (
                eval_loss(act0 + eps_a, act1, defaults)
                - eval_loss(act0 - eps_a, act1, defaults)
            ) / (2.0 * eps_a)
            assert (fd_act0.abs() > 1e-4).all()
            torch.testing.assert_close(act0.grad.squeeze(-1), fd_act0, **tol)

            for pname, eps_p in (("pole_mass", 5e-3), ("hinge_damp", 1e-3)):
                p_plus = {**defaults, pname: defaults[pname] + eps_p}
                p_minus = {**defaults, pname: defaults[pname] - eps_p}
                fd_p = (
                    eval_loss(act0, act1, p_plus) - eval_loss(act0, act1, p_minus)
                ) / (2.0 * eps_p)
                assert (fd_p.abs() > 1e-5).all(), f"world FD too small for {pname}"
                torch.testing.assert_close(leaves[pname].grad, fd_p, **tol)

        # Only the pole mass is replaced. The shared cart mass and actuator
        # gain should still receive gradients matching finite differences.
        groups = env.mujoco_dynamics.parameters()
        mass_grad = groups["body_mass"].grad
        kp_grad = groups["actuator_kp"].grad
        assert mass_grad is not None and kp_grad is not None
        assert mass_grad[1] == 0
        with torch.no_grad():
            base_mass = groups["body_mass"].detach().clone()
            eps_m = 2e-2
            m_plus, m_minus = base_mass.clone(), base_mass.clone()
            m_plus[0] += eps_m
            m_minus[0] -= eps_m
            fd_cart_mass = (
                eval_loss(
                    act0, act1, defaults, shared_overrides={"body_mass": m_plus}
                ).sum()
                - eval_loss(
                    act0, act1, defaults, shared_overrides={"body_mass": m_minus}
                ).sum()
            ) / (2.0 * eps_m)
            assert fd_cart_mass.abs() > 1e-4
            torch.testing.assert_close(mass_grad[0], fd_cart_mass, **tol)

            base_kp = groups["actuator_kp"].detach().clone()
            eps_k = 5e-2
            fd_kp = (
                eval_loss(
                    act0,
                    act1,
                    defaults,
                    shared_overrides={"actuator_kp": base_kp + eps_k},
                ).sum()
                - eval_loss(
                    act0,
                    act1,
                    defaults,
                    shared_overrides={"actuator_kp": base_kp - eps_k},
                ).sum()
            ) / (2.0 * eps_k)
            assert fd_kp.abs() > 1e-4
            torch.testing.assert_close(kp_grad[0], fd_kp, **tol)
    finally:
        env.close()


def test_gravity_axis_gradients_are_per_world_and_leave_other_axes_unchanged() -> None:
    from dexsim.engine.newton_physics import MuJoCoAdjointCfg

    adjoint = MuJoCoAdjointCfg.for_verification(
        trainable_params=("gravity",), params_batched=True, use_forward_cuda_graph=False
    )
    params = (
        DiffPhysicsParamSpec("gravity", "z", bounds=(-12.0, -6.0)),
        DiffPhysicsParamSpec("gravity", 0, batched=False),
    )
    env = _DiffCartpoleMuJoCoEnv(num_envs=3, adjoint_cfg=adjoint, params=params)
    try:
        dyn = env.mujoco_dynamics
        state = dyn.default_mujoco_state().clone()
        state[:, 1] = torch.tensor([0.20, 0.21, 0.22], device=env.device)
        targets = torch.zeros((3, 1), device=env.device)
        defaults = env.default_physics_params()
        assert defaults["gravity:z"].shape == (3,)
        assert defaults["gravity:0"].ndim == 0
        z = torch.tensor([-9.8, -8.9, -7.7], device=env.device, requires_grad=True)

        def step(g: torch.Tensor) -> torch.Tensor:
            patch = env._param_binding.build_step_params({"gravity:z": g})
            torch.testing.assert_close(
                patch["gravity"][:, :2], torch.zeros((3, 2), device=env.device)
            )
            result, _ = dyn.step_mujoco(state, target=targets, params=patch)
            return result[:, 3]

        (grad,) = torch.autograd.grad(step(z).sum(), z)
        with torch.no_grad():
            fd = (step(z + 0.01) - step(z - 0.01)) / 0.02
        assert torch.all(fd.abs() > 1e-5)
        torch.testing.assert_close(grad, fd, rtol=0.01, atol=1e-5)
    finally:
        env.close()


def test_batched_contact_force_mass_gradients_match_finite_difference() -> None:
    import warp as wp
    from dexsim.engine.newton_physics import MuJoCoAdjointCfg
    from dexsim.engine.newton_physics.newton_backend import NewtonBackend

    newton_cfg = _build_adjoint_newton_cfg(
        MuJoCoAdjointCfg.for_rl(params_batched=True), dt=0.01
    )
    backend = NewtonBackend(newton_cfg)
    try:
        for _ in range(2):
            backend.builder.begin_world()
            backend.builder.add_ground_plane()
            # Start slightly inside the plane so both worlds have active contact.
            body = backend.builder.add_body(
                xform=wp.transform((0.0, 0.0, 0.198), wp.quat_identity())
            )
            backend.builder.add_shape_sphere(body, radius=0.2)
            backend.builder.end_world()
        backend.finalize()
        dynamics = backend.functional_dynamics
        binding = DiffMuJoCoParamBinding(
            dynamics,
            SimpleNamespace(
                params=(DiffPhysicsParamSpec("body_mass", 0, name="mass"),)
            ),
        )
        state = dynamics.default_mujoco_state()
        mass = binding.default_physics_params()["mass"].requires_grad_()

        def force(m: torch.Tensor) -> torch.Tensor:
            _, contacts = dynamics.step_mujoco(
                state, params=binding.build_step_params({"mass": m})
            )
            return contacts.normal_force.sum(dim=-1)

        (grad,) = torch.autograd.grad(force(mass).sum(), mass)
        with torch.no_grad():
            delta = mass * 0.01
            reference = (force(mass + delta) - force(mass - delta)) / (2 * delta)
        assert (reference > 0).all()
        torch.testing.assert_close(grad, reference, rtol=0.01, atol=1e-4)
    finally:
        backend.close()


def test_e2e_gpu_differentiable_trainer_with_grad_advdr_on_dexsim(
    tmp_path: Path,
) -> None:
    from dexsim.engine.newton_physics import MuJoCoAdjointCfg

    adjoint_cfg = MuJoCoAdjointCfg.for_rl(
        precision="fp32_refined",
        params_batched=True,
    )
    params = (
        DiffPhysicsParamSpec(
            "body_mass", "pole", bounds=(0.20, 0.80), name="pole_mass"
        ),
        DiffPhysicsParamSpec(
            "dof_damping", "hinge", bounds=(0.05, 0.45), name="hinge_damp"
        ),
    )
    env = _DiffCartpoleMuJoCoEnv(
        num_envs=8, adjoint_cfg=adjoint_cfg, params=params, max_steps=16
    )
    try:
        torch.manual_seed(0)
        actor = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 1))
        policy = ActorOnly(4, 1, env.device, actor=actor)
        initial_weights = (
            nn.utils.parameters_to_vector(policy.parameters()).detach().clone()
        )
        algo = APG(
            cfg=APGCfg(
                device=str(env.device),
                gamma=0.98,
                optimizer=OptimizerCfg(learning_rate=3e-3),
            ),
            policy=policy,
        )
        trainer = DifferentiableTrainer(
            cfg=DifferentiableTrainerCfg(
                segment_length=8,
                rollout_mode="segmented",
                rollout_seed=0,
                deterministic_actions=True,
                adversarial_dr=AdversarialDRCfg(
                    adv_frac=0.5,
                    adv_alpha=0.15,
                    adv_warmup_updates=2,
                    adv_interval=1,
                    adv_reseed_every_adv=3,
                    adv_reseed_frac=0.25,
                    seed=0,
                ),
            ),
            env=env,
            policy=policy,
            algorithm=algo,
        )
        assert trainer.adversarial_dr is not None
        initial_phi = trainer.adversarial_dr.current_params()
        env.reset(seed=0)
        summary = trainer.train(total_updates=8)
        assert summary["num_updates"] == 8
        last_m = summary["last_train_metrics"]
        assert last_m["train/adv_dr/steps_taken"] == 6.0
        assert 0.20 <= last_m["train/adv_dr/pole_mass/mean"] <= 0.80
        assert 0.05 <= last_m["train/adv_dr/hinge_damp/mean"] <= 0.45

        cur_phi = trainer.adversarial_dr.current_params()
        assert torch.isfinite(cur_phi["pole_mass"]).all()
        assert torch.isfinite(cur_phi["hinge_damp"]).all()
        assert not torch.allclose(cur_phi["pole_mass"], initial_phi["pole_mass"])
        final_weights = nn.utils.parameters_to_vector(policy.parameters()).detach()
        assert not torch.allclose(final_weights, initial_weights)

        checkpoint = trainer.save_checkpoint(tmp_path / "advdr.pt")
        trainer.adversarial_dr.before_update(trainer.num_updates)
        expected = trainer.adversarial_dr.current_params()
        trainer.load_checkpoint(checkpoint)
        trainer.adversarial_dr.before_update(trainer.num_updates)
        for key, value in trainer.adversarial_dr.current_params().items():
            torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
    finally:
        env.close()
