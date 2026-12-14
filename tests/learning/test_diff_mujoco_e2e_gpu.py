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

"""End-to-end GPU integration tests: EmbodiChain DiffMuJoCo + Grad-AdvDR -> DexSim adjoint."""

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
    DiffMuJoCoEnvMixin,
    DiffPhysicsParamSpec,
    adjoint_contacts_valid,
)
from embodichain.learning.rl.algo import APG, APGCfg
from embodichain.learning.rl.policies import ActorOnly
from embodichain.learning.rl.utils import OptimizerCfg


def _has_dexsim_mujoco_adjoint() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from dexsim.engine.newton_physics import (  # noqa: F401
            DifferentiableContactView,
            MuJoCoAdjointCfg,
            PureMuJoCoFunctionalDynamics,
        )
    except (ImportError, AttributeError):
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _has_dexsim_mujoco_adjoint(),
    reason="CUDA and DexSim MuJoCoAdjointCfg are required for end-to-end GPU tests.",
)


class _DiffCartpoleMuJoCoEnv(DiffMuJoCoEnvMixin):
    """Minimal differentiable MuJoCo cartpole env using DiffMuJoCoCfg + DiffMuJoCoEnvMixin."""

    def __init__(
        self,
        num_envs: int,
        diff_cfg: DiffMuJoCoCfg,
        *,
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

        newton_cfg = diff_cfg.to_dexsim_newton_cfg(
            dt=dt,
            num_substeps=1,
            device=device,
            sync_to_dexsim=False,
            collision_pipeline_cfg=None,
            dexuni_kwargs={"request_body_acceleration": False},
        )
        newton_cfg.use_cuda_graph = False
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
        self._init_diff_mujoco(self._backend.functional_dynamics, diff_cfg)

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
        next_state, _contacts = self.step_differentiable_mujoco(
            self._mj_state, target=target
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
    diff_cfg = DiffMuJoCoCfg.for_rl(
        backward_precision=precision,  # type: ignore[arg-type]
        use_forward_cuda_graph=False,
        trainable_param_groups=("body_mass", "actuator_kp"),
        params_batched=False,
        params=(
            DiffPhysicsParamSpec(
                "body_mass", "pole", bounds=(0.2, 0.8), name="pole_mass"
            ),
            DiffPhysicsParamSpec(
                "dof_damping", "hinge", bounds=(0.05, 0.5), name="hinge_damp"
            ),
        ),
    )
    env = _DiffCartpoleMuJoCoEnv(num_envs=4, diff_cfg=diff_cfg)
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
        _obs, _ = env.reset(seed=0)
        act = torch.full((4, 1), 0.3, device="cuda:0", requires_grad=True)
        nxt, rew, _, _, _ = env.step(act)
        loss = -rew.sum() + 0.1 * nxt.square().sum()
        loss.backward()

        assert act.grad is not None and torch.isfinite(act.grad).all()
        assert leaves["pole_mass"].grad is not None
        assert torch.isfinite(leaves["pole_mass"].grad).all()
        assert leaves["pole_mass"].grad.abs().max().item() > 1e-6
        assert leaves["hinge_damp"].grad is not None
        assert torch.isfinite(leaves["hinge_damp"].grad).all()

        # Only the pole mass is replaced. The shared cart mass and actuator
        # gain should still receive gradients from the entire batch.
        groups = env.mujoco_dynamics.parameters()
        mass_grad = groups["body_mass"].grad
        assert mass_grad is not None
        assert mass_grad[0].abs() > 0
        assert mass_grad[1] == 0
        assert groups["actuator_kp"].grad.abs().max() > 0
    finally:
        env.close()


def test_batched_contact_force_mass_gradients_match_finite_difference() -> None:
    import warp as wp
    from dexsim.engine.newton_physics.newton_backend import NewtonBackend

    cfg = DiffMuJoCoCfg.for_rl(
        params=[DiffPhysicsParamSpec("body_mass", 0, name="mass")]
    )
    backend = NewtonBackend(cfg.to_dexsim_newton_cfg(dt=0.01))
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
        env = DiffMuJoCoEnvMixin()
        env._init_diff_mujoco(backend.functional_dynamics, cfg)
        state = env.mujoco_dynamics.default_mujoco_state()
        mass = env.default_physics_params()["mass"].requires_grad_()

        def force(m: torch.Tensor) -> torch.Tensor:
            _, contacts = env.step_differentiable_mujoco(state, params={"mass": m})
            return contacts.normal_force.sum(dim=-1)

        (grad,) = torch.autograd.grad(force(mass).sum(), mass)
        with torch.no_grad():
            delta = mass * 0.01
            reference = (force(mass + delta) - force(mass - delta)) / (2 * delta)
        assert (reference > 0).all()
        torch.testing.assert_close(grad, reference, rtol=0.01, atol=1e-4)
    finally:
        backend.close()


@pytest.mark.parametrize("collider", ["box", "mesh", "mesh_invalid"])
def test_adjoint_validity_flag_matches_gradient_finiteness(collider: str) -> None:
    """A step the adjoint cannot differentiate is flagged, never a silent NaN.

    World 0 rests on the ground, world 1 is lifted into free flight. The forward
    state is finite for either collider. The flag must name exactly the worlds
    whose state gradient is finite, whichever collider types the adjoint covers.
    """
    import newton
    import warp as wp
    from dexsim.engine.newton_physics.newton_backend import NewtonBackend

    half = 0.1
    cfg = DiffMuJoCoCfg.for_rl(
        mesh_contact_mode="invalid" if collider == "mesh_invalid" else "manifold",
        unsupported_pair_policy="ignore" if collider == "mesh_invalid" else "warn",
    )
    backend = NewtonBackend(cfg.to_dexsim_newton_cfg(dt=0.01))
    try:
        for _ in range(2):
            backend.builder.begin_world()
            backend.builder.add_ground_plane()
            # Start slightly inside the plane so the contact is active.
            body = backend.builder.add_body(
                xform=wp.transform((0.0, 0.0, half - 0.002), wp.quat_identity())
            )
            if collider == "box":
                backend.builder.add_shape_box(body, hx=half, hy=half, hz=half)
            else:
                # The same cube as a convex mesh.
                corners = [
                    (x, y, z)
                    for x in (-half, half)
                    for y in (-half, half)
                    for z in (-half, half)
                ]
                faces = [
                    (0, 1, 3, 2),
                    (4, 6, 7, 5),
                    (0, 4, 5, 1),
                    (2, 3, 7, 6),
                    (0, 2, 6, 4),
                    (1, 5, 7, 3),
                ]
                indices = [i for a, b, c, d in faces for i in (a, b, c, a, c, d)]
                backend.builder.add_shape_mesh(
                    body,
                    mesh=newton.Mesh(
                        np.asarray(corners, dtype=np.float32),
                        np.asarray(indices, dtype=np.int32),
                    ),
                )
            backend.builder.end_world()
        backend.finalize()
        env = DiffMuJoCoEnvMixin()
        env._init_diff_mujoco(backend.functional_dynamics, cfg)
        state = env.mujoco_dynamics.default_mujoco_state()
        state[1, 2] = 1.0
        state.requires_grad_()
        next_state, contacts = env.step_differentiable_mujoco(state)
        (grad,) = torch.autograd.grad(next_state.sum(), state)

        assert torch.isfinite(next_state).all()
        valid = adjoint_contacts_valid(contacts)
        assert valid.shape == (2,) and valid.dtype == torch.bool
        assert torch.equal(valid, torch.isfinite(grad).flatten(1).all(dim=1))
        assert valid[1], "free flight has no contact to differentiate"
        from dexsim.engine.newton_physics import MuJoCoAdjointCfg

        if collider == "box":
            assert valid[0], "plane-box contact is covered by the adjoint"
        elif collider == "mesh" and hasattr(MuJoCoAdjointCfg, "mesh_contact_mode"):
            assert valid[0], "plane-mesh is covered by default manifold mode"
        elif collider == "mesh_invalid":
            assert not valid[0], "mesh_contact_mode='invalid' flags mesh contact"
    finally:
        backend.close()


def test_e2e_gpu_differentiable_trainer_with_grad_advdr_on_dexsim(
    tmp_path: Path,
) -> None:
    diff_cfg = DiffMuJoCoCfg.for_rl(
        backward_precision="fp32_refined",
        params=(
            DiffPhysicsParamSpec(
                "body_mass", "pole", bounds=(0.20, 0.80), name="pole_mass"
            ),
            DiffPhysicsParamSpec(
                "dof_damping", "hinge", bounds=(0.05, 0.45), name="hinge_damp"
            ),
        ),
    )
    env = _DiffCartpoleMuJoCoEnv(num_envs=8, diff_cfg=diff_cfg, max_steps=16)
    try:
        actor = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 1))
        policy = ActorOnly(4, 1, env.device, actor=actor)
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
        summary = trainer.train(total_updates=8)
        assert summary["num_updates"] == 8
        last_m = summary["last_train_metrics"]
        assert last_m["train/adv_dr/steps_taken"] >= 4.0
        assert 0.20 <= last_m["train/adv_dr/pole_mass/mean"] <= 0.80
        assert 0.05 <= last_m["train/adv_dr/hinge_damp/mean"] <= 0.45

        assert trainer.adversarial_dr is not None
        cur_phi = trainer.adversarial_dr.current_params()
        assert torch.isfinite(cur_phi["pole_mass"]).all()
        assert torch.isfinite(cur_phi["hinge_damp"]).all()

        checkpoint = trainer.save_checkpoint(tmp_path / "advdr.pt")
        trainer.adversarial_dr.before_update(trainer.num_updates)
        expected = trainer.adversarial_dr.current_params()
        trainer.load_checkpoint(checkpoint)
        trainer.adversarial_dr.before_update(trainer.num_updates)
        for key, value in trainer.adversarial_dr.current_params().items():
            torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
    finally:
        env.close()


def test_unsupported_collider_pairs_warn_or_raise_at_build_time() -> None:
    """Unsupported mesh colliders are surfaced at finalize(), naming shapes."""
    import warnings
    import newton
    import warp as wp
    from dexsim.engine.newton_physics.newton_backend import NewtonBackend

    half = 0.1
    corners = [
        (x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)
    ]
    faces = [
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    ]
    indices = [i for a, b, c, d in faces for i in (a, b, c, a, c, d)]

    def _build_mesh_backend(policy: str, mode: str = "invalid") -> NewtonBackend:
        cfg = DiffMuJoCoCfg.for_rl(
            unsupported_pair_policy=policy, mesh_contact_mode=mode
        )
        backend = NewtonBackend(cfg.to_dexsim_newton_cfg(dt=0.01))
        backend.builder.begin_world()
        backend.builder.add_ground_plane()
        body = backend.builder.add_body(
            xform=wp.transform((0.0, 0.0, half - 0.002), wp.quat_identity())
        )
        backend.builder.add_shape_mesh(
            body,
            mesh=newton.Mesh(
                np.asarray(corners, dtype=np.float32),
                np.asarray(indices, dtype=np.int32),
            ),
        )
        backend.builder.end_world()
        return backend

    b_warn = _build_mesh_backend("warn")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            b_warn.finalize()
            _ = b_warn.functional_dynamics
        msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        assert any("mesh" in m and "plane" in m for m in msgs), msgs
        assert len(b_warn.functional_dynamics.unsupported_collider_pairs) >= 1
    finally:
        b_warn.close()

    b_raise = _build_mesh_backend("raise")
    try:
        with pytest.raises(ValueError, match="mesh"):
            b_raise.finalize()
            _ = b_raise.functional_dynamics
    finally:
        b_raise.close()

    # Default mesh_contact_mode="manifold" accepts plane-mesh with zero warnings.
    b_man = _build_mesh_backend("raise", mode="manifold")
    try:
        b_man.finalize()
        assert len(b_man.functional_dynamics.unsupported_collider_pairs) == 0
    finally:
        b_man.close()


def test_masked_invalid_worlds_do_not_poison_shared_policy_gradient_and_substeps_track_validity() -> (
    None
):
    """Verify: (1) finite forward contacts on mesh contact, (2) zero-seed per-row
    masking gives exact finite shared policy gradient, (3) unmasked invalid row
    still returns NaN, and (4) num_substeps=2 aggregates validity across substeps."""
    import newton
    import warp as wp
    from dexsim.engine.newton_physics import DifferentiableContactView
    from dexsim.engine.newton_physics.newton_backend import NewtonBackend

    half = 0.1
    corners = [
        (x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)
    ]
    faces = [
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    ]
    indices = [i for a, b, c, d in faces for i in (a, b, c, a, c, d)]

    cfg = DiffMuJoCoCfg.for_rl(
        unsupported_pair_policy="ignore", mesh_contact_mode="invalid"
    )
    backend = NewtonBackend(cfg.to_dexsim_newton_cfg(dt=0.01))
    try:
        for _ in range(2):
            backend.builder.begin_world()
            backend.builder.add_ground_plane()
            body = backend.builder.add_body(
                xform=wp.transform((0.0, 0.0, half - 0.002), wp.quat_identity())
            )
            backend.builder.add_shape_mesh(
                body,
                mesh=newton.Mesh(
                    np.asarray(corners, dtype=np.float32),
                    np.asarray(indices, dtype=np.int32),
                ),
            )
            backend.builder.end_world()
        backend.finalize()
        env = DiffMuJoCoEnvMixin()
        env._init_diff_mujoco(backend.functional_dynamics, cfg)
        base_state = env.mujoco_dynamics.default_mujoco_state()
        base_state[1, 2] = 1.0

        theta = torch.tensor([0.0], device=base_state.device, requires_grad=True)
        delta = torch.zeros_like(base_state)
        delta[:, 2] = theta
        next_state, contacts = env.step_differentiable_mujoco(base_state + delta)

        # Forward contacts stay finite (~119 N), NOT poisoned with NaN!
        assert torch.isfinite(contacts.raw).all()
        assert float(contacts.normal_force[0].detach().sum()) > 50.0
        valid = adjoint_contacts_valid(contacts)
        assert valid.tolist() == [False, True]
        assert contacts.invalid_reason is not None
        assert int(contacts.invalid_reason[0].item()) & (1 << 9)
        assert int(contacts.invalid_reason[1].item()) == 0

        # Masked loss (torch.where & boolean indexing) -> FINITE exact theta.grad!
        loss_where = torch.where(
            valid, next_state[:, 2], torch.zeros_like(next_state[:, 2])
        ).sum()
        (g_where,) = torch.autograd.grad(loss_where, theta, retain_graph=True)
        loss_idx = next_state[valid, 2].sum()
        (g_idx,) = torch.autograd.grad(loss_idx, theta, retain_graph=True)
        assert torch.isfinite(g_where).all() and torch.isfinite(g_idx).all()
        torch.testing.assert_close(
            g_where, torch.tensor([1.0], device=base_state.device), atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(g_idx, g_where)

        # Unmasked loss -> STILL fails loud with NaN!
        (g_unmasked,) = torch.autograd.grad(next_state[:, 2].sum(), theta)
        assert torch.isnan(g_unmasked).all()
    finally:
        backend.close()

    # Multi-substep (num_substeps=2): substep 0 hits mesh, substep 1 is free flight.
    cfg2 = DiffMuJoCoCfg.for_rl(
        unsupported_pair_policy="ignore", mesh_contact_mode="invalid"
    )
    backend2 = NewtonBackend(cfg2.to_dexsim_newton_cfg(dt=0.02, num_substeps=2))
    try:
        for _ in range(2):
            backend2.builder.begin_world()
            backend2.builder.add_ground_plane()
            body = backend2.builder.add_body(
                xform=wp.transform((0.0, 0.0, half - 0.002), wp.quat_identity())
            )
            backend2.builder.add_shape_mesh(
                body,
                mesh=newton.Mesh(
                    np.asarray(corners, dtype=np.float32),
                    np.asarray(indices, dtype=np.int32),
                ),
            )
            backend2.builder.end_world()
        backend2.finalize()
        fstate = backend2.create_functional_state()
        q = fstate.physical["joint_q"].detach().clone().reshape(2, 7)
        qd = fstate.physical["joint_qd"].detach().clone().reshape(2, 6)
        q[1, 2] = 1.0
        qd[0, 2] = 2.0
        q_flat = q.reshape(-1).detach().requires_grad_(True)
        fstate_in = type(fstate)(
            physical=dict(
                fstate.physical, joint_q=q_flat, joint_qd=qd.reshape(-1).detach()
            ),
            history=fstate.history,
        )
        out = backend2.functional_step(fstate_in, {}, publish=False)
        cv = DifferentiableContactView.from_state(out)
        valid2 = adjoint_contacts_valid(cv)
        assert valid2.tolist() == [False, True]
        assert out.history["adjoint_valid"].tolist() == [False, True]
        assert int(out.history["adjoint_invalid_reason"][0].item()) & (1 << 9)
        (gq,) = torch.autograd.grad(out.physical["joint_q"].sum(), q_flat)
        assert torch.equal(valid2, torch.isfinite(gq.reshape(2, 7)).all(dim=1))
    finally:
        backend2.close()
