# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Unit tests and finite-difference gradcheck for ComposableDiff & P0 decoupling."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

pytestmark = pytest.mark.no_sim
import torch

from embodichain.lab.differentiation import DiffPhysicsParamSpec, DifferentiationCfg
from embodichain.lab.gym.envs import EmbodiedEnvCfg
from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    JointDrivePropertiesCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    RigidObjectCfg,
    RobotCfg,
)
from embodichain.lab.sim.shapes import CubeCfg, SphereCfg


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU differentiable physics tests.")


def test_custom_group_param_spec_validation() -> None:
    """Custom parameter groups require explicit opt-in while preserving MuJoCo guards."""
    with pytest.raises(ValueError, match="Unknown physics parameter group"):
        DiffPhysicsParamSpec(group="contact_ke", entity=0)

    spec = DiffPhysicsParamSpec(
        group="contact_ke",
        entity=0,
        bounds=(100.0, 50000.0),
        name="ke",
        custom_group=True,
    )
    assert spec.resolved_name == "ke"
    assert spec.custom_group is True


def test_diff_cartpole_unmodified_on_composable_featherstone_fd_parity() -> None:
    """Existing DiffCartPole-v1 runs unmodified on ComposableDiffProvider (Featherstone) with exact FD gradients."""
    _require_cuda()
    from dexsim.engine.newton_physics import ProviderNewtonSolverCfg
    from embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_cartpole import (
        DiffCartPoleEnv,
    )
    from embodichain.extensions.solvers.physics.composable_diff import (
        ComposableDiffProvider,
    )

    num_envs = 4
    dt = 1.0 / 60.0
    solver_cfg = ProviderNewtonSolverCfg(
        provider_factory=ComposableDiffProvider,
        options={"integrator": "featherstone", "collision": "none"},
    )
    env_cfg = EmbodiedEnvCfg(
        num_envs=num_envs,
        max_episode_steps=100,
        sim_steps_per_control=1,
        robot=RobotCfg(
            uid="cartpole",
            build_pk_chain=False,
            joint_drive_props=JointDrivePropertiesCfg(
                drive_type="none", stiffness=0.0, damping=0.0
            ),
        ),
        differentiation=DifferentiationCfg(mode="dynamics"),
        sim_cfg=SimulationManagerCfg(
            headless=True,
            render_cfg=RenderCfg(renderer="no-render"),
            enable_ground_plane=False,
            arena_space=0.0,
            num_envs=num_envs,
            physics_cfg=NewtonPhysicsCfg(
                device="cuda:0",
                physics_dt=dt,
                num_substeps=2,
                requires_grad=True,
                collision_cfg=None,
                use_cuda_graph=False,
                sync_to_renderer=False,
                solver_cfg=solver_cfg,
            ),
        ),
    )
    env = DiffCartPoleEnv(env_cfg)
    try:
        obs0, _ = env.reset(seed=42)
        assert obs0.shape == (num_envs, 4)

        horizon = 5
        torch.manual_seed(7)
        actions_base = torch.empty((horizon, num_envs, 1), device="cuda:0").uniform_(
            -0.5, 0.5
        )

        def eval_loss(actions_seq: torch.Tensor) -> torch.Tensor:
            env.reset(seed=42)
            total = torch.zeros((), device="cuda:0")
            for t in range(horizon):
                _, rew, _, _, _ = env.step(actions_seq[t])
                total = total + rew.sum()
            return total

        a_var = actions_base.clone().detach().requires_grad_(True)
        loss = eval_loss(a_var)
        loss.backward()
        ad_grad = a_var.grad.detach().clone()
        assert torch.isfinite(ad_grad).all()
        assert ad_grad.abs().sum().item() > 1e-4

        eps = 1e-3
        for t, e in ((0, 0), (0, 2), (2, 1), (4, 3)):
            a_p = actions_base.clone()
            a_m = actions_base.clone()
            a_p[t, e, 0] += eps
            a_m[t, e, 0] -= eps
            with torch.no_grad():
                fd = (eval_loss(a_p) - eval_loss(a_m)).item() / (2.0 * eps)
            ad = ad_grad[t, e, 0].item()
            assert ad == pytest.approx(
                fd, rel=2e-2, abs=1e-4
            ), f"Mismatch at (t={t}, e={e}): ad={ad:.6f} vs fd={fd:.6f}"

        env.reset(seed=42)
        a_step = torch.full((num_envs, 1), 0.2, device="cuda:0", requires_grad=True)
        env.step(a_step)
        obs_part, _ = env.reset(options={"reset_ids": [0, 2]})
        assert obs_part.requires_grad
        env.step(torch.zeros_like(a_step))[1].sum().backward()
        assert a_step.grad[0].abs().sum().item() == 0.0
        assert a_step.grad[2].abs().sum().item() == 0.0
        assert a_step.grad[1].abs().sum().item() > 0.0

        env.reset(seed=42)
        tensors, meta = env.capture_checkpoint_state()
        obs_restored = env.restore_checkpoint_state(tensors, meta)
        assert obs_restored.shape == (num_envs, 4)

        env.graph_capture_mode = True
        env.reset(seed=42)
        obs_g, rew_g, _, _, _ = env.step(
            torch.zeros((num_envs, 1), device="cuda:0", requires_grad=True)
        )
        assert obs_g.shape == (num_envs, 4) and rew_g.requires_grad
    finally:
        env.close()


@pytest.mark.parametrize(
    "collision_mode,force_mode",
    [
        ("newton_tangent", "native"),
        ("newton_tangent", "kelvin_voigt"),
        ("newton_tangent", "softplus"),
        ("smooth_analytic", "softplus"),
    ],
)
def test_modular_rigid_contact_collision_fd_parity(
    collision_mode: str, force_mode: str
) -> None:
    """All 4 collision x contact-force combinations match central FD for rigid-ground impact & friction."""
    _require_cuda()
    from dexsim.engine.newton_physics import ProviderNewtonSolverCfg
    from embodichain.extensions.solvers.physics.composable_diff import (
        ComposableDiffProvider,
    )

    num_envs = 2
    dt = 0.004
    solver_cfg = ProviderNewtonSolverCfg(
        provider_factory=ComposableDiffProvider,
        options={
            "integrator": "semi_implicit",
            "collision": collision_mode,
            "contact_force": force_mode,
            "contact_ke": 5000.0,
            "contact_kd": 80.0,
            "contact_mu": 0.6,
            "contact_beta": 200.0,
            "friction_eps": 0.05,
        },
    )
    sim_cfg = SimulationManagerCfg(
        headless=True,
        render_cfg=RenderCfg(renderer="no-render"),
        enable_ground_plane=True,
        arena_space=0.0,
        num_envs=num_envs,
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=dt,
            num_substeps=1,
            requires_grad=True,
            collision_cfg=None,
            use_cuda_graph=False,
            sync_to_renderer=False,
            solver_cfg=solver_cfg,
        ),
    )
    sim = SimulationManager(sim_cfg)
    try:
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="ball",
                shape=SphereCfg(radius=0.1),
                init_pos=(0.0, 0.0, 0.088),
            )
        )
        sim.prepare()
        scene = sim.spawn_result
        base_state = scene.create_functional_state()
        service = scene.functional_dynamics

        def run_step(
            z_offset: torch.Tensor,
            vx_init: torch.Tensor,
            vz_init: torch.Tensor,
            ke_val: torch.Tensor | None = None,
            mu_val: torch.Tensor | None = None,
        ) -> torch.Tensor:
            bq = base_state.physical["body_q"].detach().clone()
            bqd = base_state.physical["body_qd"].detach().clone()
            z_delta = torch.zeros_like(bq)
            z_delta[:, 2] = z_offset
            bq = bq + z_delta
            vel_delta = torch.zeros_like(bqd)
            vel_delta[:, 0] = vx_init
            vel_delta[:, 2] = vz_init
            bqd = bqd + vel_delta
            st = type(base_state)(
                physical={
                    "joint_q": base_state.physical["joint_q"].detach().clone(),
                    "joint_qd": base_state.physical["joint_qd"].detach().clone(),
                    "body_q": bq,
                    "body_qd": bqd,
                },
                history=dict(base_state.history),
            )
            params = dict(service.parameters())
            if ke_val is not None:
                params["contact_ke"] = ke_val
            if mu_val is not None:
                params["contact_mu"] = mu_val
            nxt = scene.functional_step(st, {}, parameters=params, dt=dt, publish=False)
            return (
                1.5 * nxt.physical["body_qd"][:, 0]
                + 2.0 * nxt.physical["body_qd"][:, 2]
            ).sum()

        z0 = torch.tensor(0.0, device="cuda:0", requires_grad=True)
        vx0 = torch.tensor(0.8, device="cuda:0", requires_grad=True)
        vz0 = torch.tensor(-1.2, device="cuda:0", requires_grad=True)
        ke0 = torch.tensor([5000.0], device="cuda:0", requires_grad=True)
        mu0 = torch.tensor([0.6], device="cuda:0", requires_grad=True)

        loss = run_step(z0, vx0, vz0, ke0, mu0)
        loss.backward()

        eps_x = 1e-4
        with torch.no_grad():
            fd_z = (
                run_step(z0 + eps_x, vx0, vz0, ke0, mu0)
                - run_step(z0 - eps_x, vx0, vz0, ke0, mu0)
            ).item() / (2 * eps_x)
            fd_vx = (
                run_step(z0, vx0 + eps_x, vz0, ke0, mu0)
                - run_step(z0, vx0 - eps_x, vz0, ke0, mu0)
            ).item() / (2 * eps_x)
            fd_vz = (
                run_step(z0, vx0, vz0 + eps_x, ke0, mu0)
                - run_step(z0, vx0, vz0 - eps_x, ke0, mu0)
            ).item() / (2 * eps_x)

        assert z0.grad.item() == pytest.approx(fd_z, rel=2e-2, abs=1e-2)
        assert vx0.grad.item() == pytest.approx(fd_vx, rel=2e-2, abs=1e-2)
        assert vz0.grad.item() == pytest.approx(fd_vz, rel=2e-2, abs=1e-2)

        if force_mode != "native":
            eps_ke = 5.0
            eps_mu = 1e-3
            with torch.no_grad():
                fd_ke = (
                    run_step(z0, vx0, vz0, ke0 + eps_ke, mu0)
                    - run_step(z0, vx0, vz0, ke0 - eps_ke, mu0)
                ).item() / (2 * eps_ke)
                fd_mu = (
                    run_step(z0, vx0, vz0, ke0, mu0 + eps_mu)
                    - run_step(z0, vx0, vz0, ke0, mu0 - eps_mu)
                ).item() / (2 * eps_mu)
            assert ke0.grad.item() == pytest.approx(fd_ke, rel=3e-2, abs=1e-4)
            assert mu0.grad.item() == pytest.approx(fd_mu, rel=3e-2, abs=1e-3)
    finally:
        sim.close()


def test_smooth_analytic_collision_normal_derivative_and_precontact_gradient() -> None:
    """SmoothAnalyticCollision provides exact dn/dq on oblique sphere-sphere impact & non-zero pre-contact gradient."""
    _require_cuda()
    from dexsim.engine.newton_physics import ProviderNewtonSolverCfg
    from embodichain.extensions.solvers.physics.composable_diff import (
        ComposableDiffProvider,
    )

    dt = 0.004

    def build_sim(
        collision_mode: str, force_mode: str, gap_x: float
    ) -> SimulationManager:
        sim = SimulationManager(
            SimulationManagerCfg(
                headless=True,
                render_cfg=RenderCfg(renderer="no-render"),
                enable_ground_plane=False,
                arena_space=0.0,
                num_envs=1,
                physics_cfg=NewtonPhysicsCfg(
                    device="cuda:0",
                    physics_dt=dt,
                    num_substeps=1,
                    requires_grad=True,
                    collision_cfg=None,
                    use_cuda_graph=False,
                    sync_to_renderer=False,
                    solver_cfg=ProviderNewtonSolverCfg(
                        provider_factory=ComposableDiffProvider,
                        options={
                            "integrator": "semi_implicit",
                            "collision": collision_mode,
                            "contact_force": force_mode,
                            "contact_ke": 4000.0,
                            "contact_kd": 40.0,
                            "contact_mu": 0.0,
                            "contact_beta": 200.0,
                        },
                    ),
                ),
            )
        )
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="pusher",
                shape=SphereCfg(radius=0.1),
                init_pos=(0.0, 0.0, 0.5),
            )
        )
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="target",
                shape=SphereCfg(radius=0.1),
                init_pos=(0.2 + gap_x, 0.05, 0.5),
            )
        )
        sim.prepare()
        return sim

    sim_smooth = build_sim("smooth_analytic", "softplus", gap_x=-0.025)
    try:
        scene = sim_smooth.spawn_result
        base = scene.create_functional_state()

        def eval_oblique(dy: torch.Tensor) -> torch.Tensor:
            bq = base.physical["body_q"].detach().clone()
            delta = torch.zeros_like(bq)
            delta[1, 1] = dy
            st = type(base)(
                physical={
                    "joint_q": base.physical["joint_q"].detach().clone(),
                    "joint_qd": base.physical["joint_qd"].detach().clone(),
                    "body_q": bq + delta,
                    "body_qd": base.physical["body_qd"].detach().clone(),
                },
                history=dict(base.history),
            )
            nxt = scene.functional_step(st, {}, dt=dt, publish=False)
            return nxt.physical["body_qd"][1, 1]

        dy0 = torch.tensor(0.0, device="cuda:0", requires_grad=True)
        vy = eval_oblique(dy0)
        vy.backward()
        eps = 1e-4
        with torch.no_grad():
            fd_dy = (eval_oblique(dy0 + eps) - eval_oblique(dy0 - eps)).item() / (
                2 * eps
            )
        assert abs(fd_dy) > 1e-2
        assert dy0.grad.item() == pytest.approx(fd_dy, rel=2e-2, abs=1e-3)
    finally:
        sim_smooth.close()

    sim_pre_smooth = build_sim("smooth_analytic", "softplus", gap_x=0.008)
    sim_pre_hard = build_sim("newton_tangent", "kelvin_voigt", gap_x=0.008)
    try:
        for sim_obj, expect_nonzero in ((sim_pre_smooth, True), (sim_pre_hard, False)):
            scene = sim_obj.spawn_result
            base = scene.create_functional_state()
            dx = torch.tensor(0.0, device="cuda:0", requires_grad=True)
            bq = base.physical["body_q"].detach().clone()
            delta = torch.zeros_like(bq)
            delta[0, 0] = dx
            st = type(base)(
                physical={
                    "joint_q": base.physical["joint_q"].detach().clone(),
                    "joint_qd": base.physical["joint_qd"].detach().clone(),
                    "body_q": bq + delta,
                    "body_qd": base.physical["body_qd"].detach().clone(),
                },
                history=dict(base.history),
            )
            nxt = scene.functional_step(st, {}, dt=dt, publish=False)
            nxt.physical["body_qd"][1, 0].backward()
            if expect_nonzero:
                assert abs(dx.grad.item()) > 1e-3
            else:
                assert abs(dx.grad.item()) == 0.0
    finally:
        sim_pre_smooth.close()
        sim_pre_hard.close()


def test_custom_user_contact_force_module_hotswap_and_sysid(tmp_path) -> None:
    """Users can pass a custom DiffContactForceModule and optimize physics params through DifferentiableEnv."""
    _require_cuda()
    from dexsim.engine.newton_physics import ProviderNewtonSolverCfg
    from embodichain.extensions.solvers.physics.composable_diff import (
        ComposableDiffProvider,
        SmoothAnalyticCollision,
    )

    class _CustomExponentialBarrierContact:
        uses_native_solver_contacts = False

        def prepare(self, model, device, *, num_worlds: int) -> None:
            del model, device, num_worlds

        def compute_forces_warp(self, *args, **kwargs):
            raise NotImplementedError

        def compute_forces_torch(self, body_q, body_qd, contacts, params, *, dt: float):
            del dt
            tc = contacts.torch_contacts
            body_count = int(tc["body_count"])
            num_worlds = int(tc["num_worlds"])
            body_b = tc["body_b"]
            world = tc["world"].clamp(0, num_worlds - 1)
            d = tc["distance"]
            n = tc["normal"]
            ke = params["contact_ke"][world]
            fn = ke * 1e-2 * torch.exp((-100.0 * d).clamp(-30.0, 10.0))
            f_b = fn.unsqueeze(-1) * n
            wrench_b = torch.cat((f_b, torch.zeros_like(f_b)), dim=-1)
            body_f = torch.zeros(
                (body_count, 6), dtype=body_q.dtype, device=body_q.device
            )
            mask = body_b >= 0
            body_f = body_f.index_add(0, body_b[mask], wrench_b[mask])
            nf = torch.zeros((num_worlds,), dtype=body_q.dtype, device=body_q.device)
            nf = nf.index_add(0, world, fn)
            return body_f, nf.unsqueeze(-1)

    anchor_urdf = tmp_path / "anchor.urdf"
    anchor_urdf.write_text(
        '<robot name="anchor"><link name="base"><inertial><mass value="1"/>'
        '<inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial></link></robot>'
    )

    class _DropBallEnv(DifferentiableEnv):
        def _setup_robot(self, **kwargs):
            del kwargs
            self.single_action_space = gym.spaces.Box(
                -1.0, 1.0, shape=(1,), dtype=np.float32
            )
            self.single_observation_space = gym.spaces.Box(
                -np.inf, np.inf, shape=(2,), dtype=np.float32
            )
            return self.robot

        def _declare_robot(self, **kwargs):
            self.sim.add_rigid_object(
                RigidObjectCfg(
                    uid="cube",
                    shape=CubeCfg(size=(0.2, 0.2, 0.2)),
                    init_pos=(0.0, 0.0, 0.095),
                )
            )
            return super()._declare_robot(**kwargs)

        def _map_action(self, state, action):
            del state
            fz = action[:, 0] * 10.0
            z = torch.zeros_like(fz)
            w = torch.stack((z, z, fz, z, z, z), dim=-1)
            return {"wrench": self.dynamics_view.body_wrench_tensor("cube", w)}

        def _observe(self, state, task):
            del task
            pos, _ = self.dynamics_view.body_poses(state, "cube")
            vel, _ = self.dynamics_view.body_velocities(state, "cube")
            return torch.stack((pos[:, 2], vel[:, 2]), dim=-1)

        def _evaluate_transition(self, previous, action, successor, task):
            del previous, action
            obs = self._observe(successor, task)
            rew = -((obs[:, 0] - 0.12) ** 2)
            done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            return rew, done, done, task, {}

    env = _DropBallEnv(
        EmbodiedEnvCfg(
            num_envs=2,
            max_episode_steps=20,
            sim_steps_per_control=1,
            robot=RobotCfg(uid="anchor", fpath=str(anchor_urdf), build_pk_chain=False),
            differentiation=DifferentiationCfg(
                mode="dynamics",
                params=(
                    DiffPhysicsParamSpec(
                        group="contact_ke",
                        entity=0,
                        bounds=(100.0, 20000.0),
                        name="ke",
                        batched=False,
                        custom_group=True,
                    ),
                ),
            ),
            sim_cfg=SimulationManagerCfg(
                headless=True,
                render_cfg=RenderCfg(renderer="no-render"),
                enable_ground_plane=True,
                arena_space=0.0,
                num_envs=2,
                physics_cfg=NewtonPhysicsCfg(
                    device="cuda:0",
                    physics_dt=0.005,
                    num_substeps=1,
                    requires_grad=True,
                    collision_cfg=None,
                    use_cuda_graph=False,
                    sync_to_renderer=False,
                    solver_cfg=ProviderNewtonSolverCfg(
                        provider_factory=ComposableDiffProvider,
                        options={
                            "integrator": "semi_implicit",
                            "collision": SmoothAnalyticCollision(),
                            "contact_force": _CustomExponentialBarrierContact(),
                        },
                    ),
                ),
            ),
        )
    )
    try:
        assert env.differentiation_spec.physics_params is True
        assert "contact_impulse" in env.differentiation_spec.signals

        def rollout(
            ke_val: torch.Tensor, act_val: torch.Tensor
        ) -> tuple[torch.Tensor, dict]:
            env.reset(seed=0)
            env.set_physics_params({"ke": ke_val})
            total = torch.zeros((), device="cuda:0")
            last_info = {}
            for _ in range(5):
                _, rew, _, _, last_info = env.step(act_val)
                total = total + rew.sum()
            return total, last_info

        ke_var = torch.tensor(2000.0, device="cuda:0", requires_grad=True)
        act = torch.zeros((2, 1), device="cuda:0", requires_grad=True)
        loss, info = rollout(ke_var, act)
        assert "contact_impulse" in info
        loss.backward()
        assert ke_var.grad is not None and abs(ke_var.grad.item()) > 1e-7
        assert act.grad is not None and act.grad.abs().sum().item() > 1e-6

        eps = 25.0
        with torch.no_grad():
            lp, _ = rollout(
                torch.tensor(2000.0 + eps, device="cuda:0"),
                torch.zeros((2, 1), device="cuda:0"),
            )
            lm, _ = rollout(
                torch.tensor(2000.0 - eps, device="cuda:0"),
                torch.zeros((2, 1), device="cuda:0"),
            )
        fd_ke = (lp - lm).item() / (2.0 * eps)
        assert ke_var.grad.item() == pytest.approx(fd_ke, rel=2e-2, abs=1e-9)
    finally:
        env.close()
