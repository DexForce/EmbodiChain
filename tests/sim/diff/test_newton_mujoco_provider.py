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
"""Tests for external FunctionalDynamics decoupling and NewtonMuJoCoProvider."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Mapping

import gymnasium as gym
import numpy as np
import pytest
import torch
import warp as wp
import yaml

newton = pytest.importorskip("newton")
pytest.importorskip("dexsim")

from dexsim.engine.newton_physics import (
    FunctionalSolverState,
    NewtonSolverCapabilities,
    NewtonSolverContext,
    NewtonSolverExtension,
    ProviderNewtonSolverCfg,
)
from embodichain.lab.differentiation import DifferentiationCfg
from embodichain.lab.gym.envs.embodied_env import EmbodiedEnvCfg
from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.sim import SimulationManagerCfg
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.lab.sim.cfg.physics import NewtonPhysicsCfg
from embodichain.lab.sim.diff import (
    DifferentiableDynamicsView,
    NewtonMuJoCoProvider,
    is_newton_mujoco_differentiable,
)
from embodichain.lab.sim.diff import _transition as transition_mod
from embodichain.lab.sim.objects import Robot
from embodichain.utils.cuda_graph import coordinated_cuda_graph


class _DummyExternalFunctionalDynamics:
    """Minimal FunctionalDynamics protocol implementation without DexUni adjoint."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.actuator_names = ("act_a", "act_b")
        self.mj_model = SimpleNamespace(
            nq=2,
            nv=2,
            nu=2,
            nbody=3,
            qpos0=np.zeros(2, dtype=np.float32),
            actuator_biasprm=np.zeros((2, 3), dtype=np.float32),
            actuator_trnid=np.zeros((2, 2), dtype=np.int32),
        )
        self.mujoco_solver = None

    def create_state(self, native_state: Any) -> FunctionalSolverState:
        del native_state
        return FunctionalSolverState(
            physical={"joint_q": torch.zeros(4, device=self.device)},
            history={"mujoco_state": torch.zeros((2, 4), device=self.device)},
        )

    def parameters(self) -> Mapping[str, torch.Tensor]:
        return MappingProxyType({})

    def step(
        self,
        state: FunctionalSolverState,
        control: Any,
        parameters: Mapping[str, Any],
        dt: float,
    ) -> FunctionalSolverState:
        del control, parameters, dt
        return state

    def commit(self, state: FunctionalSolverState) -> None:
        del state

    def reset_history(
        self,
        state: FunctionalSolverState,
        reset_state: FunctionalSolverState,
        world_mask: Any | None,
    ) -> tuple[Mapping[str, Any], Any | None]:
        del state, world_mask
        return dict(reset_state.history), None

    def mujoco_to_newton(
        self, mj_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = mj_state.shape[0]
        return (
            mj_state[:, :2].reshape(-1),
            mj_state[:, 2:].reshape(-1),
            torch.zeros((b * 2, 7), device=mj_state.device),
            torch.zeros((b * 2, 6), device=mj_state.device),
        )


def test_decoupled_dynamics_view_and_transition_accept_external_provider() -> None:
    """Dynamics view, transition, and DifferentiableEnv validation accept FunctionalDynamics providers."""
    service = _DummyExternalFunctionalDynamics(torch.device("cpu"))
    view = DifferentiableDynamicsView(service, num_envs=2)
    assert view.nq == 2
    assert view.nv == 2
    assert view.nu == 2
    assert view.actuator_names == ("act_a", "act_b")

    seen_controls: list[dict[str, Any]] = []

    class _FakeScene:
        topology_revision = 1
        functional_dynamics = service

        def dynamics_metadata(self) -> dict[str, Any]:
            return {"world_count": 2, "particle_count": 0, "solver_type": "provider"}

        def dynamics_capabilities(self) -> NewtonSolverCapabilities:
            return NewtonSolverCapabilities(
                devices=("cpu",),
                supported_control_fields=("target", "wrench"),
            )

        def create_functional_state(self) -> FunctionalSolverState:
            return service.create_state(None)

        def functional_step(
            self,
            state: FunctionalSolverState,
            control: Mapping[str, Any],
            parameters: Any = None,
            dt: float = 0.01,
            publish: bool = False,
        ) -> FunctionalSolverState:
            del parameters, dt, publish
            seen_controls.append(dict(control))
            return state

    sim = SimpleNamespace(
        num_envs=2,
        spawn_result=_FakeScene(),
        _spawn_scene=SimpleNamespace(arena_names=("env0", "env1")),
        sim_config=SimpleNamespace(
            physics_dt=0.01,
            physics_cfg=SimpleNamespace(num_substeps=1),
        ),
    )
    tr = transition_mod._SceneTransition(
        sim,
        DifferentiationCfg(mode="dynamics", actuator_names=("act_b", "act_a")),
        intervals=1,
    )
    _, signals = tr.advance(
        tr.initial, {"target": torch.tensor([[1.0, 2.0], [3.0, 4.0]])}
    )
    assert signals == {}
    torch.testing.assert_close(
        seen_controls[0]["target"], torch.tensor([[2.0, 1.0], [4.0, 3.0]])
    )
    converted = tr.functional_state_from_mujoco(torch.ones((2, 4)))
    torch.testing.assert_close(converted.physical["joint_q"], torch.ones(4))
    torch.testing.assert_close(converted.history["mujoco_state"], torch.ones((2, 4)))

    with pytest.raises(ValueError, match="control keys subset"):
        tr.advance(tr.initial, {"joint_f": torch.zeros((2, 2))})

    # External ProviderNewtonSolverCfg passes DifferentiableEnv._setup_scene() without DexUni adjoint.
    cfg = EmbodiedEnvCfg(
        sim_cfg=SimulationManagerCfg(
            physics_cfg=NewtonPhysicsCfg(
                requires_grad=True,
                solver_cfg=ProviderNewtonSolverCfg(
                    provider_factory=NewtonMuJoCoProvider,
                    options={"forward_only": True},
                ),
                use_cuda_graph=False,
            ),
            num_envs=2,
            headless=True,
        ),
        differentiation=DifferentiationCfg(mode="dynamics"),
    )
    env = object.__new__(DifferentiableEnv)
    env.cfg = cfg
    env.sim = SimpleNamespace(has_native_renderer=False)
    seen: list[str] = []
    orig_super = DifferentiableEnv.__mro__[1]._setup_scene
    try:
        DifferentiableEnv.__mro__[1]._setup_scene = lambda self, **kw: seen.append("ok")
        env._setup_scene()
    finally:
        DifferentiableEnv.__mro__[1]._setup_scene = orig_super
    assert seen == ["ok"]


class _FeatherstoneTapeStepFn(torch.autograd.Function):
    """Warp-tape bridge for Newton SolverFeatherstone (used to test generic tape BPTT)."""

    @staticmethod
    def forward(ctx, joint_q, joint_qd, joint_f, solver, model, dt):
        device = joint_q.device
        stream = wp.stream_from_torch(torch.cuda.current_stream(device))
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            s_in = model.state(requires_grad=True)
            s_out = model.state(requires_grad=True)
            ctrl = model.control()
            ctrl.joint_f.requires_grad = True
            wp.to_torch(s_in.joint_q).copy_(joint_q.detach())
            wp.to_torch(s_in.joint_qd).copy_(joint_qd.detach())
            wp.to_torch(ctrl.joint_f).copy_(joint_f.detach())
            s_in.clear_forces()
            tape = wp.Tape()
            with tape:
                newton.eval_fk(model, s_in.joint_q, s_in.joint_qd, s_in)
                solver.step(s_in, s_out, ctrl, None, float(dt))
            out_q = wp.to_torch(s_out.joint_q).clone()
            out_qd = wp.to_torch(s_out.joint_qd).clone()
            out_bq = wp.to_torch(s_out.body_q).clone()
            out_bqd = wp.to_torch(s_out.body_qd).clone()
        ctx.tape = tape
        ctx.s_in = s_in
        ctx.s_out = s_out
        ctx.ctrl = ctrl
        ctx.device = device
        return out_q, out_qd, out_bq, out_bqd

    @staticmethod
    def backward(ctx, g_q, g_qd, g_bq, g_bqd):
        stream = wp.stream_from_torch(torch.cuda.current_stream(ctx.device))
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            grads = {}
            if g_q is not None:
                grads[ctx.s_out.joint_q] = wp.from_torch(g_q.contiguous())
            if g_qd is not None:
                grads[ctx.s_out.joint_qd] = wp.from_torch(g_qd.contiguous())
            if g_bq is not None:
                grads[ctx.s_out.body_q] = wp.from_torch(
                    g_bq.contiguous(), dtype=wp.transform
                )
            if g_bqd is not None:
                grads[ctx.s_out.body_qd] = wp.from_torch(
                    g_bqd.contiguous(), dtype=wp.spatial_vector
                )
            ctx.tape.backward(grads=grads)
            grad_q = (
                wp.to_torch(ctx.s_in.joint_q.grad).clone()
                if ctx.needs_input_grad[0]
                else None
            )
            grad_qd = (
                wp.to_torch(ctx.s_in.joint_qd.grad).clone()
                if ctx.needs_input_grad[1]
                else None
            )
            grad_f = (
                wp.to_torch(ctx.ctrl.joint_f.grad).clone()
                if ctx.needs_input_grad[2]
                else None
            )
            ctx.tape.zero()
        return grad_q, grad_qd, grad_f, None, None, None


class _TapeFeatherstoneDynamics:
    def __init__(self, solver: Any, model: Any) -> None:
        self._solver = solver
        self._model = model
        self.device = torch.device(str(model.device))

    def create_state(self, native_state: Any) -> FunctionalSolverState:
        physical = {
            name: wp.to_torch(getattr(native_state, name)).detach().clone()
            for name in ("joint_q", "joint_qd", "body_q", "body_qd")
            if getattr(native_state, name, None) is not None
            and getattr(native_state, name).size > 0
        }
        return FunctionalSolverState(physical=physical, history={})

    def parameters(self) -> Mapping[str, torch.Tensor]:
        return MappingProxyType({})

    def step(self, state, control, parameters, dt) -> FunctionalSolverState:
        del parameters
        out_q, out_qd, out_bq, out_bqd = _FeatherstoneTapeStepFn.apply(
            state.physical["joint_q"],
            state.physical["joint_qd"],
            control["joint_f"],
            self._solver,
            self._model,
            float(dt),
        )
        return FunctionalSolverState(
            physical={
                "joint_q": out_q,
                "joint_qd": out_qd,
                "body_q": out_bq,
                "body_qd": out_bqd,
            },
            history={},
        )

    def commit(self, state: FunctionalSolverState) -> None:
        del state

    def reset_history(self, state, reset_state, world_mask):
        del state, reset_state, world_mask
        return {}, None


class _TapeFeatherstoneProvider:
    def register_custom_attributes(
        self, builder: Any, options: Mapping[str, Any]
    ) -> None:
        del builder, options

    def create(
        self, context: NewtonSolverContext, options: Mapping[str, Any]
    ) -> NewtonSolverExtension:
        del options
        solver = newton.solvers.SolverFeatherstone(
            context.model, update_mass_matrix_interval=1
        )
        return NewtonSolverExtension(
            native_solver=solver,
            capabilities=NewtonSolverCapabilities(
                devices=("cuda",),
                reset=True,
                cuda_graph=False,
                reduced_coordinates=True,
                functional_contacts=True,
                external_wrenches=False,
                supported_control_fields=("joint_f",),
            ),
            functional=_TapeFeatherstoneDynamics(solver, context.model),
        )


_CARTPOLE_DIR = (
    Path(__file__).resolve().parents[3]
    / "extensions"
    / "src"
    / "embodichain"
    / "extensions"
    / "benchmarks"
    / "model_based_rl"
    / "tasks"
    / "configs"
    / "balance_flight"
    / "diff_cartpole"
)


class _TapeCartPoleEnv(DifferentiableEnv):
    def _declare_robot(self, **kwargs: Any) -> Robot:
        robot_cfg = self.cfg.robot
        assert isinstance(robot_cfg, RobotCfg)
        robot_cfg.fpath = str(_CARTPOLE_DIR / "cartpole.urdf")
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        del kwargs
        self.active_joint_ids = list(range(self.robot.dof))
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        self._dof = self.robot.dof
        self._init_span = torch.tensor(
            [0.5, 0.35, 0.2, 0.2], dtype=torch.float32, device=self.device
        )

    def _initial_physical_state(self, ids, rng, base):
        del ids
        samples = (
            torch.empty(
                (self.num_envs, 4), dtype=torch.float32, device=self.device
            ).uniform_(-1.0, 1.0, generator=rng)
            * self._init_span
        )
        phys = dict(base.physical)
        phys["joint_q"] = samples[:, :2].reshape(-1).contiguous()
        phys["joint_qd"] = samples[:, 2:].reshape(-1).contiguous()
        return FunctionalSolverState(physical=phys, history={})

    def _map_action(self, state, action):
        del state
        f_cart = 50.0 * action[:, 0]
        return {
            "joint_f": torch.stack((f_cart, torch.zeros_like(f_cart)), dim=-1).reshape(
                -1
            )
        }

    def _observe(self, state, task):
        del task
        jq = state.physical["joint_q"].reshape(self.num_envs, self._dof)
        jqd = state.physical["joint_qd"].reshape(self.num_envs, self._dof)
        return torch.cat((jq, jqd), dim=-1)

    def _evaluate_transition(self, previous, action, successor, task):
        del previous, action
        obs = self._observe(successor, task)
        x, theta, xd, thetad = obs[:, 0], obs[:, 1], obs[:, 2], obs[:, 3]
        reward = -(
            theta.square()
            + 0.1 * x.square()
            + 0.01 * xd.square()
            + 0.01 * thetad.square()
        )
        term = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return reward, term, torch.zeros_like(term), task, {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_external_warp_tape_provider_bptt_detach_and_partial_reset_gpu() -> None:
    """Generic wp.Tape rigid-body provider works end-to-end in DifferentiableEnv."""
    env_yaml = _CARTPOLE_DIR / "env.yaml"
    if not env_yaml.exists():
        pytest.skip("DiffCartPole benchmark config not present")

    cfg = config_to_cfg(yaml.safe_load(env_yaml.read_text()))
    cfg.num_envs = 4
    cfg.differentiation.actuator_names = ()
    cfg.robot.attrs.collision_props.contype = None
    cfg.robot.attrs.collision_props.conaffinity = None
    cfg.sim_cfg.physics_cfg.solver_cfg = ProviderNewtonSolverCfg(
        provider_factory=_TapeFeatherstoneProvider,
        options={},
    )
    env = _TapeCartPoleEnv(cfg=cfg)
    try:
        vals = [0.25, -0.15, 0.30]
        env.reset(seed=7)
        actions = [
            torch.full((4, 1), v, device="cuda:0", requires_grad=True) for v in vals
        ]
        loss = torch.zeros((), device="cuda:0")
        for a in actions:
            _, rew, *_ = env.step(a)
            loss = loss + rew.sum()
        loss.backward()

        # Verify analytic gradients match central finite differences.
        eps = 1e-3
        for t in range(len(vals)):

            def _eval(delta: float) -> torch.Tensor:
                env.reset(seed=7)
                tot = torch.zeros(4, device="cuda:0")
                with torch.no_grad():
                    for k, v in enumerate(vals):
                        a = torch.full(
                            (4, 1), v + (delta if k == t else 0.0), device="cuda:0"
                        )
                        _, rew, *_ = env.step(a)
                        tot = tot + rew
                return tot

            fd = (_eval(+eps) - _eval(-eps)) / (2.0 * eps)
            ana = actions[t].grad.reshape(-1)
            cos = torch.nn.functional.cosine_similarity(ana, fd, dim=0).item()
            assert cos > 0.999, f"Unexpected gradient cosine similarity at t={t}: {cos}"

        # Verify detach_state breaks gradient flow.
        env.reset(seed=7)
        a1 = torch.full((4, 1), 0.2, device="cuda:0", requires_grad=True)
        env.step(a1)
        env.detach_state()
        a2 = torch.full((4, 1), 0.2, device="cuda:0", requires_grad=True)
        _, rew2, *_ = env.step(a2)
        rew2.sum().backward()
        assert a1.grad is None
        assert a2.grad is not None and a2.grad.abs().sum().item() > 0.0

        # Verify partial reset zeroes gradients only on reset envs.
        env.reset(seed=7)
        a_pre = torch.full((4, 1), 0.2, device="cuda:0", requires_grad=True)
        env.step(a_pre)
        env.reset(options={"reset_ids": torch.tensor([0, 2], device="cuda:0")})
        a_post = torch.full((4, 1), -0.1, device="cuda:0", requires_grad=True)
        _, rew_post, *_ = env.step(a_post)
        rew_post.sum().backward()
        assert a_pre.grad[[0, 2]].abs().max().item() == 0.0
        assert a_pre.grad[[1, 3]].abs().min().item() > 0.0
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_newton_mujoco_provider_forward_parity_with_dexuni_gpu() -> None:
    """Official NewtonMuJoCoProvider matches DexUni forward rollout on unmodified DiffCartPole-v1."""
    env_yaml = _CARTPOLE_DIR / "env.yaml"
    if not env_yaml.exists():
        pytest.skip("DiffCartPole benchmark config not present")
    from embodichain.extensions.benchmarks.model_based_rl.tasks import register_tasks

    register_tasks()
    diff_ready = is_newton_mujoco_differentiable()

    def _run(use_provider: bool):
        cfg = config_to_cfg(yaml.safe_load(env_yaml.read_text()))
        cfg.num_envs = 4
        if use_provider:
            cfg.robot.attrs.collision_props.contype = None
            cfg.robot.attrs.collision_props.conaffinity = None
            cfg.sim_cfg.physics_cfg.solver_cfg = ProviderNewtonSolverCfg(
                provider_factory=NewtonMuJoCoProvider,
                options={
                    "integrator": "implicitfast",
                    "iterations": 4,
                    "tolerance": 1e-10,
                    "nconmax": 4,
                    "njmax": 16,
                    "disable_contacts": True,
                    "forward_only": not diff_ready,
                },
            )
        env = gym.make("DiffCartPole-v1", cfg=cfg)
        try:
            obs0, _ = env.reset(seed=0)
            obs_list = [obs0.detach().clone()]
            rew_list = []
            actions = [
                torch.full(
                    (4, 1),
                    0.25 if t % 2 == 0 else -0.15,
                    device="cuda:0",
                    requires_grad=diff_ready or not use_provider,
                )
                for t in range(3)
            ]
            loss = torch.zeros((), device="cuda:0")
            for a in actions:
                obs, rew, *_ = env.step(a)
                obs_list.append(obs.detach().clone())
                rew_list.append(rew.detach().clone())
                loss = loss + rew.sum()
            grads = None
            if diff_ready or not use_provider:
                loss.backward()
                grads = [a.grad.detach().clone() for a in actions]
            return obs_list, rew_list, grads
        finally:
            env.close()

    obs_dex, rew_dex, grad_dex = _run(use_provider=False)
    obs_mjw, rew_mjw, grad_mjw = _run(use_provider=True)

    for o1, o2 in zip(obs_dex, obs_mjw):
        torch.testing.assert_close(o1, o2, atol=1e-5, rtol=1e-5)
    for r1, r2 in zip(rew_dex, rew_mjw):
        torch.testing.assert_close(r1, r2, atol=1e-5, rtol=1e-5)
    if diff_ready and grad_mjw is not None and grad_dex is not None:
        for g1, g2 in zip(grad_dex, grad_mjw):
            torch.testing.assert_close(g1, g2, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_coordinated_cuda_graph_warp_external_capture_gpu() -> None:
    """Warp-owned stream exposed via stream_to_torch captures cleanly with external=True."""
    wp.init()
    wp_stream = wp.Stream("cuda:0")
    torch_stream = wp.stream_to_torch(wp_stream)
    x = torch.ones(8, device="cuda:0")
    y = torch.zeros(8, device="cuda:0")

    with torch.cuda.stream(torch_stream):
        y.copy_(x * 2.0)
    torch_stream.synchronize()

    g = torch.cuda.CUDAGraph()
    with coordinated_cuda_graph(
        g,
        stream=torch_stream,
        device="cuda:0",
        warp_stream=wp_stream,
        capture_error_mode="thread_local",
        warp_external_capture=True,
    ):
        y.copy_(x * 3.0)
    torch_stream.synchronize()

    x.fill_(4.0)
    with torch.cuda.stream(torch_stream):
        g.replay()
    torch_stream.synchronize()
    torch.testing.assert_close(y, torch.full((8,), 12.0, device="cuda:0"))
