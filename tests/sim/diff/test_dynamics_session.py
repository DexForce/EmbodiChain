# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit and GPU integration tests for DifferentiableDynamicsSession."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from embodichain.lab.differentiation import DifferentiationCfg
from embodichain.lab.sim.diff import (
    DifferentiableDynamicsSession,
    DifferentiableDynamicsView,
    DifferentiableRollout,
)
from embodichain.lab.sim.diff import _transition as transition_mod


class _FakeState:
    def __init__(
        self,
        physical: dict[str, torch.Tensor] | None = None,
        history: dict[str, torch.Tensor] | None = None,
        valid_history_lengths: torch.Tensor | None = None,
    ) -> None:
        self.physical = physical or {}
        self.history = history or {}
        self.valid_history_lengths = valid_history_lengths


def _build_mock_dynamics_session(
    *,
    num_envs: int = 2,
    invalid_step: int | None = None,
    invalid_env: int = 0,
) -> DifferentiableDynamicsSession:
    """Construct a lightweight dynamics-mode session backed by an analytic mock step."""
    session = DifferentiableDynamicsSession.__new__(DifferentiableDynamicsSession)
    session.mode = "dynamics"
    session.intervals = 1
    session.dt = 0.02
    session.arenas = tuple(f"arena_{i}" for i in range(num_envs))
    session.revision = 1
    session.binding = None
    session._dynamics_view = None
    session._controlled_joints = ()
    session._controlled_slot_to_col = None
    session._controlled_num_joints = 0
    session._num_actuators = 2
    session._target_indices = None
    session._compute_impulse = False
    session.service = SimpleNamespace(device="cpu")

    step_counter = {"n": 0}

    def _functional_step(state, control, parameters=None, dt=0.02, publish=False):
        step_idx = step_counter["n"]
        step_counter["n"] += 1
        q_next = state.physical["joint_q"] + control["target"] * dt
        valid = torch.ones((num_envs,), dtype=torch.bool)
        if invalid_step is not None and step_idx == invalid_step:
            valid[invalid_env] = False
        return _FakeState(
            physical={"joint_q": q_next, "body_qd": torch.zeros((num_envs, 6))},
            history={
                "mujoco_state": q_next,
                "adjoint_valid": valid,
            },
        )

    scene = SimpleNamespace(
        topology_revision=1,
        functional_dynamics=session.service,
        functional_step=_functional_step,
    )
    session.scene = scene
    session.sim = SimpleNamespace(num_envs=num_envs, spawn_result=scene)
    session.initial = _FakeState(
        physical={"joint_q": torch.zeros((num_envs, 2))},
        history={"mujoco_state": torch.zeros((num_envs, 2))},
    )
    return session


def test_session_compatibility_alias_and_initial_state_isolation() -> None:
    assert transition_mod._SceneTransition is DifferentiableDynamicsSession
    session = _build_mock_dynamics_session(num_envs=2)
    s0 = session.initial_state()
    s0.physical["joint_q"].fill_(9.0)
    # Template must remain untouched.
    torch.testing.assert_close(session.initial.physical["joint_q"], torch.zeros((2, 2)))
    assert session.num_envs == 2
    assert session.step_dt == pytest.approx(0.02)


def test_session_rollout_modes_tail_states_and_valid_aggregation() -> None:
    # Env 0 becomes adjoint-invalid at step 2 of 4; env 1 stays valid throughout.
    session = _build_mock_dynamics_session(num_envs=2, invalid_step=2, invalid_env=0)
    controls = torch.ones((2, 4, 2), requires_grad=True)
    ro = session.rollout(session.initial_state(), controls, tail_states=2)

    assert isinstance(ro, DifferentiableRollout)
    assert len(ro.states) == 2
    assert ro.states[-1] is ro.final_state
    assert ro.valid.tolist() == [False, True]
    # 4 steps * dt=0.02 * u=1.0 == 0.08
    torch.testing.assert_close(
        ro.final_state.physical["joint_q"], torch.full((2, 2), 0.08)
    )
    # Gradient flows cleanly from final_state back to controls.
    (grad,) = torch.autograd.grad(ro.final_state.physical["joint_q"].sum(), controls)
    torch.testing.assert_close(grad, torch.full((2, 4, 2), 0.02))

    # Callable closed-loop control with record_states=True retains all H states.
    session2 = _build_mock_dynamics_session(num_envs=2)
    ro_full = session2.rollout(
        session2.initial_state(),
        lambda step, _st: {"target": torch.full((2, 2), float(step + 1))},
        horizon_steps=3,
        record_states=True,
    )
    assert len(ro_full.states) == 3
    # Sum(1 + 2 + 3) * 0.02 = 0.12
    torch.testing.assert_close(
        ro_full.final_state.physical["joint_q"], torch.full((2, 2), 0.12)
    )
    assert ro_full.valid.tolist() == [True, True]


def test_dynamics_view_body_velocities_and_adjoint_valid() -> None:
    view = DifferentiableDynamicsView.__new__(DifferentiableDynamicsView)
    view._num_envs = 2
    view._bodies_per_world = 2
    view._device = torch.device("cpu")
    view._body_to_newton_local = (0, 0, 1)
    # Map body names via stub _body_id
    name_to_id = {"base": 1, "ball": 2}
    view._body_id = lambda name: name_to_id[name]  # type: ignore[method-assign]

    body_qd = torch.arange(2 * 2 * 6, dtype=torch.float32).reshape(4, 6)
    body_qd.requires_grad_(True)
    state = _FakeState(
        physical={"body_qd": body_qd},
        history={"adjoint_valid": torch.tensor([1, 0], dtype=torch.int32)},
    )

    lin, ang = view.body_velocities(state, "ball")
    assert lin.shape == (2, 3) and ang.shape == (2, 3)
    # World 0 body 1 is row 1 -> [6..11]; World 1 body 1 is row 3 -> [18..23]
    torch.testing.assert_close(lin, torch.tensor([[6.0, 7.0, 8.0], [18.0, 19.0, 20.0]]))
    torch.testing.assert_close(
        ang, torch.tensor([[9.0, 10.0, 11.0], [21.0, 22.0, 23.0]])
    )
    (grad,) = torch.autograd.grad(lin.sum(), body_qd)
    assert float(grad[1, :3].sum()) == 3.0 and float(grad[0].sum()) == 0.0

    lin_pair, ang_pair = view.body_velocities(state, ["base", "ball"])
    assert lin_pair.shape == (2, 2, 3) and ang_pair.shape == (2, 2, 3)
    assert view.adjoint_valid(state).tolist() == [True, False]

    # Missing adjoint_valid defaults to all True.
    state_no_flag = _FakeState(physical={"body_qd": body_qd}, history={})
    assert view.adjoint_valid(state_no_flag).tolist() == [True, True]


def test_session_rollout_accumulates_adjoint_valid_across_intervals() -> None:
    """An invalid earlier sub-interval must stay invalid across multi-interval advance()."""
    session = _build_mock_dynamics_session(num_envs=2, invalid_step=0, invalid_env=0)
    session.intervals = 2
    controls = torch.ones((2, 1, 2), requires_grad=True)

    ro = session.rollout(session.initial_state(), controls)

    assert ro.valid.tolist() == [False, True]
    assert ro.final_state.history["adjoint_valid"].tolist() == [False, True]
    # 1 control step * 2 intervals * dt=0.02 * u=1.0 == 0.04
    torch.testing.assert_close(
        ro.final_state.physical["joint_q"], torch.full((2, 2), 0.04)
    )
    (grad,) = torch.autograd.grad(ro.final_state.physical["joint_q"].sum(), controls)
    torch.testing.assert_close(grad, torch.full((2, 1, 2), 0.04))


@pytest.mark.parametrize("num_envs", [1, 2])
def test_session_ndm_device_fallback_and_flattened_joint_f(num_envs: int) -> None:
    """NeRD-like providers lacking .device and requiring flat joint_f work in rollout()."""
    dofs_per_env = 2
    seen_shapes: list[tuple[int, ...]] = []

    # Mimics _FunctionalNeRD: no .device attribute on service; device lives on solver.binding.
    nerd_service = SimpleNamespace(
        solver=SimpleNamespace(binding=SimpleNamespace(device=torch.device("cpu")))
    )

    def _functional_step(state, control, parameters=None, dt=0.02, publish=False):
        assert set(control) == {"joint_f"}
        force = control["joint_f"]
        seen_shapes.append(tuple(force.shape))
        expected = (num_envs * dofs_per_env,)
        if force.shape != expected:
            raise ValueError(f"Expected flat joint_f {expected}, got {force.shape}.")
        return _FakeState(
            physical={"joint_q": state.physical["joint_q"] + force * dt},
            history={"states_embedding": torch.zeros((num_envs, 1, 4))},
            valid_history_lengths=torch.ones((num_envs,), dtype=torch.long),
        )

    session = DifferentiableDynamicsSession.__new__(DifferentiableDynamicsSession)
    session.mode = "ndm"
    session.intervals = 1
    session.dt = 0.02
    session.arenas = tuple(f"arena_{i}" for i in range(num_envs))
    session.revision = 1
    session.binding = None
    session.service = nerd_service
    session._dynamics_view = None
    session._controlled_joints = ()
    session._controlled_slot_to_col = None
    session._controlled_num_joints = 0
    session._num_actuators = 0
    session._target_indices = None
    session._compute_impulse = False
    scene = SimpleNamespace(
        topology_revision=1,
        functional_dynamics=nerd_service,
        functional_step=_functional_step,
    )
    session.scene = scene
    session.sim = SimpleNamespace(num_envs=num_envs, spawn_result=scene)
    session.initial = _FakeState(
        physical={"joint_q": torch.zeros((num_envs * dofs_per_env,))},
        history={"states_embedding": torch.zeros((num_envs, 1, 4))},
        valid_history_lengths=torch.zeros((num_envs,), dtype=torch.long),
    )

    assert session.device == torch.device("cpu")
    controls = torch.ones((num_envs, 3, dofs_per_env), requires_grad=True)
    ro = session.rollout(session.initial_state(), controls)

    assert seen_shapes == [(num_envs * dofs_per_env,)] * 3
    assert ro.valid.tolist() == [True] * num_envs
    torch.testing.assert_close(
        ro.final_state.physical["joint_q"],
        torch.full((num_envs * dofs_per_env,), 0.06),
    )
    (grad,) = torch.autograd.grad(ro.final_state.physical["joint_q"].sum(), controls)
    torch.testing.assert_close(grad, torch.full_like(controls, 0.02))


@pytest.mark.gpu
@pytest.mark.subprocess_sim
def test_gpu_dynamics_session_and_traj_opt_end_to_end(tmp_path: Path) -> None:
    """Run a compact 2-env GPU DexUni differentiable wrench trajectory optimization."""
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        timeout=150,
    )
    assert result.returncode == 0 and "gpu diff traj opt passed" in result.stdout, (
        result.stdout + result.stderr
    )


def _run_gpu_end_to_end() -> None:
    from embodichain.compute.trajectory import (
        BSplineTrajectoryParam,
        BSplineTrajectorySpec,
    )
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import (
        MassPropertiesCfg,
        NewtonPhysicsCfg,
        RenderCfg,
        RigidBodyPhysicsCfg,
        RigidObjectCfg,
    )
    from embodichain.lab.sim.diff import (
        BatchedOptGuardCfg,
        DifferentiableTrajOptCfg,
        DifferentiableTrajectoryOptimizer,
        TrajOptProblem,
        verify_trajectory_parity,
    )
    from embodichain.lab.sim.shapes import SphereCfg

    num_envs = 2
    horizon = 12
    sim_cfg = SimulationManagerCfg(
        headless=True,
        device="cuda:0",
        num_envs=num_envs,
        arena_space=4.0,
        enable_ground_plane=False,
        render_cfg=RenderCfg(renderer="no-render"),
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=0.02,
            num_substeps=1,
            requires_grad=True,
            sync_to_renderer=False,
            collision_cfg=None,
            solver_cfg={
                "solver_type": "dexuni",
                "joint_mode": "dynamic",
                "request_body_acceleration": False,
                "adjoint": {
                    "enabled": True,
                    "precision": "fp32",
                    "refinement_steps": 0,
                    "check_residual": False,
                },
            },
        ),
    )

    with SimulationManager(sim_cfg) as sim:
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="ball",
                body_type="dynamic",
                init_pos=(0.0, 0.0, 1.0),
                shape=SphereCfg(radius=0.1),
                attrs=RigidBodyPhysicsCfg(mass_props=MassPropertiesCfg(mass=0.5)),
            )
        )
        sim.prepare()
        session = DifferentiableDynamicsSession(
            sim, DifferentiationCfg(mode="dynamics"), intervals=1
        )
        view = session.dynamics_view
        device = view.device
        qball, dball, _ = view.free_joint_addresses("ball")
        init_state = session.initial_state()
        p0 = view.qpos(init_state)[:, qball : qball + 3].detach()
        targets = p0 + torch.tensor(
            [[0.30, 0.15, 0.25], [-0.25, 0.20, 0.15]],
            dtype=torch.float32,
            device=device,
        )
        spline = BSplineTrajectoryParam(
            BSplineTrajectorySpec(num_steps=horizon, num_knots=4, end_repeat=2),
            device=device,
        )
        zero_torque = torch.zeros((num_envs, 3), dtype=torch.float32, device=device)

        def _decode(knots: torch.Tensor):
            forces, _ = spline.evaluate(knots)  # (B, H, 3)
            ctrl_seq = [
                {
                    "wrench": view.body_wrench_tensor(
                        "ball", torch.cat([forces[:, t, :], zero_torque], dim=-1)
                    )
                }
                for t in range(horizon)
            ]
            return ctrl_seq, forces

        def _evaluate(rollout: DifferentiableRollout, forces: torch.Tensor, _aux):
            pos = view.qpos(rollout.final_state)[:, qball : qball + 3]
            vel = view.qvel(rollout.final_state)[:, dball : dball + 3]
            lin_v, _ = view.body_velocities(rollout.final_state, "ball")
            torch.testing.assert_close(lin_v, vel, atol=1e-4, rtol=1e-4)
            err = ((pos - targets) ** 2).sum(dim=-1)
            loss = 20.0 * err + 1e-4 * forces.square().mean(dim=(1, 2))
            return loss, {
                "dist": torch.sqrt(err + 1e-8),
                "pos": pos.detach(),
                "vel": vel.detach(),
            }

        problem = TrajOptProblem(
            initial_state=init_state,
            initial_params=torch.zeros((num_envs, 4, 3), device=device),
            decode_controls=_decode,
            evaluate_rollout=_evaluate,
            extract_control_tensor=lambda _ctrl, forces: forces,
            history_metric_keys=("dist",),
        )
        opt = DifferentiableTrajectoryOptimizer(
            session,
            DifferentiableTrajOptCfg(
                num_iters=80,
                lr=0.6,
                snapshot_iters=(0, 79),
                guard=BatchedOptGuardCfg(max_grad_norm=50.0),
            ),
        )
        res = opt.optimize(problem)
        assert res.best_controls is not None
        assert res.snapshot_controls is not None
        assert res.snapshot_controls.shape == (2, num_envs, horizon, 3)
        # Distance must converge well below 2 cm from >0.35 m initial error.
        assert float(res.best_metrics["dist"].max().item()) < 0.02

        # Re-roll best controls via session and check exact parity.
        ctrl_best, _ = _decode(res.best_params)
        ro_check = session.rollout(session.initial_state(), ctrl_best)
        pos_chk = view.qpos(ro_check.final_state)[:, qball : qball + 3]
        vel_chk = view.qvel(ro_check.final_state)[:, dball : dball + 3]
        parity = verify_trajectory_parity(
            res.best_metrics["pos"],
            res.best_metrics["vel"],
            pos_chk,
            vel_chk,
            pos_tol_m=1e-4,
            vel_tol_m_s=1e-4,
        )
        assert parity.all_passed

    print("gpu diff traj opt passed", flush=True)


if __name__ == "__main__":
    _run_gpu_end_to_end()
