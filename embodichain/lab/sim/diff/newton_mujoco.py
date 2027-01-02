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
"""Open-source Newton ``SolverMuJoCo`` / MuJoCo Warp functional dynamics provider.

Bridges upstream Newton's ``SolverMuJoCo`` and MuJoCo Warp (including upstream
differentiable adjoints from ``newton-physics/newton`` PR #5271 / #6065) into
DexSim's :class:`~dexsim.engine.newton_physics.NewtonSolverProvider` /
:class:`~dexsim.engine.newton_physics.FunctionalDynamics` contract and
EmbodiChain's :class:`~embodichain.lab.gym.envs.differentiable_env.DifferentiableEnv`.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import replace
from types import MappingProxyType
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
import torch
import warp as wp

from dexsim.engine.newton_physics import (
    FunctionalSolverState,
    NewtonSolverCapabilities,
    NewtonSolverContext,
    NewtonSolverExtension,
)

__all__ = [
    "NewtonMuJoCoCodec",
    "NewtonMuJoCoFunctionalDynamics",
    "NewtonMuJoCoProvider",
    "is_newton_mujoco_differentiable",
]


def _resolve_diff_mjw_backend() -> tuple[Any, Any] | None:
    """Return ``(diff_mjw, _step_buffers)`` when upstream differentiable MuJoCo Warp is installed."""
    try:
        from newton._src.solvers.mujoco import _step_buffers
        from newton._src.solvers.mujoco.bwd import mjw as diff_mjw
    except ImportError:
        return None
    if not hasattr(diff_mjw, "step") or not hasattr(_step_buffers, "make_step_buffers"):
        return None
    return diff_mjw, _step_buffers


def is_newton_mujoco_differentiable() -> bool:
    """Return ``True`` when installed Newton includes MuJoCo Warp tape adjoints."""
    return _resolve_diff_mjw_backend() is not None


class NewtonMuJoCoCodec:
    """Open-source state codec between Newton flattened tensors and MuJoCo ``(B, nq + nv)``.

    Uses only public :class:`newton.solvers.SolverMuJoCo` mappings (``mj_q_start``,
    ``mj_qd_start``, ``joint_type``, ``joint_q_start``, ``joint_qd_start``) and
    :func:`newton.eval_fk`.
    """

    def __init__(self, solver: Any, device: torch.device) -> None:
        import newton

        self._solver = solver
        self._model = solver.model
        self._device = device
        self._worlds = int(solver.mjw_data.nworld)
        self._nq = int(solver.mj_model.nq)
        self._nv = int(solver.mj_model.nv)
        self._coords_per_world = int(self._model.joint_coord_count) // self._worlds
        self._dofs_per_world = int(self._model.joint_dof_count) // self._worlds
        self._tmp_state = self._model.state()

        mj_q_start = solver.mj_q_start.numpy()
        mj_qd_start = solver.mj_qd_start.numpy()
        jq_start = self._model.joint_q_start.numpy()
        jqd_start = self._model.joint_qd_start.numpy()
        joints_per_world = int(self._model.joint_count) // self._worlds
        jtype = self._model.joint_type.numpy().reshape(self._worlds, joints_per_world)[
            0
        ]

        q_pairs: list[tuple[int, int]] = []
        v_pairs: list[tuple[int, int]] = []
        quat_pairs: list[tuple[int, int]] = []

        t_prismatic = int(newton.JointType.PRISMATIC)
        t_revolute = int(newton.JointType.REVOLUTE)
        t_ball = int(newton.JointType.BALL)
        t_free = int(newton.JointType.FREE)

        for j in range(joints_per_world):
            mq = int(mj_q_start[j])
            mv = int(mj_qd_start[j])
            nq_j = int(jq_start[j + 1] - jq_start[j])
            nv_j = int(jqd_start[j + 1] - jqd_start[j])
            jt = int(jtype[j])
            if mq >= 0 and nq_j > 0:
                if jt in (t_prismatic, t_revolute):
                    for k in range(nq_j):
                        q_pairs.append((int(jq_start[j]) + k, mq + k))
                elif jt == t_ball and nq_j == 4:
                    quat_pairs.append((int(jq_start[j]), mq))
                elif jt == t_free and nq_j == 7:
                    for k in range(3):
                        q_pairs.append((int(jq_start[j]) + k, mq + k))
                    quat_pairs.append((int(jq_start[j]) + 3, mq + 3))
            if mv >= 0 and nv_j > 0:
                for k in range(nv_j):
                    v_pairs.append((int(jqd_start[j]) + k, mv + k))

        self._q_newton_idx = torch.tensor(
            [p[0] for p in q_pairs], dtype=torch.long, device=device
        )
        self._q_mj_idx = torch.tensor(
            [p[1] for p in q_pairs], dtype=torch.long, device=device
        )
        self._v_newton_idx = torch.tensor(
            [p[0] for p in v_pairs], dtype=torch.long, device=device
        )
        self._v_mj_idx = torch.tensor(
            [p[1] for p in v_pairs], dtype=torch.long, device=device
        )
        self._quat_pairs = tuple(quat_pairs)

    def newton_to_mujoco(
        self, joint_q: torch.Tensor, joint_qd: torch.Tensor
    ) -> torch.Tensor:
        """Convert flattened Newton ``(joint_q, joint_qd)`` to ``(B, nq + nv)``."""
        q = joint_q.reshape(self._worlds, self._coords_per_world)
        v = joint_qd.reshape(self._worlds, self._dofs_per_world)
        qpos = q.new_zeros((self._worlds, self._nq))
        qvel = v.new_zeros((self._worlds, self._nv))
        if self._q_mj_idx.numel() > 0:
            qpos = qpos.index_copy(
                1, self._q_mj_idx, q.index_select(1, self._q_newton_idx)
            )
        # Newton quaternions are xyzw; MuJoCo quaternions are wxyz.
        for nq_start, mq_start in self._quat_pairs:
            xyzw = q[:, nq_start : nq_start + 4]
            wxyz = torch.cat((xyzw[:, 3:4], xyzw[:, 0:3]), dim=-1)
            idx = torch.arange(mq_start, mq_start + 4, device=self._device)
            qpos = qpos.index_copy(1, idx, wxyz)
        if self._v_mj_idx.numel() > 0:
            qvel = qvel.index_copy(
                1, self._v_mj_idx, v.index_select(1, self._v_newton_idx)
            )
        return torch.cat((qpos, qvel), dim=-1)

    def mujoco_to_newton(
        self, mj_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert ``(B, nq + nv)`` MuJoCo state to Newton ``(joint_q, joint_qd, body_q, body_qd)``."""
        import newton

        qpos = mj_state[:, : self._nq]
        qvel = mj_state[:, self._nq :]
        q = qpos.new_zeros((self._worlds, self._coords_per_world))
        v = qvel.new_zeros((self._worlds, self._dofs_per_world))
        if self._q_newton_idx.numel() > 0:
            q = q.index_copy(
                1, self._q_newton_idx, qpos.index_select(1, self._q_mj_idx)
            )
        for nq_start, mq_start in self._quat_pairs:
            wxyz = qpos[:, mq_start : mq_start + 4]
            xyzw = torch.cat((wxyz[:, 1:4], wxyz[:, 0:1]), dim=-1)
            idx = torch.arange(nq_start, nq_start + 4, device=self._device)
            q = q.index_copy(1, idx, xyzw)
        if self._v_newton_idx.numel() > 0:
            v = v.index_copy(
                1, self._v_newton_idx, qvel.index_select(1, self._v_mj_idx)
            )
        joint_q = q.reshape(-1)
        joint_qd = v.reshape(-1)
        with torch.no_grad():
            wp.to_torch(self._tmp_state.joint_q).copy_(joint_q.detach())
            wp.to_torch(self._tmp_state.joint_qd).copy_(joint_qd.detach())
            newton.eval_fk(
                self._model,
                self._tmp_state.joint_q,
                self._tmp_state.joint_qd,
                self._tmp_state,
            )
            body_q = wp.to_torch(self._tmp_state.body_q).detach().clone()
            body_qd = wp.to_torch(self._tmp_state.body_qd).detach().clone()
        return joint_q, joint_qd, body_q, body_qd


class _NewtonMuJoCoTapeStepFn(torch.autograd.Function):
    """Zero-copy PyTorch autograd bridge over Newton differentiable ``mjw.step``."""

    @staticmethod
    def forward(
        ctx: Any,
        mj_state: torch.Tensor,
        ctrl: torch.Tensor | None,
        xfrc: torch.Tensor | None,
        diff_mjw: Any,
        m_diff: Any,
        d_in: Any,
        d_out: Any,
        nq: int,
        nv: int,
        nu: int,
        wp_stream: Any,
    ) -> torch.Tensor:
        stream = (
            wp_stream
            if wp_stream is not None
            else wp.stream_from_torch(torch.cuda.current_stream(mj_state.device))
        )
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            wp.to_torch(d_in.qpos).copy_(mj_state[:, :nq].detach())
            wp.to_torch(d_in.qvel).copy_(mj_state[:, nq : nq + nv].detach())
            if nu > 0:
                if ctrl is not None:
                    wp.to_torch(d_in.ctrl).copy_(ctrl.detach())
                else:
                    d_in.ctrl.zero_()
            d_in.qfrc_applied.zero_()
            xfrc_buf = wp.to_torch(d_in.xfrc_applied)
            xfrc_buf.zero_()
            if xfrc is not None:
                xfrc_buf[:, 1 : 1 + xfrc.shape[1], :].copy_(xfrc.detach())
            d_out.overflow.zero_()

            tape = wp.Tape()
            with tape:
                diff_mjw.step(m_diff, d_in, d_out)

            out_qpos = wp.to_torch(d_out.qpos).clone()
            out_qvel = wp.to_torch(d_out.qvel).clone()

        ctx.tape = tape
        ctx.d_in = d_in
        ctx.d_out = d_out
        ctx.nq = nq
        ctx.nv = nv
        ctx.nu = nu
        ctx.has_ctrl = ctrl is not None
        ctx.has_xfrc = xfrc is not None
        ctx.xfrc_bodies = xfrc.shape[1] if xfrc is not None else 0
        ctx.device = mj_state.device
        ctx.wp_stream = wp_stream
        return torch.cat((out_qpos, out_qvel), dim=-1)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        stream = (
            ctx.wp_stream
            if ctx.wp_stream is not None
            else wp.stream_from_torch(torch.cuda.current_stream(ctx.device))
        )
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            gq = grad_out[:, : ctx.nq].contiguous()
            gv = grad_out[:, ctx.nq : ctx.nq + ctx.nv].contiguous()
            ctx.tape.backward(
                grads={
                    ctx.d_out.qpos: wp.from_torch(gq),
                    ctx.d_out.qvel: wp.from_torch(gv),
                }
            )
            grad_state = None
            if ctx.needs_input_grad[0]:
                dq = wp.to_torch(ctx.d_in.qpos.grad).clone()
                dv = wp.to_torch(ctx.d_in.qvel.grad).clone()
                grad_state = torch.cat((dq, dv), dim=-1)

            grad_ctrl = None
            if ctx.has_ctrl and ctx.needs_input_grad[1] and ctx.nu > 0:
                grad_ctrl = wp.to_torch(ctx.d_in.ctrl.grad).clone()

            grad_xfrc = None
            if ctx.has_xfrc and ctx.needs_input_grad[2]:
                grad_xfrc = wp.to_torch(ctx.d_in.xfrc_applied.grad)[
                    :, 1 : 1 + ctx.xfrc_bodies, :
                ].clone()

            ctx.tape.zero()
        return (
            grad_state,
            grad_ctrl,
            grad_xfrc,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class NewtonMuJoCoFunctionalDynamics:
    """DexSim :class:`FunctionalDynamics` backed by official Newton ``SolverMuJoCo``.

    When installed Newton supports MuJoCo Warp tape adjoints (upstream PR #5271 / #6065),
    :meth:`step` runs exact analytic Warp-tape backward through :class:`torch.autograd.Function`.
    On non-differentiable Newton builds, passing ``forward_only=True`` enables forward
    rollout parity testing without backward support.

    CUDA Graph interop: allocates a Warp-owned :class:`warp.Stream` and exposes it to
    PyTorch via :attr:`capture_stream` (``wp.stream_to_torch``) and
    :attr:`warp_capture_stream` so ``torch.cuda.graph`` +
    ``wp.ScopedCapture(external=True)`` captures forward and backward cleanly.
    """

    def __init__(
        self,
        solver: Any,
        dt: float,
        *,
        max_tape_steps: int = 64,
        forward_only: bool = False,
    ) -> None:
        import mujoco

        self._solver = solver
        self._dt = float(dt)
        self._device = torch.device(str(solver.model.device))
        self._worlds = int(solver.mjw_data.nworld)
        self._codec = NewtonMuJoCoCodec(solver, self._device)
        m = solver.mj_model
        self._actuator_names = tuple(
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"actuator_{i}"
            for i in range(int(m.nu))
        )

        # Warp-owned CUDA stream wrapped for PyTorch (required for Warp external capture).
        self._wp_stream: Any = None
        self._torch_stream: torch.cuda.Stream | None = None
        if self._device.type == "cuda":
            self._wp_stream = wp.Stream(str(self._device))
            self._torch_stream = wp.stream_to_torch(self._wp_stream)

        backend = _resolve_diff_mjw_backend()
        if not forward_only and backend is None:
            raise NotImplementedError(
                "Installed Newton does not include differentiable MuJoCo Warp adjoints "
                "(requires upstream Newton PR #5271 / #6065 or a newer release). "
                'Pass options={"forward_only": True} to run forward-only verification.'
            )

        self._forward_only = bool(forward_only or backend is None)
        self._diff_mjw = None if self._forward_only else backend[0]
        self._m_diff = None
        self._step_bufs: list[tuple[Any, Any]] = []
        self._cursor = 0

        if not self._forward_only:
            _, step_buffers = backend
            self._m_diff = replace(solver.mjw_model, opt=replace(solver.mjw_model.opt))
            self._m_diff.opt.timestep.fill_(self._dt)
            self._step_bufs = [
                step_buffers.make_step_buffers(solver.mjw_model, solver.mjw_data)[:2]
                for _ in range(max(int(max_tape_steps), 1))
            ]

    @property
    def mj_model(self) -> Any:
        return self._solver.mj_model

    @property
    def mujoco_solver(self) -> Any:
        return self._solver

    @property
    def actuator_names(self) -> tuple[str, ...]:
        return self._actuator_names

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def capture_stream(self) -> torch.cuda.Stream | None:
        """PyTorch stream view of the Warp-owned capture stream."""
        return self._torch_stream

    @property
    def warp_capture_stream(self) -> Any:
        """Warp-owned CUDA stream paired with :attr:`capture_stream`."""
        return self._wp_stream

    @property
    def differentiable(self) -> bool:
        return not self._forward_only

    def mujoco_to_newton(
        self, mj_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._codec.mujoco_to_newton(mj_state)

    def create_state(self, native_state: Any) -> FunctionalSolverState:
        physical: dict[str, torch.Tensor] = {}
        for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
            arr = getattr(native_state, name, None)
            if arr is not None and arr.size > 0:
                physical[name] = wp.to_torch(arr).detach().clone()
        mj_state = (
            self._codec.newton_to_mujoco(physical["joint_q"], physical["joint_qd"])
            .detach()
            .clone()
        )
        return FunctionalSolverState(
            physical=physical,
            history={"mujoco_state": mj_state},
            valid_history_lengths=None,
        )

    def parameters(self) -> Mapping[str, torch.Tensor]:
        return MappingProxyType({})

    def _active_warp_stream(self, device: torch.device) -> Any:
        if device.type != "cuda":
            return None
        cur = torch.cuda.current_stream(device)
        if (
            self._torch_stream is not None
            and cur.cuda_stream == self._torch_stream.cuda_stream
        ):
            return self._wp_stream
        return wp.stream_from_torch(cur)

    def _step_forward_only(
        self,
        mj_state: torch.Tensor,
        target: torch.Tensor | None,
        wrench: torch.Tensor | None,
        dt: float,
    ) -> torch.Tensor:
        import mujoco_warp as mjw

        solver = self._solver
        nq = int(solver.mj_model.nq)
        nv = int(solver.mj_model.nv)
        nu = int(solver.mj_model.nu)
        solver.mj_model.opt.timestep = float(dt)
        solver.mjw_model.opt.timestep.fill_(float(dt))
        stream = self._active_warp_stream(mj_state.device)
        ctx_mgr = (
            wp.ScopedStream(stream, sync_enter=False, sync_exit=False)
            if stream is not None
            else _nullcontext()
        )
        with ctx_mgr:
            wp.to_torch(solver.mjw_data.qpos).copy_(mj_state[:, :nq].detach())
            wp.to_torch(solver.mjw_data.qvel).copy_(mj_state[:, nq : nq + nv].detach())
            if nu > 0:
                ctrl_buf = wp.to_torch(solver.mjw_data.ctrl)
                if target is not None:
                    ctrl_buf.copy_(target.detach())
                else:
                    ctrl_buf.zero_()
            xfrc = wp.to_torch(solver.mjw_data.xfrc_applied)
            xfrc.zero_()
            if wrench is not None:
                xfrc[:, 1 : 1 + wrench.shape[1], :].copy_(wrench.detach())
            wp.to_torch(solver.mjw_data.qacc_warmstart).zero_()
            mjw.step(solver.mjw_model, solver.mjw_data)
            out_qpos = wp.to_torch(solver.mjw_data.qpos).clone()
            out_qvel = wp.to_torch(solver.mjw_data.qvel).clone()
        return torch.cat((out_qpos, out_qvel), dim=-1)

    def step(
        self,
        state: FunctionalSolverState,
        control: Any,
        parameters: Mapping[str, Any],
        dt: float,
    ) -> FunctionalSolverState:
        del parameters
        mj_state = state.history["mujoco_state"]
        target = control.get("target") if isinstance(control, Mapping) else None
        wrench = control.get("wrench") if isinstance(control, Mapping) else None

        if self._forward_only:
            next_mj = self._step_forward_only(mj_state, target, wrench, float(dt))
        else:
            d_in, d_out = self._step_bufs[self._cursor % len(self._step_bufs)]
            self._cursor += 1
            m = self._solver.mj_model
            self._m_diff.opt.timestep.fill_(float(dt))
            wp_stream = self._active_warp_stream(mj_state.device)
            next_mj = _NewtonMuJoCoTapeStepFn.apply(
                mj_state,
                target,
                wrench,
                self._diff_mjw,
                self._m_diff,
                d_in,
                d_out,
                int(m.nq),
                int(m.nv),
                int(m.nu),
                wp_stream,
            )

        joint_q, joint_qd, body_q, body_qd = self._codec.mujoco_to_newton(next_mj)
        return FunctionalSolverState(
            physical={
                "joint_q": joint_q,
                "joint_qd": joint_qd,
                "body_q": body_q,
                "body_qd": body_qd,
            },
            history={"mujoco_state": next_mj},
            valid_history_lengths=None,
        )

    def commit(self, state: FunctionalSolverState) -> None:
        nq = int(self._solver.mj_model.nq)
        mj = state.history["mujoco_state"].detach()
        wp.to_torch(self._solver.mjw_data.qpos).copy_(mj[:, :nq])
        wp.to_torch(self._solver.mjw_data.qvel).copy_(mj[:, nq:])

    def reset_history(
        self,
        state: FunctionalSolverState,
        reset_state: FunctionalSolverState,
        world_mask: Any | None,
    ) -> tuple[Mapping[str, Any], Any | None]:
        selected = (
            None if world_mask is None else wp.to_torch(world_mask)[: self._worlds]
        )
        old = state.history["mujoco_state"]
        fresh = reset_state.history["mujoco_state"].detach()
        if selected is None:
            return {"mujoco_state": fresh.clone()}, None
        return {
            "mujoco_state": torch.where(selected.reshape(self._worlds, 1), fresh, old)
        }, None


@contextmanager
def _nullcontext():
    yield


@contextmanager
def _allow_static_mocap_init_diff(solver_cls: Any):
    """Temporarily allow static mocap arena roots in upstream PR #6065 ``_init_diff``."""
    orig = getattr(solver_cls, "_init_diff", None)
    if orig is None:
        yield
        return

    def _patched(self: Any) -> None:
        m = self.mjw_model
        if m.nmocap > 0 and not (
            self.enable_sleeping or m.neq or m.ntendon or m.nflex or m.na
        ):
            self._diff = WeakKeyDictionary()
            self._diff_template = self.mjw_data
            self._diff_template.qacc_warmstart.zero_()
            self._diff_model = replace(m, opt=replace(m.opt))
            return
        orig(self)

    solver_cls._init_diff = _patched
    try:
        yield
    finally:
        solver_cls._init_diff = orig


class NewtonMuJoCoProvider:
    """DexSim :class:`NewtonSolverProvider` wrapping official ``newton.solvers.SolverMuJoCo``.

    Supported ``options`` keys (all optional):
      - ``integrator`` (str, default ``"implicitfast"``)
      - ``solver`` (str, default ``"newton"``)
      - ``iterations`` (int | None)
      - ``ls_iterations`` (int | None)
      - ``tolerance`` (float | None)
      - ``nconmax`` (int | None)
      - ``njmax`` (int | None)
      - ``disable_contacts`` (bool, default ``False``)
      - ``max_tape_steps`` (int, default ``64``)
      - ``forward_only`` (bool, default ``False``)
      - ``allow_static_mocap`` (bool, default ``True``): permits DexSim fixed-base
        multi-arena static mocap roots when upstream ``SolverMuJoCo._init_diff``
        guards ``nmocap > 0``.
    """

    def register_custom_attributes(
        self, builder: Any, options: Mapping[str, Any]
    ) -> None:
        del options
        import newton

        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)

    def create(
        self, context: NewtonSolverContext, options: Mapping[str, Any]
    ) -> NewtonSolverExtension:
        import inspect
        import mujoco
        import newton

        opts = dict(options)
        solver_cls = newton.solvers.SolverMuJoCo
        sig = inspect.signature(solver_cls.__init__)

        kwargs: dict[str, Any] = {
            "integrator": opts.get("integrator", "implicitfast"),
            "solver": opts.get("solver", "newton"),
            "use_mujoco_cpu": False,
        }
        for key in ("iterations", "ls_iterations", "nconmax", "njmax"):
            if opts.get(key) is not None:
                kwargs[key] = opts[key]
        if "kinematic_switchable_roots" in sig.parameters:
            kwargs["kinematic_switchable_roots"] = opts.get(
                "kinematic_switchable_roots", False
            )

        guard_ctx = (
            _allow_static_mocap_init_diff(solver_cls)
            if opts.get("allow_static_mocap", True)
            else _nullcontext()
        )
        with guard_ctx:
            solver = solver_cls(context.model, **kwargs)

        if opts.get("tolerance") is not None:
            tol = float(opts["tolerance"])
            solver.mj_model.opt.tolerance = tol
            solver.mjw_model.opt.tolerance.fill_(tol)

        # Sync authored MuJoCo scene flags when present on the finalized Newton model.
        attrs = getattr(context.model, "mujoco", None)
        if attrs is not None:
            for name in ("disableflags", "enableflags"):
                arr = getattr(attrs, name, None)
                if arr is not None:
                    vals = np.asarray(arr.numpy()).reshape(-1)
                    if len(vals):
                        v = int(vals[0])
                        setattr(solver.mj_model.opt, name, v)
                        setattr(solver.mjw_model.opt, name, v)

        if opts.get("disable_contacts", False):
            bit = int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
            solver.mj_model.opt.disableflags |= bit
            solver.mjw_model.opt.disableflags |= bit

        functional = NewtonMuJoCoFunctionalDynamics(
            solver,
            context.dt,
            max_tape_steps=int(opts.get("max_tape_steps", 64)),
            forward_only=bool(opts.get("forward_only", False)),
        )
        return NewtonSolverExtension(
            native_solver=solver,
            capabilities=NewtonSolverCapabilities(
                devices=("cuda",),
                reset=True,
                cuda_graph=False,
                reduced_coordinates=True,
                functional_contacts=True,
                external_wrenches=True,
                supported_control_fields=("target", "wrench"),
            ),
            functional=functional,
        )
