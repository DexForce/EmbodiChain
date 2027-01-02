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

"""Composable open-source differentiable rigid-body NewtonSolverProvider."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import newton
from newton.solvers import SolverBase
import torch
from torch.autograd.function import once_differentiable
import warp as wp

from dexsim.engine.newton_physics import (
    FunctionalSolverState,
    NewtonSolverCapabilities,
    NewtonSolverContext,
    NewtonSolverExtension,
)
from embodichain.lab.sim.diff._newton_fk import _newton_fk

from .collision import build_collision
from .contact_forces import build_contact_force
from .integrators import build_integrator
from .params import ComposableParamBinder

__all__ = [
    "ComposableContactView",
    "ComposableDiffFunctionalDynamics",
    "ComposableDiffProvider",
    "ComposableDiffSolver",
]


def _stream_scope(device: torch.device) -> AbstractContextManager[Any]:
    if device.type == "cuda":
        return wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device)))
    return nullcontext()


@wp.kernel
def _add_body_wrench_kernel(
    src: wp.array(dtype=wp.spatial_vector),
    dst: wp.array(dtype=wp.spatial_vector),
):
    tid = wp.tid()
    wp.atomic_add(dst, tid, src[tid])


@dataclass(frozen=True)
class ComposableContactView:
    """Structured differentiable contact view for :class:`ComposableDiffFunctionalDynamics`."""

    normal_force: torch.Tensor


class _ComposableWarpStepFunc(torch.autograd.Function):
    """Single-substep Warp-tape <-> PyTorch-autograd bridge with zero buffer aliasing."""

    @staticmethod
    def forward(
        ctx: Any,
        joint_q: torch.Tensor,
        joint_qd: torch.Tensor,
        body_q: torch.Tensor,
        body_qd: torch.Tensor,
        body_wrench: torch.Tensor,
        joint_f: torch.Tensor,
        joint_target_q: torch.Tensor,
        joint_target_qd: torch.Tensor,
        ke_param: torch.Tensor,
        kd_param: torch.Tensor,
        mu_param: torch.Tensor,
        beta_param: torch.Tensor,
        service: ComposableDiffFunctionalDynamics,
        dt: float,
        use_warp_collision: bool,
        outer_needs_grad: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        model = service._model
        device = service._torch_device
        wp_device = model.device
        reduced = bool(service._integrator.reduced_coordinates)
        has_joints = int(model.joint_coord_count) > 0
        has_dofs = int(model.joint_dof_count) > 0
        has_bodies = int(model.body_count) > 0

        needs_grad = bool(outer_needs_grad)
        ctx.device = device
        ctx.needs_grad = needs_grad
        ctx.reduced = reduced
        ctx.has_joints = has_joints
        ctx.has_dofs = has_dofs
        ctx.has_bodies = has_bodies

        with _stream_scope(device):
            state_req_grad = bool(
                needs_grad
                or (
                    bool(getattr(model, "requires_grad", False))
                    and bool(
                        getattr(service._integrator, "requires_grad_states", False)
                    )
                )
            )
            s_in = model.state(requires_grad=state_req_grad)
            s_out = model.state(requires_grad=state_req_grad)
            ctrl = model.control()
            if needs_grad and has_dofs:
                if getattr(ctrl, "joint_f", None) is not None:
                    ctrl.joint_f.requires_grad = True
                if getattr(ctrl, "joint_target_q", None) is not None:
                    ctrl.joint_target_q.requires_grad = True
                if getattr(ctrl, "joint_target_qd", None) is not None:
                    ctrl.joint_target_qd.requires_grad = True

            owned_torch: list[torch.Tensor] = []

            def _to_wp(t: torch.Tensor, dtype: Any = None) -> wp.array:
                buf = t.detach().contiguous().clone()
                owned_torch.append(buf)
                if dtype is None:
                    return wp.from_torch(buf, requires_grad=needs_grad)
                return wp.from_torch(buf, dtype=dtype, requires_grad=needs_grad)

            jq_wp = _to_wp(joint_q) if has_joints else None
            jqd_wp = _to_wp(joint_qd) if has_dofs else None
            bq_wp = _to_wp(body_q, wp.transform) if has_bodies else None
            bqd_wp = _to_wp(body_qd, wp.spatial_vector) if has_bodies else None
            wrench_wp = _to_wp(body_wrench, wp.spatial_vector) if has_bodies else None
            jf_wp = _to_wp(joint_f) if has_dofs else None
            jtq_wp = _to_wp(joint_target_q) if has_dofs else None
            jtqd_wp = _to_wp(joint_target_qd) if has_dofs else None

            param_wps = {
                "contact_ke": _to_wp(ke_param),
                "contact_kd": _to_wp(kd_param),
                "contact_mu": _to_wp(mu_param),
                "contact_beta": _to_wp(beta_param),
            }
            nf_wp = wp.zeros(
                service._worlds,
                dtype=wp.float32,
                device=wp_device,
                requires_grad=needs_grad,
            )

            tape = wp.Tape() if needs_grad else None
            cm = tape if tape is not None else nullcontext()
            try:
                with cm:
                    if has_joints and jq_wp is not None:
                        wp.copy(s_in.joint_q, jq_wp)
                    if has_dofs and jqd_wp is not None:
                        wp.copy(s_in.joint_qd, jqd_wp)
                    s_col = s_in
                    if reduced and has_joints:
                        if getattr(service._integrator, "needs_pre_step_fk", False):
                            newton.eval_fk(model, s_in.joint_q, s_in.joint_qd, s_in)
                        elif use_warp_collision:
                            s_col = model.state(requires_grad=state_req_grad)
                            newton.eval_fk(model, s_in.joint_q, s_in.joint_qd, s_col)
                    elif has_bodies and bq_wp is not None and bqd_wp is not None:
                        wp.copy(s_in.body_q, bq_wp)
                        wp.copy(s_in.body_qd, bqd_wp)

                    if has_dofs:
                        if (
                            jf_wp is not None
                            and getattr(ctrl, "joint_f", None) is not None
                        ):
                            wp.copy(ctrl.joint_f, jf_wp)
                        if (
                            jtq_wp is not None
                            and getattr(ctrl, "joint_target_q", None) is not None
                        ):
                            wp.copy(ctrl.joint_target_q, jtq_wp)
                        if (
                            jtqd_wp is not None
                            and getattr(ctrl, "joint_target_qd", None) is not None
                        ):
                            wp.copy(ctrl.joint_target_qd, jtqd_wp)

                    if has_bodies:
                        s_in.clear_forces()
                        if wrench_wp is not None:
                            wp.copy(s_in.body_f, wrench_wp)

                    contacts_for_solver = None
                    if use_warp_collision:
                        batch = service._collision.collide_warp(
                            model, s_col, dt=dt, requires_grad=needs_grad
                        )
                        if service._contact_force.uses_native_solver_contacts:
                            contacts_for_solver = batch.newton_contacts
                        else:
                            service._contact_force.compute_forces_warp(
                                model,
                                s_col,
                                batch,
                                param_wps,
                                s_in.body_f,
                                nf_wp,
                                dt=dt,
                            )

                    service._integrator.step(
                        model, s_in, s_out, ctrl, contacts_for_solver, dt
                    )
            except BaseException:
                if tape is not None:
                    tape.reset()
                raise

            out_jq = (
                wp.to_torch(s_out.joint_q).clone()
                if has_joints
                else joint_q.detach().clone()
            )
            out_jqd = (
                wp.to_torch(s_out.joint_qd).clone()
                if has_dofs
                else joint_qd.detach().clone()
            )
            out_bq = (
                wp.to_torch(s_out.body_q).clone()
                if has_bodies
                else body_q.detach().clone()
            )
            out_bqd = (
                wp.to_torch(s_out.body_qd).clone()
                if has_bodies
                else body_qd.detach().clone()
            )
            out_nf = wp.to_torch(nf_wp).clone().unsqueeze(-1)

        if needs_grad:
            ctx._owned_torch_buffers = owned_torch
            ctx.tape = tape
            ctx.s_in = s_in
            ctx.s_col = s_col
            ctx.ctrl = ctrl
            ctx.s_out = s_out
            ctx.nf_wp = nf_wp
            ctx.inputs_wp = (
                jq_wp,
                jqd_wp,
                bq_wp,
                bqd_wp,
                wrench_wp,
                jf_wp,
                jtq_wp,
                jtqd_wp,
                param_wps["contact_ke"],
                param_wps["contact_kd"],
                param_wps["contact_mu"],
                param_wps["contact_beta"],
            )
            ctx.input_shapes = (
                joint_q.shape,
                joint_qd.shape,
                body_q.shape,
                body_qd.shape,
                body_wrench.shape,
                joint_f.shape,
                joint_target_q.shape,
                joint_target_qd.shape,
                ke_param.shape,
                kd_param.shape,
                mu_param.shape,
                beta_param.shape,
            )
        return out_jq, out_jqd, out_bq, out_bqd, out_nf

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any,
        grad_jq: torch.Tensor | None,
        grad_jqd: torch.Tensor | None,
        grad_bq: torch.Tensor | None,
        grad_bqd: torch.Tensor | None,
        grad_nf: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        if not ctx.needs_grad:
            return (None,) * 16
        try:
            with _stream_scope(ctx.device):
                ctx.tape.zero()
                grads: dict[Any, Any] = {}
                if ctx.has_joints and grad_jq is not None:
                    grads[ctx.s_out.joint_q] = wp.from_torch(
                        grad_jq.detach().contiguous()
                    )
                if ctx.has_dofs and grad_jqd is not None:
                    grads[ctx.s_out.joint_qd] = wp.from_torch(
                        grad_jqd.detach().contiguous()
                    )
                if ctx.has_bodies and grad_bq is not None:
                    grads[ctx.s_out.body_q] = wp.from_torch(
                        grad_bq.detach().contiguous(), dtype=wp.transform
                    )
                if ctx.has_bodies and grad_bqd is not None:
                    grads[ctx.s_out.body_qd] = wp.from_torch(
                        grad_bqd.detach().contiguous(), dtype=wp.spatial_vector
                    )
                if grad_nf is not None:
                    grads[ctx.nf_wp] = wp.from_torch(
                        grad_nf.detach().reshape(-1).contiguous()
                    )
                if grads:
                    ctx.tape.backward(grads=grads)

                out_grads: list[torch.Tensor | None] = []
                for idx, (arr_wp, shape) in enumerate(
                    zip(ctx.inputs_wp, ctx.input_shapes)
                ):
                    if (
                        not ctx.needs_input_grad[idx]
                        or arr_wp is None
                        or getattr(arr_wp, "grad", None) is None
                    ):
                        out_grads.append(None)
                    else:
                        out_grads.append(
                            wp.to_torch(arr_wp.grad).reshape(shape).clone()
                        )
        finally:
            if getattr(ctx, "tape", None) is not None:
                ctx.tape.reset()
                ctx.tape = None
        return (*out_grads, None, None, None, None)


class ComposableDiffFunctionalDynamics:
    """Pure-functional differentiable dynamics service with pluggable modules.

    Implements DexSim FunctionalDynamics plus EmbodiChain
    NewtonDynamicsServiceProtocol and DifferentiableContactProviderProtocol.
    """

    def __init__(
        self,
        model: Any,
        *,
        integrator: Any,
        collision: Any,
        contact_force: Any,
        param_binder: ComposableParamBinder,
        worlds: int,
    ) -> None:
        self._model = model
        self._integrator = integrator
        self._collision = collision
        self._contact_force = contact_force
        self._param_binder = param_binder
        self._worlds = int(worlds)
        self._torch_device = torch.device(wp.device_to_torch(model.device))
        self._nq = int(model.joint_coord_count) // max(self._worlds, 1)
        self._nv = int(model.joint_dof_count) // max(self._worlds, 1)
        self._bodies_per_world = int(model.body_count) // max(self._worlds, 1)
        self._zero_jq = torch.zeros(
            (int(model.joint_coord_count),),
            dtype=torch.float32,
            device=self._torch_device,
        )
        self._zero_jqd = torch.zeros(
            (int(model.joint_dof_count),),
            dtype=torch.float32,
            device=self._torch_device,
        )
        self._zero_bf = torch.zeros(
            (int(model.body_count), 6), dtype=torch.float32, device=self._torch_device
        )

    @property
    def newton_model(self) -> Any:
        return self._model

    @property
    def device(self) -> torch.device:
        return self._torch_device

    @property
    def worlds(self) -> int:
        return self._worlds

    @property
    def param_spec(self) -> Any:
        return self._param_binder.param_spec

    @property
    def actuator_names(self) -> tuple[str, ...]:
        return tuple(self._param_binder.param_spec.actuator_names)

    def parameters(self) -> Mapping[str, torch.Tensor]:
        return self._param_binder.parameters()

    def create_state(self, native_state: Any) -> FunctionalSolverState:
        physical: dict[str, torch.Tensor] = {}
        if int(self._model.joint_coord_count) > 0:
            physical["joint_q"] = wp.to_torch(native_state.joint_q).detach().clone()
        else:
            physical["joint_q"] = self._zero_jq.clone()
        if int(self._model.joint_dof_count) > 0:
            physical["joint_qd"] = wp.to_torch(native_state.joint_qd).detach().clone()
        else:
            physical["joint_qd"] = self._zero_jqd.clone()
        if int(self._model.body_count) > 0:
            physical["body_q"] = wp.to_torch(native_state.body_q).detach().clone()
            physical["body_qd"] = wp.to_torch(native_state.body_qd).detach().clone()
        history = {
            "contact_normal_force": torch.zeros(
                (self._worlds, 1), dtype=torch.float32, device=self._torch_device
            )
        }
        return FunctionalSolverState(physical=physical, history=history)

    def state_from_generalized(
        self, generalized_state: torch.Tensor
    ) -> FunctionalSolverState:
        """Build a detached :class:`FunctionalSolverState` from ``(B, nq + nv)``."""
        gen = generalized_state.detach().to(
            device=self._torch_device, dtype=torch.float32
        )
        if gen.shape != (self._worlds, self._nq + self._nv):
            raise ValueError(
                f"Expected generalized state shape {(self._worlds, self._nq + self._nv)}, "
                f"got {tuple(gen.shape)}."
            )
        jq = gen[:, : self._nq].reshape(-1).contiguous()
        jqd = gen[:, self._nq :].reshape(-1).contiguous()
        with torch.no_grad():
            if int(self._model.joint_coord_count) > 0:
                bq, bqd = _newton_fk(self._model, jq, jqd)
            else:
                st = self._model.state()
                bq = wp.to_torch(st.body_q).detach().clone()
                bqd = wp.to_torch(st.body_qd).detach().clone()
        return FunctionalSolverState(
            physical={
                "joint_q": jq.detach().clone(),
                "joint_qd": jqd.detach().clone(),
                "body_q": bq.detach().clone(),
                "body_qd": bqd.detach().clone(),
            },
            history={
                "contact_normal_force": torch.zeros(
                    (self._worlds, 1), dtype=torch.float32, device=self._torch_device
                )
            },
        )

    def _unpack_control(
        self, control: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if control is None:
            control = {}
        elif not isinstance(control, Mapping):
            raise TypeError(
                f"ComposableDiff expects a dict control mapping, got {type(control).__name__}."
            )

        body_wrench = self._zero_bf
        raw_wrench = control.get("wrench")
        if raw_wrench is not None:
            w = raw_wrench.to(device=self._torch_device, dtype=torch.float32)
            if w.ndim == 3 and w.shape == (self._worlds, self._bodies_per_world, 6):
                body_wrench = w.reshape(-1, 6)
            elif w.ndim == 2 and w.shape == (int(self._model.body_count), 6):
                body_wrench = w
            else:
                raise ValueError(
                    f"Unsupported wrench shape {tuple(w.shape)}; expected "
                    f"{(self._worlds, self._bodies_per_world, 6)} or {(int(self._model.body_count), 6)}."
                )

        joint_f = self._zero_jqd
        if control.get("joint_f") is not None:
            joint_f = (
                control["joint_f"]
                .to(device=self._torch_device, dtype=torch.float32)
                .reshape(-1)
            )

        joint_target_q = self._zero_jqd
        raw_tq = control.get("joint_target_q")
        if raw_tq is None and control.get("target") is not None:
            cand = control["target"]
            if cand.numel() == int(self._model.joint_dof_count) and cand.numel() > 0:
                raw_tq = cand
        if raw_tq is not None:
            joint_target_q = raw_tq.to(
                device=self._torch_device, dtype=torch.float32
            ).reshape(-1)

        joint_target_qd = self._zero_jqd
        if control.get("joint_target_qd") is not None:
            joint_target_qd = (
                control["joint_target_qd"]
                .to(device=self._torch_device, dtype=torch.float32)
                .reshape(-1)
            )

        return body_wrench, joint_f, joint_target_q, joint_target_qd

    def step(
        self,
        state: FunctionalSolverState,
        control: Any,
        parameters: Mapping[str, Any],
        dt: float,
    ) -> FunctionalSolverState:
        phys = state.physical
        jq = phys.get("joint_q", self._zero_jq)
        jqd = phys.get("joint_qd", self._zero_jqd)
        bq = phys["body_q"]
        bqd = phys["body_qd"]

        body_wrench, joint_f, joint_target_q, joint_target_qd = self._unpack_control(
            control
        )

        ke = self._param_binder.resolve_scalar(parameters, "contact_ke")
        kd = self._param_binder.resolve_scalar(parameters, "contact_kd")
        mu = self._param_binder.resolve_scalar(parameters, "contact_mu")
        beta = self._param_binder.resolve_scalar(parameters, "contact_beta")
        resolved_params = {
            "contact_ke": ke,
            "contact_kd": kd,
            "contact_mu": mu,
            "contact_beta": beta,
        }

        torch_nf: torch.Tensor | None = None
        use_warp_collision = not bool(self._collision.is_torch_native)
        if self._collision.is_torch_native:
            if (
                self._integrator.reduced_coordinates
                and int(self._model.joint_coord_count) > 0
                and (jq.requires_grad or jqd.requires_grad)
            ):
                bq_eff, bqd_eff = _newton_fk(self._model, jq, jqd)
            else:
                bq_eff, bqd_eff = bq, bqd
            batch = self._collision.collide_torch(
                bq_eff, bqd_eff, resolved_params, dt=float(dt)
            )
            contact_wrench, torch_nf = self._contact_force.compute_forces_torch(
                bq_eff, bqd_eff, batch, resolved_params, dt=float(dt)
            )
            body_wrench = body_wrench + contact_wrench

        step_inputs = (
            jq,
            jqd,
            bq,
            bqd,
            body_wrench,
            joint_f,
            joint_target_q,
            joint_target_qd,
            ke,
            kd,
            mu,
            beta,
        )
        outer_needs_grad = bool(
            torch.is_grad_enabled() and any(t.requires_grad for t in step_inputs)
        )
        next_jq, next_jqd, next_bq, next_bqd, warp_nf = _ComposableWarpStepFunc.apply(
            *step_inputs,
            self,
            float(dt),
            use_warp_collision,
            outer_needs_grad,
        )
        nf = torch_nf if torch_nf is not None else warp_nf
        return FunctionalSolverState(
            physical={
                "joint_q": next_jq,
                "joint_qd": next_jqd,
                "body_q": next_bq,
                "body_qd": next_bqd,
            },
            history={"contact_normal_force": nf},
        )

    def commit(self, state: FunctionalSolverState) -> None:
        del state

    def reset_history(
        self,
        state: FunctionalSolverState,
        reset_state: FunctionalSolverState,
        world_mask: Any | None,
    ) -> tuple[Mapping[str, Any], Any | None]:
        cur = state.history.get("contact_normal_force")
        fresh = reset_state.history.get("contact_normal_force")
        if cur is None or fresh is None:
            return {}, None
        if world_mask is None:
            return {"contact_normal_force": fresh.detach().clone()}, None
        mask = wp.to_torch(world_mask)[: self._worlds].to(
            device=cur.device, dtype=torch.bool
        )
        merged = torch.where(mask.unsqueeze(-1), fresh.detach(), cur)
        return {"contact_normal_force": merged}, None

    def contact_normal_force(self, state: FunctionalSolverState) -> torch.Tensor:
        nf = state.history.get("contact_normal_force")
        if nf is None:
            return torch.zeros(
                (self._worlds, 1), dtype=torch.float32, device=self._torch_device
            )
        return nf

    def contacts_from_state(
        self, state: FunctionalSolverState
    ) -> ComposableContactView:
        return ComposableContactView(normal_force=self.contact_normal_force(state))


class ComposableDiffSolver(SolverBase):
    """Native Newton SolverBase facade delegating to the configured integrator."""

    def __init__(
        self,
        model: Any,
        *,
        integrator: Any,
        collision: Any,
        contact_force: Any,
        param_binder: ComposableParamBinder,
    ) -> None:
        super().__init__(model)
        self._integrator = integrator
        self._collision = collision
        self._contact_force = contact_force
        self._param_binder = param_binder

    def step(
        self,
        state_in: Any,
        state_out: Any,
        control: Any,
        contacts: Any,
        dt: float,
    ) -> None:
        self._integrator.step(
            self.model, state_in, state_out, control, contacts, float(dt)
        )


class ComposableDiffProvider:
    """DexSim ``NewtonSolverProvider`` for modular differentiable rigid-body physics.

    Configure via ``ProviderNewtonSolverCfg(provider_factory=ComposableDiffProvider, options={...})``
    or ``RegisteredNewtonSolverCfg("composable_diff", options={...})``.
    """

    def register_custom_attributes(
        self, builder: Any, options: Mapping[str, Any]
    ) -> None:
        opts = dict(options or {})
        integrator = opts.get("integrator", "featherstone")
        if isinstance(integrator, str) and integrator.lower() in (
            "mujoco_warp",
            "mjwarp",
            "mujoco",
        ):
            from newton.solvers import SolverMuJoCo

            SolverMuJoCo.register_custom_attributes(builder)

    def create(
        self, context: NewtonSolverContext, options: Mapping[str, Any]
    ) -> NewtonSolverExtension:
        opts = dict(options or {})
        model = context.model
        device = context.device
        num_worlds = max(int(getattr(model, "world_count", 1)), 1)

        integrator = build_integrator(opts.get("integrator", "featherstone"), opts)
        collision = build_collision(opts.get("collision", "newton_tangent"), opts)
        contact_force = build_contact_force(
            opts.get("contact_force", "kelvin_voigt"), opts
        )

        integrator.prepare(model, device, num_worlds=num_worlds)
        collision.prepare(model, device, num_worlds=num_worlds)
        contact_force.prepare(model, device, num_worlds=num_worlds)

        grav = (0.0, 0.0, -9.81)
        if getattr(model, "gravity", None) is not None and len(model.gravity) > 0:
            g0 = model.gravity.numpy()[0]
            grav = (float(g0[0]), float(g0[1]), float(g0[2]))

        param_binder = ComposableParamBinder(
            worlds=num_worlds,
            device=torch.device(wp.device_to_torch(device)),
            contact_ke=float(opts.get("contact_ke", 1.0e4)),
            contact_kd=float(opts.get("contact_kd", 1.0e2)),
            contact_kf=float(opts.get("contact_kf", 1.0e3)),
            contact_mu=float(opts.get("contact_mu", 0.5)),
            contact_beta=float(opts.get("contact_beta", 200.0)),
            gravity=grav,
            actuator_names=tuple(opts.get("actuator_names", ())),
        )

        functional = ComposableDiffFunctionalDynamics(
            model,
            integrator=integrator,
            collision=collision,
            contact_force=contact_force,
            param_binder=param_binder,
            worlds=num_worlds,
        )
        native_solver = ComposableDiffSolver(
            model,
            integrator=integrator,
            collision=collision,
            contact_force=contact_force,
            param_binder=param_binder,
        )
        capabilities = NewtonSolverCapabilities(
            devices=("cpu", "cuda"),
            contact_reports=False,
            reset=True,
            cuda_graph=False,
            reduced_coordinates=bool(integrator.reduced_coordinates),
            functional_contacts=True,
            external_wrenches=True,
            supported_control_fields=None,
            runtime_controls=True,
            native_body_accelerations=False,
            supported_particle_kinds=(),
        )
        return NewtonSolverExtension(
            native_solver=native_solver,
            capabilities=capabilities,
            functional=functional,
            preserve_state=nullcontext,
        )
