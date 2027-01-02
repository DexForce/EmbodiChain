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

"""Pluggable differentiable rigid-body integrators backed by open-source Newton."""

from __future__ import annotations

from typing import Any

import newton
import warp as wp
from newton.solvers import SolverFeatherstone, SolverSemiImplicit

__all__ = [
    "FeatherstoneIntegrator",
    "MuJoCoWarpDiffIntegrator",
    "SemiImplicitIntegrator",
    "build_integrator",
]


class FeatherstoneIntegrator:
    """Reduced-coordinate articulated & free-body differentiable integrator.

    Wraps open-source :class:`newton.solvers.SolverFeatherstone` for Warp-tape AD.
    """

    reduced_coordinates: bool = True

    def __init__(
        self,
        *,
        angular_damping: float = 0.0,
        friction_smoothing: float = 1.0,
        use_tile_gemm: bool = False,
    ) -> None:
        self._angular_damping = float(angular_damping)
        self._friction_smoothing = float(friction_smoothing)
        self._use_tile_gemm = bool(use_tile_gemm)
        self._solver: SolverFeatherstone | None = None

    def prepare(self, model: Any, device: Any, *, num_worlds: int) -> Any:
        del device, num_worlds
        self._solver = SolverFeatherstone(
            model,
            angular_damping=self._angular_damping,
            use_tile_gemm=self._use_tile_gemm,
        )
        return self._solver

    def step(
        self,
        model: Any,
        state_in: Any,
        state_out: Any,
        control: Any,
        contacts: Any | None,
        dt: float,
    ) -> None:
        solver = self._solver
        assert solver is not None
        if (
            bool(getattr(state_in, "requires_grad", False))
            and int(model.joint_count) > 0
        ):
            # Newton SolverFeatherstone stores J/M/P/H/L on the solver instance
            # rather than state_out, causing multi-step BPTT to overwrite earlier
            # steps' mass-matrix and Cholesky factors before backward() runs.
            dev = model.device
            M = wp.zeros(
                (solver.M_size,), dtype=wp.float32, device=dev, requires_grad=True
            )
            J = wp.zeros(
                (solver.J_size,), dtype=wp.float32, device=dev, requires_grad=True
            )
            P = wp.empty_like(J, requires_grad=True)
            H = wp.empty(
                (solver.H_size,), dtype=wp.float32, device=dev, requires_grad=True
            )
            L = wp.zeros_like(H, requires_grad=True)
            H_mimic = (
                wp.zeros_like(H, requires_grad=True)
                if getattr(solver, "_has_joint_mimics", False)
                else None
            )
            solver.M = M
            solver.J = J
            solver.P = P
            solver.H = H
            solver.L = L
            if H_mimic is not None:
                solver.H_mimic = H_mimic
            solver._mass_matrix_dirty = True
            state_out._composable_featherstone_mats = (M, J, P, H, L, H_mimic)
        solver.step(state_in, state_out, control, contacts, float(dt))


class SemiImplicitIntegrator:
    """Maximal-coordinate rigid-body differentiable integrator.

    Wraps open-source :class:`newton.solvers.SolverSemiImplicit` for Warp-tape AD.
    """

    reduced_coordinates: bool = False

    def __init__(
        self,
        *,
        angular_damping: float = 0.0,
        friction_smoothing: float = 1.0,
        joint_attach_ke: float = 1.0e4,
        joint_attach_kd: float = 1.0e2,
    ) -> None:
        self._angular_damping = float(angular_damping)
        self._friction_smoothing = float(friction_smoothing)
        self._joint_attach_ke = float(joint_attach_ke)
        self._joint_attach_kd = float(joint_attach_kd)
        self._solver: SolverSemiImplicit | None = None

    def prepare(self, model: Any, device: Any, *, num_worlds: int) -> Any:
        del device, num_worlds
        self._solver = SolverSemiImplicit(
            model,
            angular_damping=self._angular_damping,
            joint_attach_ke=self._joint_attach_ke,
            joint_attach_kd=self._joint_attach_kd,
        )
        return self._solver

    def step(
        self,
        model: Any,
        state_in: Any,
        state_out: Any,
        control: Any,
        contacts: Any | None,
        dt: float,
    ) -> None:
        assert self._solver is not None
        self._solver.step(state_in, state_out, control, contacts, float(dt))
        if int(model.joint_coord_count) > 0:
            newton.eval_ik(model, state_out, state_out.joint_q, state_out.joint_qd)


class MuJoCoWarpDiffIntegrator:
    """Adapter for upstream differentiable :class:`newton.solvers.SolverMuJoCo`.

    Works with Newton PR #5271 / #6065 + mujoco_warp PR #2059 (hybrid analytic
    adjoints recorded through ``wp.Tape``). Raises a clear RuntimeError if the
    installed Newton build predates differentiable ``SolverMuJoCo`` support.
    """

    reduced_coordinates: bool = True
    requires_grad_states: bool = True
    needs_pre_step_fk: bool = True

    def __init__(self, **solver_kwargs: Any) -> None:
        self._solver_kwargs = dict(solver_kwargs)
        self._solver: Any | None = None

    def prepare(self, model: Any, device: Any, *, num_worlds: int) -> Any:
        del device, num_worlds
        from newton.solvers import SolverMuJoCo

        kwargs = {"use_mujoco_contacts": True, **self._solver_kwargs}
        self._solver = SolverMuJoCo(model, **kwargs)
        return self._solver

    @property
    def mujoco_solver(self) -> Any:
        return self._solver

    def step(
        self,
        model: Any,
        state_in: Any,
        state_out: Any,
        control: Any,
        contacts: Any | None,
        dt: float,
    ) -> None:
        del model
        assert self._solver is not None
        self._solver.step(state_in, state_out, control, contacts, float(dt))


def build_integrator(spec: Any, options: dict[str, Any]) -> Any:
    """Resolve an integrator name or instance."""
    if not isinstance(spec, str):
        return spec
    name = spec.strip().lower()
    if name in ("featherstone", "articulated"):
        return FeatherstoneIntegrator(
            angular_damping=float(options.get("angular_damping", 0.0)),
            friction_smoothing=float(options.get("friction_smoothing", 1.0)),
        )
    if name in ("semi_implicit", "semiimplicit", "euler"):
        return SemiImplicitIntegrator(
            angular_damping=float(options.get("angular_damping", 0.0)),
            friction_smoothing=float(options.get("friction_smoothing", 1.0)),
            joint_attach_ke=float(options.get("joint_attach_ke", 1.0e4)),
            joint_attach_kd=float(options.get("joint_attach_kd", 1.0e2)),
        )
    if name in ("mujoco_warp", "mjwarp", "mujoco"):
        return MuJoCoWarpDiffIntegrator(**dict(options.get("mujoco_kwargs", {})))
    raise ValueError(
        f"Unknown composable integrator {spec!r}; expected featherstone, "
        "semi_implicit, mujoco_warp, or a DiffIntegratorModule instance."
    )
