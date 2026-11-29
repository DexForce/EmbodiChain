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

"""Run Alloy's rigid solver directly on a DexSim Newton model and state."""

from __future__ import annotations

import math
from types import SimpleNamespace
from collections.abc import Mapping
from typing import Any

from dexsim.engine.newton_physics import NewtonSolverCapabilities, NewtonSolverExtension
from newton.solvers import SolverBase, SolverMuJoCo

__all__ = ["AlloyProvider"]


class _RigidSolver(SolverBase):
    def __init__(self, model: Any, options: Mapping[str, Any]) -> None:
        super().__init__(model)
        from alloy.isaaclab.solver import AlloyRigidSolver

        self._solver = AlloyRigidSolver(
            model,
            SimpleNamespace(
                health="off",
                use_mujoco_cpu=model.device.is_cpu,
                use_mujoco_contacts=True,
                integrator="implicitfast",
                **{k: v for k, v in options.items() if k != "route"},
            ),
        )

    def step(
        self,
        state_in: Any,
        state_out: Any,
        control: Any,
        contacts: Any,
        dt: float,
        *,
        observables: Any = None,
    ) -> None:
        self._solver.step(
            state_in, state_out, control, None, dt, observables=observables
        )

    def notify_model_changed(self, flags: int) -> None:
        self._solver.notify_model_changed(flags)

    def reset(
        self, state: Any, world_mask: Any = None, flags: int | None = None
    ) -> None:
        self._solver.reset(state, world_mask, flags)


class AlloyProvider:
    """Provide the rigid bridge or an explicitly authored Alloy particle scene."""

    capabilities = NewtonSolverCapabilities(
        devices=("cpu", "cuda"), reset=True, cuda_graph=False, contact_reports=False
    )

    def register_custom_attributes(
        self, builder: Any, options: Mapping[str, Any]
    ) -> None:
        """Declare the selected topology and validate its construction options."""
        route = options.get("route", "authored" if "scene" in options else "rigid")
        if route not in ("rigid", "authored") or (route == "authored") != (
            "scene" in options
        ):
            raise ValueError(
                "The authored route requires a scene. The rigid route uses the host model."
            )
        if "scene" in options:
            from dataclasses import replace

            if set(options) - {
                "route",
                "scene",
                "particle_kind",
                "particle_name",
                "free_body",
            }:
                raise ValueError("Unknown option for authored Alloy scene.")
            kind = options.get("particle_kind")
            if kind not in ("cloth", "fluid") or not options.get("particle_name"):
                raise ValueError(
                    "Specify the name and kind of the published particle set."
                )
            self.capabilities = replace(
                type(self).capabilities,
                devices=("cuda",),
                reset=False,
                external_wrenches=False,
                runtime_controls=False,
                supported_control_fields=(),
                supported_particle_kinds=(kind,),
            )
            return
        if set(options) - {"route", "cone", "impratio"}:
            raise ValueError(
                f"Unexpected Alloy rigid solver options: {sorted(options)}"
            )
        if options.get("cone", "pyramidal") not in ("pyramidal", "elliptic"):
            raise ValueError("Unsupported friction cone")
        impratio = options.get("impratio", 1.0)
        if (
            not isinstance(impratio, (float, int))
            or not math.isfinite(impratio)
            or impratio <= 0.0
        ):
            raise ValueError("impratio must be finite and positive")
        SolverMuJoCo.register_custom_attributes(builder)

    def create(self, context: Any, options: Mapping[str, Any]) -> NewtonSolverExtension:
        """Create one in-process solver for the finalized host model."""
        if "scene" in options:
            from .authored import _AuthoredSolver

            solver = _AuthoredSolver(context, options)
            return NewtonSolverExtension(solver, self.capabilities, close=solver.close)
        if context.model.particle_count:
            raise ValueError("Alloy's rigid bridge requires a particle-free model.")
        return NewtonSolverExtension(
            _RigidSolver(context.model, options), self.capabilities
        )
