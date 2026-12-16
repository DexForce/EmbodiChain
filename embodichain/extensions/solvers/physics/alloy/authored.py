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

"""Fixed-topology, single-world adapter for authored Alloy particle scenes.

Alloy owns the colliders, materials, private integration history and kinematic
drives. Newton publishes one particle set and optionally one free rigid body.
This route is intended for authored forward simulations.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import warp as wp
from newton.solvers import SolverBase

__all__: list[str] = []


class _AuthoredSolver(SolverBase):
    def __init__(self, context: Any, options: Mapping[str, Any]) -> None:
        super().__init__(context.model)
        import alloy

        source = alloy.Scene.from_dict(options["scene"])
        if context.model.world_count != 1 or source.worlds != 1:
            raise ValueError("Authored particle scenes currently support one world.")
        self.sim = alloy.build(source, device=str(context.device))
        try:
            self._bind(context, options)
        except BaseException:
            self.sim.close()
            raise

    def _bind(self, context: Any, options: Mapping[str, Any]) -> None:
        model = context.model
        self.dt = context.dt
        if not np.isclose(self.sim.dt, self.dt, rtol=1e-7, atol=0):
            raise ValueError("The host substep must equal the Alloy control period.")
        name = options["particle_name"]
        rows = self.sim.index.particle_range(name)
        if (
            rows != range(model.particle_count)
            or len(rows) != self.sim.engine.model.particle_count
        ):
            raise ValueError(
                "The published particle set must cover the complete Alloy particle array."
            )
        if not np.allclose(
            model.particle_q.numpy(),
            self.sim.engine.state.particle_q.numpy(),
            atol=1e-6,
            rtol=0,
        ):
            raise ValueError(
                "Particle positions or ordering differ between host and authored scene."
            )
        actual = self.sim.routes()[name]["route"]
        allowed = {"cloth": ("cloth_vbd",), "fluid": ("liquid_sph",)}
        if actual not in allowed[options["particle_kind"]]:
            raise ValueError(
                f"Authored particle route {actual!r} differs from the declared kind"
            )
        if options["particle_kind"] == "cloth" and not np.array_equal(
            model.tri_indices.numpy(), self.sim.faces(name)
        ):
            raise ValueError(
                "Cloth face ordering differs between host and authored scene."
            )
        body = options.get("free_body")
        self.body_id = None
        if body:
            self.body_id = self.sim.index.bodies[body]
            if (
                model.body_count != 1
                or model.joint_coord_count != 7
                or model.joint_dof_count != 6
            ):
                raise ValueError("The rigid publication requires one free body.")
            if model.body_label[0].split("/")[-1] != body:
                raise ValueError("The host and Alloy free body names differ.")
            src_model = self.sim.engine.model
            if not np.isclose(
                model.body_mass.numpy()[0],
                src_model.body_mass.numpy()[self.body_id],
                rtol=1e-4,
            ):
                raise ValueError("Published body mass differs from the authored body.")
            self.joint_id = self.sim.index.free_joint[body]
            source = self.sim.engine.model
            self.q_offset = int(source.joint_q_start.numpy()[self.joint_id])
            self.qd_offset = int(source.joint_qd_start.numpy()[self.joint_id])
        elif model.body_count or model.joint_count:
            raise ValueError("Unmapped dynamic body in authored particle scene.")

    def _transfer(self, host: Any, *, publish: bool) -> None:
        alloy_state = self.sim.engine.state
        fields = [
            ("particle_q", 0, self.model.particle_count),
            ("particle_qd", 0, self.model.particle_count),
        ]
        if self.body_id is not None:
            fields.extend(
                [
                    ("body_q", self.body_id, 1),
                    ("body_qd", self.body_id, 1),
                    ("joint_q", self.q_offset, 7),
                    ("joint_qd", self.qd_offset, 6),
                ]
            )
        for field, offset, count in fields:
            h, a = getattr(host, field), getattr(alloy_state, field)
            if publish:
                wp.copy(h, a, src_offset=offset, count=count)
            else:
                wp.copy(a, h, dest_offset=offset, count=count)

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
        if not np.isclose(dt, self.dt, rtol=1e-7, atol=0):
            raise ValueError(
                "Changing the Alloy authored timestep requires rebuilding."
            )
        if observables is not None:
            raise NotImplementedError("Authored Alloy scenes publish state only.")
        self.validate_observables(observables, contacts)
        self._transfer(state_in, publish=False)
        self.sim.step(1)
        state_out.assign(state_in)
        self._transfer(state_out, publish=True)

    def notify_model_changed(self, flags: int) -> None:
        if flags:
            raise NotImplementedError(
                "Rebuild authored Alloy scenes after changing model parameters."
            )

    def close(self) -> None:
        self.sim.close()
