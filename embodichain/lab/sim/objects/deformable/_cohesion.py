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

"""Native control for a material-point lattice separated by a moving edge."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
import warp as wp
from dexsim.engine.newton_physics.runtime_control import GraphRuntimeControl

from embodichain.compute.geometry._warp._cuttable_cohesion import (
    CuttableCohesion,
    apply_damage,
    damage_at_blade,
)

__all__: list[str] = []


def _validate_cohesion(value: Mapping[str, object]) -> dict:
    required = {"articulation", "link", "edge", "spacing"}
    optional = {"plastic_yield", "plastic_limit", "damage_band"}
    if (
        not isinstance(value, Mapping)
        or not required <= set(value)
        or set(value) - required - optional
    ):
        raise ValueError(
            "Cuttable cohesion requires articulation, link, edge and spacing."
        )
    result = dict(value)
    for key in ("articulation", "link"):
        if not isinstance(result[key], str) or not result[key] or "/" in result[key]:
            raise ValueError(
                f"Cohesion {key} must be a single source UID or link name."
            )
    for key, default in (
        ("spacing", None),
        ("plastic_yield", 0.03),
        ("plastic_limit", 0.18),
        ("damage_band", 0.0),
    ):
        raw = result.get(key, default)
        if type(raw) not in (int, float) or not np.isfinite(raw) or raw < 0:
            raise ValueError(f"Cohesion {key} must be finite and nonnegative.")
        result[key] = float(raw)
    if result["spacing"] == 0 or result["plastic_limit"] >= 1:
        raise ValueError(
            "Cohesion requires positive spacing and plastic_limit below 1."
        )
    edge = np.asarray(result["edge"], dtype=np.float32)
    if (
        edge.ndim != 2
        or edge.shape[1:] != (2,)
        or len(edge) < 2
        or not np.isfinite(edge).all()
        or not (np.diff(edge[:, 0]) > 0).all()
    ):
        raise ValueError(
            "Cohesion edge requires an x-ordered polyline of finite [x, z] pairs."
        )
    result["edge"] = edge
    return result


class _CuttableMaterialControl(GraphRuntimeControl):
    def __init__(self, arena: str, arena_index: int, desc, options: dict) -> None:
        self.path = f"{arena}/{desc.name}"
        self.tool = f"{arena}/{options['articulation']}"
        self.arena_index = arena_index
        self.rest = desc.positions
        self.mass = desc.particle_masses
        self.physics = desc.physics
        self.options = options
        self.cohesion: CuttableCohesion | None = None
        if not np.isscalar(self.mass):
            raise ValueError(
                "Cuttable cohesion requires uniform material point masses."
            )
        if options["damage_band"] and (
            self.physics.yield_stress is None
            or self.physics.tensile_yield_ratio is None
        ):
            raise ValueError(
                "Cohesion damage requires yield stress and tensile yield ratio."
            )

    def initialize(self, context) -> None:
        start, count = context.particle_range(self.path)
        if count != len(self.rest):
            raise RuntimeError("The cuttable material changed particle count.")
        self.particles = slice(start, start + count)
        self.tool_index = context.body_index(self.tool, self.options["link"])
        self.local = wp.transform_identity()
        self.device = context.device
        self.damage = wp.zeros(count, dtype=float, device=self.device)
        self.edge = wp.array(self.options["edge"], dtype=wp.vec2, device=self.device)
        tool_pose = wp.transform(*context.current_state.body_q.numpy()[self.tool_index])
        self.cohesion = CuttableCohesion(
            self.rest,
            mass=self.mass,
            spacing=self.options["spacing"],
            device=self.device,
            tool_pose=tool_pose,
            plastic_zone=self.damage,
            plastic_yield=self.options["plastic_yield"],
            plastic_limit=self.options["plastic_limit"],
        )
        self.materials = (
            tuple(
                zip(
                    context.mpm_material_views(self.path, "yield_stress"),
                    context.mpm_material_views(self.path, "tensile_yield_ratio"),
                    strict=True,
                )
            )
            if self.options["damage_band"]
            else ()
        )
        self._initial_history = [
            (array, wp.clone(array))
            for array in (
                self.damage,
                self.cohesion.active,
                self.cohesion.lengths,
                self.cohesion.previous_tool,
                *(view for pair in self.materials for view in pair),
            )
        ]
        self._components_cache = None

    def prepare_episode_reset(self, arena_indices: Sequence[int]):
        def restore() -> None:
            if self.arena_index in arena_indices:
                with wp.ScopedDevice(self.device):
                    for array, initial in self._initial_history:
                        wp.copy(array, initial)
                self._components_cache = None

        return restore

    def after_step(self, context, step_dt) -> None:
        self._components_cache = None

    def components(self) -> tuple[np.ndarray, np.ndarray]:
        if self._components_cache is None:
            self._components_cache = self.cohesion.components()
        return self._components_cache

    def __call__(self, context, substep_index, substep_count, substep_dt) -> None:
        current = context.current_state
        state = SimpleNamespace(
            particle_q=current.particle_q[self.particles],
            particle_qd=current.particle_qd[self.particles],
            body_q=current.body_q,
        )
        if substep_index == 0:
            self.cohesion.cut(state, self.tool_index, self.local, self.edge)
            if self.materials:
                wp.launch(
                    damage_at_blade,
                    dim=len(self.rest),
                    inputs=[
                        state.particle_q,
                        state.body_q,
                        self.tool_index,
                        self.local,
                        self.options["damage_band"],
                        self.options["spacing"],
                        self.edge,
                        self.damage,
                    ],
                    device=self.device,
                )
                for shear, tension in self.materials:
                    wp.launch(
                        apply_damage,
                        dim=len(self.rest),
                        inputs=[
                            self.damage,
                            self.physics.yield_stress,
                            self.physics.tensile_yield_ratio,
                            shear,
                            tension,
                        ],
                        device=self.device,
                    )
        self.cohesion.apply(state, substep_dt)
