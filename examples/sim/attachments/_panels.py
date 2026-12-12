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

"""Simulation and regular panel geometry shared by the two attachment examples."""

from __future__ import annotations

import numpy as np

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg, RenderCfg
from embodichain.lab.visualization import VisualizationCfg

DT = 1.0 / 120.0


def grid(x: np.ndarray, z: np.ndarray, y: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Build a regular XZ panel with ordered nodes and consistently wound faces."""
    xx, zz = np.meshgrid(x, z)
    vertices = np.column_stack((xx.ravel(), np.full(xx.size, y), zz.ravel())).astype(
        np.float32
    )
    ids = np.arange(xx.size, dtype=np.int32).reshape(xx.shape)
    a, b, c, d = (
        p.ravel() for p in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:])
    )
    faces = np.stack((a, b, c, b, d, c), axis=1).reshape(-1, 3)
    return vertices, faces


def simulation(
    *,
    headless: bool,
    visualization: VisualizationCfg,
    graph: bool,
    articulation: str,
    substeps: int,
    iterations: int,
    radius: float,
    margin: float,
    buffer_size: int,
) -> SimulationManager:
    """Create the shared two-way CUDA world with the example-specific contact settings."""
    headless = headless or visualization.backend != "none"
    renderer = "no-render" if headless and visualization.backend == "none" else "rt"
    physics = NewtonPhysicsCfg(
        device="cuda:0",
        physics_dt=DT,
        num_substeps=substeps,
        use_cuda_graph=graph,
        collision_cfg=None,
        solver_cfg={
            "solver_type": "dexuni",
            "joint_mode": "dynamic",
            "coupling": "two_way",
            "mujoco_articulation_paths": [f"arena_0/{articulation}"],
            "mujoco_options": {"iterations": 12, "ls_iterations": 12},
            "vbd_options": {
                "iterations": iterations,
                "particle_enable_self_contact": True,
                "particle_self_contact_radius": radius,
                "particle_self_contact_margin": margin,
                "particle_collision_detection_interval": 1,
                "particle_conservative_bound_relaxation": 0.85,
                "rigid_body_particle_contact_buffer_size": buffer_size,
            },
            "collision_options": {
                "broad_phase": "nxn",
                "enable_rigid_soft_full_surface_contact": True,
            },
        },
    )
    return SimulationManager(
        SimulationManagerCfg(
            headless=headless,
            visualization=visualization,
            physics_cfg=physics,
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            robot_ik_gizmo=None,
            render_cfg=RenderCfg(renderer=renderer, pipeline_residency="lazy"),
        )
    )


def ramp(time: float, start: float, end: float) -> float:
    """Evaluate a smooth unit motion command over one time interval."""
    fraction = float(np.clip((time - start) / (end - start), 0.0, 1.0))
    return fraction**2 * (3.0 - 2.0 * fraction)


def frame_view(sim: SimulationManager) -> None:
    """Frame the full hanging panel in the native viewer."""
    if not sim.sim_config.headless:
        sim.open_window()
        sim.viewer.set_look_at(
            eye=np.array([0.32, -1.0, 0.74]),
            look_at=np.array([0.0, 0.0, 0.55]),
            up=np.array([0.0, 0.0, 1.0]),
        )
