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

"""Measure a cloth drape and the compression of a falling gel cube."""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    NewtonPhysicsCfg,
    RenderCfg,
    RigidObjectCfg,
    SurfaceDeformableObjectCfg,
    SurfaceDeformablePhysicsCfg,
    TetrahedralModelCfg,
    TriangleSurfaceModelCfg,
    VolumeDeformableObjectCfg,
    VolumeDeformablePhysicsCfg,
)
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.objects import SurfaceDeformableObject, VolumeDeformableObject
from embodichain.lab.sim.shapes import CubeCfg, MeshCfg


def physics_config() -> NewtonPhysicsCfg:
    """Resolve contacts between the rigid supports and the two meshes."""
    return NewtonPhysicsCfg(
        device="cuda:0",
        physics_dt=1 / 60,
        num_substeps=4,
        solver_cfg={
            "solver_type": "dexuni",
            "kernel": "cha",
            "cha_options": {
                "nonlinear_iterations": 4,
                "linear_iterations": 30,
                "soft_contact_ke": 18000.0,
                "soft_contact_kd": 7.0,
                "soft_contact_mu": 0.5,
            },
        },
        collision_cfg={
            "enable_rigid_soft_full_surface_contact": True,
            "soft_contact_margin": 0.003,
        },
    )


def cloth_model() -> TriangleSurfaceModelCfg:
    """Split a flat rectangular grid into triangles, two per cell."""
    x, y = np.meshgrid(np.linspace(-0.18, 0.18, 25), np.linspace(-0.12, 0.12, 17))
    xy = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
    ids = np.arange(len(xy), dtype=np.int32).reshape(x.shape)
    a, b = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel()
    c, d = ids[1:, :-1].ravel(), ids[1:, 1:].ravel()
    faces = np.column_stack((a, b, d, a, d, c)).reshape(-1, 3)
    return TriangleSurfaceModelCfg(
        shape=MeshCfg(
            vertices=np.column_stack((xy, np.zeros(len(xy)))),
            triangles=faces,
            visual_material=VisualMaterialCfg(base_color=[0.02, 0.56, 0.64, 1.0]),
        ),
        attrs=SurfaceDeformablePhysicsCfg(
            density=0.28,
            newton_cha={
                "panel_vertices": xy,
                "panel_triangles": faces,
                "stretch": (900.0, 1100.0, 420.0),
                "bending": (1e-5, 1e-5, 1e-5),
            },
        ),
    )


def gel_model(youngs: float) -> TetrahedralModelCfg:
    """Split each cell of an 11 cm cube into six tetrahedra."""
    axis = np.linspace(-0.055, 0.055, 5)
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    ids = np.arange(axis.size**3).reshape(points.shape[:3])
    origins = ids[:-1, :-1, :-1].ravel()
    # Walk around the body diagonal from corner (0,0,0) to (1,1,1).
    ring = ids[(1, 1, 0, 0, 0, 1, 1), (0, 1, 1, 1, 0, 0, 0), (0, 0, 0, 1, 1, 1, 0)]
    split = [[0, a, b, ids[1, 1, 1]] for a, b in zip(ring, ring[1:])]
    cells = origins[:, None, None] + np.asarray(split)
    return TetrahedralModelCfg(
        shape=MeshCfg(
            vertices=points.reshape(-1, 3),
            visual_material=VisualMaterialCfg(base_color=[0.98, 0.24, 0.03, 1.0]),
        ),
        tetrahedra=cells.reshape(-1, 4),
        attrs=VolumeDeformablePhysicsCfg(density=450.0, youngs=youngs, poissons=0.35),
    )


def build_scene(
    sim: SimulationManager, youngs: float
) -> tuple[SurfaceDeformableObject, VolumeDeformableObject]:
    """Drop a single sheet over a beam and a soft cube onto the table."""
    for name, size, position in [
        ("platform", [0.86, 0.48, 0.04], (0.0, 0.0, -0.02)),
        ("beam", [0.075, 0.32, 0.18], (-0.15, 0.0, 0.09)),
    ]:
        sim.add_rigid_object(
            RigidObjectCfg(
                uid=name,
                body_type="static",
                init_pos=position,
                shape=CubeCfg(
                    size=size,
                    visual_material=VisualMaterialCfg(
                        base_color=[0.08, 0.18, 0.26, 1.0]
                    ),
                ),
            )
        )
    cloth = sim.add_deformable_object(
        SurfaceDeformableObjectCfg(
            uid="cloth",
            init_pos=(-0.15, 0.0, 0.28),
            particle_radius=0.0015,
            model=cloth_model(),
        )
    )
    gel = sim.add_deformable_object(
        VolumeDeformableObjectCfg(
            uid="gel",
            init_pos=(0.20, 0.0, 0.31),
            init_rot=(0, 12, 0),
            particle_radius=0.003,
            model=gel_model(youngs),
        )
    )
    return cloth, gel


def vertical_span(nodes: torch.Tensor) -> torch.Tensor:
    """Return the distance between the highest and lowest nodes per arena."""
    z = nodes[..., 2]
    return z.amax(dim=1) - z.amin(dim=1)


def main() -> None:
    """Change the gel stiffness without rebuilding the mesh by hand."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--youngs", type=float, default=12000.0, help="Young's modulus (Pa)"
    )
    args = parser.parse_args()
    if not math.isfinite(args.youngs) or args.youngs <= 0:
        parser.error("--youngs must be a finite positive value in pascals.")
    if not torch.cuda.is_available():
        parser.error(
            "This exercise needs a CUDA GPU. See the DexUniCHA recording in Advanced Tutorials."
        )
    sim_cfg = SimulationManagerCfg(
        headless=True,
        startup_summary="off",
        enable_ground_plane=False,
        physics_cfg=physics_config(),
        render_cfg=RenderCfg(renderer="no-render"),
    )
    with SimulationManager(sim_cfg) as sim:
        cloth, gel = build_scene(sim, args.youngs)
        sim.prepare()
        beam = sim.get_rigid_object("beam")
        start = gel.data.nodal_pos_w.clone()
        minimum = vertical_span(start)
        for _ in range(180):
            sim.update(step=1)
            minimum = torch.minimum(minimum, vertical_span(gel.data.nodal_pos_w))

        print(f"Beam centre height: {beam.get_local_pose()[0, 2].item():.3f} m")
        print(
            f"Cloth vertical span: {1000 * vertical_span(cloth.data.nodal_pos_w).item():.1f} mm"
        )
        print(f"Minimum gel height: {1000 * minimum.item():.1f} mm")
        sim.reset_objects_state(env_ids=[0])
        torch.testing.assert_close(gel.data.nodal_pos_w, start, atol=1e-6, rtol=0)
        print("Gel nodes restored at step", sim.physics_step_index)


if __name__ == "__main__":
    main()
