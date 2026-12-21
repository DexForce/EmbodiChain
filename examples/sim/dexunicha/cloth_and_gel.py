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

"""Drape two sewn panels over a beam and drop a soft cube onto a platform."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.cfg import (
    DeformableAttachmentCfg,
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
from embodichain.lab.visualization import (
    add_viser_args_to_parser,
    visualization_cfg_from_args,
)

from ._scene import frames, simulation


def _panels() -> TriangleSurfaceModelCfg:
    # The two inner edges are 4 mm apart. Keeping distinct vertices lets
    # DexSim infer nonzero rest lengths for the paired springs.
    x, y = np.meshgrid(np.linspace(0, 0.18, 13), np.linspace(0, 0.24, 17))
    uv = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
    ids = np.arange(len(uv), dtype=np.int32).reshape(x.shape)
    a = ids[:-1, :-1].ravel()
    c = a + x.shape[1]
    faces = np.column_stack((a, a + 1, c + 1, a, c + 1, c)).reshape(-1, 3)
    triangles = np.vstack((faces, faces + len(uv)))
    panels = np.vstack((uv, uv))
    vertices = np.column_stack((panels, np.zeros(len(panels))))
    vertices[: len(uv), 0] -= 0.182
    vertices[len(uv) :, 0] += 0.002
    return TriangleSurfaceModelCfg(
        shape=MeshCfg(
            vertices=vertices,
            triangles=triangles,
            visual_material=VisualMaterialCfg(base_color=[0.06, 0.46, 0.70, 1.0]),
        ),
        particle_selections={"left": ids[:, -1], "right": ids[:, 0] + len(uv)},
        attrs=SurfaceDeformablePhysicsCfg(
            density=0.28,
            newton_cha={
                "panel_vertices": panels,
                "panel_triangles": triangles,
                "stretch": (900.0, 1100.0, 420.0),
                "bending": (1e-5, 1e-5, 1e-5),
            },
        ),
    )


def _gel(youngs: float) -> TetrahedralModelCfg:
    # Split each cell into six positively oriented tets around its long diagonal.
    axis = np.linspace(-0.055, 0.055, 5)
    xyz = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    ids = np.arange(axis.size**3).reshape(xyz.shape[:3])
    corners = np.stack(
        [ids[i : i + 4, j : j + 4, k : k + 4] for i, j, k in np.ndindex(2, 2, 2)],
        axis=-1,
    )
    ring = [4, 6, 2, 3, 1, 5, 4]
    split = [[0, a, b, 7] for a, b in zip(ring, ring[1:])]
    return TetrahedralModelCfg(
        shape=MeshCfg(
            vertices=xyz.reshape(-1, 3),
            visual_material=VisualMaterialCfg(
                base_color=[0.97, 0.29, 0.075, 1.0], roughness=0.25
            ),
        ),
        tetrahedra=corners[..., split].reshape(-1, 4),
        attrs=VolumeDeformablePhysicsCfg(density=450.0, youngs=youngs, poissons=0.35),
    )


def add_cloth_and_gel(
    sim: SimulationManager, *, youngs: float = 12000.0
) -> tuple[SurfaceDeformableObject, VolumeDeformableObject]:
    """Declare the same physical scene for the demonstration and the tutorial.

    Args:
        sim: Unprepared DexUniCHA simulation.
        youngs: Young's modulus of the gel in pascals.

    Returns:
        The two deformable objects in declaration order.
    """
    for name, size, position in [
        ("platform", [0.82, 0.46, 0.045], (0.0, 0.0, -0.0225)),
        ("beam", [0.075, 0.32, 0.18], (-0.13, 0.0, 0.09)),
    ]:
        sim.add_rigid_object(
            RigidObjectCfg(
                uid=name,
                body_type="static",
                init_pos=position,
                shape=CubeCfg(
                    size=size,
                    visual_material=VisualMaterialCfg(
                        base_color=[0.32, 0.36, 0.42, 1.0]
                    ),
                ),
            )
        )
    cloth = sim.add_deformable_object(
        SurfaceDeformableObjectCfg(
            uid="cloth",
            init_pos=(-0.13, -0.12, 0.28),
            particle_radius=0.0015,
            model=_panels(),
        )
    )
    sim.add_deformable_attachment(
        DeformableAttachmentCfg(
            uid="seam",
            source="cloth",
            target="cloth",
            particles="left",
            target_particles="right",
            stiffness=15000.0,
        )
    )
    gel = sim.add_deformable_object(
        VolumeDeformableObjectCfg(
            uid="gel",
            init_pos=(0.205, 0.0, 0.31),
            init_rot=(0, 12, 0),
            particle_radius=0.003,
            model=_gel(youngs),
        )
    )
    return cloth, gel


def _run(sim: SimulationManager, steps: int, video: Path | None) -> None:
    cloth, gel = add_cloth_and_gel(sim)
    min_height = float("inf")
    for frame in frames(
        sim, steps, video, eye=(0.65, -1.22, 0.72), focus=(0.0, 0.0, 0.13), focal=1750.0
    ):
        if frame == 0:
            left, right = (
                cloth.get_particle_selection(key) for key in ("left", "right")
            )
            initial = [obj.data.nodal_pos_w.clone() for obj in (cloth, gel)]
            continue
        if frame % 2 and frame != steps and frame != 1:
            continue
        nodes = cloth.data.nodal_pos_w[0].cpu().numpy()
        cube = gel.data.nodal_pos_w[0].cpu().numpy()
        if not np.isfinite(nodes).all() or not np.isfinite(cube).all():
            raise RuntimeError(f"Non-finite state at frame {frame}")
        min_height = min(min_height, np.ptp(cube[:, 2]))
        gap = np.linalg.norm(nodes[left] - nodes[right], axis=1).max()
    if frame < steps:
        return
    print(
        f"Max final seam gap {gap * 1000:.2f} mm, minimum gel height {min_height * 1000:.1f} mm."
    )
    if steps >= 90 and not (
        gap < 0.012
        and nodes[:, 2].min() < 0.14
        and nodes[left, 2].mean() > 0.16
        and cube[:, 2].min() > -0.02
        and min_height < 0.11
    ):
        raise RuntimeError(
            "Expected the joined panels to drape and the gel to compress on impact."
        )
    before = sim.physics_step_index
    sim.reset_objects_state(env_ids=[0])
    for obj, start in zip((cloth, gel), initial):
        np.testing.assert_allclose(
            obj.data.nodal_pos_w.cpu().numpy(), start.cpu().numpy(), atol=1e-6
        )
    if sim.physics_step_index != before:
        raise RuntimeError("Reset changed the physics clock.")
    print(f"Restored cloth and gel at step {before}.")


def main() -> None:
    """Run the single-Arena collision and reset example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video", type=Path, help="Write a headless 720p MP4 at 30 fps."
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--steps", type=int, default=180)
    add_viser_args_to_parser(parser)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    sim = simulation(
        headless=args.headless,
        visualization=visualization_cfg_from_args(args),
        video=args.video,
        graph=not args.no_cuda_graph,
    )
    try:
        _run(sim, args.steps, args.video)
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    main()
