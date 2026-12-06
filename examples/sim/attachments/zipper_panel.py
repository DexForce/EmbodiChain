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

"""Open a sewn panel using the measured progress of a free rigid slider."""

from __future__ import annotations

import argparse

import numpy as np

from dexsim.engine.newton_physics import FilmDragControl, RigidBodyAngularDampingControl

from embodichain.data import get_data_path
from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    DeformableAttachmentCfg,
    MassPropertiesCfg,
    NewtonCollisionPropertiesCfg,
    NewtonJointDrivePropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    ParticleCurveDriveCfg,
    ParticleSeamReleaseCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    SurfaceDeformableObjectCfg,
    SurfaceDeformablePhysicsCfg,
    SurfaceElementPropertiesCfg,
    TetrahedralModelCfg,
    TriangleSurfaceModelCfg,
    VolumeDeformableObjectCfg,
    VolumeDeformablePhysicsCfg,
)
from embodichain.lab.sim.shapes import CompoundShapeCfg, CubeCfg, MeshCfg, ShapePartCfg
from embodichain.lab.visualization import (
    add_viser_args_to_parser,
    visualization_cfg_from_args,
)

from ._panels import DT, frame_view, grid, ramp, simulation

BOTTOM, TOP = 0.32, 0.75
HALF_GAP = 0.002
FABRIC_Y = -0.012
COLUMNS, ROWS = 17, 33
OFFSET = 0.75 / (ROWS - 1)


def panel() -> TriangleSurfaceModelCfg:
    """Build two bowed fabric strips with material curves ordered from top to bottom."""
    z = np.linspace(BOTTOM, TOP, ROWS)
    left, faces = grid(np.linspace(-0.25, -HALF_GAP, COLUMNS), z)
    right, _ = grid(np.linspace(HALF_GAP, 0.25, COLUMNS), z)
    points = np.vstack((left, right))
    points[:, 1] = FABRIC_Y - 0.025 * np.sin(
        np.pi * (np.abs(points[:, 0]) - HALF_GAP) / (0.25 - HALF_GAP)
    )
    left_edge = np.arange(COLUMNS - 1, len(left), COLUMNS)[::-1]
    right_edge = len(left) + np.arange(0, len(right), COLUMNS)[::-1]
    return TriangleSurfaceModelCfg(
        shape=MeshCfg(vertices=points, triangles=np.vstack((faces, faces + len(left)))),
        particle_selections={
            "left_rail": left_edge,
            "right_rail": right_edge,
            "open_left": left_edge[:-1],
            "open_right": right_edge[:-1],
            "left_clamp": np.arange(0, len(left), COLUMNS),
            "right_clamp": len(left) + np.arange(COLUMNS - 1, len(right), COLUMNS),
        },
        particle_masses=0.065 / len(points),
        attrs=SurfaceDeformablePhysicsCfg(
            surface_props=SurfaceElementPropertiesCfg(
                tri_ke=1800.0, tri_ka=1800.0, tri_kd=0.2, edge_ke=0.00005, edge_kd=0.01
            )
        ),
    )


def grip() -> TetrahedralModelCfg:
    """Make a tetrahedral silicone tab and select the nodes bonded to the ring."""
    z, y, x = np.meshgrid(
        np.linspace(-0.05, -0.028, 3),
        np.linspace(-0.036, -0.029, 3),
        np.linspace(-0.01, 0.01, 3),
        indexing="ij",
    )
    points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    ids = np.arange(27).reshape(3, 3, 3)
    corners = np.stack(
        [
            ids[k : k + 2, j : j + 2, i : i + 2].ravel()
            for k in (0, 1)
            for j in (0, 1)
            for i in (0, 1)
        ],
        axis=1,
    )
    split = [
        [0, 1, 3, 7],
        [0, 3, 2, 7],
        [0, 2, 6, 7],
        [0, 6, 4, 7],
        [0, 4, 5, 7],
        [0, 5, 1, 7],
    ]
    return TetrahedralModelCfg(
        shape=MeshCfg(vertices=points),
        tetrahedra=corners[:, split].reshape(-1, 4),
        particle_selections={"ring": np.flatnonzero(np.isclose(points[:, 1], -0.029))},
        particle_masses=0.003 / len(points),
        attrs=VolumeDeformablePhysicsCfg(
            youngs=20800.0, poissons=0.3, elasticity_damping=0.05
        ),
    )


def reached_progress(
    midline: np.ndarray, origin: np.ndarray, previous: float, command: float
) -> float:
    """Project onto the contiguous stretch of deformed seam available to the slider."""
    travel = (len(midline) - 1) * (1.0 - OFFSET)
    start = min(int(previous * travel), len(midline) - 2)
    end = min(int(np.ceil(command * travel)) + 1, len(midline) - 1)
    nodes = midline[start : end + 1]
    edge = np.diff(nodes, axis=0)
    u = np.clip(
        np.sum((origin - nodes[:-1]) * edge, axis=1)
        / np.maximum(np.sum(edge * edge, axis=1), 1e-12),
        0.0,
        1.0,
    )
    nearest = np.argmin(np.linalg.norm(nodes[:-1] + u[:, None] * edge - origin, axis=1))
    return float(np.clip((start + nearest + u[nearest]) / travel, previous, command))


def main() -> None:
    """Drive the slider, verify the opening and stop, then reset the assembly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    add_viser_args_to_parser(parser)
    args = parser.parse_args()
    sim = simulation(
        headless=args.headless,
        visualization=visualization_cfg_from_args(args),
        graph=not args.no_cuda_graph,
        articulation="fixture",
        substeps=32,
        iterations=20,
        radius=0.0015,
        margin=0.003,
        buffer_size=4096,
    )
    try:
        contact = NewtonRigidBodyMaterialCfg(ke=60000.0, kd=10.0, dynamic_friction=0.3)
        envelope = NewtonCollisionPropertiesCfg(margin=0.0)
        sim.add_articulation(
            ArticulationCfg(
                uid="fixture",
                fpath=get_data_path("DexUniAttachmentFixtures/zipper_fixture.urdf"),
                init_qpos=[0.0, 0.0],
                build_pk_chain=False,
                asset_physics_mode="overlay",
                attrs=RigidBodyPhysicsCfg(
                    collision_props=envelope, material_props=contact
                ),
                joint_drive_props=NewtonJointDrivePropertiesCfg(
                    target_mode="position_velocity",
                    stiffness=8000.0,
                    damping=40.0,
                    armature=0.01,
                ),
            )
        )
        model = panel()
        fabric = sim.add_deformable_object(
            SurfaceDeformableObjectCfg(
                uid="fabric", particle_radius=0.0008, model=model
            )
        )
        for side in ("left", "right"):
            sim.add_deformable_attachment(
                DeformableAttachmentCfg(
                    uid=side + "_mount",
                    source="fabric",
                    particles=side + "_clamp",
                    target="fixture",
                    link_name=side,
                    stiffness=80000.0,
                    damping=5.0,
                )
            )
        sim.add_deformable_attachment(
            DeformableAttachmentCfg(
                uid="center_seam",
                source="fabric",
                target="fabric",
                particles="left_rail",
                target_particles="right_rail",
                stiffness=80000.0,
                damping=4.0,
            )
        )
        slider = sim.add_rigid_object(
            RigidObjectCfg(
                uid="slider",
                body_type="dynamic",
                init_pos=(0, FABRIC_Y, TOP),
                shape=CompoundShapeCfg(
                    parts=[
                        ShapePartCfg(
                            shape=CubeCfg(size=[0.023, 0.008, 0.032]),
                            position=(0.0, -0.012, 0.0),
                        )
                    ]
                ),
                attrs=RigidBodyPhysicsCfg(
                    mass_props=MassPropertiesCfg(mass=0.02, inertia=[3e-6, 4e-6, 2e-6]),
                    collision_props=envelope,
                    material_props=contact,
                ),
            )
        )
        sim.add_deformable_object(
            VolumeDeformableObjectCfg(
                uid="grip",
                init_pos=(0, FABRIC_Y, TOP),
                particle_radius=0.0008,
                model=grip(),
            )
        )
        sim.add_deformable_attachment(
            DeformableAttachmentCfg(
                uid="grip_bond",
                source="grip",
                particles="ring",
                target="slider",
                stiffness=30000.0,
                damping=2.0,
            )
        )
        offset_z = (TOP - BOTTOM) * OFFSET
        (drive,) = sim.add_deformable_control(
            ParticleCurveDriveCfg(
                uid="slide",
                source="fabric",
                target="slider",
                particle_curves=["left_rail", "right_rail"] * 2,
                body_points=[
                    [-HALF_GAP, 0, 0],
                    [HALF_GAP, 0, 0],
                    [-HALF_GAP, 0, -offset_z],
                    [HALF_GAP, 0, -offset_z],
                ],
                offsets=[0.0, 0.0, OFFSET, OFFSET],
                stiffness=800.0,
                damping=0.08,
            )
        )
        (release,) = sim.add_deformable_control(
            ParticleSeamReleaseCfg(
                uid="open",
                source="fabric",
                particles="open_left",
                target_particles="open_right",
            )
        )
        sim.add_runtime_control(
            lambda arena, _: FilmDragControl(
                f"{arena}/fabric", air_density=1.2, normal_drag=1.2, tangential_drag=0.1
            )
        )
        sim.add_runtime_control(
            lambda arena, _: RigidBodyAngularDampingControl(
                (f"{arena}/slider",), 0.0002
            )
        )
        sim.prepare()
        frame_view(sim)
        left = fabric.get_particle_selection("left_rail")
        right = fabric.get_particle_selection("right_rail")
        initial = fabric.data.nodal_pos_w[0].cpu().numpy().copy()
        max_guide_gap = 0.0
        for frame in range(960):
            time = DT * (frame + 1)
            command = ramp(time, 2.0, 5.0)
            u = float(np.clip((time - 2.0) / 3.0, 0.0, 1.0))
            drive.set_progress(command, velocity=2.0 * u * (1.0 - u))
            nodes = fabric.data.nodal_pos_w[0].cpu().numpy()
            origin = slider.get_local_pose()[0, :3].cpu().numpy()
            release.set_progress(
                reached_progress(
                    (nodes[left] + nodes[right]) * 0.5,
                    origin,
                    release.progress,
                    command,
                )
            )
            sim.update(step=1)
            if frame % 4 == 3:
                nodes = fabric.data.nodal_pos_w[0].cpu().numpy()
                pose = slider.get_local_pose(to_matrix=True)[0].cpu().numpy()
                s = (command * (1.0 - OFFSET) + drive.offsets) * (ROWS - 1)
                i = np.minimum(s.astype(int), ROWS - 2)
                rails = np.stack((left, right, left, right))
                rows = np.arange(4)
                a, b = nodes[rails[rows, i]], nodes[rails[rows, i + 1]]
                guides = a + (s - i)[:, None] * (b - a)
                anchors = drive.body_points @ pose[:3, :3].T + pose[:3, 3]
                max_guide_gap = max(
                    max_guide_gap, float(np.linalg.norm(anchors - guides, axis=1).max())
                )
                if not np.isfinite(nodes).all() or not np.isfinite(anchors).all():
                    raise RuntimeError("Nonfinite slider or panel state.")
                gap = np.linalg.norm(nodes[left] - nodes[right], axis=1)
                if frame == 215 and gap.max() > 0.008:
                    raise RuntimeError("The seam opened before the slider moved.")
                if frame == 419 and (gap[:8].mean() < 0.03 or gap[-8:].max() > 0.012):
                    raise RuntimeError("The opening did not follow the slider.")
        print(
            f"Released {int(32*release.progress)}/32 pairs, opening {gap.mean():.5f} m, stop {gap[-1]:.5f} m, max guide error {max_guide_gap:.5f} m."
        )
        if (
            release.progress != 1.0
            or gap.mean() < 0.06
            or gap[-1] > 0.008
            or max_guide_gap > 0.003
        ):
            raise RuntimeError("The panel failed the opening, stop or guide checks.")
        sim.reset_objects_state()
        np.testing.assert_allclose(
            fabric.data.nodal_pos_w[0].cpu().numpy(), initial, rtol=0.0, atol=1e-6
        )
        if release.progress or drive.progress:
            raise RuntimeError("Reset did not close and rearm the panel.")
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    main()
