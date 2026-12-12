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

"""Move a sewn garment pocket and measure retention of a freely falling payload."""

from __future__ import annotations

import argparse
from collections import deque

import numpy as np

from dexsim.engine.newton_physics import FilmDragControl, RealtimeJointTargetControl

from embodichain.data import get_data_path
from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    DeformableAttachmentCfg,
    MassPropertiesCfg,
    NewtonCollisionPropertiesCfg,
    NewtonJointDrivePropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    SurfaceDeformableObjectCfg,
    SurfaceDeformablePhysicsCfg,
    SurfaceElementPropertiesCfg,
    TriangleSurfaceModelCfg,
)
from embodichain.lab.sim.shapes import CubeCfg, MeshCfg
from embodichain.lab.visualization import (
    add_viser_args_to_parser,
    visualization_cfg_from_args,
)

from ._panels import DT, frame_view, grid, ramp, simulation


def garment() -> TriangleSurfaceModelCfg:
    """Construct the backing and the open-mouth patch in one simulation mesh."""
    panel, main_faces = grid(np.linspace(-0.2, 0.2, 33), np.linspace(0.34, 0.84, 41))
    front, front_faces = grid(
        np.linspace(-0.125, 0.125, 21), np.linspace(0.415, 0.615, 17), -0.003
    )
    u = (front[:, 0] + 0.125) / 0.25
    v = (front[:, 2] - 0.415) / 0.2
    front[:, 1] -= 0.075 * np.sin(np.pi * u) * np.sin(0.5 * np.pi * v)
    row, col = np.indices((17, 21))
    border = (row == 0) | (col == 0) | (col == 20)
    paired = np.flatnonzero(border)
    return TriangleSurfaceModelCfg(
        shape=MeshCfg(
            vertices=np.vstack((panel, front)),
            triangles=np.vstack((main_faces, front_faces + len(panel))),
        ),
        particle_selections={
            "top": np.arange(len(panel) - 33, len(panel)),
            "front": len(panel) + paired,
            "back": (row[border] + 6) * 33 + col[border] + 6,
        },
        particle_masses=np.r_[
            np.full(len(panel), 0.065 / len(panel)),
            np.full(len(front), 0.025 / len(front)),
        ],
        attrs=SurfaceDeformablePhysicsCfg(
            surface_props=SurfaceElementPropertiesCfg(
                tri_ke=2500.0, tri_ka=2500.0, tri_kd=0.2, edge_ke=0.0008, edge_kd=0.008
            ),
            contact_material={
                "stiffness": 50000.0,
                "damping": 8.0,
                "dynamic_friction": 0.45,
            },
        ),
    )


def material_coordinates(nodes: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Express the payload position in a frame following the pocket backing."""
    lower = nodes[6 * 33 + 16]
    across = nodes[14 * 33 + 26] - nodes[14 * 33 + 6]
    across /= np.linalg.norm(across)
    up = nodes[22 * 33 + 16] - lower
    up -= np.dot(up, across) * across
    up /= np.linalg.norm(up)
    return np.stack((across, np.cross(up, across), up)) @ (center - lower)


def main() -> None:
    """Run the pocket load-retention check from the example launcher."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    add_viser_args_to_parser(parser)
    args = parser.parse_args()
    sim = simulation(
        headless=args.headless,
        visualization=visualization_cfg_from_args(args),
        graph=not args.no_cuda_graph,
        articulation="hanger",
        substeps=16,
        iterations=18,
        radius=0.0012,
        margin=0.0025,
        buffer_size=8192,
    )
    try:
        hanger = sim.add_articulation(
            ArticulationCfg(
                uid="hanger",
                fpath=get_data_path("DexUniAttachmentFixtures/hanger.urdf"),
                init_pos=(0, 0, 0.84),
                init_qpos=[0.0],
                build_pk_chain=False,
                asset_physics_mode="overlay",
                attrs=RigidBodyPhysicsCfg(
                    material_props=NewtonRigidBodyMaterialCfg(
                        ke=50000.0, kd=8.0, dynamic_friction=0.4
                    )
                ),
                joint_drive_props=NewtonJointDrivePropertiesCfg(
                    target_mode="position",
                    stiffness=6000.0,
                    damping=60.0,
                    armature=0.03,
                ),
            )
        )
        model = garment()
        cloth = sim.add_deformable_object(
            SurfaceDeformableObjectCfg(
                uid="garment", particle_radius=0.0009, model=model
            )
        )
        sim.add_deformable_attachment(
            DeformableAttachmentCfg(
                uid="clamp",
                source="garment",
                particles="top",
                target="hanger",
                link_name="bar",
                stiffness=150000.0,
                damping=8.0,
            )
        )
        sim.add_deformable_attachment(
            DeformableAttachmentCfg(
                uid="u_seam",
                source="garment",
                particles="front",
                target="garment",
                target_particles="back",
                stiffness=150000.0,
                damping=5.0,
            )
        )
        size = np.array([0.064, 0.034, 0.235])
        inertia = 0.1 / 12 * (np.sum(size**2) - size**2)
        item = sim.add_rigid_object(
            RigidObjectCfg(
                uid="payload",
                body_type="dynamic",
                shape=CubeCfg(size=size.tolist()),
                init_pos=(0.012, -0.085, 0.72),
                init_rot=(25.0, 0.0, 0.0),
                attrs=RigidBodyPhysicsCfg(
                    mass_props=MassPropertiesCfg(mass=0.1, inertia=inertia),
                    collision_props=NewtonCollisionPropertiesCfg(margin=0.0),
                    material_props=NewtonRigidBodyMaterialCfg(
                        ke=50000.0, kd=8.0, dynamic_friction=0.45
                    ),
                ),
            )
        )
        (drive,) = sim.add_runtime_control(
            lambda arena, _: RealtimeJointTargetControl(f"{arena}/hanger", np.zeros(1))
        )
        sim.add_runtime_control(
            lambda arena, _: FilmDragControl(
                f"{arena}/garment",
                air_density=1.2,
                normal_drag=1.2,
                tangential_drag=0.1,
            )
        )
        sim.prepare()
        frame_view(sim)
        groups = {
            name: cloth.get_particle_selection(name)
            for name in ("top", "front", "back")
        }
        rest = cloth.data.nodal_pos_w[0].cpu().numpy().copy()
        mount_local = rest[groups["top"]] - [0, 0, 0.84]
        rest_lengths = np.linalg.norm(
            rest[groups["front"]] - rest[groups["back"]], axis=1
        )
        hold = deque(maxlen=31)
        max_seam = max_mount = 0.0
        for frame in range(960):
            t = (frame + 1) * DT
            drive.set_target(
                [
                    0.035 * ramp(t, 2.5, 3.7)
                    - 0.07 * ramp(t, 4.0, 5.2)
                    + 0.035 * ramp(t, 5.5, 6.5)
                ]
            )
            sim.update(step=1)
            if frame % 4 == 3:
                nodes = cloth.data.nodal_pos_w[0].cpu().numpy()
                center = item.get_local_pose()[0, :3].cpu().numpy()
                bar = hanger.get_link_pose("bar", to_matrix=True)[0].cpu().numpy()
                seam = np.linalg.norm(
                    nodes[groups["front"]] - nodes[groups["back"]], axis=1
                )
                anchors = mount_local @ bar[:3, :3].T + bar[:3, 3]
                max_seam = max(max_seam, float(np.max(np.abs(seam - rest_lengths))))
                max_mount = max(
                    max_mount,
                    float(np.linalg.norm(nodes[groups["top"]] - anchors, axis=1).max()),
                )
                if not np.isfinite(nodes).all() or not np.isfinite(center).all():
                    raise RuntimeError("Nonfinite garment or payload state.")
                hold.append(material_coordinates(nodes, center))
        slide = float(np.ptp(np.asarray(hold), axis=0).max())
        print(
            f"Seam error {max_seam:.5f} m, mount gap {max_mount:.5f} m, payload slip {slide:.5f} m, final center {center}."
        )
        if (
            max_seam > 0.008
            or max_mount > 0.006
            or slide > 0.008
            or not (
                0.72 - center[2] > 0.15
                and 0.39 < center[2] < 0.65
                and abs(center[0]) < 0.15
                and -0.12 < center[1] < -0.005
            )
        ):
            raise RuntimeError(
                "The pocket failed to retain the free payload within the measured limits."
            )
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    main()
