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

"""Use a dynamic W1 to pack a jar, lift the loaded bag and set it down."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

import numpy as np
from scipy.spatial.transform import Rotation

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
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.shapes import CubeCfg, CylinderCfg, MeshCfg
from embodichain.lab.visualization import (
    add_viser_args_to_parser,
    visualization_cfg_from_args,
)

from ._scene import DT, frames, simulation


def _reference() -> ModuleType:
    # The SDK ships standalone scripts with sibling imports. Limit their search
    # path to this import so they cannot shadow other modules during simulation.
    import dexsim

    folder = Path(dexsim.__file__).parent / "examples/physics/multiphys"
    if not (folder / "demo_dexunicha_w1_gift_bag.py").is_file():
        raise RuntimeError(
            "This example needs a DexSim build including the DexUniCHA W1 examples."
        )
    sys.path.insert(0, str(folder))
    try:
        import demo_dexunicha_w1_gift_bag as reference
    finally:
        sys.path.pop(0)
    return reference


def _target(ref: ModuleType, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # W1 gift-bag reference waypoints, in seconds, metres and degrees.
    # Each row controls a TCP position, half opening and wrist pitch.
    grip, pick, drop, home = ref.GRIP, ref.PICK, ref.DROP, ref.HOME
    lift = grip + (-0.008, 0.006, 0.225)
    left = ref.sample_keys(
        t,
        [
            (0, grip, 0, 156),
            (9.1, grip, 0, 156),
            (10, grip + (-0.035, 0.018, 0.045), 0, 147),
            (11.55, lift, 0, 141),
            (12.7, lift + (0.055, -0.035, -0.01), 0, 140),
            (13.7, lift + (0, 0.019, -0.015), 0, 145),
            (15.3, grip + (0.015, 0, 0.010), 0, 156),
            (16, grip + (0.015, 0, 0.003), 0, 156),
        ],
    )
    right = ref.sample_keys(
        t,
        [
            (0, home, 0.038, 132),
            (0.75, home, 0.038, 132),
            (1.9, pick + (0, 0, 0.13), 0.04, 150),
            (2.85, pick, 0.04, 150),
            (3.6, pick, 0.016, 150),
            (3.82, pick, 0.016, 150),
            (5.05, ref.PICK_HIGH, 0.016, 146),
            (6.8, drop + (0, 0, 0.054), 0.016, 116),
            (7.22, drop, 0.016, 116),
            (7.58, drop, 0.045, 116),
            (8.12, drop + (0, 0, 0.080), 0.045, 116),
            (9.03, home, 0.037, 132),
        ],
    )
    positions, gaps, pitch = zip(left, right)
    rotations = Rotation.from_euler("y", np.asarray(pitch)[:, None], degrees=True)
    return np.asarray(positions), np.asarray(gaps), rotations.as_quat()


def _add_w1(
    sim: SimulationManager, ref: ModuleType, source: Path, directory: Path, steps: int
) -> None:
    urdf, palms = ref.fixed_stance_asset(
        source.resolve(strict=True), directory / "w1.urdf", pharmacy=False
    )
    names, plan = ref.create_plan(
        urdf,
        partial(_target, ref),
        steps,
        pharmacy=False,
        device="cuda:0",
        palms=palms,
        gaze=ref.gaze,
    )
    # Arm, neck and gripper drives have very different effective inertias.
    gains = {}
    for name in names:
        if "FINGER" in name:
            gains[name] = (50000.0, 100.0)
        elif name.startswith("NECK"):
            gains[name] = (360.0, 32.0)
        else:
            gains[name] = (12000.0, 350.0)
    sim.add_articulation(
        ArticulationCfg(
            uid="w1",
            fpath=str(urdf),
            build_pk_chain=False,
            asset_physics_mode="overlay",
            init_qpos=plan[0].tolist(),
            init_qpos_joint_names=names,
            attrs=RigidBodyPhysicsCfg(
                collision_props=NewtonCollisionPropertiesCfg(margin=0.0),
                material_props=NewtonRigidBodyMaterialCfg(dynamic_friction=4.0),
            ),
            joint_drive_props=NewtonJointDrivePropertiesCfg(
                target_mode="position_velocity",
                stiffness={key: kp for key, (kp, _) in gains.items()},
                damping={key: kd for key, (_, kd) in gains.items()},
                max_effort={"NECK1": 24.0, "NECK2": 24.0},
            ),
        )
    )
    sim.add_runtime_control(ref.W1Motion(names, plan))


def _run(
    sim: SimulationManager,
    ref: ModuleType,
    source: Path,
    directory: Path,
    steps: int,
    video: Path | None,
) -> None:
    _add_w1(sim, ref, source, directory, steps)
    sim.add_rigid_object(
        RigidObjectCfg(
            uid="worktop",
            body_type="static",
            init_pos=(0.48, 0, ref.TABLE_Z - 0.025),
            shape=CubeCfg(
                size=[0.72, 1.46, 0.05],
                visual_material=VisualMaterialCfg(base_color=[0.25, 0.32, 0.37, 1.0]),
            ),
            attrs=RigidBodyPhysicsCfg(
                collision_props=NewtonCollisionPropertiesCfg(margin=0.0),
                material_props=NewtonRigidBodyMaterialCfg(dynamic_friction=0.5),
            ),
        )
    )
    points, faces, panel, panel_faces, visual, _, corners, rim, bottom = ref.open_bag()
    # The print has separate UV islands for all five panels. Duplicate vertices
    # at the folds belong to the render mesh only, not the sewn simulation mesh.
    visual_shape = None
    film = None
    if sim.sim_config.render_cfg.renderer != "no-render":
        film = ref.film_material(directory)
        visual_shape = MeshCfg(
            vertices=visual.vertices,
            triangles=visual.triangles,
            uv_coords=visual.uv_coords,
            visual_material=VisualMaterialCfg(
                base_color=list(film.base_color),
                base_color_texture=film.base_color_map,
                roughness=film.roughness,
                roughness_texture=film.roughness_map,
                ior=film.ior,
                parameters={
                    "double_sided": True,
                    "thin_walled": True,
                    "transmission": film.transmission,
                },
            ),
        )
    bag = sim.add_deformable_object(
        SurfaceDeformableObjectCfg(
            uid="gift_bag",
            init_pos=tuple(ref.BAG_ORIGIN),
            particle_radius=0.0013,
            model=TriangleSurfaceModelCfg(
                shape=MeshCfg(vertices=points, triangles=faces),
                visual_shape=visual_shape,
                visual_binding_mode="nearest_vertex",
                attrs=SurfaceDeformablePhysicsCfg(
                    density=0.16,
                    surface_props=SurfaceElementPropertiesCfg(edge_kd=2e-6),
                    newton_cha=dict(
                        panel_vertices=panel,
                        panel_triangles=panel_faces,
                        stretch=(1600, 2000, 690),
                        bending=(1.5e-4, 9e-5, 1.1e-4),
                    ),
                ),
            ),
        )
    )
    # The SDK infers each positive spring length from the initial corner fold.
    for row, pairs in enumerate(corners):
        a, b = np.asarray(pairs).T
        sim.add_deformable_attachment(
            DeformableAttachmentCfg(
                uid=f"hem_{row}",
                source="gift_bag",
                target="gift_bag",
                particles=a,
                target_particles=b,
                stiffness=110.0 * len(a),
            )
        )
    jar = sim.add_rigid_object(
        RigidObjectCfg(
            uid="jar",
            body_type="dynamic",
            init_pos=tuple(ref.JAR_START),
            shape=CylinderCfg(
                radius=0.0244,
                half_height=0.036,
                visual_material=VisualMaterialCfg(base_color=[0.93, 0.31, 0.09, 1.0]),
            ),
            attrs=RigidBodyPhysicsCfg(
                mass_props=MassPropertiesCfg(mass=0.046),
                collision_props=NewtonCollisionPropertiesCfg(margin=0.0),
                material_props=NewtonRigidBodyMaterialCfg(
                    ke=8e4, kd=25.0, kf=1500.0, dynamic_friction=2.1
                ),
            ),
        )
    )
    samples = []
    for frame in frames(
        sim,
        steps,
        video,
        eye=(1.95, -0.94, 1.75),
        focus=(0.37, 0.035, 1.19),
        focal=1370.0,
    ):
        if frame == 0:
            if film is not None:
                # The transmission map keeps the printed ink opaque on clear film.
                (material,) = bag.get_visual_material_inst()
                if (
                    material is None
                    or material.mat.set_transmission_map(film.transmission_map) != 0
                ):
                    raise RuntimeError("Failed to bind the gift bag transmission map.")
            continue
        if frame % 4 and frame != steps:
            continue
        q = bag.data.nodal_pos_w[0].cpu().numpy()
        p = jar.get_local_pose()[0, :3].cpu().numpy()
        if not np.isfinite(q).all() or not np.isfinite(p).all():
            raise RuntimeError(f"Non-finite state at frame {frame}")
        floor = np.quantile(q[bottom, 2], 0.1)
        samples.append([frame * DT, *p, floor, np.median(q[rim, 2]), *q.mean(axis=0)])
        if frame % 60 == 0:
            print(
                f"{frame * DT:5.2f}s  jar {p.round(3)}  bag floor {floor:.3f} m",
                flush=True,
            )
    if frame == steps:
        ref.inspect_motion(np.asarray(samples))


def main() -> None:
    """Run the W1 gift-bag example with the packaged DexSim reference motion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--w1-urdf",
        type=Path,
        required=True,
        help="V030 parallel-gripper robot.urdf from the DexSim W1 bag-packing bundle",
    )
    parser.add_argument(
        "--video", type=Path, help="Write a headless 720p MP4 at 30 fps."
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument(
        "--steps",
        type=int,
        default=960,
        help="Run 2–960 steps. The complete 16 s motion takes 960 steps.",
    )
    add_viser_args_to_parser(parser)
    args = parser.parse_args()
    if not 2 <= args.steps <= 960:
        parser.error("--steps must be between 2 and 960")
    if not args.w1_urdf.is_file():
        parser.error(f"W1 URDF not found: {args.w1_urdf}")
    ref = _reference()
    with TemporaryDirectory(prefix="cha_w1_") as directory:
        sim = simulation(
            headless=args.headless,
            visualization=visualization_cfg_from_args(args),
            video=args.video,
            graph=not args.no_cuda_graph,
            gift=True,
        )
        try:
            _run(sim, ref, args.w1_urdf, Path(directory), args.steps, args.video)
        finally:
            sim.destroy(exit_process=False)
            SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    main()
