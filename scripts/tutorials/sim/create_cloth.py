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

"""
This script demonstrates how to create a simulation scene using SimulationManager.
It shows the basic setup of simulation context, adding objects, lighting, and sensors.
"""

from __future__ import annotations

import argparse
import time
from embodichain.cli.sim import add_sim_args_to_parser


def build_parser() -> argparse.ArgumentParser:
    """Build CLI options without initializing simulation resources."""
    parser = argparse.ArgumentParser(
        description="Create a simulation scene with SimulationManager"
    )
    add_sim_args_to_parser(parser)
    parser.add_argument("--steps", type=int, help="Stop after this many physics steps.")
    parser.set_defaults(device="cuda", physics="newton")
    return parser


if __name__ == "__main__":
    # Parse before importing optional simulation/planning dependencies.
    _cli_args = build_parser().parse_args()


import os
import tempfile

import open3d as o3d
import torch
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.visualization import visualization_cfg_from_args
from embodichain.lab.sim.cfg import (
    SurfaceElementPropertiesCfg,
    MassPropertiesCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    SurfaceDeformableObjectCfg,
    SurfaceDeformablePhysicsCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.shapes import MeshCfg, CubeCfg
from embodichain.lab.sim.objects import SurfaceDeformableObject


def create_2d_grid_mesh(
    width: float, height: float, nx: int = 1, ny: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a flat rectangle in the XY plane centered at `origin`.

    The rectangle is subdivided into an `nx` by `ny` grid (cells) and
    triangulated. `nx=1, ny=1` yields the simple two-triangle rectangle.

    Returns an vertices and triangles.
    """
    w = float(width)
    h = float(height)
    if nx < 1 or ny < 1:
        raise ValueError("nx and ny must be >= 1")

    # Vectorized vertex positions using PyTorch
    x_lin = torch.linspace(-w / 2.0, w / 2.0, steps=nx + 1, dtype=torch.float64)
    y_lin = torch.linspace(-h / 2.0, h / 2.0, steps=ny + 1, dtype=torch.float64)
    yy, xx = torch.meshgrid(y_lin, x_lin, indexing="ij")
    xx_flat = xx.reshape(-1)
    yy_flat = yy.reshape(-1)
    zz_flat = torch.full_like(xx_flat, 0, dtype=torch.float64)
    verts = torch.stack([xx_flat, yy_flat, zz_flat], dim=1)  # (Nverts, 3)

    # Vectorized triangle indices
    idx = torch.arange((nx + 1) * (ny + 1), dtype=torch.int64).reshape(ny + 1, nx + 1)
    v0 = idx[:-1, :-1].reshape(-1)
    v1 = idx[:-1, 1:].reshape(-1)
    v2 = idx[1:, :-1].reshape(-1)
    v3 = idx[1:, 1:].reshape(-1)
    tri1 = torch.stack([v0, v1, v3], dim=1)
    tri2 = torch.stack([v0, v3, v2], dim=1)
    faces = torch.cat([tri1, tri2], dim=0).to(torch.int32)
    return verts, faces


def main(args: argparse.Namespace | None = None) -> None:
    """Main function to create and run the simulation scene."""

    # Parse command line arguments
    parser = build_parser()
    if args is None:
        args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive.")
    if args.physics != "newton":
        parser.error("Cloth requires --physics newton.")
    if not str(args.device).startswith("cuda"):
        parser.error("Cloth requires a CUDA device.")

    # Configure the simulation
    sim_cfg = SimulationManagerCfg(
        width=1920,
        height=1080,
        headless=args.headless,
        num_envs=args.num_envs,
        arena_space=args.arena_space,
        gpu_id=args.gpu_id,
        physics_dt=1.0 / 100.0,  # Physics timestep (100 Hz)
        device=args.device,
        render_cfg=RenderCfg(renderer=args.renderer),
        physics_cfg=NewtonPhysicsCfg(
            num_substeps=4,
            collision_cfg=None,
            solver_cfg={
                "solver_type": "dexuni",
                "vbd_options": {
                    "iterations": 5,
                    "particle_enable_self_contact": False,
                    "particle_self_contact_radius": 0.002,
                    "particle_self_contact_margin": 0.002,
                    "particle_enable_tile_solve": True,
                    "rigid_contact_k_start": 1.0e4,
                },
                "collision_options": {"soft_contact_margin": 0.002},
            },
        ),
        visualization=visualization_cfg_from_args(args),
    )

    # Create the simulation instance
    sim = SimulationManager(sim_cfg)

    print("[INFO]: Scene setup complete!")

    cloth_verts, cloth_faces = create_2d_grid_mesh(width=0.3, height=0.3, nx=12, ny=12)
    cloth_mesh = o3d.geometry.TriangleMesh(
        vertices=o3d.utility.Vector3dVector(cloth_verts.to("cpu").numpy()),
        triangles=o3d.utility.Vector3iVector(cloth_faces.to("cpu").numpy()),
    )
    cloth_save_path = os.path.join(tempfile.gettempdir(), "cloth_mesh.ply")
    o3d.io.write_triangle_mesh(cloth_save_path, cloth_mesh)
    # add cloth to the scene
    cloth = sim.add_deformable_object(
        cfg=SurfaceDeformableObjectCfg(
            uid="cloth",
            shape=MeshCfg(fpath=cloth_save_path),
            init_pos=[0.5, 0.0, 0.8],
            init_rot=[0, 0, 0],
            # The grid spacing is 0.025 m, so avoid Newton's much larger
            # 0.1 m default particle radius for this small cloth mesh.
            particle_radius=0.01,
            attrs=SurfaceDeformablePhysicsCfg(
                density=0.02,
                surface_props=SurfaceElementPropertiesCfg(
                    tri_ke=2.0e3,
                    tri_ka=2.0e3,
                    tri_kd=0.1,
                    edge_ke=2.0,
                    edge_kd=0.1,
                ),
            ),
        )
    )
    padding_box_cfg = RigidObjectCfg(
        uid="padding_box",
        shape=CubeCfg(
            size=[0.1, 0.1, 0.06],
        ),
        attrs=RigidBodyPhysicsCfg(
            mass_props=MassPropertiesCfg(mass=1.0),
            material_props=RigidBodyMaterialCfg(
                static_friction=0.95,
                dynamic_friction=0.9,
                restitution=0.01,
            ),
        ),
        body_type="dynamic",
        init_pos=[0.5, 0.0, 0.04],
        init_rot=[0.0, 0.0, 0.0],
    )
    sim.add_rigid_object(cfg=padding_box_cfg)
    print("[INFO]: Add cloth object complete!")

    sim.prepare()

    # Open window when the scene has been set up
    if not args.headless or getattr(args, "web", False):
        sim.open_viewer()

    print(f"[INFO]: Running simulation with {args.num_envs} environment(s)")
    print("[INFO]: Press Ctrl+C to stop the simulation")

    # Run the simulation
    run_simulation(sim, cloth, steps=args.steps)


def run_simulation(
    sim: SimulationManager, cloth: SurfaceDeformableObject, *, steps: int | None = None
) -> None:
    """Run the simulation loop.

    Args:
        sim: The SimulationManager instance to run
        cloth: The cloth object to simulate.
        steps: Number of physics steps, or None to run until interrupted.
    """

    try:
        step_count = 0
        last_time = time.perf_counter()
        last_step = 0
        while steps is None or step_count < steps:
            # Update physics simulation
            sim.update(step=1)
            step_count += 1

            if step_count % 100 == 0:
                current_time = time.perf_counter()
                elapsed = current_time - last_time
                fps = (
                    sim.num_envs * (step_count - last_step) / elapsed
                    if elapsed > 0.0
                    else 0.0
                )
                print(f"[INFO]: Simulation step: {step_count}, FPS: {fps:.2f}")
                last_time = current_time
                last_step = step_count

    except KeyboardInterrupt:
        print("\n[INFO]: Stopping simulation...")
    finally:
        # Clean up resources
        sim.destroy()
        print("[INFO]: Simulation terminated successfully")


if __name__ == "__main__":
    main(_cli_args)
