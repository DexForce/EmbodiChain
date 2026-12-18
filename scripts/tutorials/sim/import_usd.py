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
This script demonstrates how to import USD files into the scene.
Scene imports retain source-authored entity types and replicate through the
simulation manager's arena configuration.
"""

from __future__ import annotations

import argparse
import time
from embodichain.cli.sim import _demo_device_kwargs, add_sim_args_to_parser


def build_parser() -> argparse.ArgumentParser:
    """Build CLI options without initializing simulation resources."""
    parser = argparse.ArgumentParser(
        description="Create a simulation scene with SimulationManager"
    )
    add_sim_args_to_parser(parser)
    parser.set_defaults(physics="newton")
    return parser


if __name__ == "__main__":
    # Parse before importing optional simulation/planning dependencies.
    _cli_args = build_parser().parse_args()


import numpy as np

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.visualization import visualization_cfg_from_args
from embodichain.lab.sim.cfg import (
    MassPropertiesCfg,
    RenderCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    UsdImportCfg,
    UsdSourceCfg,
    physics_cfg_for_backend,
)
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.lab.sim.objects import (
    RigidObject,
    RigidObjectCfg,
    RobotCfg,
    Robot,
)
from embodichain.data import get_data_path


def main(args: argparse.Namespace | None = None) -> None:
    """Main function to create and run the simulation scene."""

    # Parse command line arguments
    parser = build_parser()
    if args is None:
        args = parser.parse_args()

    # Configure the simulation
    sim_cfg = SimulationManagerCfg(
        width=1920,
        height=1080,
        headless=True,
        physics_dt=1.0 / 100.0,  # Physics timestep (100 Hz)
        **_demo_device_kwargs(args),
        render_cfg=RenderCfg(
            renderer=args.renderer,
        ),  # Enable ray tracing for better visuals
        physics_cfg=physics_cfg_for_backend(args.physics),
        num_envs=1,
        arena_space=3.0,
        visualization=visualization_cfg_from_args(args),
    )

    # Create the simulation instance
    sim = SimulationManager(sim_cfg)

    cube: RigidObject = sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="cube",
            shape=CubeCfg(size=[0.1, 0.1, 0.1]),
            body_type="dynamic",
            attrs=RigidBodyPhysicsCfg(
                mass_props=MassPropertiesCfg(mass=1.0),
                material_props=RigidBodyMaterialCfg(
                    dynamic_friction=0.5,
                    static_friction=0.5,
                    restitution=0.1,
                ),
            ),
            init_pos=[0.0, 0.0, 1.0],
        )
    )

    sugar_box_path = get_data_path("SugarBox/sugar_box_usd/sugar_box.usda")
    print(f"Loading USD file from: {sugar_box_path}")
    scene_pose = np.eye(4, dtype=np.float32)
    scene_pose[:3, 3] = (0.2, 0.2, 1.0)
    sugar_box = sim.add_usd(
        UsdImportCfg(
            name="sugar_box",
            source=UsdSourceCfg(file_path=sugar_box_path),
            namespace="sugar_box",
            pose=scene_pose,
        )
    )

    # Add objects to the scene
    h1_path = get_data_path("UnitreeH1Usd/H1_usd/h1.usd")
    print(f"Loading USD file from: {h1_path}")
    h1: Robot = sim.add_robot(
        cfg=RobotCfg(
            uid="h1",
            fpath=h1_path,
            build_pk_chain=False,
            init_pos=[-0.2, -0.2, 1.05],
            asset_physics_mode="overlay",
        )
    )

    # Open window when the scene has been set up
    sim.prepare()
    if not args.headless or getattr(args, "web", False):
        sim.open_viewer()

    print("[INFO]: Scene setup complete!")
    print("[INFO]: Press Ctrl+C to stop the simulation")

    # Run the simulation
    run_simulation(sim)


def run_simulation(sim: SimulationManager):
    """Run the simulation loop.

    Args:
        sim: The SimulationManager instance to run
    """

    step_count = 0

    try:
        last_time = time.time()
        last_step = 0
        while True:
            # Update physics simulation
            sim.update(step=1)
            time.sleep(0.03)  # Sleep to limit update rate (optional)
            step_count += 1

            # Print FPS every second
            if step_count % 100 == 0:
                current_time = time.time()
                elapsed = current_time - last_time
                fps = (
                    sim.num_envs * (step_count - last_step) / elapsed
                    if elapsed > 0
                    else 0
                )
                # print(f"[INFO]: Simulation step: {step_count}, FPS: {fps:.2f}")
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
