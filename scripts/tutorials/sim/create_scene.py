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
It shows the basic setup of simulation context, adding objects, and sensors.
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
    parser.add_argument(
        "--max_steps",
        type=int,
        default=1000,
        help=(
            "Number of simulation steps before exiting in headless recording " "mode."
        ),
    )
    parser.add_argument(
        "--record-fps",
        type=int,
        default=20,
        help="Output video FPS for headless recording.",
    )
    parser.add_argument(
        "--record-save-path",
        type=str,
        default=None,
        help="Optional mp4 output path for headless recording.",
    )
    return parser


if __name__ == "__main__":
    # Parse before importing optional simulation/planning dependencies.
    _cli_args = build_parser().parse_args()


from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    MassPropertiesCfg,
    RenderCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    physics_cfg_for_backend,
)
from embodichain.lab.sim.shapes import CubeCfg, MeshCfg, MeshCollisionCfg
from embodichain.lab.sim.objects import RigidObject, RigidObjectCfg
from embodichain.lab.visualization import visualization_cfg_from_args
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
        physics_cfg=physics_cfg_for_backend(args.physics),
        render_cfg=RenderCfg(
            renderer=args.renderer,
        ),
        num_envs=args.num_envs,
        arena_space=3.0,
        visualization=visualization_cfg_from_args(args),
    )

    # Create the simulation instance
    sim = SimulationManager(sim_cfg)

    # Add cube object to the scene
    cube: RigidObject = sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="cube",
            shape=CubeCfg(size=[0.1, 0.1, 0.1]),
            body_type="dynamic",
            attrs=RigidBodyPhysicsCfg(
                mass_props=MassPropertiesCfg(mass=0.1),
                material_props=RigidBodyMaterialCfg(
                    dynamic_friction=0.5,
                    static_friction=0.5,
                    restitution=0.1,
                ),
            ),
            init_pos=[0, 0.0, 1.0],
        )
    )

    # Add chair object to the scene
    path = get_data_path("Chair/chair.glb")
    chair: RigidObject = sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="chair",
            shape=MeshCfg(
                fpath=path,
                collision=MeshCollisionCfg(
                    approximation="convex_decomposition",
                    max_hulls=32,
                    acd_method="coacd",
                ),
            ),
            body_type="dynamic",
            attrs=RigidBodyPhysicsCfg(
                mass_props=MassPropertiesCfg(mass=10.0),
            ),
            body_scale=[0.5, 0.5, 0.5],
            init_pos=[0.0, 0.0, 0.51],
            init_rot=[0.0, 0.0, 0.0],
        )
    )

    # Materialize the complete initial scene before exposing it to the viewer.
    sim.prepare()

    print("[INFO]: Scene setup complete!")
    print(f"[INFO]: Running simulation with {args.num_envs} environment(s)")
    print("[INFO]: Press Ctrl+C to stop the simulation")

    # Open window when the scene has been set up
    if not args.headless or getattr(args, "web", False):
        sim.open_viewer()

    if args.headless and not args.viser:
        if not sim.start_window_record(
            save_path=args.record_save_path,
            fps=args.record_fps,
            max_memory=2048,
            video_prefix="create_scene_headless",
            look_at=((2.6, -2.2, 1.6), (0.0, 0.0, 0.45), (0.0, 0.0, 1.0)),
        ):
            raise RuntimeError("Failed to start headless recording")
        print("[INFO]: Headless recording enabled.")
        print(
            "[INFO]: The output path is reported by `SimulationManager.start_window_record()`."
        )
        print(f"[INFO]: Running {args.max_steps} steps before exporting the video")

    # Run the simulation
    run_simulation(sim, max_steps=args.max_steps)


def run_simulation(
    sim: SimulationManager,
    max_steps: int | None = None,
) -> None:
    """Run the simulation loop.

    Args:
        sim: The SimulationManager instance to run.
        max_steps: Optional maximum number of simulation steps to execute.
    """

    step_count = 0

    try:
        last_time = time.time()
        last_step = 0
        while True:
            # Update physics simulation
            sim.update(step=1)
            step_count += 1

            if max_steps is not None and step_count >= max_steps:
                break

            # Print FPS every second
            if step_count % 100 == 0:
                current_time = time.time()
                elapsed = current_time - last_time
                fps = (
                    sim.num_envs * (step_count - last_step) / elapsed
                    if elapsed > 0
                    else 0
                )
                print(f"[INFO]: Simulation step: {step_count}, FPS: {fps:.2f}")
                last_time = current_time
                last_step = step_count

            if max_steps is not None and step_count >= max_steps:
                print(f"[INFO]: Reached {max_steps} steps. Stopping simulation...")
                break

    except KeyboardInterrupt:
        print("\n[INFO]: Stopping simulation...")
    finally:
        if sim.is_window_recording():
            sim.stop_window_record()
            sim.wait_window_record_saves()

        # Clean up resources
        sim.destroy()


if __name__ == "__main__":
    main(_cli_args)
