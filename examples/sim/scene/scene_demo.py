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
It supports loading kitchen/factory/office scenes via EmbodiChainDataset.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from embodichain.cli.sim import add_sim_args_to_parser


def build_parser() -> argparse.ArgumentParser:
    """Build CLI options without initializing simulation resources."""
    parser = argparse.ArgumentParser(
        description="Create a simulation scene with SimulationManager"
    )
    parser.add_argument(
        "--scene",
        type=str,
        default="kitchen",
        choices=["kitchen", "factory", "office", "local"],
        help="Choose which scene to load",
    )
    add_sim_args_to_parser(parser)
    parser.set_defaults(physics="newton")
    return parser


if __name__ == "__main__":
    # Parse before importing optional simulation/planning dependencies.
    _cli_args = build_parser().parse_args()


import math
import embodichain.utils.logger as logger
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.visualization import visualization_cfg_from_args
from embodichain.lab.sim.cfg import (
    RenderCfg,
    physics_cfg_for_backend,
    RigidBodyPhysicsCfg,
    LightCfg,
    RobotCfg,
    URDFCfg,
)
from embodichain.lab.sim.shapes import MeshCfg
from embodichain.lab.sim.objects import RigidObject, RigidObjectCfg, Robot
from embodichain.data.assets.scene_assets import SceneData
from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT


def resolve_asset_path(scene_name: str) -> str:
    """
    Resolve the asset path for a given scene (.glb/.gltf),
    downloading if needed using EmbodiChainData.
    """

    current_dir = Path(__file__).parent
    local_glb = current_dir / f"{scene_name}.glb"
    local_gltf = current_dir / f"{scene_name}.gltf"
    if local_glb.exists():
        logger.log_info(f"Using local asset: {local_glb}")
        return str(local_glb)
    if local_gltf.exists():
        logger.log_info(f"Using local asset: {local_gltf}")
        return str(local_gltf)

    scene_data = SceneData()

    extracted_dir = Path(EMBODICHAIN_DEFAULT_DATA_ROOT) / "extract" / "SceneData"
    glb_path = extracted_dir / f"{scene_name}.glb"
    gltf_path = extracted_dir / f"{scene_name}.gltf"

    if glb_path.exists():
        logger.log_info(f"Using downloaded asset: {glb_path}")
        return str(glb_path)
    if gltf_path.exists():
        logger.log_info(f"Using downloaded asset: {gltf_path}")
        return str(gltf_path)

    raise FileNotFoundError(
        f"No .glb or .gltf found in extracted folder: {extracted_dir}"
    )


def run_simulation(sim: SimulationManager):
    """Run the simulation loop."""
    try:
        while True:
            time.sleep(0.01)
    except KeyboardInterrupt:
        logger.log_info("\n Stopping simulation...")


def main(args: argparse.Namespace | None = None) -> None:
    parser = build_parser()
    if args is None:
        args = parser.parse_args()

    logger.log_info(f"Initializing scene '{args.scene}'")

    logger.log_info(f"Resolving and downloading scene '{args.scene}' if needed...")
    try:
        asset_path = resolve_asset_path(args.scene)
        logger.log_info(f"Scene asset ready at: {asset_path}")
    except Exception as e:
        print(f"Failed to download or resolve scene asset: {e}")
        return

    sim_cfg = SimulationManagerCfg(
        width=1920,
        height=1080,
        headless=True,
        physics_dt=1.0 / 100.0,
        device=args.device,
        render_cfg=RenderCfg(renderer=args.renderer),
        physics_cfg=physics_cfg_for_backend(args.physics),
        num_envs=args.num_envs,
        arena_space=10.0,
        visualization=visualization_cfg_from_args(args),
    )
    with SimulationManager(sim_cfg) as sim:
        _simulate(sim, args, asset_path)


def _simulate(
    sim: SimulationManager, args: argparse.Namespace, asset_path: str
) -> None:

    num_lights = 8
    radius = 5
    height = 8
    intensity = 50
    lights = []

    for i in range(num_lights):
        angle = 2 * math.pi * i / num_lights
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        z = height
        uid = f"l{i+1}"
        cfg = LightCfg(uid=uid, intensity=intensity, radius=600, init_pos=[x, y, z])
        lights.append(sim.add_light(cfg))

    physics_attrs = RigidBodyPhysicsCfg.from_dict(
        {
            "mass_props": {"mass": 10},
            "material_props": {
                "dynamic_friction": 0.5,
                "static_friction": 0.5,
                "restitution": 0.1,
            },
        }
    )

    try:
        logger.log_info(f"Loading scene asset into simulation: {asset_path}")
        scene_obj: RigidObject = sim.add_rigid_object(
            cfg=RigidObjectCfg(
                uid=args.scene,
                shape=MeshCfg(fpath=asset_path),
                body_type="static",
                init_pos=[0.0, 0.0, 0.1],
                # The imported kitchen is already in the renderer's Z-up frame.
                init_rot=[0, 0, 0] if args.scene == "kitchen" else [90, 180, 0],
                attrs=physics_attrs,
            )
        )
        if args.scene == "factory":
            from embodichain.extensions.robots.dexforce.w1.cfg import DexforceW1Cfg

            w1_robot: Robot = sim.add_robot(
                cfg=DexforceW1Cfg.from_dict(
                    {
                        "uid": "dexforce_w1",
                        "version": "v021",
                        "init_pos": [-1, -0.5, 0],
                        "init_rot": [0, 0, 90],
                    }
                ),
            )

    except Exception as e:
        logger.log_info(f"Failed to load scene asset: {e}")
        return

    sim.prepare()

    logger.log_info(f"Scene '{args.scene}' setup complete!")
    logger.log_info(f"Running simulation with {args.num_envs} environment(s)")
    logger.log_info("Press Ctrl+C to stop the simulation")

    if not args.headless or getattr(args, "web", False):
        sim.open_viewer()

    run_simulation(sim)


if __name__ == "__main__":
    main(_cli_args)
