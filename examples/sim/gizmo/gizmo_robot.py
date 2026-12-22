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
"""Control a UR10 end effector with a native DexSim or Viser Gizmo."""

from __future__ import annotations

import time
import argparse
from embodichain.cli.sim import _demo_device_kwargs, add_sim_args_to_parser


def build_parser() -> argparse.ArgumentParser:
    """Build CLI options without initializing simulation resources."""
    parser = argparse.ArgumentParser(
        description="Create a simulation scene with SimulationManager"
    )
    add_sim_args_to_parser(parser)
    parser.set_defaults(physics="newton")
    parser.add_argument(
        "--ik-solver",
        choices=("dexsim", "pytorch", "pink"),
        default="dexsim",
        help="IK solver; the native window always uses DexSim's IKGizmoController.",
    )
    return parser


if __name__ == "__main__":
    # Parse before importing optional simulation/planning dependencies.
    _cli_args = build_parser().parse_args()


import torch
import numpy as np

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.visualization import visualization_cfg_from_args
from embodichain.lab.sim.motion.solvers import PinkSolverCfg, PytorchSolverCfg
from embodichain.lab.sim.objects import (
    GizmoCfg,
    create_robot_ik_gizmo_controller,
)
from embodichain.lab.sim.cfg import (
    RenderCfg,
    physics_cfg_for_backend,
    RobotCfg,
    URDFCfg,
    JointDrivePropertiesCfg,
)
from embodichain.data import get_data_path
from embodichain.utils import logger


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
        physics_dt=1.0 / 100.0,
        **_demo_device_kwargs(args),
        render_cfg=RenderCfg(renderer=args.renderer),
        physics_cfg=physics_cfg_for_backend(args.physics),
        visualization=visualization_cfg_from_args(args),
    )

    with SimulationManager(sim_cfg) as sim:
        _simulate(sim, args)


def _simulate(sim: SimulationManager, args: argparse.Namespace) -> None:

    # Get UR10 URDF path
    ur10_urdf_path = get_data_path("UniversalRobots/UR10/UR10.urdf")
    gripper_urdf_path = get_data_path("DH_PGC_140_50_M/DH_PGC_140_50_M.urdf")

    # Native IK needs only chain metadata. Build an EmbodiChain solver only
    # when explicitly selected, and share the same TCP configuration.
    gizmo_cfg = GizmoCfg(
        ik_solver="dexsim" if args.ik_solver == "dexsim" else "embodichain",
        ik_root_link_name="base_link",
        ik_end_link_name="ee_link",
        ik_tcp_pose=[
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.12],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )
    solver_cfg = None
    if args.ik_solver != "dexsim":
        solver_type = PinkSolverCfg if args.ik_solver == "pink" else PytorchSolverCfg
        solver_cfg = {
            "arm": solver_type(
                root_link_name=gizmo_cfg.ik_root_link_name,
                end_link_name=gizmo_cfg.ik_end_link_name,
                tcp=gizmo_cfg.ik_tcp_pose,
            )
        }

    # Create UR10 robot
    robot_cfg = RobotCfg(
        uid="ur10_gizmo_test",
        urdf_cfg=URDFCfg(
            components=[
                {"component_type": "arm", "urdf_path": ur10_urdf_path},
                {"component_type": "hand", "urdf_path": gripper_urdf_path},
            ]
        ),
        control_parts={
            "arm": ["Joint[0-9]"],
            "eef": ["FINGER[1-2]"],
        },
        solver_cfg=solver_cfg,
        joint_drive_props=JointDrivePropertiesCfg(
            stiffness={"Joint[0-9]": 1e4, "FINGER[1-2]": 1e2},
            damping={"Joint[0-9]": 1e3, "FINGER[1-2]": 1e1},
            max_effort={"Joint[0-9]": 1e5, "FINGER[1-2]": 1e3},
            drive_type="force",
        ),
        init_qpos=[0.0, -np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, 0.0, 0.0, 0.0],
    )
    robot = sim.add_robot(cfg=robot_cfg)
    sim.prepare()

    # Set initial joint positions
    initial_qpos = torch.tensor(
        [[0.0, -np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, 0.0]],
        dtype=torch.float32,
        device=sim.device,
    )
    joint_ids = robot.get_joint_ids("arm")
    robot.set_qpos(qpos=initial_qpos, joint_ids=joint_ids, target=False)
    robot.set_qpos(qpos=initial_qpos, joint_ids=joint_ids)
    sim.update(step=1)

    native_window_opened = False
    if not args.headless and not getattr(args, "web", False):
        native_window_opened = sim.open_viewer()

    native_control = None
    if native_window_opened:
        native_control = create_robot_ik_gizmo_controller(
            robot,
            control_part="arm",
            cfg=gizmo_cfg,
            world=sim.get_world(),
        )
    elif args.viser or getattr(args, "web", False):
        sim.enable_gizmo(
            uid="ur10_gizmo_test",
            control_part="arm",
            gizmo_cfg=gizmo_cfg,
        )
        if not sim.has_gizmo("ur10_gizmo_test", control_part="arm"):
            logger.log_error("Failed to enable gizmo!")
            return
    else:
        logger.log_warning(
            "Gizmo interaction is disabled in headless mode without Viser."
        )

    logger.log_info("Gizmo-Robot example started!")
    if native_window_opened or args.viser or getattr(args, "web", False):
        logger.log_info("Use the gizmo to drag the robot end-effector (EE)")
    if native_window_opened:
        logger.log_info("Press I to show or hide the native robot IK Gizmo")
    logger.log_info("Press Ctrl+C to stop the simulation")

    run_simulation(sim, native_control)


def run_simulation(sim: SimulationManager, native_control=None):
    step_count = 0
    try:
        last_time = time.perf_counter()
        last_step = 0
        while True:
            frame_start = time.perf_counter()
            if native_control is not None:
                native_control[0].update()
            sim.update(step=1)
            step_count += 1

            if step_count % 100 == 0:
                current_time = time.perf_counter()
                elapsed = current_time - last_time
                fps = (
                    sim.num_envs * (step_count - last_step) / elapsed
                    if elapsed > 0
                    else 0
                )
                logger.log_info(f"Simulation step: {step_count}, FPS: {fps:.2f}")
                last_time = current_time
                last_step = step_count

            elapsed = time.perf_counter() - frame_start
            time.sleep(max(0.0, sim.sim_config.physics_dt - elapsed))
    except KeyboardInterrupt:
        logger.log_info("\nStopping simulation...")


if __name__ == "__main__":
    main(_cli_args)
