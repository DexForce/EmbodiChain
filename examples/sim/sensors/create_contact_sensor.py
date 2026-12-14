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
    return parser


if __name__ == "__main__":
    # Parse before importing optional simulation/planning dependencies.
    _cli_args = build_parser().parse_args()


import torch

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.visualization import visualization_cfg_from_args
from embodichain.lab.sim.cfg import (
    DefaultRigidBodyPropertiesCfg,
    LinkPhysicsOverrideCfg,
    MassPropertiesCfg,
    NewtonCollisionPropertiesCfg,
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    RenderCfg,
    physics_cfg_for_backend,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
)
from embodichain.lab.sim.sensors import (
    ContactSensorCfg,
    ArticulationContactFilterCfg,
)
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.lab.sim.objects import RigidObject, RigidObjectCfg, Robot, RobotCfg
from embodichain.data import get_data_path


def _grasp_contact(**material: float) -> RigidBodyPhysicsCfg:
    """Enable torsional friction on the two fingers and the grasped cube."""
    return RigidBodyPhysicsCfg(
        collision_props=NewtonCollisionPropertiesCfg(condim=4),
        material_props=NewtonRigidBodyMaterialCfg(torsional_friction=0.1, **material),
    )


def create_cube(
    sim: SimulationManager,
    uid: str,
    position: list = (0.0, 0.0, 0),
    *,
    grasped: bool = False,
) -> RigidObject:
    """create cube

    Args:
        sim (SimulationManager): simulation manager
        uid (str): uid of the rigid object
        position (list, optional): init position. Defaults to (0., 0., 0).
        grasped: Whether the fingers close on this cube.

    Returns:
        RigidObject: rigid object
    """
    cube_size = (0.025, 0.025, 0.025)
    material = dict(dynamic_friction=0.9, static_friction=0.95, restitution=0.01)
    attrs = (
        _grasp_contact(**material)
        if grasped and sim.is_newton_backend
        else RigidBodyPhysicsCfg(material_props=RigidBodyMaterialCfg(**material))
    )
    attrs.mass_props = MassPropertiesCfg(mass=0.1)
    attrs.rigid_props = DefaultRigidBodyPropertiesCfg(sleep_threshold=0.0)
    cube: RigidObject = sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid=uid,
            shape=CubeCfg(size=cube_size),
            body_type="dynamic",
            attrs=attrs,
            init_pos=position,
        )
    )
    return cube


def robot_grasp_pose(robot: Robot, cube: RigidObject, sim: SimulationManager):
    sim.update(step=100)
    arm_ids = robot.get_joint_ids("arm")
    gripper_ids = robot.get_joint_ids("eef")
    rest_arm_qpos = robot.get_qpos()[:, arm_ids]
    ee_xpos = robot.compute_fk(qpos=rest_arm_qpos, name="arm", to_matrix=True)
    target_xpos = ee_xpos.clone()
    cube_xpos = cube.get_local_pose(to_matrix=True)
    cube_position = cube_xpos[:, :3, 3]

    target_xpos[:, :3, 3] = cube_position

    approach_xpos = target_xpos.clone()
    approach_xpos[:, 2, 3] += 0.1

    is_success, approach_qpos = robot.compute_ik(
        pose=approach_xpos, joint_seed=rest_arm_qpos, name="arm"
    )
    is_success, target_qpos = robot.compute_ik(
        pose=target_xpos, joint_seed=approach_qpos, name="arm"
    )
    robot.set_qpos(approach_qpos, joint_ids=arm_ids)
    sim.update(step=40)

    robot.set_qpos(target_qpos, joint_ids=arm_ids)
    sim.update(step=40)
    hand_close_qpos = (
        torch.tensor([0.025, 0.025], device=sim.device)
        .unsqueeze(0)
        .repeat(sim.num_envs, 1)
    )
    robot.set_qpos(hand_close_qpos, joint_ids=gripper_ids)
    sim.update(step=20)


def create_robot(
    sim: SimulationManager, uid: str, position: list = (0.0, 0.0, 0)
) -> Robot:
    """create robot

    Args:
        sim (SimulationManager): _description_
        uid (str): _description_
        position (list, optional): _description_. Defaults to (0., 0., 0).

    Returns:
        Robot: _description_
    """
    ur10_urdf_path = get_data_path("UniversalRobots/UR10/UR10.urdf")
    pgi_urdf_path = get_data_path("DH_PGC_140_50/DH_PGC_140_50.urdf")
    robot_cfg_dict = {
        "uid": uid,
        "urdf_cfg": {
            "components": [
                {
                    "component_type": "arm",
                    "urdf_path": ur10_urdf_path,
                    "transform": [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                },
                {
                    "component_type": "hand",
                    "urdf_path": pgi_urdf_path,
                    "transform": [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                },
            ],
        },
        "init_pos": position,
        "init_qpos": [0.0, -1.57, 1.57, -1.57, -1.57, 0.0, 0.0, 0.0],
        "joint_drive_props": {
            "stiffness": {"Joint[1-6]": 1e4, "finger[1-2]_joint": 1e2},
            "damping": {"Joint[1-6]": 1e3, "finger[1-2]_joint": 1e1},
            "max_effort": {"Joint[1-6]": 1e5, "finger[1-2]_joint": 1e3},
        },
        "solver_cfg": {
            "arm": {
                "class_type": "PytorchSolver",
                "end_link_name": "ee_link",
                "root_link_name": "base_link",
                "tcp": [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.13],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            }
        },
        "control_parts": {"arm": ["Joint[1-6]"], "eef": ["finger[1-2]_joint"]},
    }
    robot_cfg = RobotCfg.from_dict(robot_cfg_dict)
    if sim.is_newton_backend:
        robot_cfg.link_attrs = {
            "grasp": LinkPhysicsOverrideCfg(
                link_names_expr=["finger[12]_link"], attrs=_grasp_contact()
            )
        }
    robot: Robot = sim.add_robot(cfg=robot_cfg)
    return robot


def main(args: argparse.Namespace | None = None) -> None:
    """Main function to create and run the simulation scene."""

    # Parse command line arguments
    parser = build_parser()
    if args is None:
        args = parser.parse_args()

    # Reduce slow tangential slip during the sustained grasp.
    physics_cfg = physics_cfg_for_backend(args.physics)
    if isinstance(physics_cfg, NewtonPhysicsCfg):
        physics_cfg.solver_cfg = {
            "solver_type": "dexuni",
            "mujoco_options": {"cone": "elliptic", "impratio": 1_000.0},
        }
    sim_cfg = SimulationManagerCfg(
        width=1920,
        height=1080,
        num_envs=args.num_envs,
        headless=True,
        physics_dt=1.0 / 100.0,  # Physics timestep (100 Hz)
        **_demo_device_kwargs(args),
        render_cfg=RenderCfg(
            renderer=args.renderer
        ),  # Enable ray tracing for better visuals
        physics_cfg=physics_cfg,
        visualization=visualization_cfg_from_args(args),
    )

    # Create the simulation instance
    sim = SimulationManager(sim_cfg)

    # Add objects to the scene
    cube0 = create_cube(sim, "cube0", position=[0.0, 0.0, 0.03])
    cube1 = create_cube(sim, "cube1", position=[0.0, 0.0, 0.06])
    cube2 = create_cube(sim, "cube2", position=[0.0, 0.0, 0.09], grasped=True)
    robot = create_robot(sim, "UR10_PGI", position=[0.5, 0.0, 0.0])
    sim.prepare()

    print("[INFO]: Scene setup complete!")
    print(f"[INFO]: Running simulation with {args.num_envs} environment(s)")
    print("[INFO]: Press Ctrl+C to stop the simulation")

    # Open window when the scene has been set up
    if not args.headless or getattr(args, "web", False):
        sim.open_viewer()

    robot_grasp_pose(robot, cube2, sim)
    # Run the simulation
    run_simulation(sim)


def run_simulation(sim: SimulationManager):
    """Run the simulation loop.

    Args:
        sim: The SimulationManager instance to run
    """

    step_count = 0
    # contact filter config
    contact_filter_cfg = ContactSensorCfg()
    contact_filter_cfg.rigid_uid_list = ["cube0", "cube1", "cube2"]
    contact_filter_art_cfg = ArticulationContactFilterCfg()
    contact_filter_art_cfg.articulation_uid = "UR10_PGI"
    contact_filter_art_cfg.link_name_list = ["finger1_link", "finger2_link"]
    contact_filter_cfg.articulation_cfg_list = [contact_filter_art_cfg]
    contact_filter_cfg.filter_need_both_actor = True

    contact_sensor = sim.add_sensor(sensor_cfg=contact_filter_cfg)

    try:
        accmulated_cost_time = 0.0
        while True:
            # Update physics simulation
            sim.update(step=1)
            start_time = time.time()
            contact_sensor.update()
            contact_report = contact_sensor.get_data()
            accmulated_cost_time += time.time() - start_time
            step_count += 1

            # Print FPS every second
            if step_count % 100 == 0:
                average_cost_time = accmulated_cost_time / 100.0
                print(
                    f"[INFO]: Fetch contact cost time: {average_cost_time * 1000:.2f} ms, num_envs: {sim.num_envs}"
                )
                # filter contact report for a rigid object with a articulation link
                assert contact_sensor.item_user_ids is not None
                filter_actor_ids = torch.as_tensor(
                    [
                        actor_id
                        for actor_id in contact_sensor.item_user_ids.tolist()
                        if contact_sensor.get_actor_info(actor_id).path.endswith(
                            "/cube2"
                        )
                        or contact_sensor.get_actor_info(actor_id).link_name
                        == "finger1_link"
                    ],
                    dtype=torch.int32,
                    device=sim.device,
                )
                filter_contact_report = contact_sensor.filter_by_user_ids(
                    filter_actor_ids
                )
                # print("filter_contact_report", filter_contact_report)
                # visualize contact points
                contact_sensor.set_contact_point_visibility(
                    visible=True, rgba=(0.0, 0.0, 1.0, 1.0), point_size=6.0
                )
                accmulated_cost_time = 0.0

    except KeyboardInterrupt:
        print("\n[INFO]: Stopping simulation...")
    finally:
        # Clean up resources
        sim.destroy()
        print("[INFO]: Simulation terminated successfully")


if __name__ == "__main__":
    main(_cli_args)
