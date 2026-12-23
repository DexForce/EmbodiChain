# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Build a grasp target and two waypoints for the single-arm lesson."""

from __future__ import annotations

import math
import torch

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.cfg import RigidObjectCfg
from embodichain.lab.sim.objects import Robot, RigidObject
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.utils.math import matrix_from_euler
from embodichain.extensions.robots._manipulation.arms import create_tutorial_robot_cfg
from embodichain.extensions.robots._manipulation.contacts import (
    create_tutorial_rigid_body_physics,
    clone_local_pose_from_first_env,
    configure_newton_gripper_contacts,
)

OBJECT_SIZE = (0.05, 0.05, 0.05)
OBJECT_XY = (-0.42, -0.08)


def mount(sim: SimulationManager, family: str) -> Robot:
    """Use the calibrated grasp TCP when solving arm motion."""
    cfg = create_tutorial_robot_cfg(family, tcp_point="grasp")
    configure_newton_gripper_contacts(sim, cfg)
    return sim.add_robot(cfg=cfg)


def create_pick_object(sim: SimulationManager) -> RigidObject:
    """Create a settled cube for the PickUp and Place sequence."""
    ground_clearance = 0.001 if sim.physics.solver_type == "dexuni" else 0.0
    obj = sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="cube",
            shape=CubeCfg(size=list(OBJECT_SIZE)),
            attrs=create_tutorial_rigid_body_physics(
                mass=0.05,
                dynamic_friction=0.97,
                static_friction=0.99,
                linear_damping=0.2,
                angular_damping=0.2,
                newton_contact=sim.is_newton_backend,
            ),
            init_pos=[*OBJECT_XY, 0.5 * OBJECT_SIZE[2] + ground_clearance],
        )
    )
    sim.prepare()
    sim.update(step=10)
    clone_local_pose_from_first_env(obj)
    obj.clear_dynamics()
    return obj


def make_place_eef_poses(device: torch.device) -> torch.Tensor:
    """Build hover and release waypoints for the multi-waypoint Place target."""
    rotation = matrix_from_euler(
        torch.tensor(
            [math.atan2(0.9977, 0.0539), math.asin(0.0401), math.pi],
            dtype=torch.float32,
            device=device,
        ),
        convention="ZYX",
    )
    poses = []
    # The authored four-decimal orientation needs projection onto SO(3).
    u, _, vh = torch.linalg.svd(rotation)
    rotation = u @ vh
    for position in ((-0.40, 0.48, 0.20), (-0.40, 0.48, 0.10)):
        pose = torch.eye(4, dtype=torch.float32, device=device)
        pose[:3, :3], pose[:3, 3] = rotation, torch.tensor(position, device=device)
        poses.append(pose)
    return torch.stack(poses)


def make_eef_pose_at(robot: Robot, position: torch.Tensor) -> torch.Tensor:
    """Reuse the current TCP orientation at a requested position.

    Args:
        robot: Robot whose current arm pose supplies the orientation.
        position: Position tensor with shape ``(3,)`` or ``(num_envs, 3)``.

    Returns:
        A single or batched homogeneous pose matching ``position``.
    """
    pose = robot.compute_fk(
        qpos=robot.get_qpos(name="arm"), name="arm", to_matrix=True
    ).clone()
    if position.dim() == 1:
        pose = pose[0]
    pose[..., :3, 3] = position
    return pose


def initialize_pre_pick_robot_pose(
    robot: Robot,
    obj: RigidObject,
    hand_open: torch.Tensor,
    *,
    height: float = 0.36,
    clear_dynamics: bool = True,
) -> None:
    """Set a tutorial robot at a deterministic open-gripper pose above an object.

    Args:
        robot: Robot to initialize.
        obj: Object below the pre-pick TCP pose.
        hand_open: Open gripper joint positions.
        height: World-Z coordinate for the pre-pick TCP pose.
        clear_dynamics: Clear robot dynamics after initialization. Disable only
            after the host has cleared the complete Newton articulation world.

    Raises:
        RuntimeError: If the pre-pick pose is unreachable.
    """
    position = obj.get_local_pose(to_matrix=True)[:, :3, 3].clone()
    position[:, 2] = height
    ik_success, arm_qpos = robot.compute_ik(
        pose=make_eef_pose_at(robot, position),
        joint_seed=robot.get_qpos(name="arm"),
        name="arm",
    )
    if not torch.all(ik_success):
        raise RuntimeError("Failed to initialize the robot at the pre-pick pose.")

    hand_qpos = hand_open.unsqueeze(0).repeat(robot.get_qpos().shape[0], 1)
    for target in (False, True):
        robot.set_qpos(arm_qpos, name="arm", target=target)
        robot.set_qpos(hand_qpos, name="eef", target=target)
    if clear_dynamics:
        robot.clear_dynamics()
