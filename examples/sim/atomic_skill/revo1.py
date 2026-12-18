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

"""Pick up a cylinder with a configured Revo1, optionally place it 12 cm away."""

from __future__ import annotations

import argparse

import torch

from embodichain.lab.sim.atomic_skills import (
    EndEffectorPoseGoal,
    GraspGoal,
    MotionPolicy,
    PickUpOptions,
    PlaceGoal,
    PlaceOptions,
    create_simulation_atomic_skill_engine,
)
from examples.sim.atomic_skill._revo1_scene import CylinderScene
from examples.sim.atomic_skill.revo1_gripper import load_revo1_gripper
from examples.sim.atomic_skill.support import create_tutorial_motion_generator

__all__ = ["run"]


def _motion(steps: int) -> MotionPolicy:
    return MotionPolicy(
        strategy="ik_interp",
        sample_count=steps,
        velocity_targets="zero",
        acceleration_limit=1.25,
    )


def run(args: argparse.Namespace) -> None:
    """Run the UR5 + Revo1 preset from the pickup or place example."""
    # -- PickUp --
    gripper = load_revo1_gripper(args.grasps, args.candidate_id)
    pre_grasp_distance = 0.08
    scene = CylinderScene(args, gripper, pre_grasp_distance=pre_grasp_distance)
    engine = create_simulation_atomic_skill_engine(
        motion_generator=create_tutorial_motion_generator(scene.robot, args.planner),
        scene_entities=(scene.cylinder,),
        control_profiles={"eef": gripper.profile(scene.robot)},
    )
    binding = {"primary": {"motion": "arm", "grasp": "eef"}}
    pick = engine.make_invocation(
        "pick_up",
        GraspGoal(scene.cylinder_semantics),
        control_parts=binding,
        motion_policy=_motion(240),
        skill_options=PickUpOptions(
            fixed_object_to_eef=torch.as_tensor(gripper.object_from_tcp),
            pre_grasp_distance=pre_grasp_distance,
            lift_height=0.10,
            cartesian_lift=True,
            hand_interp_steps=40,
            preload_steps=8,
            grasp_settle_steps=20,
        ),
    )
    # -- Execution --
    if args.skill == "pickup":
        scene.execute(engine, pick)
        return

    # Compile the full motion before starting the viewer.
    # Place counts are lower bounds. The acceleration limit sets the moving time.
    release = scene.release_pose(offset_y=0.12)
    place = engine.make_invocation(
        "place",
        PlaceGoal(release),
        control_parts=binding,
        motion_policy=_motion(50),
        skill_options=PlaceOptions(
            approach_lift_height=0.10,
            lift_height=0.0,
            hand_interp_steps=45,
            release_settle_steps=20,
            cartesian_approach=True,
        ),
    )

    # Back away from the side of the cylinder with the fingers open.
    retreat = engine.make_invocation(
        "move_end_effector",
        EndEffectorPoseGoal(scene.retreat_pose(release)),
        control_parts={"primary": {"motion": "arm"}},
        motion_policy=_motion(100),
    )
    scene.execute(engine, pick, place, retreat)
