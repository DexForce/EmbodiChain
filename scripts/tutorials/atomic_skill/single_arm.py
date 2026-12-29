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

"""Teach single-arm Atomic Skills by compiling PickUp followed by Place.

This walkthrough exposes the typed application code that composes those skills.
"""

from __future__ import annotations

import argparse

from embodichain.lab.sim.atomic_skills import (
    ControlPartCommandProfile,
    GraspGoal,
    MotionPolicy,
    PickUpOptions,
    PlaceGoal,
    PlaceOptions,
    create_simulation_atomic_skill_engine,
)
from embodichain.lab.sim import SimulationManager
from embodichain.extensions.robots._manipulation.contacts import (
    broadcast_waypoint_pose_batch,
    create_antipodal_semantics,
    create_parallel_jaw_grasp_pose_generator,
)
from embodichain.extensions.robots._manipulation.gripper_geometry import (
    get_hand_open_close_qpos,
)

if __package__:
    from . import _lesson as lesson
    from . import _pick as scene
else:
    try:
        import _lesson as lesson
        import _pick as scene
    except ModuleNotFoundError:
        from scripts.tutorials.atomic_skill import _lesson as lesson
        from scripts.tutorials.atomic_skill import _pick as scene


def main() -> None:
    """Build the scene, bind one arm/hand, compile two goals, and play the result."""
    args = lesson.lesson_parser("Pick up and place a cube.").parse_args()
    with lesson.skill_scene(args) as sim:
        exercise(sim, args)


def exercise(sim: SimulationManager, args: argparse.Namespace) -> None:
    """Bind the resources, compile the plan and execute it."""
    # -- Scene setup --
    robot = scene.mount(sim, args.robot)
    obj = scene.create_pick_object(sim)
    sim.prepare()
    hand_open, hand_close = get_hand_open_close_qpos(robot)
    scene.initialize_pre_pick_robot_pose(robot, obj, hand_open)
    semantics = create_antipodal_semantics(obj, label="cube")

    # -- Resources --
    engine = create_simulation_atomic_skill_engine(
        motion_generator=lesson.make_motion(robot, args.planner),
        scene_entities=(obj,),
        control_profiles={
            "eef": ControlPartCommandProfile.joint_positions(
                open=hand_open, grasp=hand_close
            )
        },
        grasp_pose_generators={
            "eef": create_parallel_jaw_grasp_pose_generator(
                robot=robot, n_sample=args.n_sample, force_refresh=args.force_reannotate
            )
        },
    )
    binding = {"primary": {"motion": "arm", "grasp": "eef"}}
    policy = MotionPolicy(strategy="motion_gen", sample_count=120)

    # -- Goals --
    pick = engine.make_invocation(
        "pick_up",
        GraspGoal(semantics),
        control_parts=binding,
        motion_policy=policy,
        skill_options=PickUpOptions(
            pre_grasp_distance=0.15, lift_height=0.16, hand_interp_steps=12
        ),
    )
    place = engine.make_invocation(
        "place",
        PlaceGoal(
            broadcast_waypoint_pose_batch(
                scene.make_place_eef_poses(sim.device), robot.get_qpos().shape[0]
            )
        ),
        control_parts=binding,
        motion_policy=policy,
        skill_options=PlaceOptions(lift_height=0.10, hand_interp_steps=12),
    )

    # -- Planning --
    wait = lesson.prepare_viewer(sim, args)
    context = engine.initial_context(control_dt=sim.sim_config.physics_dt)
    requests = lesson.prepared_requests(engine, (pick, place), context)
    compiled = engine.compile(requests, context)
    if not bool(compiled.plan_success.all()):
        raise RuntimeError("The single-arm walkthrough could not plan both skills.")

    # -- Playback --
    # compile() projects the PickUp attachment for planning Place. Actual
    # physical grasp/release happens only when the host plays these commands.
    lesson.replay(
        sim,
        robot,
        compiled.trajectory,
        args,
        video_prefix="single_arm_walkthrough",
        hold_steps=120,
    )
    if wait:
        sim.wait_for_input("Press Enter to finish the walkthrough...")


if __name__ == "__main__":
    main()
