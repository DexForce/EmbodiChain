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

"""Switch the hardware binding without changing the object goal."""

from __future__ import annotations

import argparse

import torch

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.atomic_skills import (
    AssembleAffordance,
    AssembleGoal,
    AtomicSkillEngine,
    GraspGoal,
    HandOverGoal,
    HandOverOptions,
    MotionPolicy,
    ObjectSemantics,
    PickUpOptions,
    PlaceOptions,
    SceneEntityPose,
    SkillInvocation,
    create_simulation_atomic_skill_engine,
)
from embodichain.utils import set_seed
from embodichain.extensions.robots._manipulation.embodiments import (
    EmbodimentCfg,
    create_embodiment,
    create_scene,
    MeasuredTaskCheck,
)
from embodichain.extensions.robots._manipulation.contacts import (
    create_antipodal_semantics,
    create_parallel_jaw_grasp_pose_generator,
)

if __package__:
    from . import _lesson as lesson
else:
    try:
        import _lesson as lesson
    except ModuleNotFoundError:
        from scripts.tutorials.atomic_skill import _lesson as lesson


def parse_arguments() -> argparse.Namespace:
    """Validate one of the calibrated task and tool combinations."""
    parser = lesson.lesson_parser(
        "Switch a task between robot setups.",
        robots=("ur5", "franka", "arx5", "cobotmagic", "tianji", "w1_030"),
    )
    parser.set_defaults(robot=None)
    parser.add_argument(
        "--task", choices=("pick_place", "handover"), default="pick_place"
    )
    parser.add_argument(
        "--gripper", choices=("auto", "pika", "dh_ag95"), default="auto"
    )
    args = parser.parse_args()
    if args.robot is None:
        args.robot = "ur5" if args.task == "pick_place" else "w1_030"
    robots = (
        ("ur5", "franka", "arx5")
        if args.task == "pick_place"
        else ("cobotmagic", "tianji", "w1_030")
    )
    if args.robot not in robots:
        parser.error(f"{args.task} supports robots {', '.join(robots)}")
    mounted = args.robot in ("ur5", "w1_030")
    if args.gripper != "auto" and not mounted:
        parser.error("--gripper pika/dh_ag95 is supported on ur5 and w1_030")
    if args.gripper == "auto":
        args.gripper = "pika" if mounted else "native"
    if args.num_envs != 1:
        parser.error("This walkthrough uses exactly one environment")
    return args


def pick_place(
    engine: AtomicSkillEngine,
    semantics: ObjectSemantics,
    cfg: EmbodimentCfg,
    target: torch.Tensor,
    place_goal: AssembleGoal,
) -> tuple[SkillInvocation, ...]:
    """Describe the object task using one logical manipulation participant."""
    policy = MotionPolicy(strategy="motion_gen", sample_count=120)
    return (
        engine.make_invocation(
            "pick_up",
            GraspGoal(semantics),
            control_parts=cfg.binding,
            motion_policy=policy,
            skill_options=PickUpOptions(
                fixed_object_to_eef=cfg.fixed_object_to_eef,
                pre_grasp_distance=0.10,
                lift_height=0.12,
                hand_interp_steps=60,
                grasp_settle_steps=30,
                approach_alignment_max_angle=0.175,
                downstream_object_target_poses=(target,),
            ),
        ),
        engine.make_invocation(
            "place",
            place_goal,
            control_parts=cfg.binding,
            motion_policy=policy,
            skill_options=PlaceOptions(
                lift_height=0.10, hand_interp_steps=60, release_settle_steps=30
            ),
        ),
    )


def handover(
    engine: AtomicSkillEngine,
    semantics: ObjectSemantics,
    cfg: EmbodimentCfg,
    target: torch.Tensor,
    place_goal: AssembleGoal,
) -> tuple[SkillInvocation, ...]:
    """Transfer between explicit roles, then place with the receiving resource."""
    policy = MotionPolicy(strategy="motion_gen", sample_count=480)
    return (
        engine.make_invocation(
            "hand_over",
            HandOverGoal(semantics, target_pose=target),
            control_parts=cfg.binding,
            motion_policy=policy,
            skill_options=HandOverOptions(
                arm_selection="bound",
                release_at_target=False,
                pre_grasp_distance=0.08,
                lift_height=cfg.handover_lift_height,
                retreat_distance=0.03,
                hand_interp_steps=60,
                hold_steps=20,
                retreat_steps=30,
            ),
        ),
        engine.make_invocation(
            "place",
            place_goal,
            control_parts={"primary": cfg.binding["destination"]},
            motion_policy=policy,
            skill_options=PlaceOptions(
                lift_height=0.10, hand_interp_steps=60, release_settle_steps=30
            ),
        ),
    )


def main() -> None:
    """Run the selected task and measure the final position of the object."""
    args = parse_arguments()
    set_seed(0)
    cfg = create_embodiment(args.robot, args.gripper, args.task)
    with lesson.skill_scene(args) as sim:
        exercise(sim, args, cfg)


def exercise(
    sim: SimulationManager, args: argparse.Namespace, cfg: EmbodimentCfg
) -> None:
    """Keep the same two recipes while the embodiment supplies the resources."""
    robot, obj, pad = create_scene(sim, cfg)
    # 1. Hardware bindings and named jaw commands form the skill interface.
    engine = create_simulation_atomic_skill_engine(
        motion_generator=lesson.make_motion(robot, args.planner),
        scene_entities=(obj, pad),
        control_profiles=cfg.command_profiles(robot.device),
        grasp_pose_generators={
            part: create_parallel_jaw_grasp_pose_generator(
                robot=robot,
                arm_control_part=part.replace("eef", "arm"),
                n_sample=args.n_sample,
                force_refresh=args.force_reannotate,
                gripper_data=model,
                hand_commands=(cfg.commands[part]["open"], cfg.commands[part]["grasp"]),
                collision_geometry=cfg.collision_geometries[part],
                approach_direction_samples=1,
            )
            for part, model in cfg.models.items()
        },
    )

    # 2. The destination describes an OBJECT pose relative to its support pad.
    # Place resolves the grasp's object_to_eef internally, for every tool TCP.
    relative = torch.eye(4, device=sim.device)
    relative[2, 3] = cfg.destination_half_height + cfg.object_size[2] * 0.5 + 0.001
    place_goal = AssembleGoal(
        affordance=AssembleAffordance(assemble_to_base_pose=relative),
        base_pose=SceneEntityPose(pad.uid),
    )
    target = pad.get_local_pose(to_matrix=True)[0] @ relative
    semantics = create_antipodal_semantics(obj, label="transfer_object")
    recipe = pick_place if args.task == "pick_place" else handover
    invocations = recipe(engine, semantics, cfg, target, place_goal)

    wait = lesson.prepare_viewer(sim, args)
    context = engine.initial_context(control_dt=sim.sim_config.physics_dt)
    requests = lesson.prepared_requests(engine, invocations, context)
    compiled = engine.compile(requests, context)
    if not bool(compiled.plan_success.all()):
        raise RuntimeError("Could not plan the selected task")
    measured = MeasuredTaskCheck(cfg, robot, obj, compiled)
    x, y, z = cfg.task_origin
    lesson.replay(
        sim,
        robot,
        compiled.trajectory,
        args,
        video_prefix=f"{args.task}_{args.robot}_{args.gripper}",
        hold_steps=100,
        look_at=cfg.preview_look_at
        or ((x - 1.1, y - 1.0, z + 0.9), (x, y, z), (0.0, 0.0, 1.0)),
        observe=measured.observe,
    )
    measured.finish(sim, target)
    if wait:
        sim.wait_for_input("Press Enter to finish...")


if __name__ == "__main__":
    main()
