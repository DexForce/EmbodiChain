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

"""Demonstrate AxisAlign on the same cube and robot used by PickUp."""

from __future__ import annotations

import argparse
import math

import torch
from typing import Sequence
from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.atomic_skills import (
    AxisAlignAffordance,
    AxisAlignGoal,
    AxisAlignOptions,
    ControlPartCommandProfile,
    create_simulation_atomic_skill_engine,
    MotionPolicy,
    ObjectSemantics,
)
from embodichain.lab.sim.cfg import RigidObjectCfg
from embodichain.lab.sim.objects import RigidObject
from embodichain.lab.sim.shapes import CubeCfg
from examples.sim.atomic_skill.support import (
    DEFAULT_GRIPPER_CLOSE_QPOS,
    DEXUNI_CUBE_CLOSE_QPOS,
    add_ur5_gripper_robot,
    clone_local_pose_from_first_env,
    create_affordance_sampling_context,
    create_antipodal_semantics,
    create_parallel_jaw_grasp_pose_generator,
    create_toppra_motion_generator,
    create_tutorial_argument_parser,
    create_tutorial_rigid_body_physics,
    sample_simulation,
    draw_axis_marker,
    get_hand_open_close_qpos,
    initialize_pre_pick_robot_pose,
    log_affordance_branch_diagnostics,
    parse_affordance_sampling_arguments,
    prepare_tutorial_scene,
    replay_trajectory,
    _compile_demo,
)

OBJECT_SIZE = (0.05, 0.05, 0.05)
OBJECT_XY = (-0.42, -0.08)
DEFAULT_INTERNAL_AXIS = (1.0, 0.0, 0.0)
DEFAULT_TARGET_AXIS = (0.0, 0.0, 1.0)
HORIZONTAL_TARGET_AXIS = (0.0, 1.0, 0.0)
ALIGNMENT_AXES = {
    "upright": (DEFAULT_INTERNAL_AXIS, DEFAULT_TARGET_AXIS),
    "horizontal_align": (DEFAULT_INTERNAL_AXIS, HORIZONTAL_TARGET_AXIS),
}
ALIGN_SAMPLE_INTERVAL = 180
HAND_INTERP_STEPS = 12
POST_TRAJECTORY_STEPS = 240

RECORD_LOOK_AT = (
    (-1.5, 0.2, 1.0),
    (-0.4, 0.0, 0.2),
    (0.0, 0.0, 1.0),
)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for the AxisAlign tutorial."""
    parser = create_tutorial_argument_parser(
        "Demonstrate upright or horizontal AxisAlign on a cube.",
        features=("affordance_sampling", "grasp_sampling", "visualize_axes"),
    )
    parser.add_argument(
        "--alignment",
        choices=tuple(ALIGNMENT_AXES),
        default="upright",
        help="Choose the object-axis alignment example.",
    )
    return parse_affordance_sampling_arguments(parser)


def create_align_object(
    sim,
    obj_position=None,
) -> RigidObject:
    """Create the same settled cube used by the PickUp tutorial."""
    init_pos = (
        [*OBJECT_XY, OBJECT_SIZE[2]] if obj_position is None else list(obj_position)
    )
    obj = sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="cube",
            shape=CubeCfg(size=list(OBJECT_SIZE)),
            attrs=create_tutorial_rigid_body_physics(
                mass=0.05,
                dynamic_friction=0.97,
                static_friction=0.99,
                newton_contact=sim.is_newton_backend,
            ),
            init_pos=init_pos,
        )
    )
    sim.update(step=10)
    clone_local_pose_from_first_env(obj)
    obj.clear_dynamics()
    return obj


def create_axis_align_semantics(
    obj: RigidObject, obj_internal_axis: Sequence[float]
) -> ObjectSemantics:
    """Extend the tutorial antipodal affordance with a local alignment axis."""
    semantics = create_antipodal_semantics(
        obj,
        label="cube",
    )
    antipodal = semantics.affordance
    return ObjectSemantics(
        label=semantics.label,
        geometry=semantics.geometry,
        properties=semantics.properties,
        entity_id=semantics.entity_id,
        affordance=AxisAlignAffordance(
            mesh_vertices=antipodal.mesh_vertices,
            mesh_triangles=antipodal.mesh_triangles,
            validation_attrs=antipodal.validation_attrs,
            internal_axis=torch.tensor(obj_internal_axis, dtype=torch.float32),
        ),
    )


def run(args: argparse.Namespace) -> None:
    """Plan and replay a grasp followed by axis alignment.

    Args:
        args: Resolved standalone or configured host arguments.
    """
    with sample_simulation(args) as sim:
        _simulate(sim, args)


def _simulate(sim: SimulationManager, args: argparse.Namespace) -> None:
    robot = add_ur5_gripper_robot(sim, tcp_point="grasp", newton_mimic_stabilizer=True)
    obj = create_align_object(sim)
    hand_open, hand_close = get_hand_open_close_qpos(
        robot,
        close_qpos=(
            DEXUNI_CUBE_CLOSE_QPOS
            if args.robot == "ur5" and sim.physics.solver_type == "dexuni"
            else DEFAULT_GRIPPER_CLOSE_QPOS
        ),
    )
    initialize_pre_pick_robot_pose(robot, obj, hand_open)
    motion_gen = create_toppra_motion_generator(
        robot,
        planner=getattr(args, "planner", "trapezoidal"),
    )

    engine = create_simulation_atomic_skill_engine(
        motion_generator=motion_gen,
        scene_entities=(obj,),
        control_profiles={
            "eef": ControlPartCommandProfile.joint_positions(
                open=hand_open,
                grasp=hand_close,
            )
        },
        grasp_pose_generators={
            "eef": create_parallel_jaw_grasp_pose_generator(
                hand_commands=(hand_open, hand_close),
                robot=robot,
                n_sample=args.n_sample,
                force_refresh=args.force_reannotate,
                tcp_symmetry=getattr(args, "tcp_symmetry", "z_roll_180"),
                approach_direction_samples=getattr(args, "grasp_approach_samples", 4),
                # The settled cube rests on its local -Z face. Validate top
                # grasps so the pads seat squarely before the quarter turn.
                validation_support_up_axis=(0.0, 0.0, 1.0),
            )
        },
    )
    # apply object internal axis to the semantics creation
    obj_internal_axis = ALIGNMENT_AXES[args.alignment][0]
    # apply target axis for the alignment skill
    align_target_axis = ALIGNMENT_AXES[args.alignment][1]
    semantics = create_axis_align_semantics(obj, obj_internal_axis)
    if not args.no_vis_eef_axis:
        draw_axis_marker(
            sim,
            "axis_align_object_axis",
            obj.get_local_pose(to_matrix=True),
        )
    wait_for_user = prepare_tutorial_scene(
        sim,
        args,
        f"Inspect the cube, then press Enter to plan {args.alignment} AxisAlign...",
    )

    compiled = _compile_demo(
        engine,
        args,
        (
            engine.make_invocation(
                "axis_align",
                AxisAlignGoal(semantics),
                control_parts={
                    "primary": {"motion": "arm", "grasp": "eef"},
                },
                motion_policy=MotionPolicy(
                    strategy="motion_gen",
                    sample_count=ALIGN_SAMPLE_INTERVAL,
                ),
                skill_options=AxisAlignOptions(
                    target_axis=torch.tensor(
                        align_target_axis,
                        dtype=torch.float32,
                        device=sim.device,
                    ),
                    approach_direction=torch.tensor(
                        [0.0, 0.0, -1.0],
                        dtype=torch.float32,
                        device=sim.device,
                    ),
                    # A tilted pinch lets the cube rotate as the pads seat.
                    approach_alignment_max_angle=math.radians(1.0),
                    pre_grasp_distance=0.15,
                    lift_height=0.16,
                    hand_interp_steps=HAND_INTERP_STEPS,
                ),
            ),
        ),
        engine.initial_context(
            control_dt=sim.sim_config.physics_dt,
            affordance_sampling=create_affordance_sampling_context(args),
        ),
    )
    log_affordance_branch_diagnostics(compiled.skill_plans[0])
    if not compiled.plan_success.all():
        if getattr(args, "run", None) is not None:
            raise RuntimeError(
                f"Atomic planning failed: {compiled.plan_success.tolist()}"
            )
        raise RuntimeError("Failed to plan AxisAlign demo trajectory.")

    if wait_for_user:
        sim.wait_for_input("Press Enter to replay the AxisAlign demo...")
    replay_trajectory(
        sim,
        robot,
        compiled.trajectory,
        args,
        video_prefix=f"axis_align_{args.alignment}_cube_auto_play",
        hold_steps=POST_TRAJECTORY_STEPS,
        look_at=RECORD_LOOK_AT,
        compiled=compiled,
    )
    # Check the object's axis after settling. The commanded wrist angle
    # alone cannot reveal sliding between the finger pads.
    rotation = obj.get_local_pose(to_matrix=True)[:, :3, :3]
    actual_axis = rotation @ rotation.new_tensor(obj_internal_axis)
    cosine = actual_axis @ rotation.new_tensor(align_target_axis)
    error = torch.acos(cosine.clamp(-1.0, 1.0))
    print("Measured axis error (deg)", error.rad2deg().tolist())
    if not (error <= 0.1).all():
        raise RuntimeError("Axis alignment error exceeded 0.1 rad after settling.")
    if wait_for_user:
        sim.wait_for_input("Press Enter to exit the simulation...")


def main() -> None:
    """Run the standalone example with its original arguments."""
    run(parse_arguments())


if __name__ == "__main__":
    main()


__all__: list[str] = []
