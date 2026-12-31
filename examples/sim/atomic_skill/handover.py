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

"""Demonstrate the unified dual-arm PickUp-to-HandOver atomic skill."""

from __future__ import annotations

import argparse
import math

import torch

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.atomic_skills import (
    ControlPartCommandProfile,
    create_simulation_atomic_skill_engine,
    HandOverGoal,
    HandOverOptions,
    MotionPolicy,
)
from embodichain.lab.sim.cfg import RigidObjectCfg
from embodichain.data import get_data_path
from embodichain.lab.sim.objects import RigidObject, Robot
from embodichain.lab.sim.shapes import MeshCfg, MeshCollisionCfg

from embodichain.utils import logger
from examples.sim.atomic_skill.scenario import (
    add_dual_tutorial_robot,
    add_support_surface,
    settle_object,
)
from examples.sim.atomic_skill.support import (
    TutorialRobot,
    clone_local_pose_from_first_env,
    create_affordance_sampling_context,
    create_antipodal_semantics,
    create_parallel_jaw_grasp_pose_generator,
    create_toppra_motion_generator,
    create_tutorial_argument_parser,
    create_tutorial_rigid_body_physics,
    sample_simulation,
    get_hand_open_close_qpos,
    log_affordance_branch_diagnostics,
    parse_affordance_sampling_arguments,
    prepare_tutorial_scene,
    publish_tutorial_scene,
    replay_trajectory,
    _compile_demo,
    serve_tutorial_scene,
)

VERTICAL_OBJECT_MESH_PATH = get_data_path("SodaCan/simple_cola_can.obj")
HORIZONTAL_OBJECT_MESH_PATH = get_data_path(
    "CoordinatedPlacementAndPickment/pencil.glb"
)
VERTICAL_OBJECT_SCALE = (0.56, 0.56, 0.56)
HORIZONTAL_OBJECT_SCALE = (2.0, 2.0, 2.0)
SUPPORT_SURFACE_Z = 0.50
SUPPORT_SURFACE_SIZE = (0.8, 1.2, 0.02)
SUPPORT_SURFACE_CENTER = (
    0.0,
    0.0,
    SUPPORT_SURFACE_Z - 0.5 * SUPPORT_SURFACE_SIZE[2],
)

# --- Adjustable scene placeholders -----------------------------------------
# The object starts on one side and is delivered to the other. HandOver chooses
# the nearer arm for pickup and computes the middle handover position itself.
OBJECT_INIT_XY = (0.0, 0.02)
OBJECT_ROT_VERTICAL = (90.0, 0.0, 0.0)
# Align the pencil's long axis (local Y) with the two arms. Its +Z face
# rests on the table, 33.75 mm from the mesh origin at this scale.
OBJECT_ROT_HORIZONTAL = (0.0, 180.0, 0.0)
HORIZONTAL_START_HEIGHT = 0.038
HORIZONTAL_RELEASE_CLEARANCE = 0.012
FINAL_OBJECT_XYZ = (0.0, -0.2, 0.6)
# ---------------------------------------------------------------------------

# Calibrated master angle; signed joint commands follow the URDF mimic directions.
HAND_CLOSE_QPOS = 0.5
HANDOVER_GRIPPER_MODEL = {
    "model_id": "robotiq_2f_140",
    "min_opening_width": 0.005,
    "max_opening_width": 0.140,
}
HORIZONTAL_HAND_CLOSE_QPOS = 0.025
HORIZONTAL_GRIPPER_MODEL = {
    "model_id": "dh_pgc_140_50",
    "min_opening_width": 0.002,
    "max_opening_width": 0.050,
}
HANDOVER_SAMPLE_INTERVAL = 220
HANDOVER_HAND_INTERP_STEPS = 10
HANDOVER_PRE_GRASP_DISTANCE = 0.08
HANDOVER_LIFT_HEIGHT = 0.15
TRAJECTORY_SIM_STEPS = 4
HANDOVER_RECORD_LOOK_AT = (
    (-1.0, 0.2, 1.8),
    (-0.4, 0.0, 0.7),
    (0.0, 0.0, 1.0),
)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for the demo."""
    parser = create_tutorial_argument_parser(
        "Dual-arm handover demo",
        features=(
            "affordance_sampling",
            "grasp_sampling",
            "diagnose_plan",
            "headless_play",
        ),
        default_device="cpu",
        default_renderer="hybrid",
    )
    parser.add_argument(
        "--is_horizontal",
        action="store_true",
        help="Hand over a horizontal stick with PGC-140-50 grippers.",
    )
    full_budget = parser.get_default("n_sample")
    parser.set_defaults(n_sample=None)
    args = parse_affordance_sampling_arguments(parser)
    if args.n_sample is None:
        # Default needs the full search to cover both ends of the resting stick.
        args.n_sample = (
            full_budget if args.is_horizontal and args.physics == "default" else 256
        )
    return args


def create_dual_robot(
    sim: SimulationManager,
    robot_type: TutorialRobot,
    *,
    is_horizontal: bool = False,
) -> Robot:
    """Mount PGC-140-50 for the stick, or Robotiq 2F-140 for the soda can."""
    # Move the receiver out of the stick's long axis. An end-on approach
    # puts the PGC palm in the way of the shaft during closure.
    right_home = None
    if is_horizontal and robot_type == "ur5" and not sim.is_newton_backend:
        right_home = tuple(map(math.radians, (-25, -120, 120, -90, -90, 0)))
    return add_dual_tutorial_robot(
        sim,
        robot_type=robot_type,
        uid=f"Dual{robot_type.title()}HandOver",
        urdf_name=f"dual_{robot_type}_hand_over",
        gripper="pgc_140_50" if is_horizontal else "robotiq_2f_140",
        solver="pytorch" if robot_type == "franka" else "ur",
        ur_ik_nearest_weight=(1.0, 4.0, 1.0, 1.0, 1.0, 1.0),
        right_arm_home=right_home,
        hand_stiffness=1e3,
        hand_damping=1e2,
        hand_max_effort=1e4,
        newton_mimic_stabilizer=True if sim.is_newton_backend else None,
    )


def create_support_surface(sim: SimulationManager) -> RigidObject:
    """Create a compact support slab under the staged object."""
    return add_support_surface(
        sim,
        size=SUPPORT_SURFACE_SIZE,
        center=SUPPORT_SURFACE_CENTER,
    )


def create_handover_object(
    sim: SimulationManager,
    args: argparse.Namespace | None = None,
) -> RigidObject:
    """Create the mode-specific mesh object on the support surface."""
    is_horizontal = bool(getattr(args, "is_horizontal", False))
    mesh_path = (
        HORIZONTAL_OBJECT_MESH_PATH if is_horizontal else VERTICAL_OBJECT_MESH_PATH
    )
    body_scale = HORIZONTAL_OBJECT_SCALE if is_horizontal else VERTICAL_OBJECT_SCALE
    start_height = HORIZONTAL_START_HEIGHT if is_horizontal else 0.12
    return sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="handover_object",
            shape=MeshCfg(
                fpath=mesh_path,
                compute_uv=False,
                collision=MeshCollisionCfg(
                    approximation="convex_decomposition",
                    max_hulls=16,
                ),
            ),
            attrs=create_tutorial_rigid_body_physics(
                mass=0.01,
                dynamic_friction=0.97,
                static_friction=0.99,
                angular_damping=1.0,
                linear_damping=0.5,
                contact_offset=0.001,
                rest_offset=0.0,
                restitution=0.01,
                min_position_iters=32,
                min_velocity_iters=8,
                max_depenetration_velocity=2.0,
                newton_contact=sim.is_newton_backend,
            ),
            init_pos=[*OBJECT_INIT_XY, SUPPORT_SURFACE_Z + start_height],
            init_rot=(OBJECT_ROT_HORIZONTAL if is_horizontal else OBJECT_ROT_VERTICAL),
            body_scale=body_scale,
        )
    )


def _approach_ring(
    count: int, downward_degrees: float
) -> tuple[tuple[float, float, float], ...]:
    """Distribute validation directions uniformly around the support normal."""
    z = -math.tan(math.radians(downward_degrees))
    return tuple(
        (math.cos(i * math.tau / count), math.sin(i * math.tau / count), z)
        for i in range(count)
    )


def run_handover_demo(
    args: argparse.Namespace,
    sim: SimulationManager,
    robot: Robot,
) -> None:
    """Plan and optionally execute one unified pick-up and handover."""
    create_support_surface(sim)
    obj = create_handover_object(sim, args)
    sim.prepare()
    settle_object(sim, obj, step=0)
    clone_local_pose_from_first_env(obj)
    obj.clear_dynamics()
    publish_tutorial_scene(sim, args)
    object_semantics = create_antipodal_semantics(obj, label="handover")
    motion_gen = create_toppra_motion_generator(
        robot,
        planner=getattr(args, "planner", "trapezoidal"),
    )

    is_horizontal = bool(getattr(args, "is_horizontal", False))
    close_qpos = HORIZONTAL_HAND_CLOSE_QPOS if is_horizontal else HAND_CLOSE_QPOS
    left_open, left_close = get_hand_open_close_qpos(
        robot, hand_control_part="left_eef", close_qpos=close_qpos
    )
    right_open, right_close = get_hand_open_close_qpos(
        robot, hand_control_part="right_eef", close_qpos=close_qpos
    )

    up = directions = None
    pickup_tolerance = 25.0 if is_horizontal else None
    side_receive = is_horizontal and args.robot == "ur5" and not sim.is_newton_backend
    if side_receive:
        # A near-vertical pickup limits twist before the receiver closes.
        # Cover both arms across the stick's different resting faces.
        pickup_tolerance = 8.0
        directions = ((0.0, 0.0, -1.0), *_approach_ring(4, 70), *_approach_ring(8, 50))
    elif (
        not is_horizontal
        and args.robot in ("ur5", "franka")
        and not sim.is_newton_backend
    ):
        # Both hands approach the upright can 30 degrees below horizontal.
        up = (0.0, 1.0, 0.0)
        directions = _approach_ring(8, 30)
    handover_options = HandOverOptions(
        pre_grasp_distance=HANDOVER_PRE_GRASP_DISTANCE,
        lift_height=HANDOVER_LIFT_HEIGHT,
        hand_interp_steps=HANDOVER_HAND_INTERP_STEPS,
        pickup_approach_tolerance_deg=pickup_tolerance,
    )
    generators = {
        side
        + "_eef": create_parallel_jaw_grasp_pose_generator(
            hand_commands=commands,
            robot=robot,
            arm_control_part=side + "_arm",
            n_sample=args.n_sample,
            force_refresh=args.force_reannotate,
            tcp_symmetry=getattr(args, "tcp_symmetry", "z_roll_180"),
            approach_direction_samples=getattr(args, "grasp_approach_samples", 4),
            validation_support_up_axis=up,
            validation_approach_directions=directions,
            gripper_data=(
                HORIZONTAL_GRIPPER_MODEL if is_horizontal else HANDOVER_GRIPPER_MODEL
            ),
        )
        for side, commands in (
            ("left", (left_open, left_close)),
            ("right", (right_open, right_close)),
        )
    }
    if side_receive:
        # Leave room in the candidate pool for both ends. The central 20%
        # of the stick is unavailable to either hand during the exchange.
        for generator in generators.values():
            generator.validated_labels.algorithm.update(
                angle_weight=0.95, center_weight=0.05
            )
    engine = create_simulation_atomic_skill_engine(
        motion_generator=motion_gen,
        scene_entities=(obj,),
        control_profiles={
            "left_eef": ControlPartCommandProfile.joint_positions(
                open=left_open,
                grasp=left_close,
            ),
            "right_eef": ControlPartCommandProfile.joint_positions(
                open=right_open,
                grasp=right_close,
            ),
        },
        grasp_pose_generators=generators,
    )
    wait_for_user = prepare_tutorial_scene(
        sim, args, "Inspect the scene, then press Enter to plan the handover..."
    )
    # Let the object settle before measuring its support height.
    for _ in range(50):
        sim.update(step=10)
    final_pose = torch.eye(4, dtype=torch.float32)
    final_pose[:3, 3] = torch.as_tensor(FINAL_OBJECT_XYZ)
    if is_horizontal or sim.is_newton_backend:
        # Release close to the support to avoid bouncing off the table.
        settled_z = obj.get_local_pose(to_matrix=True)[0, 2, 3].item()
        final_pose[2, 3] = settled_z + (
            HORIZONTAL_RELEASE_CLEARANCE
            if is_horizontal and not side_receive
            else 0.004
        )
    compiled = _compile_demo(
        engine,
        args,
        (
            engine.make_invocation(
                "hand_over",
                HandOverGoal(object_semantics, target_pose=final_pose),
                control_parts={
                    "source": {
                        "motion": "left_arm",
                        "grasp": "left_eef",
                    },
                    "destination": {
                        "motion": "right_arm",
                        "grasp": "right_eef",
                    },
                },
                motion_policy=MotionPolicy(
                    strategy="motion_gen",
                    sample_count=HANDOVER_SAMPLE_INTERVAL,
                ),
                skill_options=handover_options,
            ),
        ),
        engine.initial_context(
            control_dt=sim.sim_config.physics_dt,
            affordance_sampling=create_affordance_sampling_context(args),
        ),
    )
    log_affordance_branch_diagnostics(compiled.skill_plans[0])
    success = compiled.plan_success
    traj = compiled.trajectory.positions

    if not success.all():
        raise RuntimeError(f"HandOver planning failed: {success.tolist()}")

    if args.diagnose_plan:
        logger.log_info(f"Planned full trajectory with {traj.shape[1]} waypoints.")
        return

    if wait_for_user:
        sim.wait_for_input("Press Enter to execute the handover...")

    replay_trajectory(
        sim,
        robot,
        compiled.trajectory,
        args,
        video_prefix="handover_auto_play",
        hold_steps=0,
        look_at=HANDOVER_RECORD_LOOK_AT,
        compiled=compiled,
    )
    if wait_for_user:
        sim.wait_for_input("Press Enter to exit the simulation...")


def run(args: argparse.Namespace) -> None:
    """Run the dual-arm handover demo.

    Args:
        args: Resolved standalone or configured host arguments.
    """
    with sample_simulation(
        args,
        arena_space=3.0,
        # Match physical label validation during the loaded stick transfer.
        default_num_substeps=(
            32
            if getattr(args, "is_horizontal", False)
            and args.robot == "ur5"
            and args.physics == "default"
            else None
        ),
    ) as sim:
        _simulate(sim, args)


def _simulate(sim: SimulationManager, args: argparse.Namespace) -> None:
    robot = create_dual_robot(
        sim, args.robot, is_horizontal=bool(getattr(args, "is_horizontal", False))
    )
    run_handover_demo(args, sim, robot)
    serve_tutorial_scene(sim, args)


def main() -> None:
    """Run the standalone example with its original arguments."""
    run(parse_arguments())


if __name__ == "__main__":
    main()


__all__: list[str] = []
