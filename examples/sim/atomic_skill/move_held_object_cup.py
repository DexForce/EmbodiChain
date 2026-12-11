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

"""Demonstrate moving a held object to an object-centric target pose."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import trimesh

from embodichain.data import get_data_path
from embodichain.lab.sim.atomic_skills import (
    ControlPartCommandProfile,
    create_simulation_atomic_skill_engine,
    EndEffectorPoseGoal,
    GraspGoal,
    HeldObjectPoseGoal,
    MotionPolicy,
    PickUpOptions,
)
from embodichain.lab.sim.cfg import RigidObjectCfg
from embodichain.lab.sim.objects import RigidObject
from embodichain.lab.sim.shapes import MeshCfg, MeshCollisionCfg
from embodichain.utils import logger
from examples.sim.atomic_skill.support import (
    _compile_demo,
    DEFAULT_GRIPPER_CLOSE_QPOS,
    add_tutorial_robot,
    broadcast_pose_batch,
    clone_local_pose_from_first_env,
    create_antipodal_semantics,
    create_curobo_motion_generator,
    create_parallel_jaw_grasp_pose_generator,
    create_tutorial_argument_parser,
    create_tutorial_rigid_body_physics,
    create_tutorial_simulation,
    draw_axis_marker,
    get_hand_open_close_qpos,
    make_clear_dynamics_callback,
    make_eef_pose_at,
    prepare_tutorial_scene,
    replay_trajectory,
    run_tutorial,
)
from examples.sim.atomic_skill.support import (
    compute_pick_close_end_step,
    initialize_benchmark_simulation,
    make_eef_pose_at,
)

OBJECT_MESH_PATH = "PaperCup/paper_cup.ply"
OBJECT_XY = (-0.42, -0.08)
OBJECT_INITIAL_Z = 0.05
MOVE_SAMPLE_INTERVAL = 60
PICK_SAMPLE_INTERVAL = 120
MOVE_HELD_OBJECT_SAMPLE_INTERVAL = 120
HAND_INTERP_STEPS = 12
POST_TRAJECTORY_STEPS = 240
# Candidate for this cup and UR5/DH PGI; transport orientation remains unaligned.
DEXUNI_CUP_CLOSE_QPOS = 0.0115


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for the MoveHeldObject tutorial."""
    parser = create_tutorial_argument_parser(
        "Pick up a paper cup and move it by object pose.",
        features=("grasp_sampling", "visualize_axes"),
    )
    return parser.parse_args()


def create_pick_object(sim) -> RigidObject:
    """Create and settle the paper cup used by the tutorial."""
    mesh = trimesh.load_mesh(get_data_path(OBJECT_MESH_PATH), process=False)
    # Author cup proportions in the mesh; physical body scale must be uniform.
    mesh.apply_scale((0.75, 0.75, 1.0))
    obj = sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="paper_cup",
            shape=MeshCfg(
                vertices=mesh.vertices,
                triangles=mesh.faces,
                normals=mesh.vertex_normals,
                collision=MeshCollisionCfg(
                    approximation="convex_decomposition",
                    max_hulls=16,
                ),
            ),
            attrs=create_tutorial_rigid_body_physics(
                mass=0.01,
                dynamic_friction=0.97,
                static_friction=0.99,
                newton_contact=sim.is_newton_backend,
            ),
            init_pos=[*OBJECT_XY, OBJECT_INITIAL_Z],
        )
    )
    sim.prepare()
    sim.update(step=10)
    clone_local_pose_from_first_env(obj)
    obj.clear_dynamics()
    return obj


def make_object_target_pose(device: torch.device) -> torch.Tensor:
    """Build the desired final paper-cup pose in the object frame."""
    pose = torch.eye(4, dtype=torch.float32, device=device)
    pose[:3, :3] = torch.tensor(
        [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float32,
        device=device,
    )
    pose[:3, 3] = torch.tensor([-0.3, -0.3, 0.5], device=device)
    return pose


def main() -> None:
    """Plan MoveEndEffector -> PickUp -> MoveHeldObject."""
    args = parse_arguments()
    sim = create_tutorial_simulation(
        args,
        newton_solver_options=(
            {
                "vbd_options": {"rigid_contact_history": True},
                "collision_options": {"contact_matching": "latest"},
            }
            if args.physics == "newton" and args.robot == "ur5"
            else None
        ),
    )
    use_vbd_grasp = args.robot == "ur5" and sim.physics.solver_type == "dexuni"
    robot = add_tutorial_robot(
        sim,
        args.robot,
        newton_gripper_friction=4.0 if use_vbd_grasp else None,
    )
    obj = create_pick_object(sim)
    sim.prepare()
    motion_gen = create_curobo_motion_generator(
        robot,
        planner=getattr(args, "planner", "trapezoidal"),
    )
    hand_open, hand_close = get_hand_open_close_qpos(
        robot,
        close_qpos=(
            DEXUNI_CUP_CLOSE_QPOS if use_vbd_grasp else DEFAULT_GRIPPER_CLOSE_QPOS
        ),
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
            )
        },
    )
    semantics = create_antipodal_semantics(
        obj,
        label="paper_cup",
    )
    move_position = obj.get_local_pose(to_matrix=True)[0, :3, 3].clone()
    move_position[2] = 0.36
    num_envs = robot.get_qpos().shape[0]
    move_target = broadcast_pose_batch(make_eef_pose_at(robot, move_position), num_envs)
    object_target = broadcast_pose_batch(make_object_target_pose(sim.device), num_envs)
    if not args.no_vis_eef_axis:
        draw_axis_marker(sim, "move_held_object_target_axis", object_target)
    wait_for_user = prepare_tutorial_scene(
        sim, args, "Inspect the paper cup, then press Enter to plan..."
    )

    motion_mapping = {"primary": {"motion": "arm"}}
    manipulation_mapping = {"primary": {"motion": "arm", "grasp": "eef"}}
    compiled = _compile_demo(
        engine,
        args,
        (
            engine.make_invocation(
                "move_end_effector",
                EndEffectorPoseGoal(move_target),
                control_parts=motion_mapping,
                motion_policy=MotionPolicy(
                    strategy="motion_gen",
                    sample_count=MOVE_SAMPLE_INTERVAL,
                ),
            ),
            engine.make_invocation(
                "pick_up",
                GraspGoal(semantics),
                control_parts=manipulation_mapping,
                motion_policy=MotionPolicy(
                    strategy="motion_gen",
                    sample_count=PICK_SAMPLE_INTERVAL,
                ),
                skill_options=PickUpOptions(
                    pre_grasp_distance=0.15,
                    lift_height=0.16,
                    hand_interp_steps=HAND_INTERP_STEPS,
                ),
            ),
            engine.make_invocation(
                "move_held_object",
                HeldObjectPoseGoal(object_target),
                control_parts=manipulation_mapping,
                motion_policy=MotionPolicy(
                    strategy="motion_gen",
                    sample_count=MOVE_HELD_OBJECT_SAMPLE_INTERVAL,
                ),
            ),
        ),
        engine.initial_context(control_dt=sim.sim_config.physics_dt),
    )
    if not compiled.plan_success.all():
        logger.log_warning("Failed to plan MoveHeldObject demo trajectory.")
        return

    if wait_for_user:
        sim.wait_for_input("Press Enter to replay the MoveHeldObject demo...")
    clear_after_step = compiled.segment(1, "lift").start
    replay_trajectory(
        sim,
        robot,
        compiled.trajectory,
        args,
        video_prefix="move_held_object_auto_play",
        hold_steps=POST_TRAJECTORY_STEPS,
        on_trajectory_step=make_clear_dynamics_callback(obj, clear_after_step),
    )
    if wait_for_user:
        sim.wait_for_input("Press Enter to exit the simulation...")


if __name__ == "__main__":
    run_tutorial(main)


def initialize_simulation(args) -> "SimulationManager":
    """Create the tutorial simulation for interactive or benchmark runs."""
    return initialize_benchmark_simulation(args)


def create_robot(sim: "SimulationManager") -> "Robot":
    """Add the default MoveHeldObject tutorial robot."""
    robot = add_tutorial_robot(sim, "ur5")
    # DexSim binds body_data (and therefore get_qpos) only after prepare().
    sim.prepare()
    return robot


def make_pre_pick_eef_pose(robot: "Robot", position) -> "torch.Tensor":
    """Build the canonical top-down EEF pose at ``position``."""
    return make_eef_pose_at(robot, position)
