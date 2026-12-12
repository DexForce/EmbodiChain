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

"""Demonstrate dual-arm coordinated pickment with selectable object meshes.

The two selected arms pinch opposite sides of one object, lift it together, and
move the object to an object-centric target pose while both grippers stay closed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from embodichain.lab.sim import SimulationManager
from embodichain.data import get_data_path
from embodichain.lab.sim.atomic_skills import (
    AtomicSkillEngine,
    ControlPartCommandProfile,
    CoordinatedPickGoal,
    CoordinatedPickmentOptions,
    MotionPolicy,
    HeldObjectState,
    TaskState,
)
from embodichain.lab.sim.cfg import RigidObjectCfg
from embodichain.lab.sim.objects import RigidObject, Robot
from embodichain.lab.sim.sensors import ContactSensor, ContactSensorCfg
from embodichain.lab.sim.shapes import MeshCfg, MeshCollisionCfg
from embodichain.utils import logger
from embodichain.utils.math import matrix_from_euler, pose_inv
from examples.sim.atomic_skill.scenario import (
    add_dual_tutorial_robot,
    add_support_surface,
    compute_world_bounds,
    get_local_vertices,
    log_skill_plan,
    resolve_cached_data_path,
    rotate_pose_about_world_z,
    settle_object,
)
from examples.sim.atomic_skill.support import (
    _compile_demo,
    TutorialRobot,
    broadcast_pose_batch,
    clone_local_pose_from_first_env,
    create_antipodal_semantics,
    create_parallel_jaw_grasp_pose_generator,
    create_toppra_motion_generator,
    create_tutorial_argument_parser,
    create_tutorial_rigid_body_physics,
    create_tutorial_simulation,
    draw_axis_marker,
    format_tensor,
    get_hand_open_close_qpos,
    prepare_tutorial_scene,
    replay_trajectory,
    run_tutorial,
    start_auto_play_recording,
    stop_auto_play_recording,
)

PICKMENT_ASSET_ROOT = "CoordinatedPlacementAndPickment"
GRIPPER_TCP_Z = 0.121
SUPPORT_SURFACE_Z = 0.55
SUPPORT_SURFACE_SIZE = (0.7, 1.20, 0.02)
SUPPORT_SURFACE_CENTER = (
    0.0,
    0.0,
    SUPPORT_SURFACE_Z - 0.5 * SUPPORT_SURFACE_SIZE[2],
)
PICKMENT_RECORD_LOOK_AT = (
    (-0.25, 0.02, 2.5),
    (0.0, 0.02, 0.75),
    (0.0, 0.0, 1.0),
)


@dataclass(frozen=True)
class PickmentObjectPreset:
    """Configuration for an object used by the coordinated pickment demo."""

    label: str
    mesh_path: str
    init_xy: tuple[float, float]
    init_rot: tuple[float, float, float]
    surface_clearance: float
    body_scale: tuple[float, float, float]
    target_translation: tuple[float, float, float]
    target_world_yaw_deg: float
    hand_close_qpos: float


OBJECT_PRESETS = {
    "pencil": PickmentObjectPreset(
        label="pencil",
        mesh_path=f"{PICKMENT_ASSET_ROOT}/pencil.glb",
        init_xy=(-0.02, 0.02),
        # Rotate the imported pencil from its default upright orientation to a supported pose.
        init_rot=(90.0, 0.0, 0.0),
        surface_clearance=0.008,
        body_scale=(2.0, 2.0, 2.0),
        target_translation=(0.22, -0.04, 0.16),
        target_world_yaw_deg=0.0,
        hand_close_qpos=0.026,
    ),
    "pot": PickmentObjectPreset(
        label="pot",
        mesh_path=f"{PICKMENT_ASSET_ROOT}/pot.glb",
        init_xy=(-0.02, 0.02),
        init_rot=(-90.0, 90.0, 0.0),
        surface_clearance=0.008,
        body_scale=(2.0, 2.0, 2.0),
        target_translation=(-0.12, -0.03, 0.12),
        target_world_yaw_deg=0.0,
        hand_close_qpos=0.026,
    ),
    "water_basin": PickmentObjectPreset(
        label="water_basin",
        mesh_path=get_data_path("WaterBasin/water_basin.glb"),
        init_xy=(0.0, 0.02),
        init_rot=(0.0, 0.0, 0.0),
        surface_clearance=0.008,
        body_scale=(1.0, 1.0, 1.0),
        target_translation=(-0.12, -0.03, 0.12),
        target_world_yaw_deg=0.0,
        hand_close_qpos=0.026,
    ),
    "plastic_tray": PickmentObjectPreset(
        label="plastic_tray",
        mesh_path=get_data_path("PlasticTray/plastic_tray.glb"),
        init_xy=(-0.02, 0.02),
        # The GLB is Y-up. Map its long X axis to world Y between the arms
        # and its open side to world Z before computing support clearance.
        init_rot=(90.0, 90.0, 0.0),
        surface_clearance=0.008,
        body_scale=(1.0, 1.0, 1.0),
        target_translation=(-0.12, -0.03, 0.12),
        target_world_yaw_deg=0.0,
        hand_close_qpos=0.026,
    ),
}
PICKMENT_SAMPLE_INTERVAL = 96
PICKMENT_OBJECT_MOTION_KEYFRAMES = 6
PICKMENT_PRE_GRASP_DISTANCE = 0.11
PICKMENT_LIFT_HEIGHT = 0.10
PICKMENT_HAND_INTERP_STEPS = 10
PICKMENT_HOLD_STEPS = 4
ROBOTIQ_2F_140_CLOSE_QPOS = 0.7
# Calibrated for the plastic tray and UR5/DH PGI one-way contact.
DEXUNI_TRAY_CLOSE_QPOS = 0.023
TRAJECTORY_SIM_STEPS = 4


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for the demo."""
    parser = create_tutorial_argument_parser(
        "Dual-arm coordinated pickment demo",
        features=(
            "debug_state",
            "diagnose_plan",
            "grasp_sampling",
            "headless_play",
            "visualize_axes",
        ),
        default_renderer="hybrid",
    )
    parser.add_argument(
        "--object",
        choices=sorted(OBJECT_PRESETS),
        default="plastic_tray",
        help="Object mesh to grasp in the coordinated pickment demo.",
    )
    parser.add_argument(
        "--solver",
        choices=("pytorch", "ur"),
        default=None,
        help="IK solver for the UR dual-arm fixture.",
    )
    parser.add_argument(
        "--hand_interp_steps",
        type=int,
        default=None,
        help="Samples for simultaneous gripper closure.",
    )
    parser.add_argument(
        "--sample_count",
        type=int,
        default=None,
        help="Pickup motion samples; increase for slower physical playback.",
    )
    parser.add_argument(
        "--resume_held",
        action="store_true",
        help="After pickup, observe the existing dual hold and continue through two waypoints.",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="Release after resumed transport; requires --resume_held.",
    )
    args = parser.parse_args()
    tray = args.robot == "ur5" and args.object == "plastic_tray"
    # The tray needs both jaws to settle before the lift starts.
    if args.solver is None:
        args.solver = "ur" if tray else "pytorch"
    if args.hand_interp_steps is None:
        args.hand_interp_steps = 60 if tray else PICKMENT_HAND_INTERP_STEPS
    if args.sample_count is None:
        args.sample_count = 600 if tray else PICKMENT_SAMPLE_INTERVAL
    return args


def create_dual_robot(
    sim: SimulationManager,
    robot_type: TutorialRobot,
    *,
    newton_gripper_friction: float | None = None,
    solver: Literal["pytorch", "ur"] = "pytorch",
) -> Robot:
    """Create the selected dual-arm robot with its matching grippers.

    Args:
        sim: Simulation manager owning the fixture.
        robot_type: Robot preset family.
        solver: Existing PyTorch or analytic UR IK backend for UR arms.

    Returns:
        The declared dual-arm robot.
    """
    return add_dual_tutorial_robot(
        sim,
        robot_type=robot_type,
        uid=f"Dual{robot_type.title()}CoordinatedPickment",
        urdf_name=f"dual_{robot_type}_coordinated_pickment",
        tcp_z=GRIPPER_TCP_Z,
        solver=solver,
        newton_gripper_friction=newton_gripper_friction,
    )


def create_support_surface(sim: SimulationManager) -> RigidObject:
    """Create a compact support slab under the staged object."""
    return add_support_surface(
        sim,
        size=SUPPORT_SURFACE_SIZE,
        center=SUPPORT_SURFACE_CENTER,
    )


def create_pickment_object(
    sim: SimulationManager,
    preset: PickmentObjectPreset,
) -> RigidObject:
    """Create the selected object mesh on the support surface."""
    obj = sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid=preset.label,
            shape=MeshCfg(
                fpath=resolve_cached_data_path(preset.mesh_path),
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
            init_pos=[preset.init_xy[0], preset.init_xy[1], SUPPORT_SURFACE_Z],
            init_rot=list(preset.init_rot),
            body_scale=preset.body_scale,
        )
    )
    sim.prepare()
    obj.cfg.init_pos = compute_supported_init_pos(obj, preset)
    obj.reset()
    return obj


def compute_supported_init_pos(
    obj: RigidObject,
    preset: PickmentObjectPreset,
) -> tuple[float, float, float]:
    """Place an object so its rotated mesh bottom sits on the support surface."""
    vertices = get_local_vertices(obj)
    rot = torch.as_tensor(preset.init_rot, dtype=torch.float32, device=vertices.device)
    rot = rot.unsqueeze(0) * torch.pi / 180.0
    upright_rot = matrix_from_euler(rot, "XYZ")[0]
    rotated_vertices = vertices @ upright_rot.T
    bottom_z = rotated_vertices[:, 2].min().item()
    z = SUPPORT_SURFACE_Z + preset.surface_clearance - bottom_z
    return (preset.init_xy[0], preset.init_xy[1], z)


def compute_left_to_right_arm_direction(
    robot: Robot,
    device: torch.device | str,
) -> torch.Tensor:
    """World-frame unit direction from the left arm base to the right arm base.

    The affordance sampler projects the object mesh onto this direction to split
    it into left/right grasp regions, so it must share the frame of the object
    pose (the local arena frame). Reading the two arm base links keeps the
    direction correct regardless of the arms' joint configuration.

    Args:
        robot: Dual-arm robot whose arms define the left/right sides.
        device: Device on which the returned direction should live.

    Returns:
        A normalized ``(3,)`` direction vector.
    """
    left_root = robot.cfg.solver_cfg["left_arm"].root_link_name
    right_root = robot.cfg.solver_cfg["right_arm"].root_link_name
    left_base = robot.get_link_pose(link_name=left_root, env_ids=[0], to_matrix=True)[
        0, :3, 3
    ]
    right_base = robot.get_link_pose(link_name=right_root, env_ids=[0], to_matrix=True)[
        0, :3, 3
    ]
    direction = (right_base - left_base).to(device=device, dtype=torch.float32)
    return direction / direction.norm().clamp_min(1e-6)


def build_object_target_pose(
    object_pose: torch.Tensor,
    object_vertices: torch.Tensor,
    preset: PickmentObjectPreset,
    device: torch.device,
) -> torch.Tensor:
    """Build the target pose for the whole object."""
    pose = rotate_pose_about_world_z(
        object_pose.clone().to(device=device, dtype=torch.float32),
        preset.target_world_yaw_deg,
    )
    pose[:3, 3] += torch.tensor(
        preset.target_translation, dtype=torch.float32, device=device
    )
    bottom_z = compute_world_bounds(pose, object_vertices)[0][2]
    pose[2, 3] += SUPPORT_SURFACE_Z + preset.surface_clearance + 0.10 - bottom_z
    return pose


def log_scene_targets(
    object_label: str,
    object_pose: torch.Tensor,
    target_pose: torch.Tensor,
) -> None:
    """Log compact object and target positions."""
    logger.log_info(
        "pickment scene: "
        f"object={object_label}, "
        f"object_origin={format_tensor(object_pose[:3, 3])}, "
        f"target_origin={format_tensor(target_pose[:3, 3])}"
    )


def draw_pickment_target_axes(
    sim: SimulationManager,
    object_target_pose: torch.Tensor,
    num_envs: int,
) -> None:
    """Draw the semantic axis for the target object pose.

    Left/right grasp poses are sampled inside the action from the antipodal
    affordance, so only the object-centric target axis is drawn ahead of
    planning.
    """
    draw_axis_marker(
        sim,
        "coordinated_pickment_object_target_axis",
        broadcast_pose_batch(object_target_pose, num_envs=num_envs),
        axis_len=0.12,
        axis_size=0.005,
    )


def log_execution_state(
    robot: Robot,
    obj: RigidObject,
    step_idx: int,
    total_steps: int,
) -> None:
    """Log hand and object state during execution."""
    object_pose = obj.get_local_pose(to_matrix=True)
    left_hand = robot.get_qpos(name="left_eef")
    right_hand = robot.get_qpos(name="right_eef")
    logger.log_info(
        f"step={step_idx}/{total_steps - 1}, "
        f"left_hand={format_tensor(left_hand[0])}, "
        f"right_hand={format_tensor(right_hand[0])}, "
        f"{obj.uid}_pos={format_tensor(object_pose[0, :3, 3])}"
    )


def _hand_contact_paths(robot: Robot, sensor: ContactSensor) -> dict[str, set[str]]:
    """Resolve configured hand links, including mimic fingers and fixed pads."""
    sensor.update()
    assert robot.control_parts is not None
    parent_joints = {
        link: {joint.name for joint in robot.get_parent_joint_chain(link)}
        for link in robot.link_names
    }
    paths = {}
    for side in ("left", "right"):
        hand_joints = set(robot.control_parts[f"{side}_eef"])
        # Some fixtures command only the leader; the opposing finger follows
        # a URDF mimic joint and must also count as part of this hand.
        while True:
            followers = {
                robot.joint_names[child]
                for child, parent in zip(robot.mimic_ids, robot.mimic_parents)
                if robot.joint_names[parent] in hand_joints
            }
            if followers <= hand_joints:
                break
            hand_joints |= followers
        links = [link for link, chain in parent_joints.items() if chain & hand_joints]
        if not links:
            raise ValueError(f"No moving contact links for {side}_eef.")
        paths[side] = {
            info.path + "/" + info.link_name
            for actor_id in sensor.get_actor_ids(robot.uid, links)
            .cpu()
            .flatten()
            .tolist()
            for info in (sensor.get_actor_info(actor_id),)
        }
    return paths


def run_coordinated_pickment_demo(
    args: argparse.Namespace,
    sim: SimulationManager,
    robot: Robot,
) -> None:
    """Plan and optionally execute coordinated object pickment."""
    if args.resume_held and args.num_envs != 1:
        raise ValueError(
            "The observed shared-hold demonstration currently requires one environment."
        )
    if args.release and not args.resume_held:
        raise ValueError("--release requires --resume_held in this example.")
    preset = OBJECT_PRESETS[args.object]
    create_support_surface(sim)
    obj = create_pickment_object(sim, preset)
    settle_object(sim, obj, step=0)
    object_pose_batch = clone_local_pose_from_first_env(obj)
    obj.clear_dynamics()
    object_pose = object_pose_batch[0].to(device=sim.device, dtype=torch.float32)
    num_envs = object_pose_batch.shape[0]
    object_vertices = get_local_vertices(obj)
    object_semantics = create_antipodal_semantics(
        obj,
        label=preset.label,
    )
    left_to_right_arm_direction = compute_left_to_right_arm_direction(robot, sim.device)
    contact_sensor = (
        sim.add_sensor(
            ContactSensorCfg(
                uid="pickment_contacts",
                rigid_uid_list=[obj.uid],
                filter_need_both_actor=False,
                max_contacts_per_env=64,
            )
        )
        if args.resume_held
        else None
    )
    motion_gen = create_toppra_motion_generator(
        robot,
        planner=getattr(args, "planner", "trapezoidal"),
    )

    hand_close_qpos = (
        ROBOTIQ_2F_140_CLOSE_QPOS if args.robot == "ur10" else preset.hand_close_qpos
    )
    if (
        args.robot == "ur5"
        and args.object == "plastic_tray"
        and sim.physics.solver_type == "dexuni"
    ):
        hand_close_qpos = DEXUNI_TRAY_CLOSE_QPOS
    left_open, left_close = get_hand_open_close_qpos(
        robot,
        hand_control_part="left_eef",
        close_qpos=hand_close_qpos,
    )
    right_open, right_close = get_hand_open_close_qpos(
        robot,
        hand_control_part="right_eef",
        close_qpos=hand_close_qpos,
    )
    pickment_options = CoordinatedPickmentOptions(
        pre_grasp_distance=PICKMENT_PRE_GRASP_DISTANCE,
        lift_height=PICKMENT_LIFT_HEIGHT,
        hand_interp_steps=args.hand_interp_steps,
        hold_steps=PICKMENT_HOLD_STEPS,
        object_motion_keyframes=PICKMENT_OBJECT_MOTION_KEYFRAMES,
        left_to_right_arm_direction=left_to_right_arm_direction,
        middle_empty_ratio=0.7,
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
        )
        for side, commands in (
            ("left", (left_open, left_close)),
            ("right", (right_open, right_close)),
        )
    }
    engine = AtomicSkillEngine(
        motion_generator=motion_gen,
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
    target_pose = build_object_target_pose(
        object_pose,
        object_vertices,
        preset,
        sim.device,
    )
    log_scene_targets(preset.label, object_pose, target_pose)
    if not args.no_vis_eef_axis:
        draw_pickment_target_axes(sim, target_pose, num_envs=num_envs)

    pickment_target = CoordinatedPickGoal(
        semantics=object_semantics,
        object_target_pose=broadcast_pose_batch(target_pose, num_envs=num_envs),
        object_initial_pose=broadcast_pose_batch(object_pose, num_envs=num_envs),
    )

    wait_for_user = prepare_tutorial_scene(
        sim, args, "Inspect the scene, then press Enter to plan pickment..."
    )

    start_time = time.time()
    compiled = _compile_demo(
        engine,
        args,
        (
            engine.make_invocation(
                "coordinated_pickment",
                pickment_target,
                control_parts={
                    "left": {"motion": "left_arm", "grasp": "left_eef"},
                    "right": {"motion": "right_arm", "grasp": "right_eef"},
                },
                motion_policy=MotionPolicy(
                    strategy="motion_gen",
                    sample_count=args.sample_count,
                ),
                skill_options=pickment_options,
            ),
        ),
        engine.initial_context(control_dt=sim.sim_config.physics_dt),
    )
    success = compiled.plan_success
    traj = compiled.trajectory.positions
    logger.log_info(
        f"Plan coordinated pickment cost time: {time.time() - start_time:.2f} seconds"
    )
    if not success.all():
        raise RuntimeError("Failed to plan coordinated pickment trajectory.")
    joint_ids = list(range(robot.dof))
    log_skill_plan(
        robot,
        "coordinated_pickment",
        traj,
        joint_ids,
        {
            segment.name: segment.waypoint_count
            for segment in compiled.skill_plans[0].segments
        },
    )

    if args.diagnose_plan:
        return

    if wait_for_user:
        sim.wait_for_input("Press Enter to execute coordinated pickment...")

    def log_execution(step_idx: int, total_steps: int) -> None:
        if args.debug_state and (
            step_idx % max(1, total_steps // 10) == 0 or step_idx == total_steps - 1
        ):
            log_execution_state(robot, obj, step_idx, total_steps)

    if not args.resume_held:
        replay_trajectory(
            sim,
            robot,
            compiled.trajectory,
            args,
            video_prefix=f"coordinated_pickment_{args.object}_auto_play",
            hold_steps=0,
            trajectory_sim_steps=TRAJECTORY_SIM_STEPS,
            on_trajectory_step=log_execution,
            look_at=PICKMENT_RECORD_LOOK_AT,
        )
    else:
        observations: list[dict[str, object]] = []
        stage = "pickup"
        assert contact_sensor is not None
        hand_contact_paths = _hand_contact_paths(robot, contact_sensor)

        def contact_paths() -> list[str]:
            assert contact_sensor is not None
            contact_sensor.update()
            data = contact_sensor.get_data()
            ids = data["user_ids"][data["is_valid"]].detach().cpu().flatten().tolist()
            return sorted(
                {
                    info.path + ("/" + info.link_name if info.link_name else "")
                    for actor_id in ids
                    if actor_id >= 0
                    for info in (contact_sensor.get_actor_info(actor_id),)
                }
            )

        def observe(index: int, count: int) -> None:
            observations.append(
                {
                    "stage": stage,
                    "index": index,
                    "contact_actor_paths": contact_paths(),
                    "eef_poses": {
                        arm: robot.compute_fk(
                            robot.get_qpos(name=arm), name=arm, to_matrix=True
                        )
                        .detach()
                        .cpu()
                        .tolist()
                        for arm in ("left_arm", "right_arm")
                    },
                    "object_pose": obj.get_local_pose(to_matrix=True)
                    .detach()
                    .cpu()
                    .tolist(),
                    "left_hand_qpos": robot.get_qpos(name="left_eef")
                    .detach()
                    .cpu()
                    .tolist(),
                    "right_hand_qpos": robot.get_qpos(name="right_eef")
                    .detach()
                    .cpu()
                    .tolist(),
                }
            )

        recording = start_auto_play_recording(
            sim, args, "coordinated_pickment_resume", look_at=PICKMENT_RECORD_LOOK_AT
        )
        try:
            replay_trajectory(
                sim,
                robot,
                compiled.trajectory,
                args,
                video_prefix="",
                record=False,
                hold_steps=50,
                on_trajectory_step=observe,
            )
            # Acquire one measured relation per hand after physical pickup.
            # These seed the observed input hold; continuation never re-samples
            # grasps or re-estimates either attachment transform.
            held_pose = obj.get_local_pose(to_matrix=True).clone()
            initial_bottom = compute_world_bounds(object_pose, object_vertices)[0][2]
            held_bottom = compute_world_bounds(held_pose[0], object_vertices)[0][2]
            if float(held_bottom - initial_bottom) < 0.04:
                raise RuntimeError(
                    "Object was not lifted; refusing to assert a shared hold."
                )
            acquisition_contacts = sorted(
                set(contact_paths()).union(
                    *(row["contact_actor_paths"] for row in observations[-20:])
                )
            )
            logger.log_info(
                f"Acquisition bottom: initial={float(initial_bottom):.6f}, held={float(held_bottom):.6f}; recent contacts={acquisition_contacts}"
            )
            if not all(
                hand_contact_paths[side].intersection(acquisition_contacts)
                for side in ("left", "right")
            ):
                raise RuntimeError(
                    f"Shared hold lacks bilateral gripper contacts: {acquisition_contacts}"
                )
            held_states = {}
            for arm in ("left_arm", "right_arm"):
                eef = robot.compute_fk(
                    robot.get_qpos(name=arm), name=arm, to_matrix=True
                )
                held_states[arm] = HeldObjectState(
                    object_semantics, pose_inv(held_pose) @ eef, eef
                )
            held_task = TaskState(
                batch_size=num_envs, device=sim.device, held_objects=held_states
            )
            waypoints = held_pose[:, None].repeat(1, 2, 1, 1)
            waypoints[:, 0, 2, 3] += 0.03
            waypoints[:, 1, 0, 3] += 0.04
            if args.release:
                waypoints[:, 1, 2, 3] += SUPPORT_SURFACE_Z + 0.008 - held_bottom
            resumed = engine.compile(
                (
                    engine.make_invocation(
                        "coordinated_pickment",
                        CoordinatedPickGoal(
                            object_semantics, waypoints, resume_held=True
                        ),
                        control_parts={
                            "left": {"motion": "left_arm", "grasp": "left_eef"},
                            "right": {"motion": "right_arm", "grasp": "right_eef"},
                        },
                        motion_policy=MotionPolicy(
                            strategy="ik_interp", sample_count=240
                        ),
                        skill_options=replace(
                            pickment_options,
                            release=args.release,
                            release_steps=30,
                            retreat_steps=40,
                        ),
                    ),
                ),
                engine.initial_context(
                    task=held_task, control_dt=sim.sim_config.physics_dt
                ),
            )
            if not resumed.plan_success.all():
                raise RuntimeError(
                    f"Resumed planning failed: {resumed.plan_success.tolist()}"
                )
            stage = "resume_release" if args.release else "resume_hold"
            replay_trajectory(
                sim,
                robot,
                resumed.trajectory,
                args,
                video_prefix="",
                record=False,
                hold_steps=50,
                on_trajectory_step=observe,
            )
            final_pose = obj.get_local_pose(to_matrix=True)
            error_mm = (final_pose[:, :3, 3] - waypoints[:, -1, :3, 3]) * 1000
            report = {
                "physics": args.physics,
                "renderer": args.renderer,
                "control_dt": sim.sim_config.physics_dt,
                "pickup_plan_success": compiled.plan_success.detach().cpu().tolist(),
                "resume_plan_success": resumed.plan_success.detach().cpu().tolist(),
                "resume_segments": [
                    {"name": segment.name, "start": segment.start, "stop": segment.stop}
                    for segment in resumed.skill_plans[0].segments
                ],
                "acquisition_contact_actor_paths": acquisition_contacts,
                "configured_hand_contact_paths": {
                    side: sorted(paths) for side, paths in hand_contact_paths.items()
                },
                "held_input_source": "Measured object pose and robot FK after physical pickup; no attachment or object teleport during playback.",
                "input_object_to_eef": {
                    key: held.object_to_eef.detach().cpu().tolist()
                    for key, held in held_states.items()
                },
                "target_object_pose": waypoints[:, -1].detach().cpu().tolist(),
                "final_object_pose": final_pose.detach().cpu().tolist(),
                "position_error_xyz_mm": error_mm.detach().cpu().tolist(),
                "release": args.release,
                "observations": observations,
            }
            if args.auto_play_video_path:
                Path(args.auto_play_video_path).with_suffix(".json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
            logger.log_info(
                f"Completed {stage} with final XYZ offset from the last waypoint "
                f"of {report['position_error_xyz_mm']} mm."
            )
        except Exception as exc:
            if args.auto_play_video_path:
                Path(args.auto_play_video_path).with_suffix(".json").write_text(
                    json.dumps(
                        {
                            "status": "failed",
                            "error": str(exc),
                            "physics": args.physics,
                            "renderer": args.renderer,
                            "observations": observations,
                        },
                        indent=2,
                    )
                    + "\n"
                )
            raise
        finally:
            stop_auto_play_recording(sim, recording)
    if wait_for_user:
        sim.wait_for_input("Press Enter to exit the simulation...")


def main() -> None:
    """Run the coordinated pickment demo."""
    args = parse_arguments()
    sim = create_tutorial_simulation(
        args,
        arena_space=3.0,
        newton_solver_options=(
            {
                "vbd_options": {"rigid_contact_history": True},
                "collision_options": {"contact_matching": "latest"},
            }
            if args.physics == "newton"
            and args.robot == "ur5"
            and args.object == "plastic_tray"
            else None
        ),
    )
    use_vbd_grasp = (
        args.robot == "ur5"
        and args.object == "plastic_tray"
        and sim.physics.solver_type == "dexuni"
    )
    robot = create_dual_robot(
        sim,
        args.robot,
        solver=args.solver,
        newton_gripper_friction=4.0 if use_vbd_grasp else None,
    )
    run_coordinated_pickment_demo(args, sim, robot)


if __name__ == "__main__":
    run_tutorial(main)
