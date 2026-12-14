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

"""Demonstrate OpenDoor with automatic handle-to-hinge resolution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import math

import torch

from embodichain.data import get_data_path
from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.atomic_skills import (
    AtomicSkillEngine,
    ControlPartCommandProfile,
    MotionPolicy,
    ObjectSemantics,
    ObservedArticulationJointState,
    OpenDoorAffordance,
    OpenDoorGoal,
    OpenDoorOptions,
    SceneSnapshot,
)
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    RigidBodyPhysicsCfg,
)
from embodichain.lab.sim.objects import Articulation
from embodichain.utils import logger
from examples.sim.atomic_skill.support import (
    add_ur5_gripper_robot,
    configure_newton_link_contacts,
    create_affordance_sampling_context,
    create_parallel_jaw_grasp_pose_generator,
    create_toppra_motion_generator,
    create_tutorial_argument_parser,
    create_tutorial_simulation,
    draw_axis_marker,
    get_hand_open_close_qpos,
    log_affordance_branch_diagnostics,
    parse_affordance_sampling_arguments,
    prepare_tutorial_scene,
    replay_trajectory,
    _compile_demo,
    run_tutorial,
)

MICROWAVE_ASSET = "Microwave/microwave.urdf"
HANDLE_LINK_NAME = "handle_link"
MICROWAVE_SCENE_ENTITY_ID = "microwave"
MICROWAVE_POSITION = (-1.0, 0.20, 0.4)
MICROWAVE_ORIENTATION = (0.0, 0.0, 90.0)  # degrees
HANDLE_SCENE_ENTITY_ID = "microwave-door-handle"
TRAJECTORY_SAMPLE_COUNT = 300
HAND_INTERP_STEPS = 30
POST_TRAJECTORY_STEPS = 240


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for the door-opening tutorial."""
    parser = create_tutorial_argument_parser(
        "Grasp a microwave handle and open its door with OpenDoor.",
        features=("affordance_sampling", "grasp_sampling", "visualize_axes"),
    )
    parser.add_argument(
        "--sample_handle_grasps",
        action="store_true",
        help="Use the antipodal label cache instead of the mounted handle grasps.",
    )
    parser.add_argument(
        "--open_angle",
        type=float,
        default=math.radians(60.0),
        help="Desired absolute hinge opening in radians (default: 60 degrees).",
    )
    parser.add_argument(
        "--initial_angle",
        type=float,
        default=None,
        help="Optional initial hinge angle in radians, staged before planning.",
    )
    parser.add_argument("--approach_distance", type=float, default=0.10)
    parser.add_argument("--retract_distance", type=float, default=0.10)
    parser.add_argument("--door_waypoint_count", type=int, default=50)
    parser.add_argument(
        "--sample_count",
        type=int,
        default=TRAJECTORY_SAMPLE_COUNT,
        help="Minimum motion samples; increase to slow difficult hinge paths.",
    )
    return parse_affordance_sampling_arguments(parser)


def create_microwave(sim: SimulationManager) -> Articulation:
    """Create the fixed-base microwave with an unactuated door hinge."""
    microwave_cfg = ArticulationCfg(
        uid="microwave",
        fpath=get_data_path(MICROWAVE_ASSET),
        asset_physics_mode="overlay",
        root_props=ArticulationRootPropertiesCfg(fixed_base=True),
        init_pos=MICROWAVE_POSITION,
        init_rot=MICROWAVE_ORIENTATION,
        joint_drive_props=JointDrivePropertiesCfg(drive_type="none"),
        attrs=RigidBodyPhysicsCfg.from_dict(
            {"material_props": {"static_friction": 1.0, "dynamic_friction": 1.0}}
        ),
    )
    configure_newton_link_contacts(
        sim,
        microwave_cfg,
        group_name="newton_handle_contacts",
        link_names_expr=[HANDLE_LINK_NAME],
    )
    microwave = sim.add_articulation(cfg=microwave_cfg)
    sim.update(step=10)
    return microwave


def create_door_handle_semantics(microwave: Articulation) -> ObjectSemantics:
    """Resolve the parent door hinge from ``handle_link``.

    For ``Microwave/microwave.urdf``, ``OpenDoorAffordance`` traverses the
    fixed ``door_handle_fixed_joint`` and resolves ``door_hinge``.
    """
    affordance = OpenDoorAffordance.from_articulation(
        microwave,
        HANDLE_LINK_NAME,
    )
    logger.log_info(
        f"OpenDoor resolved parent revolute joint {affordance.joint_name!r} "
        f"from handle link {HANDLE_LINK_NAME!r}."
    )
    return ObjectSemantics(
        label="microwave_door_handle",
        geometry={},
        entity_id=HANDLE_SCENE_ENTITY_ID,
        affordance=affordance,
    )


def run(args: argparse.Namespace) -> None:
    """Plan and replay a 60-degree microwave-door opening by default.

    Args:
        args: Resolved standalone or configured host arguments.
    """
    sim = create_tutorial_simulation(args)
    robot = add_ur5_gripper_robot(
        sim,
        init_qpos=[0.0, -1.57, 1.57, -3.14, -1.57, 0.0, 0.0, 0.0],
        tcp_point="grasp",
    )
    microwave = create_microwave(sim)
    hand_open, hand_close = get_hand_open_close_qpos(robot, close_qpos=0.04)
    semantics = create_door_handle_semantics(microwave)
    affordance = semantics.affordance
    assert isinstance(affordance, OpenDoorAffordance)
    assert affordance.joint_limits is not None
    lower_limit, upper_limit = affordance.joint_limits
    closed_position = lower_limit if affordance.opening_direction > 0 else upper_limit
    open_position = upper_limit if affordance.opening_direction > 0 else lower_limit
    open_fraction = (args.open_angle - closed_position) / (
        open_position - closed_position
    )
    hinge_joint_index = microwave.joint_names.index(affordance.joint_name)
    if getattr(args, "initial_angle", None) is not None:
        if (
            not math.isfinite(args.initial_angle)
            or not lower_limit <= args.initial_angle <= upper_limit
        ):
            raise ValueError("initial_angle must lie within the finite hinge limits.")
        # Fixture initialization only. Playback never writes the door state.
        initial_qpos = microwave.get_qpos(target=False).clone()
        initial_qpos[:, hinge_joint_index] = args.initial_angle
        microwave.set_qpos(initial_qpos, target=False)
        sim.update(step=10)
    handle_pose = microwave.get_link_pose(HANDLE_LINK_NAME, to_matrix=True)
    hinge_position = microwave.get_qpos(target=False)[
        :, hinge_joint_index : hinge_joint_index + 1
    ].clone()
    if not args.no_vis_eef_axis:
        draw_axis_marker(sim, "door_handle_link_pose", handle_pose)

    generators = {}
    handle_grasps = None
    if getattr(args, "sample_handle_grasps", False):
        generators["eef"] = create_parallel_jaw_grasp_pose_generator(
            hand_commands=(hand_open, hand_close),
            robot=robot,
            n_sample=args.n_sample,
            force_refresh=args.force_reannotate,
            tcp_symmetry=getattr(args, "tcp_symmetry", "z_roll_180"),
            approach_direction_samples=getattr(args, "grasp_approach_samples", 4),
        )
    else:
        # The 170 mm cylindrical grip runs along handle_link Z. Approach
        # along +Y with jaws closing along X, clear of both end brackets.
        handle_grasps = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ).repeat(3, 1, 1)
        handle_grasps[:, 2, 3] = torch.tensor([0.0, 0.02, -0.02])

    engine = AtomicSkillEngine(
        motion_generator=create_toppra_motion_generator(
            robot,
            planner=getattr(args, "planner", "trapezoidal"),
        ),
        control_profiles={
            "eef": ControlPartCommandProfile.joint_positions(
                open=hand_open,
                grasp=hand_close,
            )
        },
        grasp_pose_generators=generators,
    )
    wait_for_user = prepare_tutorial_scene(
        sim,
        args,
        "Inspect the microwave, then press Enter to plan OpenDoor...",
    )
    compiled = _compile_demo(
        engine,
        args,
        (
            engine.make_invocation(
                "open_door",
                OpenDoorGoal(
                    semantics,
                    handle_pose,
                    open_fraction=open_fraction,
                ),
                control_parts={"primary": {"motion": "arm", "grasp": "eef"}},
                motion_policy=MotionPolicy(
                    # Contact/path segments require exact Cartesian samples.
                    strategy="ik_interp",
                    sample_count=getattr(args, "sample_count", TRAJECTORY_SAMPLE_COUNT),
                ),
                skill_options=OpenDoorOptions(
                    handle_grasp_poses=handle_grasps,
                    hand_interp_steps=HAND_INTERP_STEPS,
                    door_waypoint_count=args.door_waypoint_count,
                    approach_distance=args.approach_distance,
                    retract_distance=args.retract_distance,
                ),
            ),
        ),
        context=engine.initial_context(
            scene=SceneSnapshot(
                timestamp=0.0,
                version=0,
                articulation_joints={
                    (
                        MICROWAVE_SCENE_ENTITY_ID,
                        affordance.joint_name,
                    ): ObservedArticulationJointState(hinge_position)
                },
            ),
            control_dt=sim.sim_config.physics_dt,
            affordance_sampling=create_affordance_sampling_context(args),
        ),
    )
    log_affordance_branch_diagnostics(compiled.skill_plans[0])
    if not compiled.plan_success.all():
        raise RuntimeError(
            f"OpenDoor planning failed: {compiled.plan_success.tolist()}"
        )

    focus_position = handle_pose[0, :3, 3].tolist()
    camera_position = [
        focus_position[0] + 0.4,
        focus_position[1] + 0.3,
        focus_position[2] + 1.5,
    ]
    if wait_for_user:
        sim.wait_for_input("Press Enter to replay OpenDoor...")
    measured_hinge: list[list[float]] = []

    def observe_hinge(index: int, count: int) -> None:
        if not args.auto_play_video_path:
            return
        measured_hinge.append(
            microwave.get_qpos(target=False)[:, hinge_joint_index]
            .detach()
            .cpu()
            .tolist()
        )

    replay_trajectory(
        sim,
        robot,
        compiled.trajectory,
        args,
        video_prefix="open_door_auto_play",
        hold_steps=POST_TRAJECTORY_STEPS,
        look_at=[camera_position, focus_position, [0.0, 0.0, 1.0]],
        compiled=compiled,
        on_trajectory_step=observe_hinge,
    )
    report = {
        "initial_hinge_rad": hinge_position[:, 0].detach().cpu().tolist(),
        "target_hinge_rad": args.open_angle,
        "final_hinge_rad": microwave.get_qpos(target=False)[:, hinge_joint_index]
        .detach()
        .cpu()
        .tolist(),
        "measured_hinge_rad": measured_hinge,
        "plan_success": compiled.plan_success.detach().cpu().tolist(),
        "physics": args.physics,
        "renderer": args.renderer,
        "control_dt": sim.sim_config.physics_dt,
        "trajectory_duration_s": compiled.trajectory.duration.detach().cpu().tolist(),
    }
    logger.log_info(
        f"OpenDoor hinge moved from {report['initial_hinge_rad']} to "
        f"{report['final_hinge_rad']} rad (target {args.open_angle} rad)."
    )
    if args.auto_play_video_path:
        Path(args.auto_play_video_path).with_suffix(".hinge.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
    if wait_for_user:
        sim.wait_for_input("Press Enter to exit the simulation...")


def main() -> None:
    """Run the standalone example with its original arguments."""
    run(parse_arguments())


if __name__ == "__main__":
    run_tutorial(main)


__all__: list[str] = []
