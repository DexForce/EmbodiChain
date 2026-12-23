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

"""Demonstrate PickUp on a cube with a configurable approach direction."""

from __future__ import annotations

import argparse

import numpy as np
import torch

from embodichain.lab.sim import SimulationManager, VisualMaterialCfg
from embodichain.lab.sim.atomic_skills import (
    ControlPartCommandProfile,
    create_simulation_atomic_skill_engine,
    GraspGoal,
    PickUpOptions,
    MotionPolicy,
)
from embodichain.lab.sim.cfg import RigidObjectCfg
from embodichain.lab.sim.objects import RigidObject, Robot
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.utils import logger
from examples.sim.atomic_skill.defaults import _add_gripper_args, _validate_gripper
from examples.sim.atomic_skill.support import (
    DEFAULT_GRIPPER_CLOSE_QPOS,
    DEXUNI_CUBE_CLOSE_QPOS,
    add_tutorial_robot,
    clone_local_pose_from_first_env,
    create_affordance_sampling_context,
    create_antipodal_semantics,
    create_curobo_motion_generator,
    create_parallel_jaw_grasp_pose_generator,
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
from examples.sim.atomic_skill.support import (
    compute_pick_close_end_step,
    initialize_benchmark_simulation,
)

OBJECT_SIZE = (0.05, 0.05, 0.05)
OBJECT_XY = (-0.42, -0.08)
PICK_SAMPLE_INTERVAL = 120
HAND_INTERP_STEPS = 12
POST_TRAJECTORY_STEPS = 240
APPROACH_DIRECTIONS = {
    "top": (0.0, 0.0, -1.0),
    "side": (0.0, 1.0, 0.0),
    "side_y": (0.0, -1.0, 0.0),
}


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for the PickUp tutorial."""
    parser = create_tutorial_argument_parser(
        "Demonstrate PickUp on a cube.",
        default_robot=None,
        features=("affordance_sampling", "grasp_sampling", "visualize_axes"),
    )
    _add_gripper_args(parser)
    parser.set_defaults(skill="pickup")
    parser.add_argument(
        "--approach", choices=[*APPROACH_DIRECTIONS, "custom"], default="top"
    )
    parser.add_argument("--custom_approach_direction", type=float, nargs=3)
    args = parse_affordance_sampling_arguments(parser)
    _validate_gripper(args)
    return args


def _so101_fixture(
    sim: SimulationManager,
) -> tuple[Robot, torch.Tensor, torch.Tensor, dict]:
    """Mount the follower jaw with its native TCP and benchmark finger dynamics."""
    from embodichain.data import get_data_path
    from embodichain.data.urdf import materialize_urdf_subtree
    from embodichain.extensions.robots import URRobotCfg
    from embodichain.robot_registry import resolve_gripper_defaults
    from embodichain.lab.sim.utility.gripper_geometry import (
        build_gripper_collision_geometry,
    )

    hand = resolve_gripper_defaults("SO101Follower")
    source = materialize_urdf_subtree(get_data_path(hand["fpath"]), hand["root_link"])
    mount = np.diag([-1.0, 1.0, -1.0, 1.0])
    names = hand["control_parts"]["eef"]
    opened, closed = (
        torch.tensor([hand["joint_commands"][key][j] for j in names], device=sim.device)
        for key in ("open", "grasp")
    )
    drives = {
        k: {"eef": v} for k, v in hand["joint_drive_props"].items() if k != "drive_type"
    }
    for key, value in (("stiffness", 5e4), ("damping", 5e3), ("max_effort", 1e6)):
        drives[key]["arm"] = value
    # Scale damping with stiffness as in the benchmark, with softer PhysX gains.
    stiffness = 15.0 if sim.is_newton_backend else 14.5
    drives["stiffness"]["eef"] = stiffness
    drives["damping"]["eef"] = stiffness / 10.0
    drives["max_effort"]["eef"] = 0.4 if sim.is_newton_backend else 1.3
    pad_attrs = {
        "mass_props": {"mass": 0.1, "recompute_inertia": True},
        "material_props": {"static_friction": 1.5, "dynamic_friction": 1.5},
    }
    if sim.is_newton_backend:
        pad_attrs["collision_props"] = {"condim": 4}
        pad_attrs["material_props"].update(
            solref=(-400000, -2000), torsional_friction=0.01
        )
    cfg = URRobotCfg.from_dict(
        {
            "robot_type": "ur5",
            "init_qpos": [0.0, -1.57, 1.57, -1.57, -1.57, 0.0, *opened.tolist()],
            "urdf_cfg": {
                "fname": "pickup_ur5_so101",
                "components": [
                    {
                        "component_type": "hand",
                        "urdf_path": str(source),
                        "transform": mount,
                    }
                ],
            },
            "control_parts": {"eef": names},
            "solver_cfg": {
                "arm": {"tcp": mount @ np.asarray(hand["default_root_from_tcp"])}
            },
            "joint_drive_props": drives,
            "link_attrs": {
                "finger_pads": {
                    "link_names_expr": hand["pad_links"],
                    "attrs": pad_attrs,
                }
            },
        }
    )
    return (
        sim.add_robot(cfg=cfg),
        opened,
        closed,
        dict(
            gripper_data=hand, collision_geometry=build_gripper_collision_geometry(hand)
        ),
    )


def create_pick_object(sim: SimulationManager, *, so101: bool = False) -> RigidObject:
    """Create a settled cube for antipodal grasp planning."""
    size = (0.025,) * 3 if so101 else OBJECT_SIZE
    shape = CubeCfg(size=list(size))
    if so101:
        shape.visual_material = VisualMaterialCfg(
            uid="pickup_cube_blue", base_color=[0.02, 0.22, 0.95, 1.0], roughness=0.5
        )
    obj = sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="cube",
            shape=shape,
            attrs=create_tutorial_rigid_body_physics(
                mass=0.02 if so101 else 0.05,
                dynamic_friction=1.5 if so101 else 0.97,
                static_friction=1.5 if so101 else 0.99,
                newton_contact=sim.is_newton_backend,
            ),
            init_pos=[*OBJECT_XY, size[2]],
        )
    )
    sim.prepare()
    sim.update(step=10)
    clone_local_pose_from_first_env(obj)
    obj.clear_dynamics()
    return obj


def resolve_approach_direction(
    args: argparse.Namespace, device: torch.device
) -> torch.Tensor:
    """Resolve and validate a normalized approach direction."""
    direction = (
        args.custom_approach_direction
        if args.approach == "custom"
        else APPROACH_DIRECTIONS[args.approach]
    )
    if direction is None:
        raise ValueError(
            "--custom_approach_direction is required for --approach custom."
        )
    approach = torch.tensor(direction, dtype=torch.float32, device=device)
    if torch.linalg.norm(approach) < 1e-6:
        raise ValueError("approach_direction must be non-zero.")
    return torch.nn.functional.normalize(approach, dim=0)


def run(args: argparse.Namespace) -> None:
    """Plan and replay a sampled antipodal PickUp trajectory.

    Args:
        args: Resolved standalone or configured host arguments.
    """
    if getattr(args, "gripper", "default") == "revo1":
        from examples.sim.atomic_skill.revo1 import run as run_revo1

        run_revo1(args)
        return

    with sample_simulation(args) as sim:
        _simulate(sim, args)


def _simulate(sim: SimulationManager, args: argparse.Namespace) -> None:
    sampling = create_affordance_sampling_context(args)
    so101 = getattr(args, "gripper", "default") == "so101"
    geometry = {}
    if so101:
        if args.robot != "ur5":
            raise ValueError("The SO101 fixture requires the UR5 arm.")
        robot, hand_open, hand_close, geometry = _so101_fixture(sim)
    else:
        robot = add_tutorial_robot(sim, args.robot, tcp_point="grasp")
    obj = create_pick_object(sim, so101=so101)
    if not so101:
        hand_open, hand_close = get_hand_open_close_qpos(
            robot,
            close_qpos=(
                DEXUNI_CUBE_CLOSE_QPOS
                if args.robot == "ur5" and sim.physics.solver_type == "dexuni"
                else DEFAULT_GRIPPER_CLOSE_QPOS
            ),
        )
    initialize_pre_pick_robot_pose(robot, obj, hand_open)
    motion_gen = create_curobo_motion_generator(
        robot,
        use_cuda_graph=args.physics != "newton",
        planner=getattr(args, "planner", "trapezoidal"),
    )
    generator = create_parallel_jaw_grasp_pose_generator(
        **geometry,
        hand_commands=(hand_open, hand_close),
        robot=robot,
        n_sample=args.n_sample,
        force_refresh=args.force_reannotate,
        tcp_symmetry=getattr(args, "tcp_symmetry", "z_roll_180"),
        approach_direction_samples=getattr(args, "grasp_approach_samples", 4),
    )
    if so101:
        # Mounted-hand validation inherits contact materials but omits mass.
        generator.validated_labels.hand["link_attrs"] = {
            "finger_pads": robot.cfg.link_attrs["finger_pads"].to_dict()
        }
        generator.validated_labels.validation_physics_config = {
            "num_substeps": sim.sim_config.physics_cfg.num_substeps
        }
        generator.validated_labels.algorithm.update(
            ray_deviation_angle=0.0, approach_deviation_angle=0.035
        )
        generator.validated_labels.validation_approach_directions = (
            tuple(resolve_approach_direction(args, sim.device).tolist()),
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
        grasp_pose_generators={"eef": generator},
    )
    semantics = create_antipodal_semantics(
        obj,
        label="cube",
    )
    if not args.no_vis_eef_axis:
        draw_axis_marker(sim, "pickup_object_axis", obj.get_local_pose(to_matrix=True))
    wait_for_user = prepare_tutorial_scene(
        sim, args, "Inspect the cube, then press Enter to plan PickUp..."
    )

    options = PickUpOptions(
        approach_direction=resolve_approach_direction(args, sim.device),
        pre_grasp_distance=0.15,
        lift_height=0.16,
        # Slow the moving jaw before contact to limit rebound against the cube.
        hand_interp_steps=100 if so101 else HAND_INTERP_STEPS,
        grasp_settle_steps=60 if so101 else 0,
    )
    compiled = _compile_demo(
        engine,
        args,
        (
            engine.make_invocation(
                "pick_up",
                GraspGoal(semantics),
                control_parts={"primary": {"motion": "arm", "grasp": "eef"}},
                motion_policy=MotionPolicy(
                    strategy="motion_gen",
                    sample_count=PICK_SAMPLE_INTERVAL,
                ),
                skill_options=options,
            ),
        ),
        engine.initial_context(
            control_dt=sim.sim_config.physics_dt,
            affordance_sampling=sampling,
        ),
    )
    log_affordance_branch_diagnostics(compiled.skill_plans[0])
    if not compiled.plan_success.all():
        if getattr(args, "run", None) is not None:
            raise RuntimeError(
                f"Atomic planning failed: {compiled.plan_success.tolist()}"
            )
        logger.log_warning("Failed to plan PickUp demo trajectory.")
        return

    if wait_for_user:
        sim.wait_for_input("Press Enter to replay the PickUp demo...")
    if so101:
        initial_z = obj.get_local_pose(to_matrix=True)[:, 2, 3].clone()
    replay_trajectory(
        sim,
        robot,
        compiled.trajectory,
        args,
        video_prefix="pickup_cube_auto_play",
        hold_steps=POST_TRAJECTORY_STEPS,
        look_at=(
            ((-0.78, -0.28, 0.24), (*OBJECT_XY, 0.12), (0.0, 0.0, 1.0))
            if so101
            else None
        ),
        compiled=compiled,
    )
    if so101:
        lift = obj.get_local_pose(to_matrix=True)[:, 2, 3] - initial_z
        print(f"SO101 cube lift after hold (m): {lift.tolist()}", flush=True)
        retained = bool((lift > 0.1).all())
        if getattr(args, "run", None) is not None:
            record = args.run.replays[-1]
            record.update(measured_task_success=retained, cube_lift_m=lift.tolist())
            args.run.write_replay(record)
        if not retained:
            raise RuntimeError("SO101 failed to retain the cube after lift.")
    if wait_for_user:
        sim.wait_for_input("Press Enter to exit the simulation...")


def main() -> None:
    """Run the standalone example with its original arguments."""
    run(parse_arguments())


if __name__ == "__main__":
    main()


def initialize_simulation(args) -> "SimulationManager":
    """Create the tutorial simulation for interactive or benchmark runs."""
    return initialize_benchmark_simulation(args)


def create_robot(sim: "SimulationManager") -> "Robot":
    """Add the default PickUp tutorial robot."""
    robot = add_tutorial_robot(sim, "ur5", tcp_point="grasp")
    # DexSim binds body_data (and therefore get_qpos) only after prepare().
    sim.prepare()
    return robot


__all__: list[str] = []
