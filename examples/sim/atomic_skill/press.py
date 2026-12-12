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

"""Demonstrate Press on an articulation link or rigid object."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from embodichain.data import get_data_path
from embodichain.lab.sim.atomic_skills import (
    AtomicSkillEngine,
    ControlPartCommandProfile,
    MotionPolicy,
    ObjectSemantics,
    PressAffordance,
    PressGoal,
    PressOptions,
    sample_initial_articulation_geometry,
)
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.objects import Articulation, RigidObject
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.utils import logger
from examples.sim.atomic_skill.support import (
    add_ur5_gripper_robot,
    configure_newton_link_contacts,
    create_affordance_sampling_context,
    create_toppra_motion_generator,
    create_tutorial_argument_parser,
    create_tutorial_rigid_body_physics,
    create_tutorial_simulation,
    get_hand_open_close_qpos,
    log_affordance_branch_diagnostics,
    parse_affordance_sampling_arguments,
    prepare_tutorial_scene,
    replay_trajectory,
    _compile_demo,
    run_tutorial,
)

MICROWAVE_ASSET = "Microwave/microwave.urdf"
BUTTON_LINK_NAME = "button_link"
MICROWAVE_POSITION = (-1.0, -0.30, 0.4)
MICROWAVE_ORIENTATION = (0.0, 0.0, 90)  # degrees
PRESS_SAMPLE_INTERVAL = 256
HAND_INTERP_STEPS = 12
POST_TRAJECTORY_STEPS = 256
RIGID_BUTTON_POSITION = (-0.7, -0.00, 0.70)
RIGID_BUTTON_SIZE = (0.04, 0.02, 0.04)
BUTTON_SCENE_ENTITY_ID = "press-target"


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for the Press tutorial."""
    parser = create_tutorial_argument_parser(
        "Demonstrate Press on an articulation-link or rigid button.",
        features=("affordance_sampling", "visualize_axes"),
    )
    parser.add_argument("--press_distance", type=float, default=0.03)
    parser.add_argument(
        "--dwell_duration",
        type=float,
        default=0.0,
        help="Seconds to hold the pressed pose before retracting (pose control).",
    )
    parser.add_argument(
        "--press_position",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Optional target-local press position overriding the affordance.",
    )
    parser.add_argument(
        "--rigid_object",
        action="store_true",
        help="Use a standalone rigid button instead of the microwave link.",
    )
    return parse_affordance_sampling_arguments(parser)


def create_microwave(sim) -> Articulation:
    """Create the fixed-base microwave articulation used by the demo."""
    microwave_cfg = ArticulationCfg(
        uid="microwave",
        fpath=get_data_path(MICROWAVE_ASSET),
        asset_physics_mode="overlay",
        root_props=ArticulationRootPropertiesCfg(fixed_base=True),
        init_pos=MICROWAVE_POSITION,
        init_qpos=(0, 0, 0, 0),
        init_rot=MICROWAVE_ORIENTATION,
        joint_drive_props=JointDrivePropertiesCfg(
            drive_type="force",
            stiffness=1e-3,
            damping=1e2,
            max_effort=1e-2,
        ),
    )
    configure_newton_link_contacts(
        sim,
        microwave_cfg,
        group_name="newton_button_contacts",
        link_names_expr=[BUTTON_LINK_NAME],
    )
    microwave = sim.add_articulation(cfg=microwave_cfg)
    sim.update(step=10)
    return microwave


def create_rigid_button(sim) -> RigidObject:
    """Create the standalone static rigid button used by the optional demo."""
    button = sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="rigid_button",
            shape=CubeCfg(size=list(RIGID_BUTTON_SIZE)),
            attrs=create_tutorial_rigid_body_physics(
                newton_contact=sim.is_newton_backend,
            ),
            body_type="static",
            init_pos=RIGID_BUTTON_POSITION,
        )
    )
    sim.update(step=10)
    return button


def create_button_semantics(
    target: Articulation | RigidObject,
) -> tuple[ObjectSemantics, torch.Tensor]:
    """Create press semantics for an articulation-link or rigid button."""
    if isinstance(target, Articulation):
        target_pose = target.get_link_pose(BUTTON_LINK_NAME, to_matrix=True)
        geometry = sample_initial_articulation_geometry(
            target,
            BUTTON_LINK_NAME,
            initial_qpos=target.cfg.init_qpos,
            initial_qpos_joint_names=target.joint_names,
            body_scale=target.cfg.body_scale,
        ).to_object_geometry()
        affordance = PressAffordance()
        label = "microwave_start_button"
    else:
        vertices = target.get_vertices(env_ids=[0], scale=True)[0]
        target_pose = target.get_local_pose(to_matrix=True)
        geometry = {}
        press_axis = torch.tensor([-1.0, 0.0, 0.0], device=target.device)
        affordance = PressAffordance(
            press_axis=press_axis,
            press_position=_surface_center(vertices, press_axis),
        )
        label = "rigid_button"
    return (
        ObjectSemantics(
            label=label,
            geometry=geometry,
            entity_id=BUTTON_SCENE_ENTITY_ID,
            affordance=affordance,
        ),
        target_pose,
    )


def _surface_center(
    vertices: torch.Tensor,
    inward_axis: torch.Tensor,
) -> tuple[float, float, float]:
    """Return the center of the outermost mesh face opposite inward travel."""
    vertices = torch.as_tensor(vertices, dtype=torch.float32, device=inward_axis.device)
    axis = inward_axis.to(dtype=torch.float32)
    axis = axis / torch.linalg.vector_norm(axis)
    projection = torch.matmul(vertices, axis)
    surface = vertices[torch.isclose(projection, projection.min(), atol=1.0e-5)]
    point = surface.mean(dim=0)
    return tuple(float(value) for value in point)


def run(args: argparse.Namespace) -> None:
    """Plan and replay Press for the selected target object type.

    Args:
        args: Resolved standalone or configured host arguments.
    """
    sim = create_tutorial_simulation(args)
    robot = add_ur5_gripper_robot(
        sim, init_qpos=[0.0, -1.57, 1.57, -3.14, -1.57, 0.0, 0.0, 0.0]
    )
    target = create_rigid_button(sim) if args.rigid_object else create_microwave(sim)
    sim.prepare()
    hand_open, hand_close = get_hand_open_close_qpos(robot, close_qpos=0.040)
    motion_gen = create_toppra_motion_generator(
        robot,
        planner=getattr(args, "planner", "trapezoidal"),
    )
    semantics, target_pose = create_button_semantics(target)
    affordance = semantics.affordance
    assert isinstance(affordance, PressAffordance)

    engine = AtomicSkillEngine(
        motion_generator=motion_gen,
        control_profiles={
            "eef": ControlPartCommandProfile.joint_positions(
                open=hand_open,
                grasp=hand_close,
            )
        },
    )
    wait_for_user = prepare_tutorial_scene(
        sim,
        args,
        "Inspect the button target, then press Enter to plan Press...",
    )

    compiled = _compile_demo(
        engine,
        args,
        (
            engine.make_invocation(
                "press",
                PressGoal(
                    semantics,
                    target_pose,
                ),
                control_parts={"primary": {"motion": "arm", "grasp": "eef"}},
                motion_policy=MotionPolicy(
                    # Contact/path segments require exact Cartesian samples.
                    strategy="ik_interp",
                    sample_count=PRESS_SAMPLE_INTERVAL,
                ),
                skill_options=PressOptions(
                    hand_interp_steps=HAND_INTERP_STEPS,
                    approach_distance=0.12,
                    press_distance=args.press_distance,
                    dwell_duration=getattr(args, "dwell_duration", 0.0),
                    press_position=(
                        None
                        if args.press_position is None
                        else tuple(args.press_position)
                    ),
                ),
            ),
        ),
        context=engine.initial_context(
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
        logger.log_warning("Failed to plan the Press demo trajectory.")
        return

    if isinstance(target, RigidObject):
        focus_pose = target.get_local_pose(to_matrix=True)
    elif isinstance(target, Articulation):
        focus_pose = target.get_link_pose(BUTTON_LINK_NAME, to_matrix=True)
    else:
        raise ValueError("Unsupported target type for Press demo.")
    focus_position = [focus_pose[0, 0, 3], focus_pose[0, 1, 3], focus_pose[0, 2, 3]]
    camera_position = [
        focus_position[0] + 0.0,
        focus_position[1] + 0.3,
        focus_position[2] + 0.2,
    ]
    look_at = [camera_position, focus_position, [0, 0, 1]]
    if wait_for_user:
        sim.wait_for_input("Press Enter to replay the Press demo...")
    observed: list[dict[str, object]] = []
    plan = compiled.skill_plans[0]

    def observe_press(index: int, count: int) -> None:
        if not args.auto_play_video_path:
            return
        eef_pose = robot.compute_fk(
            robot.get_qpos(name="arm"), name="arm", to_matrix=True
        )
        observed.append(
            {
                "index": index,
                "phase": plan.segment_at(index).name,
                "eef_position_m": eef_pose[:, :3, 3].detach().cpu().tolist(),
                "hand_qpos": robot.get_qpos(name="eef").detach().cpu().tolist(),
                "target_joint_qpos": (
                    target.get_qpos(target=False).detach().cpu().tolist()
                    if isinstance(target, Articulation)
                    else None
                ),
            }
        )

    replay_trajectory(
        sim,
        robot,
        compiled.trajectory,
        args,
        video_prefix=(
            "press_rigid_button_auto_play"
            if args.rigid_object
            else "press_microwave_button_auto_play"
        ),
        hold_steps=POST_TRAJECTORY_STEPS,
        look_at=look_at,
        compiled=compiled,
        on_trajectory_step=observe_press,
    )
    if args.auto_play_video_path:
        report = {
            "requested_dwell_s": getattr(args, "dwell_duration", 0.0),
            "control_dt": sim.sim_config.physics_dt,
            "physics": args.physics,
            "renderer": args.renderer,
            "plan_success": compiled.plan_success.detach().cpu().tolist(),
            "trajectory_duration_s": compiled.trajectory.duration.detach()
            .cpu()
            .tolist(),
            "segments": [
                {"name": segment.name, "start": segment.start, "stop": segment.stop}
                for segment in plan.segments
            ],
            "observations": observed,
        }
        Path(args.auto_play_video_path).with_suffix(".observations.json").write_text(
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
