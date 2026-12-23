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

"""Pick up a mesh with a configured Revo1, optionally place it 12 cm away."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.atomic_skills import (
    EndEffectorPoseGoal,
    GraspGoal,
    MotionPolicy,
    PickUpOptions,
    PlaceGoal,
    PlaceOptions,
    create_simulation_atomic_skill_engine,
)
from examples.sim.atomic_skill._revo1_scene import Revo1Scene
from examples.sim.atomic_skill.defaults import _revo1_sampling_args
from examples.sim.atomic_skill.revo1_gripper import Revo1Gripper, load_revo1_gripper
from examples.sim.atomic_skill.support import (
    _tutorial_physics_cfg,
    create_tutorial_motion_generator,
    sample_simulation,
)

__all__ = ["run"]


def _motion(steps: int) -> MotionPolicy:
    return MotionPolicy(
        strategy="ik_interp",
        sample_count=steps,
        velocity_targets="zero",
        acceleration_limit=1.25,
    )


def _sample_grasps(args: argparse.Namespace, out: Path) -> Path:
    """Run the common sampler and validator before creating the arm world."""
    # Keep the headless validation world and its renderer separate from the
    # arm simulator. A failed run must never reuse an older validation file.
    directory = Path(tempfile.mkdtemp(prefix="grasps-", dir=out))
    source = (
        ["--mesh", str(Path(args.mesh).expanduser().resolve())]
        if args.mesh is not None
        else ["--object", args.grasp_object or "cylinder"]
    )
    command = [
        sys.executable,
        "-m",
        "scripts.tutorials.grasp.dexterous_grasp_generator",
        "--headless",
        "--physics",
        args.physics,
        *source,
        *_revo1_sampling_args(args),
        "--seed",
        str(getattr(args, "sampling_seed", 0)),
        "--preload-ratio",
        str(getattr(args, "preload_ratio", 0.1)),
        "--num-envs",
        "32",
        "--out",
        str(directory),
    ]
    if args.grasp_count is not None:
        command.extend(["--count", str(args.grasp_count)])
    subprocess.run(command, cwd=Path(__file__).resolve().parents[3], check=True)
    return directory / "validated.npz"


def _validated_gripper(args: argparse.Namespace) -> Revo1Gripper:
    """Stop before creating the robot if the requested grasp lacks evidence."""
    out = Path(getattr(args, "output_dir", f"/tmp/atomic-skill/{args.skill}")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    try:
        archive = (
            Path(args.grasps) if args.grasps is not None else _sample_grasps(args, out)
        )
        gripper = load_revo1_gripper(
            archive, args.candidate_id, robot=args.robot, physics=args.physics
        )
    except Exception as exc:
        result = dict(success=False, stage="grasp_validation", reason=str(exc))
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        raise
    print(
        f"Using validated palm pose and joint targets for candidate {gripper.candidate_id} from {archive}",
        flush=True,
    )
    return gripper


def _configure_cylinder_pickup(
    args: argparse.Namespace, gripper: Revo1Gripper
) -> dict[str, object] | None:
    """Apply the measured drive and contact settings only to the mounted demo."""
    if (
        args.physics != "newton"
        or args.robot != "ur10"
        or args.skill != "pickup"
        or args.mesh is not None
        or args.grasps is not None
        or args.grasp_object not in (None, "cylinder")
    ):
        return None

    # Add inertia to the followers without turning them into driven joints.
    drives = gripper.robot_cfg.joint_drive_props
    drives.damping["eef"] = 0.18
    drives.armature = {**(drives.armature or {}), "eef": 0.003, "RIGHT_.*_PIP": 0.0003}
    gripper.robot_cfg.validate()

    # The scene override replaces the entire VBD group. Keep contact history.
    physics = _tutorial_physics_cfg("newton", gripper="revo1")
    vbd = physics.solver_cfg["vbd_options"]
    return {"vbd_options": {**vbd, "rigid_contact_stick_freeze_translation_eps": 0.0}}


def run(args: argparse.Namespace) -> None:
    """Run the selected UR arm and Revo1 from the pickup or place example."""
    gripper = _validated_gripper(args)
    options = _configure_cylinder_pickup(args, gripper)
    with sample_simulation(
        args, default_num_substeps=4, newton_solver_options=options
    ) as sim:
        _simulate(sim, args, gripper)


def _simulate(
    sim: SimulationManager, args: argparse.Namespace, gripper: Revo1Gripper
) -> None:
    # -- PickUp --
    pre_grasp_distance = 0.08
    scene = Revo1Scene(sim, args, gripper, pre_grasp_distance=pre_grasp_distance)
    engine = create_simulation_atomic_skill_engine(
        motion_generator=create_tutorial_motion_generator(scene.robot, args.planner),
        scene_entities=(scene.obj,),
        control_profiles={"eef": gripper.profile(scene.robot)},
    )
    binding = {"primary": {"motion": "arm", "grasp": "eef"}}
    pick = engine.make_invocation(
        "pick_up",
        GraspGoal(scene.obj_semantics),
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

    # Retreat along the grasp approach with the fingers open.
    retreat = engine.make_invocation(
        "move_end_effector",
        EndEffectorPoseGoal(scene.retreat_pose(release)),
        control_parts={"primary": {"motion": "arm"}},
        motion_policy=_motion(100),
    )
    scene.execute(engine, pick, place, retreat)
