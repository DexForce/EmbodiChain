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

"""Run a semantic Cartesian move through a real cuRobo collision-world revision."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from importlib.metadata import version
import json
import os
from pathlib import Path
from typing import ClassVar, TYPE_CHECKING

from embodichain.lab.visualization.cli import (
    add_viser_args_to_parser,
    visualization_cfg_from_args,
)

if TYPE_CHECKING:
    from embodichain.lab.sim.atomic_skills import AtomicSkillEngine
    from embodichain.lab.task_program.compiler.lowering import SemanticCallCompiler
    from embodichain.lab.task_program.semantics import SceneRegistry, SkillPolicyPreset

__all__ = ["main"]

_CALL_ID = "example.move_end_effector"
_SEED = 7
_WIDE_OBSTACLE_SIZE = (0.17, 0.14, 0.18)
_VISIBLE_DETOUR_M = 0.08


def _compiler(
    registry: SceneRegistry,
    engine: AtomicSkillEngine,
    *,
    preset: SkillPolicyPreset | None = None,
    control_parts: dict[str, str] | None = None,
) -> SemanticCallCompiler:
    """Register the example's data-only target against the typed Atomic Skill."""
    import torch

    from embodichain.lab.sim.atomic_skills import (
        CARTESIAN_POSE_CAPABILITY,
        EndEffectorPoseGoal,
        ExecutionRunnerCfg,
        MotionPolicy,
        MoveEndEffector,
        MoveEndEffectorOptions,
        PlanningContext,
        RecoveryPolicy,
        SkillDescriptor,
    )
    from embodichain.lab.sim.atomic_skills.tracking import TrackingPolicy
    from embodichain.lab.task_program.compiler.lowering import (
        RegisteredSemanticLowerer,
        SemanticCallCompiler,
        SemanticLowering,
    )
    from embodichain.lab.task_program.semantics import (
        BoundSemanticCall,
        ControlPartEndpoint,
        EffectAssurance,
        RegisteredSemanticCall,
        RobotResource,
        RobotSkillProfile,
        SceneManifest,
        SemanticCallDescriptor,
        SemanticIntegrationManifest,
        SkillPolicyPreset,
        builtin_semantic_call_catalog,
    )
    from examples.sim.atomic_skill import dynamic_obstacle_recovery as reference

    descriptor = MoveEndEffector.descriptor()

    class CartesianTargetLowerer(RegisteredSemanticLowerer):
        call_id: ClassVar[str] = _CALL_ID
        target_descriptor: ClassVar[SkillDescriptor] = descriptor
        preserves_symbolic_state: ClassVar[bool] = True

        def lower(
            self,
            call: RegisteredSemanticCall,
            *,
            context: PlanningContext,
            bound: BoundSemanticCall,
            option_template: MoveEndEffectorOptions,
        ) -> SemanticLowering:
            del bound, option_template
            values = call.arguments.get("target_pose")
            if (
                type(values) is not tuple
                or len(values) != 16
                or any(type(item) not in (int, float) for item in values)
            ):
                raise ValueError("target_pose must be a flattened 4x4 matrix.")
            pose = torch.tensor(
                values, device=context.robot.qpos.device, dtype=context.robot.qpos.dtype
            ).reshape(4, 4)
            return SemanticLowering(goal=EndEffectorPoseGoal(xpos=pose))

    if preset is None:
        preset = SkillPolicyPreset(
            "avoid",
            effect_assurance=EffectAssurance.PROJECTED,
            skill_option_templates={_CALL_ID: MoveEndEffectorOptions()},
            motion_policy=MotionPolicy(
                strategy="motion_gen",
                sample_count=reference.SAMPLE_COUNT,
                velocity_targets="zero",
                dynamic_collision_mode="required",
            ),
            tracking_policy=TrackingPolicy.joint_position(
                in_flight_max_abs_error=0.12,
                terminal_max_abs_error=0.1,
            ),
            recovery_policy=RecoveryPolicy(max_replans=2, max_skill_retries=0),
            runner_cfg=ExecutionRunnerCfg(
                minimum_cycle_time=reference.COMMAND_CYCLE_TIME
            ),
        )
    parts = (
        {"manipulator": reference.CONTROL_PART}
        if control_parts is None
        else control_parts
    )
    profile = RobotSkillProfile(
        profile_id=(
            "example_cartesian_recovery"
            if control_parts
            else "franka_obstacle_recovery"
        ),
        resources={
            resource_id: RobotResource(
                resource_id=resource_id,
                endpoints={
                    "motion": ControlPartEndpoint(
                        control_part=part,
                        capabilities=frozenset({CARTESIAN_POSE_CAPABILITY}),
                    )
                },
            )
            for resource_id, part in parts.items()
        },
        presets={preset.preset_id: preset},
        default_preset=preset.preset_id,
    )
    catalog = builtin_semantic_call_catalog().with_descriptor(
        SemanticCallDescriptor(
            call_id=_CALL_ID,
            spec_type=RegisteredSemanticCall,
            target_descriptor=descriptor,
        )
    )
    integration = SemanticIntegrationManifest(
        scene=SceneManifest.from_registry(registry),
        robot_profile=profile,
        call_catalog=catalog,
    ).bind(registry, engine)
    return SemanticCallCompiler(
        integration, registered_lowerers=(CartesianTargetLowerer(),)
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Compare the planned route against the obstacle and the executed detour."""
    parser = argparse.ArgumentParser(
        prog="embodichain run-example sim/task_program/recovery dynamic-obstacle",
        description=__doc__,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Keep the obstacle in its starting position.",
    )
    parser.add_argument(
        "--wide-obstacle",
        action="store_true",
        help="Use a larger blocker and require a measured detour of at least 8 cm.",
    )
    parser.add_argument("--no-video", action="store_true")
    add_viser_args_to_parser(parser)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Choose a new or empty output directory.")
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")

    import torch

    from embodichain.extensions.robots import FrankaPandaCfg
    from embodichain.lab.sim import (
        SimulationManager,
        SimulationManagerCfg,
        VisualMaterialCfg,
    )
    from embodichain.lab.sim.atomic_skills import (
        AtomicSkillEngine,
        ExecutionEventKind,
        SimulationExecutionAdapter,
    )
    from embodichain.lab.sim.atomic_skills.runner import RunnerStep
    from embodichain.lab.sim.cfg import (
        CollisionPropertiesCfg,
        NewtonPhysicsCfg,
        RenderCfg,
        RigidBodyPhysicsCfg,
    )
    from embodichain.lab.sim.motion.motion_generator import (
        MotionGenCfg,
        MotionGenerator,
    )
    from embodichain.lab.sim.motion.planners.curobo.curobo_planner import (
        CuroboAutoGenCfg,
        CuroboPlannerCfg,
        CuroboWorldCfg,
    )
    from embodichain.lab.sim.objects import RigidObjectCfg
    from embodichain.lab.sim.shapes import CubeCfg
    from embodichain.lab.task_program.runtime.executor import SemanticCallExecutor
    from embodichain.lab.task_program.semantics import (
        EffectEvidenceCollector,
        EffectEvidenceProviderRegistry,
        RegisteredSemanticCall,
        SceneCollisionRole,
        SceneCollisionWorldMode,
        SceneRegistry,
    )
    from embodichain.utils import set_seed
    from examples.sim.atomic_skill import dynamic_obstacle_recovery as reference

    output.mkdir(parents=True, exist_ok=True)
    set_seed(_SEED)
    sim = SimulationManager(
        SimulationManagerCfg(
            physics_cfg=NewtonPhysicsCfg(),
            headless=True,
            device="cuda:0",
            num_envs=1,
            width=1280,
            height=720,
            render_cfg=RenderCfg(renderer="fast-rt"),
            visualization=visualization_cfg_from_args(args),
        ),
        requires_native_renderer=not args.no_video,
    )
    planner = None
    recording = False
    arm_part = reference.CONTROL_PART
    obstacle_uid = reference.OBSTACLE_UID
    obstacle_size = (
        _WIDE_OBSTACLE_SIZE if args.wide_obstacle else reference.OBSTACLE_SIZE
    )
    try:
        robot = sim.add_robot(
            FrankaPandaCfg.from_dict({"uid": "Franka", "robot_type": "panda"})
        )
        obstacle = sim.add_rigid_object(
            RigidObjectCfg(
                uid=obstacle_uid,
                shape=CubeCfg(
                    size=list(obstacle_size),
                    visual_material=VisualMaterialCfg(
                        uid="orange_obstacle", base_color=[1.0, 0.18, 0.03, 1.0]
                    ),
                ),
                attrs=RigidBodyPhysicsCfg(
                    collision_props=CollisionPropertiesCfg(collision_enabled=False),
                ),
                body_type="kinematic",
                init_pos=list(reference.OBSTACLE_START_POSITION),
                init_rot=[0.0, 0.0, 0.0],
            )
        )
        sim.update(step=10)
        motion = MotionGenerator(
            MotionGenCfg(
                planner_cfg=CuroboPlannerCfg(
                    robot_uid=robot.uid,
                    collision_activation_distance=reference.REPLAN_COLLISION_ACTIVATION_DISTANCE,
                    auto_gen=CuroboAutoGenCfg(
                        sphere_density=reference.COLLISION_SPHERE_FIT_DENSITY,
                        collision_sphere_buffer=reference.ROBOT_COLLISION_BUFFER,
                    ),
                    world=CuroboWorldCfg(
                        rigid_objects=[obstacle],
                        overrides={obstacle_uid: "cuboid"},
                        dynamic_obstacle_names=[obstacle_uid],
                        multi_env=False,
                    ),
                    warmup_iterations=0,
                )
            )
        )
        planner = motion.planner
        registry = SceneRegistry.from_simulation(
            sim,
            rigid_objects={obstacle_uid: obstacle_uid},
            collision_roles={obstacle_uid: SceneCollisionRole.DYNAMIC},
            collision_world_mode=SceneCollisionWorldMode.SHARED,
        )
        adapter = SimulationExecutionAdapter(
            sim,
            robot,
            control_dt=reference.COMMAND_CYCLE_TIME,
            scene_provider=registry.make_planning_scene_provider(motion, batch_size=1),
        )
        runtime = SemanticCallExecutor(
            _compiler(registry, AtomicSkillEngine(motion)),
            adapter,
            adapter,
            EffectEvidenceCollector(EffectEvidenceProviderRegistry()),
            clock=adapter,
        )

        def measured_pose() -> torch.Tensor:
            return robot.compute_fk(
                qpos=robot.get_qpos(name=arm_part), name=arm_part, to_matrix=True
            )

        target = measured_pose().clone()
        target[:, :3, 3] += target.new_tensor([0.22, 0.24, 0.12])
        call = RegisteredSemanticCall(
            call_id=_CALL_ID,
            arguments={"target_pose": tuple(target[0].reshape(-1).cpu().tolist())},
            resources={"primary": "manipulator"},
        )
        original_path = replacement_path = blocking_pose = None
        measured_after_move: list[torch.Tensor] = []
        measured_path: list[dict[str, object]] = []
        lead_in_s = 0.6 if not args.no_video else 0.0
        start_time = sim.simulation_time
        moved_at = replanned_at = None
        trigger = 0
        waypoint = 0

        def on_step(step: RunnerStep) -> None:
            nonlocal original_path, replacement_path, blocking_pose, moved_at, replanned_at, trigger, waypoint
            session = runtime._require_runner().session
            if original_path is None:
                original_path = reference._command_eef_positions(
                    robot, session.active_commands, control_part=arm_part
                )
                trigger = reference._obstacle_motion_trigger_command(
                    original_path.shape[1] - 1,
                    path_fraction=reference.OBSTACLE_TRIGGER_PATH_FRACTION,
                )
                blocking_pose, waypoint = reference._blocking_obstacle_pose(
                    obstacle.get_local_pose(to_matrix=True),
                    original_path,
                    path_fraction=reference.BLOCKING_PATH_FRACTION,
                )
                if recording:
                    reference._draw_eef_path(
                        sim,
                        "initial_path",
                        original_path,
                        stride=reference.TRAJECTORY_MARKER_STRIDE,
                        axis_len=0.03,
                        axis_size=0.0015,
                    )
            observed = measured_pose()[:, :3, 3]
            measured_path.append(
                {
                    "time_s": sim.simulation_time - start_time,
                    "tcp_xyz_m": observed[0].cpu().tolist(),
                }
            )
            if moved_at is not None:
                measured_after_move.append(observed.clone())
            if (
                step.tick is not None
                and moved_at is not None
                and replacement_path is None
                and any(
                    event.kind is ExecutionEventKind.REPLANNED
                    and bool(event.env_mask.any())
                    for event in step.tick.events
                )
            ):
                replacement_path = reference._command_eef_positions(
                    robot, session.active_commands, control_part=arm_part
                )
                replanned_at = sim.simulation_time - start_time
                if recording:
                    reference._draw_eef_path(
                        sim,
                        "replacement_path",
                        replacement_path,
                        stride=reference.TRAJECTORY_MARKER_STRIDE,
                        axis_len=0.05,
                        axis_size=0.0025,
                    )
            if not args.baseline and moved_at is None and step.command_count >= trigger:
                moved_at = sim.simulation_time - start_time
                reference._animate_obstacle_to_pose(
                    obstacle,
                    adapter,
                    obstacle.get_local_pose(to_matrix=True),
                    target_pose=blocking_pose,
                    duration=reference.OBSTACLE_MOVE_DURATION,
                    pace_wall_time=False,
                )

        if not args.no_video:
            recording = sim.start_window_record(
                save_path=str(output / "native.mp4"),
                fps=24,
                max_memory=1500,
                look_at=((1.35, 0.95, 0.93), (0.35, 0.03, 0.43), (0.0, 0.0, 1.0)),
                use_sim_time=True,
            )
            if not recording:
                raise RuntimeError("Could not start the native video recorder.")
            adapter.sleep(lead_in_s)
        result = runtime.run(
            call,
            workflow_id="dynamic_obstacle_recovery",
            on_step=on_step,
            max_steps=2000,
        )
        final_error = float(
            torch.linalg.vector_norm(measured_pose()[..., :3, 3] - target[..., :3, 3])
        )
        trace = result.to_metadata()
        (output / "runtime.json").write_text(json.dumps(trace, indent=2) + "\n")
        events = [event["kind"] for event in trace["events"]]
        if (
            result.success_mask.tolist() != [True]
            or final_error > reference.MAXIMUM_FINAL_EEF_ERROR
        ):
            raise RuntimeError(
                f"Cartesian goal was not reached: {result.message}; error={final_error:.3f} m."
            )
        (attempted_call,) = trace["calls"]
        revisions = [
            attempt["planned_collision_world_revision"][0]
            for attempt in attempted_call["plan_attempts"]
        ]
        report = {
            "success": True,
            "mode": "baseline" if args.baseline else "obstacle_motion",
            "dexsim_engine": version("dexsim-engine"),
            "goal_error_m": final_error,
            "collision_world_revisions": revisions,
            "obstacle_size_m": obstacle_size,
        }
        if args.baseline:
            if "collision_world_changed" in events:
                raise RuntimeError(
                    "The stationary baseline experienced a collision-world change."
                )
        else:
            if (
                moved_at is None
                or replacement_path is None
                or len(revisions) < 2
                or revisions[-1] <= revisions[0]
                or "collision_world_changed" not in events
                or events.index("collision_world_changed") >= events.index("replanned")
            ):
                raise RuntimeError(
                    "Could not verify collision-world-triggered replanning."
                )
            blocked = float(
                reference._minimum_cuboid_clearance(
                    original_path,
                    blocking_pose,
                    size=obstacle_size,
                )[0]
            )
            planned_clearance = float(
                reference._minimum_cuboid_clearance(
                    replacement_path,
                    blocking_pose,
                    size=obstacle_size,
                )[0]
            )
            observed_path = torch.stack(measured_after_move, dim=1)
            measured_clearance = float(
                reference._minimum_cuboid_clearance(
                    observed_path,
                    blocking_pose,
                    size=obstacle_size,
                )[0]
            )
            # Measure the distance to the original continuous waypoint polyline.
            segment_start = original_path[:, :-1]
            segment_vectors = original_path[:, 1:] - segment_start
            relative = observed_path[:, :, None] - segment_start[:, None]
            projection = (
                (relative * segment_vectors[:, None]).sum(dim=-1)
                / segment_vectors.square().sum(dim=-1)[:, None].clamp_min(1.0e-12)
            ).clamp(0.0, 1.0)
            measured_detour = float(
                torch.linalg.vector_norm(
                    relative - projection[..., None] * segment_vectors[:, None], dim=-1
                )
                .amin(dim=-1)
                .amax()
            )
            if (
                blocked >= 0.0
                or min(planned_clearance, measured_clearance)
                < reference.MINIMUM_REPLAN_CLEARANCE
            ):
                raise RuntimeError(
                    f"Unexpected TCP clearances (original, replacement, measured) "
                    f"{blocked:.3f}, {planned_clearance:.3f}, {measured_clearance:.3f} m."
                )
            if args.wide_obstacle and measured_detour < _VISIBLE_DETOUR_M:
                raise RuntimeError(
                    f"Expected at least {_VISIBLE_DETOUR_M:.2f} m of measured detour, "
                    f"got {measured_detour:.3f} m."
                )
            report.update(
                obstacle_move_time_s=moved_at,
                replan_time_s=replanned_at,
                blocked_waypoint=waypoint,
                original_tcp_clearance_m=blocked,
                replacement_tcp_clearance_m=planned_clearance,
                measured_tcp_clearance_m=measured_clearance,
                maximum_measured_detour_m=measured_detour,
            )
        paths = {
            "recording_lead_in_s": lead_in_s,
            "terminal_time_s": sim.simulation_time - start_time,
            "original_tcp_xyz_m": original_path[0].cpu().tolist(),
            "replacement_tcp_xyz_m": (
                None if replacement_path is None else replacement_path[0].cpu().tolist()
            ),
            "measured_tcp": measured_path,
            "obstacle_start_xyz_m": list(reference.OBSTACLE_START_POSITION),
            "obstacle_blocking_xyz_m": blocking_pose[0, :3, 3].cpu().tolist(),
            "obstacle_size_m": obstacle_size,
        }
        (output / "paths.json").write_text(json.dumps(paths, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if recording:
            adapter.sleep(1.0)
    finally:
        try:
            if recording:
                if sim.is_window_recording():
                    sim.stop_window_record()
                sim.wait_window_record_saves()
        finally:
            if planner is not None:
                planner.close()
            sim.destroy(exit_process=False)
            SimulationManager.flush_cleanup_queue()
    return 0
