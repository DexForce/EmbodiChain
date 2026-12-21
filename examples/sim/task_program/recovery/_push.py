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

"""Replan a planar push after the cube moves before contact."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import version
import json
import os
from pathlib import Path
from typing import Any

import torch

from embodichain.lab.gym.envs.task_program.bridge import (
    BufferedGymCommandSink,
    EnvironmentStepClock,
    GymPlanningObservationProvider,
    RuntimeCommandFrameEncoder,
    TaskProgramDemoBridge,
)
from embodichain.lab.sim import (
    SimulationManager,
    SimulationManagerCfg,
    VisualMaterialCfg,
)
from embodichain.lab.sim.atomic_skills import (
    CARTESIAN_POSE_CAPABILITY,
    FORWARD_KINEMATICS_CAPABILITY,
    GRASP_CAPABILITY,
    AtomicSkillEngine,
    ControlPartCommandProfile,
    EntityState,
    ExecutionRunnerCfg,
    MotionPolicy,
    PlanningContext,
    PushObjectOptions,
    RecoveryPolicy,
    RobotObservation,
    TaskState,
    TrackingPolicy,
)
from embodichain.lab.sim.cfg import RenderCfg, RigidObjectCfg, VisualObjectCfg
from embodichain.lab.sim.objects import Robot
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.lab.task_program.compiler.lowering import SemanticCallCompiler
from embodichain.lab.task_program.compiler.program import TaskProgramCompiler
from embodichain.lab.task_program.integrations._configured_services import (
    _PushObjectLowererFactory,
)
from embodichain.lab.task_program.integrations.simulation.bindings import (
    SimulationRigidObjectBinding,
    SimulationSceneBinding,
)
from embodichain.lab.task_program.integrations.simulation.policies import (
    SimulationSegmentPolicyPort,
)
from embodichain.lab.task_program.language.decoder import decode_task_program
from embodichain.lab.task_program.runtime.executor import SemanticCallExecutor
from embodichain.lab.task_program.semantics import (
    ControlPartEndpoint,
    EffectAssurance,
    EffectEvidenceCollector,
    EffectEvidenceProviderRegistry,
    RegisteredSemanticCall,
    RobotResource,
    RobotSkillProfile,
    SceneManifest,
    SemanticCallDescriptor,
    SemanticIntegrationManifest,
    SkillPolicyPreset,
    builtin_semantic_call_catalog,
)
from embodichain.lab.task_program.semantics.scene import (
    SceneEntityRegistration,
    SceneObjectRef,
    SceneRegistry,
)
from embodichain.lab.visualization.cli import (
    add_viser_args_to_parser,
    visualization_cfg_from_args,
)
from embodichain.utils import set_seed
from examples.sim.atomic_skill.dynamic_obstacle_recovery import _command_eef_positions
from examples.sim.atomic_skill.support import (
    _tutorial_physics_cfg,
    add_ur5_gripper_robot,
    create_toppra_motion_generator,
    create_tutorial_rigid_body_physics,
    get_hand_open_close_qpos,
)

__all__ = ["main"]

_SEED = 7
_PHYSICS_DT = 0.01
_CONTROL_STEPS = 4
_CONTROL_DT = _CONTROL_STEPS * _PHYSICS_DT
_PUSH_TARGET = (-0.42, 0.10, 0.025)
_PUSH_TOLERANCE_M = 0.028


@dataclass(frozen=True)
class _PushScene:
    binding: SimulationSceneBinding
    registry: SceneRegistry
    factory: _PushObjectLowererFactory
    arguments: dict[str, str]
    options: PushObjectOptions
    target_data: dict[str, Any]
    validators: list[dict[str, Any]]
    post: list[dict[str, Any]]
    observe: Callable[[], dict[str, Any]]
    disturb: Callable[[], None]
    camera: tuple[tuple[float, float, float], ...]


class _StaticPose:
    def __init__(self, pose: torch.Tensor) -> None:
        self.pose = pose

    def observe(self, *, timestamp: float, env_ids: torch.Tensor) -> EntityState:
        del timestamp
        return EntityState(self.pose.expand(len(env_ids), -1, -1))


def _push_case(sim: SimulationManager) -> _PushScene:
    cube = sim.add_rigid_object(
        RigidObjectCfg(
            uid="cube",
            shape=CubeCfg(
                size=[0.05] * 3,
                visual_material=VisualMaterialCfg(
                    uid="orange_cube",
                    base_color=[0.95, 0.15, 0.025, 1.0],
                ),
            ),
            init_pos=[-0.42, -0.08, 0.025],
            attrs=create_tutorial_rigid_body_physics(
                mass=0.05,
                dynamic_friction=0.97,
                static_friction=0.99,
                newton_contact=sim.is_newton_backend,
            ),
        )
    )
    sim.add_visual_object(
        VisualObjectCfg(
            uid="goal_marker",
            shape=CubeCfg(
                size=[0.067, 0.067, 0.001],
                visual_material=VisualMaterialCfg(
                    uid="goal_teal",
                    base_color=[0.04, 0.7, 0.40, 1.0],
                ),
            ),
            init_pos=[_PUSH_TARGET[0], _PUSH_TARGET[1], 0.002],
        )
    )
    sim.update(step=15)
    pose = torch.eye(4, device=sim.device)
    pose[:3, 3] = pose.new_tensor(_PUSH_TARGET)
    binding = SimulationSceneBinding(
        "planar_push", rigid_objects=(SimulationRigidObjectBinding("cube", "cube"),)
    )
    scene = SceneRegistry.from_simulation(sim, rigid_objects={"cube": "cube"})
    registry = SceneRegistry(
        (
            *scene.registrations,
            SceneEntityRegistration(
                ref=SceneObjectRef("push_goal"),
                state_provider=_StaticPose(pose),
            ),
        )
    )

    def observe() -> dict[str, Any]:
        xyz = cube.get_local_pose()[0, :3]
        return {
            "cube_xyz_m": xyz.cpu().tolist(),
            "target_error_m": float(torch.linalg.vector_norm(xyz - pose[:3, 3])),
        }

    def disturb() -> None:
        displaced = cube.get_local_pose().clone()
        displaced[:, 1] -= 0.085
        cube.set_local_pose(displaced)
        velocity = displaced.new_zeros((1, 3))
        cube.set_velocity(lin_vel=velocity, ang_vel=velocity)

    return _PushScene(
        binding,
        registry,
        _PushObjectLowererFactory(routes=(("cube", "push_goal"),)),
        {"object": "cube", "target": "push_goal"},
        PushObjectOptions(
            hand_interp_steps=10,
            # Clear the near face while lowering the fingers, then close the
            # gap during the planar part of the push.
            contact_distance=0.050,
            push_overshoot=0.010,
        ),
        {
            "push_goal": {
                "kind": "pose",
                "position": list(_PUSH_TARGET),
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            }
        },
        [
            {
                "kind": "object_near_target",
                "object": "cube",
                "target": "push_goal",
                "position_tolerance": _PUSH_TOLERANCE_M,
            }
        ],
        [{"kind": "wait_stable", "entity": "cube"}],
        observe,
        disturb,
        ((-0.99, -0.76, 0.74), (-0.43, -0.02, 0.27), (0.0, 0.0, 1.0)),
    )


def _run(
    sim: SimulationManager,
    robot: Robot,
    case: _PushScene,
    mode: str,
    output: Path,
) -> None:
    motion = create_toppra_motion_generator(robot, planner="trapezoidal")
    hand_open, hand_grasp = get_hand_open_close_qpos(robot, close_qpos=0.04)
    commands = {
        "eef": ControlPartCommandProfile.joint_positions(
            open=hand_open, grasp=hand_grasp
        )
    }
    engine = AtomicSkillEngine(motion, control_profiles=commands)
    runner_cfg = ExecutionRunnerCfg(minimum_cycle_time=_CONTROL_DT)
    call_id = case.factory.call_id
    budget = int(mode == "recover")
    preset = SkillPolicyPreset(
        "measured_contact",
        effect_assurance=EffectAssurance.PROJECTED,
        motion_policy=MotionPolicy(
            strategy="ik_interp",
            sample_count=300,
            ik_seed_mode="sequential",
            velocity_limit=0.35,
        ),
        skill_option_templates={call_id: case.options},
        tracking_policy=TrackingPolicy.timed(),
        recovery_policy=RecoveryPolicy(
            max_replans=budget,
            max_skill_retries=0,
            goal_translation_threshold=0.045,
            goal_rotation_threshold=0.12,
        ),
        runner_cfg=runner_cfg,
    )
    profile = RobotSkillProfile(
        profile_id="ur5_contact_demo",
        resources={
            "arm": RobotResource(
                resource_id="arm",
                endpoints={
                    "motion": ControlPartEndpoint(
                        control_part="arm",
                        capabilities=frozenset(
                            {
                                CARTESIAN_POSE_CAPABILITY,
                                FORWARD_KINEMATICS_CAPABILITY,
                            }
                        ),
                    ),
                    "grasp": ControlPartEndpoint(
                        control_part="eef", capabilities=frozenset({GRASP_CAPABILITY})
                    ),
                },
            )
        },
        command_profiles=commands,
        presets={preset.preset_id: preset},
        default_preset=preset.preset_id,
    )
    catalog = builtin_semantic_call_catalog().with_descriptor(
        SemanticCallDescriptor(
            call_id=call_id,
            spec_type=RegisteredSemanticCall,
            target_descriptor=case.factory.target_descriptor,
        )
    )
    registry = case.registry
    integration = SemanticIntegrationManifest(
        scene=SceneManifest.from_registry(registry),
        robot_profile=profile,
        call_catalog=catalog,
    ).bind(registry, engine)
    compiler = SemanticCallCompiler(
        integration,
        registered_lowerers=(
            case.factory.create(
                simulation=sim,
                robot=robot,
                scene_registry=registry,
                engine=engine,
            ),
        ),
    )
    declaration = {
        "program_id": case.binding.registry_id,
        "integration": {
            "robot_profile": profile.profile_id,
            "scene_registry": case.binding.registry_id,
            "runtime_preset": preset.preset_id,
        },
        "targets": case.target_data,
        "program": {
            "kind": "segment",
            "name": "contact_task",
            "steps": {
                "kind": "invoke",
                "call": {
                    "kind": "registered",
                    "call_id": call_id,
                    "arguments": case.arguments,
                    "resources": {"primary": "arm"},
                },
            },
            "post": case.post,
            "validators": case.validators,
        },
    }
    program = TaskProgramCompiler.from_scene_registry(registry).compile(
        decode_task_program(declaration)
    )
    clock = EnvironmentStepClock(_CONTROL_DT)
    env_ids = torch.zeros(1, dtype=torch.long, device=sim.device)
    scene_provider = registry.make_planning_scene_provider(motion, batch_size=1)

    def capture(state: TaskState) -> PlanningContext:
        now = clock.now()
        return PlanningContext(
            robot=RobotObservation(
                timestamp=now, qpos=robot.get_qpos(), qvel=robot.get_qvel()
            ),
            task=state,
            scene=scene_provider.snapshot(timestamp=now, env_ids=env_ids),
            env_ids=env_ids,
            control_dt=_CONTROL_DT,
        )

    observer = GymPlanningObservationProvider(capture)
    sink = BufferedGymCommandSink(RuntimeCommandFrameEncoder(observer), clock)
    runtime = SemanticCallExecutor(
        compiler,
        observer,
        sink,
        EffectEvidenceCollector(EffectEvidenceProviderRegistry()),
        clock=clock,
    )
    port = SimulationSegmentPolicyPort(
        sim,
        robot,
        case.binding,
        env_ids=env_ids,
        step_dt=_CONTROL_DT,
    )
    bridge = TaskProgramDemoBridge(
        program,
        runtime,
        sink,
        clock,
        post_policy_port=port,
        validator_port=port,
        runner_cfg=runner_cfg,
    )
    timeline: list[dict[str, Any]] = []
    plans: list[dict[str, Any]] = []
    injection = None
    for segment in bridge.iter_segments():
        for action in segment.actions:
            command = action.metadata.get("bridge_action_kind") == "runtime_command"
            phase = runtime._last_sent_command_phase() if command else None
            if phase is not None:
                if len(plans) <= budget:
                    session = runtime._require_runner().session
                    generation = session.plan_attempts[-1].attempt_generation
                    if len(plans) == generation:
                        points = _command_eef_positions(
                            robot, session.active_commands, control_part="arm"
                        )
                        plans.append(
                            {
                                "attempt": generation,
                                "time_s": clock.now(),
                                "initial_state": case.observe(),
                                "tcp_xyz_m": points[0].cpu().tolist(),
                            }
                        )
                if mode != "baseline" and injection is None and phase[0] == "approach":
                    before = case.observe()
                    case.disturb()
                    injection = {
                        "time_s": clock.now(),
                        "phase": phase[0],
                        "before": before,
                        "after": case.observe(),
                    }
            robot.set_qpos(action.value)
            sim.update(step=_CONTROL_STEPS)
            tcp = (
                robot.compute_fk(
                    qpos=robot.get_qpos("arm"), name="arm", to_matrix=True
                )[0, :3, 3]
                .cpu()
                .tolist()
            )
            timeline.append(
                {
                    "time_s": clock.now() + _CONTROL_DT,
                    "phase": None if phase is None else phase[0],
                    "command": command,
                    "tcp_xyz_m": tcp,
                    **case.observe(),
                }
            )
        segment.validator()
        receipt = segment.metadata
    success = bridge.completion_mask.tolist()
    for name, data in (
        ("program", declaration),
        ("runtime", receipt),
        ("timeline", {"injection": injection, "steps": timeline, "plans": plans}),
    ):
        (output / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    call = receipt["runtime"]["calls"][0]
    events = call["events"]
    shifted = [event for event in events if event["kind"] == "dynamic_goal_changed"]
    replans = [event for event in events if event["kind"] == "replanned"]
    expected = mode != "disabled"
    if (
        success != [expected]
        or len(replans) != budget
        or len(shifted) != int(mode != "baseline")
        or (mode != "baseline" and injection is None)
    ):
        raise RuntimeError(
            f"Expected acceptance {expected}, recovery budget {budget}. "
            f"Measured acceptance {success}, {len(replans)} replans, terminal state {case.observe()}."
        )
    if mode == "disabled" and not any(
        e["kind"] == "recovery_exhausted" for e in events
    ):
        raise RuntimeError("The zero-budget call did not report recovery exhaustion.")
    report = {
        "success": True,
        "episode_accepted": expected,
        "mode": mode,
        "seed": _SEED,
        "dexsim_engine": version("dexsim-engine"),
        "call": call_id,
        "injection": injection,
        "replan_budget": budget,
        "replans": len(replans),
        "replan_time_s": replans[0]["timestamp"] if replans else None,
        "control_time_s": clock.now(),
        "final_object": case.observe(),
        "physical_validators": receipt["validation"]["validators"],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Record one contact-task recovery or measure its zero-budget stop."""
    parser = argparse.ArgumentParser(
        prog="embodichain run-example sim/task_program/recovery push",
        description=__doc__,
    )
    parser.add_argument(
        "--mode", choices=("baseline", "recover", "disabled"), default="recover"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    add_viser_args_to_parser(parser)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Choose a new or empty output directory.")
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    output.mkdir(parents=True, exist_ok=True)
    set_seed(_SEED)
    sim = SimulationManager(
        SimulationManagerCfg(
            physics_cfg=_tutorial_physics_cfg("newton"),
            headless=True,
            num_envs=1,
            device="cuda:0",
            width=960,
            height=540,
            physics_dt=_PHYSICS_DT,
            render_cfg=RenderCfg(renderer="fast-rt"),
            visualization=visualization_cfg_from_args(args),
        ),
        requires_native_renderer=not args.no_video,
    )
    recording = False
    try:
        robot = add_ur5_gripper_robot(
            sim,
            init_qpos=(0.0, -1.57, 1.57, -3.14, -1.57, 0.0, 0.0, 0.0),
            tcp_point="grasp",
        )
        case = _push_case(sim)
        if not args.no_video:
            recording = sim.start_window_record(
                save_path=str(output / "native.mp4"),
                fps=24,
                max_memory=2600,
                look_at=case.camera,
                use_sim_time=True,
            )
            if not recording:
                raise RuntimeError("Could not start the native contact-task recorder.")
        _run(sim, robot, case, args.mode, output)
        if recording:
            sim.update(step=70)
    finally:
        try:
            if recording:
                if sim.is_window_recording():
                    sim.stop_window_record()
                sim.wait_window_record_saves()
        finally:
            sim.destroy(exit_process=False)
            SimulationManager.flush_cleanup_queue()
    if recording and not (output / "native.mp4").is_file():
        raise RuntimeError("The native recorder did not save the contact-task clip.")
    return 0
