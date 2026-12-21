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

"""Compare a constrained UR5 Press with its configured contact-roll candidate."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from importlib.metadata import version
import json
from math import pi
import os
from pathlib import Path
from typing import Any

import torch

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.atomic_skills import (
    CARTESIAN_POSE_CAPABILITY,
    FORWARD_KINEMATICS_CAPABILITY,
    GRASP_CAPABILITY,
    AtomicSkillEngine,
    ControlPartCommandProfile,
    EntityState,
    ExecutionRunnerCfg,
    MotionPolicy,
    PressOptions,
    RecoveryPolicy,
    RunnerStep,
    SimulationExecutionAdapter,
    TrackingPolicy,
)
from embodichain.lab.sim.atomic_skills.primitives.press import PressPlanningRecovery
from embodichain.lab.sim.cfg import NewtonPhysicsCfg, RenderCfg
from embodichain.lab.sim.motion.motion_generator import MotionGenerator
from embodichain.lab.sim.objects import Articulation, Robot
from embodichain.lab.task_program.compiler.lowering import SemanticCallCompiler
from embodichain.lab.task_program.compiler.program import TaskProgramCompiler
from embodichain.lab.task_program.integrations._configured_controls import (
    _PressLowererFactory,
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
    SceneRegistry,
    SemanticCallDescriptor,
    SemanticIntegrationManifest,
    SkillPolicyPreset,
    builtin_semantic_call_catalog,
)
from embodichain.lab.task_program.semantics.scene import (
    SceneAffordanceRef,
    SceneEntityRegistration,
    SceneObjectRef,
)
from embodichain.lab.visualization.cli import (
    add_viser_args_to_parser,
    visualization_cfg_from_args,
)
from embodichain.utils import set_seed
from examples.sim.atomic_skill.press import (
    BUTTON_LINK_NAME,
    create_button_semantics,
    create_microwave,
)
from examples.sim.atomic_skill.support import (
    add_ur5_gripper_robot,
    create_toppra_motion_generator,
    get_hand_open_close_qpos,
)

__all__ = ["main"]

_SEED = 7
_CONTROL_DT = 0.04
_MIN_STROKE_M = 0.004


class _ButtonPose:
    def __init__(self, microwave: Articulation) -> None:
        self.microwave = microwave

    def observe(self, *, timestamp: float, env_ids: torch.Tensor) -> EntityState:
        del timestamp
        pose = self.microwave.get_link_pose(BUTTON_LINK_NAME, to_matrix=True)
        return EntityState(pose.index_select(0, env_ids))


def _execute(
    sim: SimulationManager,
    robot: Robot,
    microwave: Articulation,
    motion: MotionGenerator,
    mode: str,
    wrist_limits: tuple[float, float],
    output: Path,
    *,
    lead_in_s: float,
) -> dict[str, Any]:
    button = SceneObjectRef("button")
    affordance = SceneAffordanceRef("button_press")
    semantics, _ = create_button_semantics(microwave)
    scene = SceneRegistry(
        (
            SceneEntityRegistration(ref=button, state_provider=_ButtonPose(microwave)),
            SceneEntityRegistration(
                ref=affordance,
                parent=button,
                native_name="press",
                affordance=semantics.affordance,
                affordance_capabilities=frozenset({"affordance.press"}),
                affordance_revision="1",
                relative_pose=torch.eye(4, device=robot.device),
            ),
        )
    )
    open_, grasp = get_hand_open_close_qpos(robot, close_qpos=0.04)
    commands = {
        "eef": ControlPartCommandProfile.joint_positions(open=open_, grasp=grasp)
    }
    engine = AtomicSkillEngine(motion, control_profiles=commands)
    factory = _PressLowererFactory(object_affordances=(("button", "button_press"),))
    preset = SkillPolicyPreset(
        "press",
        effect_assurance=EffectAssurance.PROJECTED,
        motion_policy=MotionPolicy(
            strategy="ik_interp",
            sample_count=180,
            velocity_targets="zero",
            velocity_limit=0.45,
            ik_seed_mode="sequential",
        ),
        skill_option_templates={
            factory.call_id: PressOptions(
                hand_interp_steps=12,
                approach_distance=0.12,
                press_distance=0.023,
                contact_roll_alternatives=(
                    (pi / 2,) if mode in ("fallback", "blocked") else ()
                ),
            )
        },
        tracking_policy=TrackingPolicy.timed(),
        recovery_policy=RecoveryPolicy(
            max_replans=0,
            max_skill_retries=0,
            planning_recovery=PressPlanningRecovery(),
        ),
        runner_cfg=ExecutionRunnerCfg(minimum_cycle_time=_CONTROL_DT),
    )
    profile = RobotSkillProfile(
        profile_id="press_ur5",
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
    call_catalog = builtin_semantic_call_catalog().with_descriptor(
        SemanticCallDescriptor(
            call_id=factory.call_id,
            spec_type=RegisteredSemanticCall,
            target_descriptor=factory.target_descriptor,
        )
    )
    integration = SemanticIntegrationManifest(
        scene=SceneManifest.from_registry(scene),
        robot_profile=profile,
        call_catalog=call_catalog,
    ).bind(scene, engine)
    compiler = SemanticCallCompiler(
        integration,
        registered_lowerers=(
            factory.create(
                simulation=sim, robot=robot, scene_registry=scene, engine=engine
            ),
        ),
    )
    program_data = {
        "program_id": "press_candidate",
        "targets": {},
        "integration": {
            "robot_profile": profile.profile_id,
            "scene_registry": "microwave",
            "runtime_preset": preset.preset_id,
        },
        "program": {
            "kind": "invoke",
            "call": {
                "kind": "registered",
                "call_id": factory.call_id,
                "arguments": {"object": button.entity_id},
                "resources": {"primary": "arm"},
            },
        },
    }
    program = TaskProgramCompiler.from_scene_registry(scene).compile(
        decode_task_program(program_data)
    )
    (segment,) = program.iter_segments()
    (call,) = segment.calls
    adapter = SimulationExecutionAdapter(
        sim,
        robot,
        control_dt=_CONTROL_DT,
        scene_provider=scene.make_planning_scene_provider(motion, batch_size=1),
    )
    runtime = SemanticCallExecutor(
        compiler,
        adapter,
        adapter,
        EffectEvidenceCollector(EffectEvidenceProviderRegistry()),
        clock=adapter,
    )
    joint = microwave.joint_names.index("button_joint")
    rest_position = float(microwave.get_qpos()[0, joint])
    timeline: list[dict[str, Any]] = []

    def measure(step: RunnerStep) -> None:
        phase = runtime._last_sent_command_phase()
        timeline.append(
            {
                "time_s": step.timestamp,
                "dispatch_count": step.command_count,
                "phase": None if phase is None else phase[0],
                "button_stroke_m": float(microwave.get_qpos()[0, joint])
                - rest_position,
            }
        )

    result = runtime.run(call.call, workflow_id=program.program_id, on_step=measure)
    trace = result.to_metadata()
    (call_trace,) = trace["calls"]
    (attempt,) = call_trace["plan_attempts"]
    diagnostics = attempt["planner_diagnostics"]
    recovery = diagnostics.get("metadata", {}).get("press_roll_recovery")
    peak = max(timeline, key=lambda sample: sample["button_stroke_m"])
    sends = max(sample["dispatch_count"] for sample in timeline)
    for name, payload in (
        ("program", program_data),
        ("runtime", trace),
        ("timeline", timeline),
    ):
        (output / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    accepted = mode in ("fallback", "baseline")
    if result.success_mask.tolist() != [accepted]:
        raise RuntimeError(
            f"Unexpected Press result {result.message}; see runtime.json."
        )
    if accepted and peak["button_stroke_m"] < _MIN_STROKE_M:
        raise RuntimeError(
            f"Measured button stroke did not reach {_MIN_STROKE_M} m: {peak}."
        )
    if not accepted and (sends or peak["button_stroke_m"] > 0.001):
        raise RuntimeError(
            "An infeasible Press dispatched a trajectory or moved the button."
        )
    if mode in ("fallback", "blocked") and (
        recovery is None
        or recovery.get("accepted") is not accepted
        or recovery.get("complete_plans") != 2
    ):
        raise RuntimeError(
            f"Expected one nominal plan and one roll candidate: {recovery}."
        )
    return {
        "success": True,
        "episode_accepted": accepted,
        "mode": mode,
        "seed": _SEED,
        "dexsim_engine": version("dexsim-engine"),
        "wrist_limits_rad": wrist_limits,
        "press_roll_recovery": recovery,
        "trajectory_commands_dispatched": sends,
        "minimum_stroke_m": _MIN_STROKE_M,
        "peak_stroke": peak,
        "lead_in_s": lead_in_s,
        "duration_s": adapter.now(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run a physical Press or establish that the planner stops before dispatch."""
    parser = argparse.ArgumentParser(
        prog="embodichain run-example sim/task_program/recovery press",
        description=__doc__,
    )
    parser.add_argument(
        "--mode", required=True, choices=("fallback", "disabled", "blocked", "baseline")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    add_viser_args_to_parser(parser)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Choose a new or empty output directory.")
    os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    output.mkdir(parents=True, exist_ok=True)
    set_seed(_SEED)

    sim = SimulationManager(
        SimulationManagerCfg(
            physics_cfg=NewtonPhysicsCfg(),
            headless=True,
            device="cuda:0",
            width=1280,
            height=720,
            physics_dt=0.01,
            render_cfg=RenderCfg(renderer="fast-rt"),
            visualization=visualization_cfg_from_args(args),
        ),
        requires_native_renderer=not args.no_video,
    )
    recording = False
    try:
        wrist = pi / 4 if args.mode == "blocked" else pi / 2
        wrist_limits = {
            "baseline": (-2 * pi, 2 * pi),
            "blocked": (0.65, 0.93),
        }.get(args.mode, (1.1, 2.0))
        robot = add_ur5_gripper_robot(
            sim, init_qpos=(0.0, -1.57, 1.57, -3.14, -1.57, wrist, 0.0, 0.0)
        )
        microwave = create_microwave(sim)
        sim.prepare()
        limits = robot.get_qpos().new_tensor([wrist_limits])
        robot.set_qpos_limits(limits, joint_ids=[robot.get_joint_ids("arm")[-1]])
        motion = create_toppra_motion_generator(robot, planner="trapezoidal")
        sim.update(step=10)
        if not args.no_video:
            recording = sim.start_window_record(
                save_path=str(output / "native.mp4"),
                fps=25,
                max_memory=1500,
                look_at=((-0.15, -0.86, 0.89), (-0.70, -0.06, 0.47), (0.0, 0.0, 1.0)),
                use_sim_time=True,
            )
            if not recording:
                raise RuntimeError("Could not start the native recorder.")
        lead_in_s = 0.6
        sim.update(step=60)
        report = _execute(
            sim,
            robot,
            microwave,
            motion,
            args.mode,
            wrist_limits,
            output,
            lead_in_s=lead_in_s,
        )
        if recording:
            sim.update(step=120)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        try:
            if recording:
                sim.stop_window_record()
                sim.wait_window_record_saves()
        finally:
            sim.destroy(exit_process=False)
            SimulationManager.flush_cleanup_queue()
    return 0
