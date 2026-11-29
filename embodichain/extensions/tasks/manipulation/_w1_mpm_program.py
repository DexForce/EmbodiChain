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

"""Task Program bindings for the calibrated W1 tool paths."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import torch
from tensordict import TensorDict

from embodichain.lab.evaluation import (
    EvaluationSpec,
    EvaluationStatus,
    PredicateSpec,
    builtin_predicates,
)
from embodichain.lab.gym.envs.task_program.bridge import GymPlanningObservationProvider
from embodichain.lab.sim.atomic_skills import (
    AtomicSkillEngine,
    JointPositionGoal,
    MotionPolicy,
    MoveJoints,
    MoveJointsOptions,
    RecoveryPolicy,
    TimedTrajectory,
    TrackingPolicy,
)
from embodichain.lab.sim.atomic_skills.policies import DynamicCollisionMode
from embodichain.lab.sim.atomic_skills.requirements import JOINT_POSITION_CAPABILITY
from embodichain.lab.sim.atomic_skills.runner import ExecutionRunnerCfg
from embodichain.lab.task_program import (
    ConditionValidatorCfg,
    InvokeCfg,
    RegisteredSemanticCallCfg,
    SegmentCfg,
    SequenceCfg,
    TaskProgramCfg,
    TaskProgramIntegrationCfg,
)
from embodichain.lab.task_program.compiler.lowering import (
    RegisteredSemanticLowerer,
    SemanticLowering,
)
from embodichain.lab.task_program.integrations.environment import (
    TaskProgramEnvironmentAdapter,
)
from embodichain.lab.task_program.integrations.catalog import (
    SimulationTaskProgramRegistration,
)
from embodichain.lab.task_program.integrations.simulation.bindings import (
    SimulationRobotSkillProfileBinding,
    SimulationSceneBinding,
)
from embodichain.lab.task_program.language.semantic_contracts import (
    SemanticCallContract,
)
from embodichain.lab.task_program.semantics import (
    ControlPartEndpoint,
    EffectAssurance,
    RegisteredSemanticCall,
    RobotResource,
    RobotSkillProfile,
    SceneRegistry,
    SemanticCallCatalog,
    SemanticCallDescriptor,
    SkillPolicyPreset,
)

__all__: list[str] = []

_CALL = "simulation.joint_trajectory_phase"
_PHASES = {
    "pour_rice": (
        ("grasp_and_lift", 348),
        ("move_above_cooker", 420),
        ("pour_and_upright", 750),
        ("return_cup", 990),
    ),
    "cut_bread": (
        ("approach_loaf", 162),
        ("cut_first_slice", 618),
        ("cut_second_slice", 1110),
        ("settle_three_pieces", 1200),
    ),
    "scoop_sand": (
        ("enter_sand", 252),
        ("lift_scoop", 360),
        ("transfer_and_unload", 546),
        ("settle_sand", 660),
    ),
    "roll_dough": (("first_pass", 180), ("second_pass", 336), ("lift_and_settle", 420)),
}


class _W1Robot:
    """Expose measured W1 joint rows in the authored drive order."""

    uid = "w1"

    def __init__(self, demo: Any, *, device: torch.device) -> None:
        self.native = demo.robot
        self.device = device
        self.phases: dict[str, torch.Tensor] = {}
        rows = {
            joint.name.rsplit("/", 1)[-1]: joint.dof_start
            for joint in self.native.joint_dof_layout
        }
        self.joint_names = tuple(demo.joint_names)
        self._rows = [rows[name.rsplit("/", 1)[-1]] for name in self.joint_names]
        self.dof = len(self._rows)
        self.control_parts = {"w1_drives": self.joint_names}

    def get_joint_ids(self, name: str) -> list[int]:
        if name not in self.control_parts:
            raise KeyError(name)
        return list(range(self.dof))

    def get_qpos(self) -> torch.Tensor:
        return torch.as_tensor(
            self.native.get_current_qpos()[self._rows], device=self.device
        ).reshape(1, -1)

    def get_qvel(self) -> torch.Tensor:
        return torch.as_tensor(
            self.native.get_current_qvel()[self._rows], device=self.device
        ).reshape(1, -1)

    def get_proprioception(self) -> TensorDict:
        return TensorDict(
            {"qpos": self.get_qpos(), "qvel": self.get_qvel()},
            batch_size=[1],
            device=self.device,
        )


class _W1Ports:
    scene_registry_id = "w1_mpm_workbench"
    robot_profile_id = "w1_v030_calibrated"

    def __init__(
        self,
        robot: _W1Robot,
        simulation: Any,
        acceptance: _MaterialAcceptance,
        registration: SimulationTaskProgramRegistration,
    ) -> None:
        self.robot = robot
        self.simulation = simulation
        self.acceptance = acceptance
        self.task_program_registration = registration

    def create_scene_registry(self) -> SceneRegistry:
        return SceneRegistry(())

    def create_robot_skill_profile(self) -> RobotSkillProfile:
        return self.task_program_registration.robot_profile_binding.declare()

    def registration_owned_segment_policy_ports(self) -> tuple:
        return None, self.acceptance

    def create_registered_semantic_lowerers(
        self, *, scene_registry: SceneRegistry, engine: AtomicSkillEngine
    ) -> tuple[RegisteredSemanticLowerer, ...]:
        return self.task_program_registration.create_registered_semantic_lowerers(
            simulation=self.simulation,
            robot=self.robot,
            scene_registry=scene_registry,
            engine=engine,
        )

    def create_atomic_skill_engine(
        self, profile: RobotSkillProfile
    ) -> AtomicSkillEngine:
        # MoveJoints consumes the calibrated samples at their authored cadence.
        # Its endpoint state still belongs to the live robot.
        motion = SimpleNamespace(
            robot=self.robot,
            device=self.robot.device,
            planner=SimpleNamespace(
                cfg=SimpleNamespace(planner_type="calibrated_samples")
            ),
        )
        engine = AtomicSkillEngine(motion, load_builtins=False)
        engine.register(MoveJoints())
        return engine

    def create_planning_observation_provider(
        self, *, scene_registry: Any, engine: AtomicSkillEngine, clock: Any
    ) -> GymPlanningObservationProvider:
        return GymPlanningObservationProvider(
            lambda task: engine.initial_context(
                task=task, timestamp=clock.now(), control_dt=clock.step_dt
            )
        )

    def create_effect_evidence_providers(self, **kwargs: Any) -> tuple:
        return ()


class _PhaseLowerer(RegisteredSemanticLowerer):
    call_id: ClassVar[str] = _CALL
    target_descriptor = MoveJoints.descriptor()
    preserves_symbolic_state: ClassVar[bool] = True

    def __init__(self, phases: dict[str, torch.Tensor]) -> None:
        self.phases = phases

    def lower(
        self,
        call: RegisteredSemanticCall,
        *,
        context: Any,
        bound: Any,
        option_template: Any,
    ) -> SemanticLowering:
        positions = self.phases[call.arguments["phase"]]
        dt = torch.full(
            positions.shape[:2],
            context.require_control_dt(),
            dtype=torch.float64,
            device=positions.device,
        )
        return SemanticLowering(
            goal=JointPositionGoal(
                TimedTrajectory(positions, None, None, dt, context.env_ids)
            )
        )


@dataclass(frozen=True)
class _PhaseFactory:
    names: tuple[str, ...]
    call_id: ClassVar[str] = _CALL
    revision: ClassVar[str] = "1"
    target_descriptor = MoveJoints.descriptor()

    @property
    def argument_contract(self) -> SemanticCallContract:
        return SemanticCallContract(required={"phase": self.names}, optional={})

    def create(
        self,
        *,
        simulation: Any,
        robot: _W1Robot,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> RegisteredSemanticLowerer:
        if engine.robot is not robot or tuple(robot.phases) != self.names:
            raise ValueError("The trajectory phases do not match the declared live W1.")
        return _PhaseLowerer(robot.phases)


class _MaterialAcceptance:
    def __init__(self, checks: dict[str, Callable[[], dict[str, Any]]]) -> None:
        self.checks = checks
        self.results: dict[str, dict[str, Any]] = {}

    def validate_validator(self, validator: Any, *, segment: Any) -> None:
        if validator.cfg.ref not in self.checks:
            raise ValueError(f"Unknown material-point condition {validator.cfg.ref!r}.")

    def validate(self, validator: Any, *, segment: Any) -> bool:
        name = validator.cfg.ref
        try:
            self.results[name] = self.checks[name]()
            passed = 1.0
        except (AssertionError, RuntimeError) as error:
            self.results[name] = {"failure": str(error)}
            passed = 0.0
        result = validator.spec.evaluate(
            {name: torch.tensor([[passed]])}, batch_size=1
        )[name]
        return bool((result.status == EvaluationStatus.SATISFIED).all())

    def validator_metadata(self, validator: Any, *, segment: Any) -> dict[str, Any]:
        return self.results.get(validator.cfg.ref, {})


def _joint_samples(demo: Any, steps: int) -> tuple[torch.Tensor, np.ndarray]:
    """Sample IK targets without advancing or modifying any native physics state."""
    import warp as wp

    desired_joint_rows = []
    desired_tcp_rows = []
    dt = demo.frame_dt
    with wp.ScopedDevice(demo.args.device):
        for index in range(1, steps + 1):
            instant = index * dt
            target, fingers = demo.plan(instant)
            for objective, rotation in zip(
                demo.rotations, demo.gripper_rotations(instant), strict=True
            ):
                objective.set_target_rotation(0, wp.vec4(*rotation))
            demo._solve_ik(target, fingers, iterations=demo.args.ik_iterations)
            desired_joint_rows.append(demo._public_joint_row())
            desired_tcp_rows.append(target)
    return torch.from_numpy(np.stack(desired_joint_rows)).unsqueeze(0), np.stack(
        desired_tcp_rows
    )


def _check_phase(task: str, name: str, demo: Any) -> dict[str, Any]:
    if task == "cut_bread":
        expected = {"approach_loaf": 1, "cut_first_slice": 2, "cut_second_slice": 3}[
            name
        ]
        counts = sorted(demo.cut.cohesion.components()[1].tolist())
        if len(counts) != expected:
            raise RuntimeError(f"{name} produced {counts} material components.")
        return {"piece_samples": counts}
    if task == "pour_rice" and demo.args.coupling == "two_way":
        cup, pot, spill = demo.rice_locations()
        if (name == "pour_and_upright" and (pot < 0.95 or spill > 0.02)) or (
            name != "pour_and_upright" and cup < 0.95
        ):
            raise RuntimeError(f"{name} observed rice fractions {(cup, pot, spill)}.")
        return {"cup_fraction": cup, "pot_fraction": pot, "spilled_fraction": spill}
    if task == "scoop_sand" and name == "lift_scoop":
        if demo.peak_lifted < 0.60:
            raise RuntimeError(
                f"The scoop lifted only {demo.peak_lifted:.1%} of the sand."
            )
        return {"peak_lifted_fraction": demo.peak_lifted}
    if task == "roll_dough":
        result = demo.measurements()
        if name == "first_pass" and result["thickness_mm"] >= 24.0:
            raise RuntimeError(
                f"The first pass left the dough at {result['thickness_mm']:.2f} mm."
            )
        if name == "second_pass" and result["axle_travel_rad"] < 0.20:
            raise RuntimeError("The roll completed without passive axle motion.")
        return result
    return {}


class _W1ProgramFactory:
    """Own one task extension registration and construct its live episode bridge."""

    def __init__(self, task: str) -> None:
        self.task = task
        phases = _PHASES[task]
        names = tuple(name for name, _ in phases)
        validators = tuple(
            name
            for name in names
            if name == names[-1] or task != "scoop_sand" or name == "lift_scoop"
        )
        profile = SimulationRobotSkillProfileBinding(
            profile_id=_W1Ports.robot_profile_id,
            resources=(
                RobotResource(
                    resource_id="w1",
                    endpoints={
                        "motion": ControlPartEndpoint(
                            control_part="w1_drives",
                            capabilities=frozenset({JOINT_POSITION_CAPABILITY}),
                        )
                    },
                ),
            ),
            presets=(
                SkillPolicyPreset(
                    "calibrated",
                    skill_option_templates={_CALL: MoveJointsOptions()},
                    effect_assurance=EffectAssurance.PROJECTED,
                    motion_policy=MotionPolicy(
                        dynamic_collision_mode=DynamicCollisionMode.OFF
                    ),
                    tracking_policy=TrackingPolicy.timed(),
                    recovery_policy=RecoveryPolicy(max_replans=0, max_skill_retries=0),
                    runner_cfg=ExecutionRunnerCfg(
                        minimum_cycle_time=0.0,
                        hold_on_completion=False,
                        hold_during_effect_verification=False,
                    ),
                ),
            ),
            default_preset="calibrated",
        )
        predicates = builtin_predicates()
        conditions = {
            name: predicates.compile(
                EvaluationSpec(
                    {
                        name: PredicateSpec(
                            "scalar_range",
                            {"value": name},
                            {"minimum": 1.0, "maximum": 1.0},
                        )
                    },
                    (name,),
                )
            )
            for name in validators
        }
        self.registration = SimulationTaskProgramRegistration(
            scene_binding=SimulationSceneBinding(_W1Ports.scene_registry_id),
            robot_profile_binding=profile,
            call_catalog=SemanticCallCatalog(
                (
                    SemanticCallDescriptor(
                        _CALL, RegisteredSemanticCall, MoveJoints.descriptor()
                    ),
                )
            ),
            registered_semantic_lowerer_factories=(_PhaseFactory(names),),
            evaluation_conditions=conditions,
        )

        self.steps = phases[-1][1]
        self.program = TaskProgramCfg(
            program_id=f"w1_{task}",
            integration=TaskProgramIntegrationCfg(
                robot_profile=_W1Ports.robot_profile_id,
                scene_registry=_W1Ports.scene_registry_id,
                runtime_preset="calibrated",
            ),
            program=SequenceCfg(
                items=tuple(
                    SegmentCfg(
                        name=name,
                        steps=InvokeCfg(
                            call=RegisteredSemanticCallCfg(
                                call_id=_CALL,
                                arguments={"phase": name},
                                resources={"primary": "w1"},
                            )
                        ),
                        validators=(
                            (ConditionValidatorCfg(ref=name),)
                            if name in validators
                            else ()
                        ),
                    )
                    for name in names
                )
            ),
        )

    def create_adapter(self, environment: Any) -> TaskProgramEnvironmentAdapter:
        demo = environment.sim.demo
        if demo.frame != 0 or demo.minimum_task_frames != self.steps:
            raise ValueError(
                "The calibrated Task Program requires a freshly reset workbench."
            )
        samples, tcp_samples = _joint_samples(demo, self.steps)
        start = 0
        phases = {}
        for name, stop in _PHASES[self.task]:
            phases[name] = samples[:, start:stop].to(environment.device)
            start = stop
        environment.robot.phases = phases
        environment._tcp_samples = tcp_samples
        final = _PHASES[self.task][-1][0]
        checks = {
            name: (
                environment._measure_completion
                if name == final
                else partial(_check_phase, self.task, name, demo)
            )
            for name in self.registration.catalog.evaluation_conditions
        }
        ports = _W1Ports(
            environment.robot,
            demo.scene,
            _MaterialAcceptance(checks),
            self.registration,
        )
        return TaskProgramEnvironmentAdapter(
            ports,
            step_dt=environment.step_dt,
            registration=self.registration,
        )
