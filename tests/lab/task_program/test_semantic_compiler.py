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

"""Tests for static semantic analysis and JIT invocation lowering."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import MethodType
from typing import ClassVar
from unittest.mock import Mock

import pytest
import torch

from embodichain.lab.sim.atomic_skills import (
    SkillOptions,
    Affordance,
    AffordanceSample,
    AntipodalAffordance,
    AtomicSkillEngine,
    BATCH_INVERSE_KINEMATICS_CAPABILITY,
    CARTESIAN_POSE_CAPABILITY,
    ControlPartCommandProfile,
    DynamicCollisionMode,
    EntityState,
    FORWARD_KINEMATICS_CAPABILITY,
    GRASP_CAPABILITY,
    GraspGoal,
    HandOverGoal,
    HandOverOptions,
    HeldObjectState,
    MotionPolicy,
    MoveEndEffector,
    MoveEndEffectorOptions,
    ObjectSemantics,
    PickUp,
    PickUpOptions,
    Place as PlaceSkill,
    PlaceGoal,
    PlaceOptions,
    PlanningContext,
    RecoveryPolicy,
    RobotObservation,
    SceneEntityPose,
    SkillDescriptor,
    TaskState,
)
from embodichain.lab.sim.atomic_skills.tracking import (
    JointPositionTrackingMetric,
    TrackingPolicy,
)
from embodichain.lab.task_program.semantics.calls import (
    HandOver,
    Pick,
    Place,
    RegisteredSemanticCall,
    SemanticCallDescriptor,
    SemanticPose,
    builtin_semantic_call_catalog,
)
from embodichain.lab.task_program.compiler.lowering import (
    ContainerRelationTargetGrounder,
    GroundedSemanticCall,
    HandOverPoseProvider,
    HandOverPoseTargets,
    HeldObjectGuardBaseline,
    RegisteredHeldObjectEffect,
    RegisteredSemanticLowerer,
    RegisteredSemanticEffect,
    RelationTargetGrounder,
    SemanticLowering,
    SemanticObjectTarget,
    SemanticRelationTarget,
    SemanticCallCompiler,
    SemanticWorkflow,
    SupportSurfaceRelationTargetGrounder,
)
from embodichain.lab.task_program.semantics.effects import (
    BinaryEffectClause,
    BinaryEvidenceKind,
    COMPOSITE_EFFECT_MONITOR_ID,
    COMPOSITE_EFFECT_MONITOR_REVISION,
    CompositeEffectMonitorFactory,
    ControlPartEvidenceAddress,
    EffectMonitor,
    EffectMonitorRef,
    EffectMonitorRegistry,
    HeldObjectRelation,
    HeldObjectStateExpectation,
    PoseRelationClause,
    PoseRelationExpectation,
    SemanticEffectKind,
    SemanticEffectSpec,
    SymbolicStateKey,
)
from embodichain.lab.task_program.semantics.integration import (
    BoundSemanticCall,
    SceneManifest,
    SemanticIntegrationManifest,
    SemanticValidationError,
)
from embodichain.lab.task_program.semantics.profiles import (
    ControlPartEndpoint,
    EffectAssurance,
    ResourceBinding,
    RobotResource,
    RobotSkillProfile,
    SkillPolicyPreset,
    WorkflowRecoveryPolicy,
)
from embodichain.lab.task_program.semantics.scene import (
    ContainerAffordance,
    GRASP_AFFORDANCE_CAPABILITY,
    PLACEMENT_TARGET_AFFORDANCE_REVISION,
    PLACE_IN_AFFORDANCE_CAPABILITY,
    PLACE_ON_AFFORDANCE_CAPABILITY,
    SceneAffordanceRef,
    SceneCollisionRole,
    SceneCollisionWorldMode,
    SceneEntityRegistration,
    SceneObjectRef,
    SceneRegistry,
    SupportSurfaceAffordance,
)

_MOTION_CAPABILITIES = frozenset(
    {
        BATCH_INVERSE_KINEMATICS_CAPABILITY,
        CARTESIAN_POSE_CAPABILITY,
        FORWARD_KINEMATICS_CAPABILITY,
    }
)
_PICK_TARGET = PickUp.descriptor()
_PLACE_TARGET = PlaceSkill.descriptor()


def _skill_option_templates(*, registered: bool = False) -> dict[str, SkillOptions]:
    """Return complete exact options for the test semantic catalog."""
    templates: dict[str, SkillOptions] = {
        "pick": PickUpOptions(),
        "place": PlaceOptions(),
        "hand_over": HandOverOptions(),
    }
    if registered:
        templates["vendor.inspect"] = PickUpOptions()
    return templates


def _preset(
    preset_id: str,
    *,
    registered: bool = False,
    **kwargs: object,
) -> SkillPolicyPreset:
    """Build one complete test preset."""
    kwargs.setdefault(
        "skill_option_templates",
        _skill_option_templates(registered=registered),
    )
    kwargs.setdefault("effect_assurance", EffectAssurance.VERIFIED)
    kwargs.setdefault(
        "effect_monitors",
        {
            semantic_id: EffectMonitorRef(
                COMPOSITE_EFFECT_MONITOR_ID,
                COMPOSITE_EFFECT_MONITOR_REVISION,
            )
            for semantic_id in ("pick", "place", "hand_over")
        },
    )
    return SkillPolicyPreset(preset_id, **kwargs)


class _PoseProvider:
    """Return a fixed pose while exposing observation call count."""

    def __init__(self, pose: torch.Tensor) -> None:
        self.pose = pose
        self.calls = 0

    def observe(
        self,
        *,
        timestamp: float,
        env_ids: torch.Tensor,
    ) -> EntityState:
        del timestamp, env_ids
        self.calls += 1
        return EntityState(self.pose)


class _GeometryProvider:
    """Return one opaque planner-facing geometry descriptor."""

    def get_geometry(self) -> object:
        return object()


class _FrameRelationGrounder(RelationTargetGrounder):
    """Explicit test contract: relation frame equals target object frame."""

    capability: ClassVar[str] = PLACE_ON_AFFORDANCE_CAPABILITY
    affordance_type: ClassVar[type[Affordance]] = Affordance
    affordance_revision: ClassVar[str] = "relation-v1"

    def ground(
        self,
        relation: SemanticRelationTarget,
        *,
        affordance: Affordance,
        context: PlanningContext,
    ) -> SceneEntityPose:
        del affordance, context
        return SceneEntityPose(relation.affordance.entity_id)


class _InspectLowerer(RegisteredSemanticLowerer):
    """Test extension proving a lowerer cannot replace compiler ownership."""

    call_id: ClassVar[str] = "vendor.inspect"
    target_descriptor: ClassVar[SkillDescriptor] = _PICK_TARGET

    def __init__(self) -> None:
        self.option_templates: list[SkillOptions] = []
        self.planning_masks: list[torch.Tensor | None] = []

    def lower(
        self,
        call: RegisteredSemanticCall,
        *,
        context: PlanningContext,
        bound: object,
        option_template: SkillOptions,
    ) -> SemanticLowering:
        del call, bound
        self.planning_masks.append(context.planning_mask)
        self.option_templates.append(option_template)
        return SemanticLowering(
            goal=GraspGoal(
                semantics=ObjectSemantics(
                    affordance=AntipodalAffordance(),
                    geometry={},
                    entity_id="cube",
                )
            )
        )


class _EffectfulInspectLowerer(_InspectLowerer):
    """Registered test call declaring one compiler-grounded attach effect."""

    effect_contract_kind: ClassVar[SemanticEffectKind] = SemanticEffectKind.ATTACH

    def lower(
        self,
        call: RegisteredSemanticCall,
        *,
        context: PlanningContext,
        bound: object,
        option_template: SkillOptions,
    ) -> SemanticLowering:
        lowering = super().lower(
            call,
            context=context,
            bound=bound,
            option_template=option_template,
        )
        return SemanticLowering(
            goal=lowering.goal,
            registered_effect=RegisteredSemanticEffect(
                effect_kind=SemanticEffectKind.ATTACH,
                held_objects=(
                    RegisteredHeldObjectEffect(
                        expectation_id="destination",
                        relation=HeldObjectRelation.ATTACHED,
                        object_id="cube",
                        slot_id="primary",
                    ),
                ),
            ),
        )


class _ReleasingInspectLowerer(_InspectLowerer):
    """Registered test call requiring one verified release baseline."""

    effect_contract_kind: ClassVar[SemanticEffectKind] = SemanticEffectKind.RELEASE

    def __init__(self, *, phase_checks: bool = False) -> None:
        super().__init__()
        self.phase_checks = phase_checks

    def lower(
        self,
        call: RegisteredSemanticCall,
        *,
        context: PlanningContext,
        bound: object,
        option_template: SkillOptions,
    ) -> SemanticLowering:
        lowering = super().lower(
            call,
            context=context,
            bound=bound,
            option_template=option_template,
        )
        return SemanticLowering(
            goal=lowering.goal,
            registered_effect=RegisteredSemanticEffect(
                effect_kind=SemanticEffectKind.RELEASE,
                held_objects=(
                    RegisteredHeldObjectEffect(
                        expectation_id="source",
                        relation=HeldObjectRelation.DETACHED,
                        object_id="cube",
                        slot_id="primary",
                        **(
                            {
                                "release_before_segment": "retract",
                                "retain_during_segments": ("approach",),
                            }
                            if self.phase_checks
                            else {}
                        ),
                    ),
                ),
            ),
        )


class _PlacingInspectLowerer(RegisteredSemanticLowerer):
    """Registered test call that sets the held cube down through ``Place``."""

    call_id: ClassVar[str] = "vendor.inspect"
    target_descriptor: ClassVar[SkillDescriptor] = _PLACE_TARGET
    effect_contract_kind: ClassVar[SemanticEffectKind] = SemanticEffectKind.RELEASE

    def lower(
        self,
        call: RegisteredSemanticCall,
        *,
        context: PlanningContext,
        bound: object,
        option_template: SkillOptions,
    ) -> SemanticLowering:
        del call, context, bound, option_template
        return SemanticLowering(
            goal=PlaceGoal(xpos=SceneEntityPose("table")),
            registered_effect=RegisteredSemanticEffect(
                effect_kind=SemanticEffectKind.RELEASE,
                held_objects=(
                    RegisteredHeldObjectEffect(
                        expectation_id="primary",
                        relation=HeldObjectRelation.DETACHED,
                        object_id="cube",
                        slot_id="primary",
                        release_before_segment="retract",
                        retain_during_segments=("approach",),
                    ),
                ),
            ),
        )


class _AcquiringInspectLowerer(_EffectfulInspectLowerer):
    def __init__(self, expectation_id: str = "destination") -> None:
        super().__init__()
        self.expectation_id = expectation_id

    def lower(
        self,
        call: RegisteredSemanticCall,
        *,
        context: PlanningContext,
        bound: object,
        option_template: SkillOptions,
    ) -> SemanticLowering:
        result = super().lower(
            call, context=context, bound=bound, option_template=option_template
        )
        return replace(
            result,
            registered_effect=replace(
                result.registered_effect,
                held_objects=tuple(
                    replace(
                        item,
                        expectation_id=self.expectation_id,
                        acquire_before_segment="lift",
                        retain_during_segments=("lift",),
                    )
                    for item in result.registered_effect.held_objects
                ),
            ),
        )


class _RetainingInspectLowerer(_InspectLowerer):
    """Test extension that safely exposes retained-object look-ahead."""

    def __init__(self, target: SemanticPose) -> None:
        super().__init__()
        self.target = target.snapshot()

    def pick_lookahead_targets(
        self,
        call: RegisteredSemanticCall,
        *,
        picked_object: SceneObjectRef,
        bound: BoundSemanticCall,
        previous_target: SemanticObjectTarget | None,
    ) -> tuple[SemanticObjectTarget, ...] | None:
        del call, picked_object, bound, previous_target
        return (SemanticObjectTarget(pose=self.target),)


class _StatePreservingInspectLowerer(_InspectLowerer):
    """Test extension declaring an exact effectless symbolic-state contract."""

    preserves_symbolic_state: ClassVar[bool] = True


class _DerivedGraspGoal(GraspGoal):
    """Executable subclass that an extension must not smuggle into the core."""


class _SubclassOutputLowerer(RegisteredSemanticLowerer):
    """Try to bypass exact target contracts with executable subclasses."""

    call_id: ClassVar[str] = "vendor.inspect"
    target_descriptor: ClassVar[SkillDescriptor] = _PICK_TARGET

    def __init__(self, output: str) -> None:
        self.output = output

    def lower(
        self,
        call: RegisteredSemanticCall,
        *,
        context: PlanningContext,
        bound: BoundSemanticCall,
        option_template: SkillOptions,
    ) -> SemanticLowering:
        del call, context, bound, option_template
        semantics = ObjectSemantics(
            affordance=AntipodalAffordance(),
            geometry={},
            entity_id="cube",
        )
        if self.output == "goal":
            return SemanticLowering(goal=_DerivedGraspGoal(semantics=semantics))
        return SemanticLowering(
            goal=GraspGoal(semantics=semantics),
            skill_options=PickUpOptions(pre_grasp_distance=0.99),
        )


class _DualCenterHandOverProvider(HandOverPoseProvider):
    """Resolve named dual-arm handover poses without observing during analysis."""

    provider_id: ClassVar[str] = "dual_center"

    def __init__(self) -> None:
        self.calls = 0

    def resolve(
        self,
        call: HandOver,
        *,
        context: PlanningContext,
        bound: BoundSemanticCall,
    ) -> HandOverPoseTargets:
        del call, context, bound
        self.calls += 1
        return HandOverPoseTargets(
            final=SemanticObjectTarget(pose=SceneEntityPose("table_top")),
        )


class _CountingRelationMonitorFactory(CompositeEffectMonitorFactory):
    """Count monitor construction without changing built-in behavior."""

    def __init__(self) -> None:
        self.calls = 0

    def create(
        self,
        spec: SemanticEffectSpec,
        ref: EffectMonitorRef,
    ) -> EffectMonitor:
        self.calls += 1
        return super().create(spec, ref)


class _BadCreatingRelationMonitorFactory(CompositeEffectMonitorFactory):
    """Return an invalid monitor value after successful static validation."""

    def create(
        self,
        spec: SemanticEffectSpec,
        ref: EffectMonitorRef,
    ) -> EffectMonitor:
        del spec, ref
        return object()  # type: ignore[return-value]


def _scene_registry(
    *,
    dynamic_collision: bool = False,
    grasp_geometry: AntipodalAffordance | None = None,
) -> tuple[SceneRegistry, tuple[_PoseProvider, _PoseProvider]]:
    cube_provider = _PoseProvider(torch.eye(4).repeat(2, 1, 1))
    table_pose = torch.eye(4).repeat(2, 1, 1)
    table_pose[:, 0, 3] = 0.6
    table_provider = _PoseProvider(table_pose)
    cube = SceneObjectRef("cube")
    table = SceneObjectRef("table")
    grasp = SceneAffordanceRef("cube_grasp")
    table_top = SceneAffordanceRef("table_top")
    registry = SceneRegistry(
        (
            SceneEntityRegistration(
                ref=cube,
                state_provider=cube_provider,
                semantic_type="cube",
                default_affordances={GRASP_AFFORDANCE_CAPABILITY: grasp},
                geometry_provider=(_GeometryProvider() if dynamic_collision else None),
                collision_role=(
                    SceneCollisionRole.DYNAMIC
                    if dynamic_collision
                    else SceneCollisionRole.NONE
                ),
            ),
            SceneEntityRegistration(
                ref=grasp,
                parent=cube,
                native_name="grasp",
                affordance=grasp_geometry or AntipodalAffordance(),
                affordance_capabilities=frozenset({GRASP_AFFORDANCE_CAPABILITY}),
                affordance_revision="grasp-v1",
                relative_pose=torch.eye(4),
            ),
            SceneEntityRegistration(
                ref=table,
                state_provider=table_provider,
                semantic_type="table",
                default_affordances={PLACE_ON_AFFORDANCE_CAPABILITY: table_top},
            ),
            SceneEntityRegistration(
                ref=table_top,
                parent=table,
                native_name="top",
                affordance=Affordance(),
                affordance_capabilities=frozenset({PLACE_ON_AFFORDANCE_CAPABILITY}),
                affordance_revision="relation-v1",
                relative_pose=torch.eye(4),
            ),
        ),
        collision_world_mode=(
            SceneCollisionWorldMode.PER_ENV if dynamic_collision else None
        ),
    )
    return registry, (cube_provider, table_provider)


def _profile(
    *,
    preset: SkillPolicyPreset | None = None,
    registered: bool = False,
) -> RobotSkillProfile:
    return RobotSkillProfile(
        profile_id="test_robot",
        resources={
            "manipulator": RobotResource(
                resource_id="manipulator",
                endpoints={
                    "motion": ControlPartEndpoint(
                        control_part="arm",
                        capabilities=_MOTION_CAPABILITIES,
                    ),
                    "grasp": ControlPartEndpoint(
                        control_part="hand",
                        capabilities=frozenset({GRASP_CAPABILITY}),
                    ),
                },
            )
        },
        command_profiles={
            "hand": ControlPartCommandProfile.joint_positions(
                open=torch.tensor([0.0]),
                grasp=torch.tensor([1.0]),
            )
        },
        presets={
            "safe": (
                _preset("safe", registered=registered) if preset is None else preset
            )
        },
        default_preset="safe",
    )


def _dual_profile(
    *,
    provider_id: str | None = "dual_center",
    preset: SkillPolicyPreset | None = None,
) -> RobotSkillProfile:
    resources = {
        side: RobotResource(
            resource_id=side,
            endpoints={
                "motion": ControlPartEndpoint(
                    control_part=f"{side}_arm",
                    capabilities=_MOTION_CAPABILITIES,
                ),
                "grasp": ControlPartEndpoint(
                    control_part=f"{side}_hand",
                    capabilities=frozenset({GRASP_CAPABILITY}),
                ),
            },
        )
        for side in ("left", "right")
    }
    return RobotSkillProfile(
        profile_id="dual_robot",
        resources=resources,
        command_profiles={
            f"{side}_hand": ControlPartCommandProfile.joint_positions(
                open=torch.tensor([0.0]),
                grasp=torch.tensor([1.0]),
            )
            for side in ("left", "right")
        },
        defaults={
            "pick_up": ResourceBinding({"primary": "left"}),
            "hand_over": ResourceBinding({"source": "left", "destination": "right"}),
        },
        presets={"safe": _preset("safe") if preset is None else preset},
        default_preset="safe",
        grounding_providers=({} if provider_id is None else {"hand_over": provider_id}),
    )


def _engine(
    profile: RobotSkillProfile,
    *,
    supports_dynamic_collision_world: bool = False,
) -> AtomicSkillEngine:
    robot = Mock()
    robot.device = torch.device("cpu")
    control_parts = tuple(
        sorted(
            {
                endpoint.control_part
                for resource in profile.resources.values()
                for endpoint in resource.endpoints.values()
                if type(endpoint) is ControlPartEndpoint
            }
        )
    )
    joint_ids = {name: [index] for index, name in enumerate(control_parts)}
    robot.dof = len(control_parts)
    robot.control_parts = {name: object() for name in control_parts}
    robot.get_qpos.return_value = torch.zeros(2, robot.dof)
    robot.get_qvel.return_value = torch.zeros(2, robot.dof)
    robot.get_joint_ids.side_effect = lambda name: joint_ids[name]
    robot.get_solver.return_value = object()
    generator = Mock()
    generator.robot = robot
    generator.device = torch.device("cpu")
    generator.planner.cfg.planner_type = "stub_planner"
    generator.supports_dynamic_collision_world = supports_dynamic_collision_world
    return AtomicSkillEngine(
        generator,
        control_profiles=profile.skill_control_profiles(),
    )


def _integration(
    registry: SceneRegistry,
    *,
    registered: bool = False,
    registered_target: SkillDescriptor = _PICK_TARGET,
    profile: RobotSkillProfile | None = None,
    supports_dynamic_collision_world: bool = False,
) -> tuple[SemanticIntegrationManifest, AtomicSkillEngine]:
    selected_profile = _profile(registered=registered) if profile is None else profile
    catalog = builtin_semantic_call_catalog()
    if registered:
        assert registered_target.binding_contract is not None
        catalog = catalog.with_descriptor(
            SemanticCallDescriptor(
                call_id="vendor.inspect",
                spec_type=RegisteredSemanticCall,
                target_descriptor=registered_target,
            )
        )
    manifest = SemanticIntegrationManifest(
        scene=SceneManifest.from_registry(registry),
        robot_profile=selected_profile,
        call_catalog=catalog,
    )
    return manifest, _engine(
        selected_profile,
        supports_dynamic_collision_world=supports_dynamic_collision_world,
    )


def _compiler(
    registry: SceneRegistry,
    *,
    registered: bool = False,
    registered_target: SkillDescriptor = _PICK_TARGET,
    relation_grounders: tuple[RelationTargetGrounder, ...] = (
        _FrameRelationGrounder(),
    ),
    registered_lowerers: tuple[RegisteredSemanticLowerer, ...] = (),
    handover_pose_providers: tuple[HandOverPoseProvider, ...] = (),
    profile: RobotSkillProfile | None = None,
    effect_monitor_registry: EffectMonitorRegistry | None = None,
    supports_dynamic_collision_world: bool = False,
) -> tuple[SemanticCallCompiler, AtomicSkillEngine]:
    manifest, engine = _integration(
        registry,
        registered=registered,
        registered_target=registered_target,
        profile=profile,
        supports_dynamic_collision_world=supports_dynamic_collision_world,
    )
    bound = manifest.bind(registry, engine)
    return (
        SemanticCallCompiler(
            bound,
            relation_grounders=relation_grounders,
            registered_lowerers=registered_lowerers,
            handover_pose_providers=handover_pose_providers,
            effect_monitor_registry=effect_monitor_registry,
        ),
        engine,
    )


def _context(
    registry: SceneRegistry,
    *,
    task: TaskState | None = None,
    timestamp: float = 0.0,
    robot_dof: int = 2,
) -> PlanningContext:
    env_ids = torch.tensor([0, 1], dtype=torch.long)
    scene = registry.make_scene_provider(
        translation_threshold=0.0,
        rotation_threshold=0.0,
    ).snapshot(timestamp=timestamp, env_ids=env_ids)
    return PlanningContext(
        robot=RobotObservation(
            timestamp=timestamp,
            qpos=torch.zeros(2, robot_dof),
            qvel=torch.zeros(2, robot_dof),
        ),
        task=TaskState.empty(2, "cpu") if task is None else task,
        scene=scene,
        env_ids=env_ids,
    )


def _held_context(
    registry: SceneRegistry,
    semantics: ObjectSemantics,
    object_to_eef: torch.Tensor,
    *,
    env_mask: torch.Tensor | None = None,
    task_state_key: str = "manipulator",
    robot_dof: int = 2,
) -> PlanningContext:
    held = HeldObjectState(
        semantics=semantics,
        object_to_eef=object_to_eef,
        grasp_xpos=torch.eye(4).repeat(2, 1, 1),
        env_mask=env_mask,
    )
    return _context(
        registry,
        task=TaskState(
            batch_size=2,
            device="cpu",
            held_objects={task_state_key: held},
        ),
        robot_dof=robot_dof,
    )


@pytest.mark.parametrize(
    ("grounder", "capability", "affordance_type"),
    (
        (
            SupportSurfaceRelationTargetGrounder(),
            PLACE_ON_AFFORDANCE_CAPABILITY,
            SupportSurfaceAffordance,
        ),
        (
            ContainerRelationTargetGrounder(),
            PLACE_IN_AFFORDANCE_CAPABILITY,
            ContainerAffordance,
        ),
    ),
)
def test_builtin_relation_grounders_preserve_late_pose_and_confidence(
    grounder: RelationTargetGrounder,
    capability: str,
    affordance_type: type[Affordance],
) -> None:
    """Production relation grounders keep target frames live and typed."""
    registry, _ = _scene_registry()
    relation = SemanticRelationTarget(
        capability=capability,
        affordance=SceneAffordanceRef("declared_target"),
        payload_type=affordance_type,
        payload_revision=PLACEMENT_TARGET_AFFORDANCE_REVISION,
    )

    target = grounder.ground(
        relation,
        affordance=affordance_type(minimum_confidence=0.65),
        context=_context(registry),
    )

    assert type(target) is SceneEntityPose
    assert target.entity_id == "declared_target"
    assert target.relative_pose is None
    assert target.minimum_confidence == pytest.approx(0.65)


def test_container_relation_grounder_applies_release_clearance() -> None:
    """Container placement releases above, without changing its final frame."""
    registry, _ = _scene_registry()
    relation = SemanticRelationTarget(
        capability=PLACE_IN_AFFORDANCE_CAPABILITY,
        affordance=SceneAffordanceRef("declared_target"),
        payload_type=ContainerAffordance,
        payload_revision=PLACEMENT_TARGET_AFFORDANCE_REVISION,
    )

    target = ContainerRelationTargetGrounder().ground(
        relation,
        affordance=ContainerAffordance(
            minimum_confidence=0.65,
            release_clearance=0.12,
        ),
        context=_context(registry),
    )

    assert target.entity_id == "declared_target"
    assert target.relative_pose is not None
    assert torch.equal(target.relative_pose[:3, :3], torch.eye(3))
    assert target.relative_pose[:3, 3].tolist() == pytest.approx([0.0, 0.0, 0.12])
    assert target.minimum_confidence == pytest.approx(0.65)


def test_curated_analysis_selects_exact_preset_monitor_without_creating_it() -> None:
    registry, providers = _scene_registry()
    factory = _CountingRelationMonitorFactory()
    compiler, _ = _compiler(
        registry,
        effect_monitor_registry=EffectMonitorRegistry((factory,)),
    )

    workflow = compiler.analyze((Pick(object=SceneObjectRef("cube")),))

    monitor_ref = workflow.calls[0].effect_monitor_ref
    assert monitor_ref is not None
    assert monitor_ref.monitor_id == COMPOSITE_EFFECT_MONITOR_ID
    assert monitor_ref.revision == COMPOSITE_EFFECT_MONITOR_REVISION
    assert workflow.calls[0].symbolic_writes == frozenset(
        {SymbolicStateKey.held_object("manipulator")}
    )
    assert not workflow.calls[0].opaque_symbolic_effect
    assert factory.calls == 0
    assert [provider.calls for provider in providers] == [0, 0]


def test_curated_analysis_selects_monitors_per_semantic_call() -> None:
    registry, _ = _scene_registry()
    profile = _profile(
        preset=_preset(
            "safe",
            effect_monitors={
                "pick": EffectMonitorRef(
                    COMPOSITE_EFFECT_MONITOR_ID,
                    COMPOSITE_EFFECT_MONITOR_REVISION,
                ),
                "place": EffectMonitorRef(
                    COMPOSITE_EFFECT_MONITOR_ID,
                    COMPOSITE_EFFECT_MONITOR_REVISION,
                ),
            },
        )
    )
    compiler, _ = _compiler(registry, profile=profile)

    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube")),
            Place(
                object=SceneObjectRef("cube"),
                at=SemanticPose((0.5, 0.0, 0.3), (0.0, 0.0, 0.0, 1.0)),
            ),
        )
    )

    assert workflow.calls[0].effect_monitor_ref is not None
    assert workflow.calls[1].effect_monitor_ref is not None


def test_verified_curated_analysis_rejects_missing_monitor() -> None:
    registry, _ = _scene_registry()
    profile = _profile(
        preset=_preset("safe", effect_monitors={}),
    )
    compiler, _ = _compiler(registry, profile=profile)

    with pytest.raises(SemanticValidationError) as error:
        compiler.analyze((Pick(object=SceneObjectRef("cube")),))

    assert error.value.diagnostic.code == "missing_effect_monitor"


def test_trajectory_only_analysis_omits_effect_contracts_gates_and_guards() -> None:
    """Open-loop presets lower Pick without installing physical verification."""
    registry, _ = _scene_registry()
    profile = _profile(
        preset=_preset(
            "safe",
            effect_assurance=EffectAssurance.PROJECTED,
            effect_monitors={},
        ),
    )
    compiler, _ = _compiler(registry, profile=profile)

    workflow = compiler.analyze((Pick(object=SceneObjectRef("cube")),))
    grounded = compiler.ground(workflow, 0, _context(registry))

    assert workflow.calls[0].effect_monitor_ref is None
    assert grounded.effect_spec is None
    assert grounded.effect_monitor is None
    assert grounded.effect_gates == ()
    assert grounded.effect_guards == ()
    assert grounded.invocation.phase_effect_gates == ()


def test_uninstalled_effect_monitor_fails_analysis_without_factory_creation() -> None:
    registry, providers = _scene_registry()
    factory = _CountingRelationMonitorFactory()
    profile = _profile(
        preset=_preset(
            "safe",
            effect_monitors={
                "pick": EffectMonitorRef("test.not_installed", "1"),
            },
        ),
    )
    compiler, _ = _compiler(
        registry,
        profile=profile,
        effect_monitor_registry=EffectMonitorRegistry((factory,)),
    )

    with pytest.raises(SemanticValidationError) as error:
        compiler.analyze((Pick(object=SceneObjectRef("cube")),))

    assert error.value.diagnostic.code == "effect_monitor_not_installed"
    assert factory.calls == 0
    assert [provider.calls for provider in providers] == [0, 0]


def test_invalid_effect_monitor_config_fails_analysis_without_side_effects() -> None:
    registry, providers = _scene_registry()
    factory = _CountingRelationMonitorFactory()
    profile = _profile(
        preset=_preset(
            "safe",
            effect_monitors={
                "pick": EffectMonitorRef(
                    COMPOSITE_EFFECT_MONITOR_ID,
                    COMPOSITE_EFFECT_MONITOR_REVISION,
                    {
                        "attached_translation_threshold": 0.10,
                        "detached_translation_threshold": 0.05,
                    },
                ),
            },
        ),
    )
    compiler, _ = _compiler(
        registry,
        profile=profile,
        effect_monitor_registry=EffectMonitorRegistry((factory,)),
    )

    with pytest.raises(SemanticValidationError) as error:
        compiler.analyze((Pick(object=SceneObjectRef("cube")),))

    diagnostic = error.value.diagnostic
    assert diagnostic.code == "invalid_effect_monitor_config"
    assert diagnostic.path == ("workflow", 0, "effect_monitor")
    assert factory.calls == 0
    assert [provider.calls for provider in providers] == [0, 0]


@pytest.mark.parametrize("invocation_id", [None, "program/segment-1:0"])
def test_pick_effect_spec_binds_destination_and_fresh_monitor_per_grounding(
    invocation_id: str | None,
) -> None:
    registry, _ = _scene_registry()
    compiler, _ = _compiler(registry)
    workflow = compiler.analyze((Pick(object=SceneObjectRef("cube")),))
    context = _context(registry)

    first = compiler.ground(workflow, 0, context, invocation_id=invocation_id)
    repeated = compiler.ground(workflow, 0, context, invocation_id=invocation_id)
    revised = compiler.ground(
        workflow, 0, context, revision=1, invocation_id=invocation_id
    )

    spec = first.effect_spec
    assert spec is not None
    assert spec.semantic_id == "pick"
    assert spec.effect_kind is SemanticEffectKind.ATTACH
    assert spec.skill_id == first.invocation.skill_id
    assert spec.invocation_id == first.invocation.invocation_id
    assert spec.invocation_id == (invocation_id or f"{workflow.workflow_id}:0")
    assert spec.invocation_revision == 0
    torch.testing.assert_close(spec.env_ids, context.env_ids)
    assert len(spec.state_expectations) == 1
    relation = spec.state_expectations[0]
    assert isinstance(relation, HeldObjectStateExpectation)
    assert relation.expectation_id == "destination"
    assert relation.relation is HeldObjectRelation.ATTACHED
    assert relation.object_id == "cube"
    assert relation.slot_id == "primary"
    assert relation.resource_id == "manipulator"
    assert relation.task_state_key == "manipulator"
    pose, constraint = spec.clauses
    assert isinstance(pose, PoseRelationClause)
    assert pose.expectation is PoseRelationExpectation.MATCHED
    assert pose.baseline_object_to_endpoint is None
    assert pose.source.address == ControlPartEvidenceAddress("arm", "pose_relation")
    assert isinstance(constraint, BinaryEffectClause)
    assert constraint.evidence_kind is BinaryEvidenceKind.CONSTRAINT
    assert constraint.expected is True
    assert constraint.source.address == ControlPartEvidenceAddress("hand", "constraint")
    assert (
        first.analyzed.bound.binding.skill_binding.endpoint(
            "primary", "motion"
        ).task_state_key
        == "manipulator"
    )
    assert first.effect_monitor is not None
    assert repeated.effect_monitor is not None
    assert revised.effect_monitor is not None
    assert repeated.effect_monitor is not first.effect_monitor
    assert revised.effect_monitor is not first.effect_monitor
    assert repeated.effect_spec is not None
    assert repeated.effect_spec.invocation_revision == 0
    assert revised.effect_spec is not None
    assert revised.effect_spec.invocation_revision == 1
    assert revised.effect_monitor.spec.invocation_revision == 1
    assert len(first.effect_guards) == 1
    guard = first.effect_guards[0]
    assert guard.guard_id == "destination_attached"
    assert guard.active_segments == ("lift",)
    assert guard.baseline is HeldObjectGuardBaseline.PLANNED_EFFECT
    assert guard.task_state_key == "manipulator"
    assert guard.invalidation_task_state_keys == ("manipulator",)
    assert guard.retry_action is True
    assert guard.effect_monitor is not first.effect_monitor
    assert guard.effect_spec.effect_kind is SemanticEffectKind.ATTACH
    assert repeated.effect_guards[0].effect_monitor is not guard.effect_monitor
    assert len(first.effect_gates) == 1
    gate = first.effect_gates[0]
    assert gate.gate_id == "destination_acquired"
    assert gate.segment_name == "lift"
    assert gate.retry_action is True
    assert gate.effect_monitor is not first.effect_monitor
    assert gate.effect_monitor is not guard.effect_monitor
    assert gate.effect_spec.state_expectations[0].expectation_id == "destination"
    assert gate.effect_spec.effect_kind is SemanticEffectKind.ATTACH
    assert first.invocation.phase_effect_gates == (gate.requirement,)
    assert repeated.effect_gates[0].effect_monitor is not gate.effect_monitor


def test_place_effect_spec_binds_source_and_verified_detach_baseline() -> None:
    registry, _ = _scene_registry()
    compiler, _ = _compiler(registry)
    pick_workflow = compiler.analyze((Pick(object=SceneObjectRef("cube")),))
    pick = compiler.ground(pick_workflow, 0, _context(registry))
    semantics = pick.invocation.goal.semantics
    object_to_eef = torch.eye(4).repeat(2, 1, 1)
    object_to_eef[:, 2, 3] = 0.12
    context = _held_context(registry, semantics, object_to_eef)
    workflow = compiler.analyze(
        (
            Place(
                object=SceneObjectRef("cube"),
                at=SemanticPose(
                    (0.5, -0.2, 0.4),
                    (0.0, 0.0, 0.0, 1.0),
                ),
            ),
        )
    )

    assert workflow.calls[0].symbolic_writes == frozenset(
        {SymbolicStateKey.held_object("manipulator")}
    )
    grounded = compiler.ground(workflow, 0, context)

    spec = grounded.effect_spec
    assert spec is not None
    assert spec.semantic_id == "place"
    assert spec.effect_kind is SemanticEffectKind.RELEASE
    assert len(spec.state_expectations) == 1
    relation = spec.state_expectations[0]
    assert isinstance(relation, HeldObjectStateExpectation)
    assert relation.expectation_id == "source"
    assert relation.relation is HeldObjectRelation.DETACHED
    assert relation.object_id == "cube"
    assert relation.slot_id == "primary"
    assert relation.resource_id == "manipulator"
    assert relation.task_state_key == "manipulator"
    pose, constraint = spec.clauses
    assert isinstance(pose, PoseRelationClause)
    assert pose.expectation is PoseRelationExpectation.SEPARATED
    assert pose.baseline_object_to_endpoint is not None
    torch.testing.assert_close(
        pose.baseline_object_to_endpoint,
        object_to_eef,
    )
    assert isinstance(constraint, BinaryEffectClause)
    assert constraint.expected is False
    assert len(grounded.effect_guards) == 1
    guard = grounded.effect_guards[0]
    assert guard.guard_id == "source_attached"
    assert guard.active_segments == ("approach",)
    assert guard.baseline is HeldObjectGuardBaseline.VERIFIED_TASK_STATE
    assert guard.task_state_key == "manipulator"
    assert guard.invalidation_task_state_keys == ("manipulator",)
    assert guard.retry_action is False
    guard_pose, guard_constraint = guard.effect_spec.clauses
    assert isinstance(guard_pose, PoseRelationClause)
    assert guard_pose.expectation is PoseRelationExpectation.MATCHED
    assert guard_pose.baseline_object_to_endpoint is None
    assert isinstance(guard_constraint, BinaryEffectClause)
    assert guard_constraint.expected is True
    assert len(grounded.effect_gates) == 1
    gate = grounded.effect_gates[0]
    assert gate.gate_id == "source_released"
    assert gate.segment_name == "retract"
    assert gate.retry_action is True
    assert gate.effect_spec.effect_kind is SemanticEffectKind.RELEASE
    gate_relation = gate.effect_spec.state_expectations[0]
    assert isinstance(gate_relation, HeldObjectStateExpectation)
    assert gate_relation.expectation_id == "source"
    assert gate_relation.relation is HeldObjectRelation.DETACHED
    (gate_constraint,) = gate.effect_spec.clauses
    assert isinstance(gate_constraint, BinaryEffectClause)
    assert gate_constraint.expected is False
    assert grounded.invocation.phase_effect_gates == (gate.requirement,)


@pytest.mark.parametrize(
    "final_target, skill_retries, workflow_attempts, retry_source_loss",
    [
        (None, 0, 0, True),
        (SemanticPose((0.0, -0.2, 0.6), (0.0, 0.0, 0.0, 1.0)), 0, 2, False),
        (None, 1, 2, True),
    ],
)
def test_handover_effect_spec_binds_source_and_destination_relations(
    final_target: SemanticPose | None,
    skill_retries: int,
    workflow_attempts: int,
    retry_source_loss: bool,
) -> None:
    registry, _ = _scene_registry()
    provider = _DualCenterHandOverProvider()
    compiler, _ = _compiler(
        registry,
        profile=_dual_profile(
            preset=_preset(
                "safe",
                recovery_policy=RecoveryPolicy(max_skill_retries=skill_retries),
                workflow_recovery_policy=WorkflowRecoveryPolicy(workflow_attempts),
            )
        ),
        handover_pose_providers=(provider,),
    )
    workflow = compiler.analyze(
        (HandOver(object=SceneObjectRef("cube"), final_target=final_target),)
    )

    assert workflow.calls[0].symbolic_writes == frozenset(
        {
            SymbolicStateKey.held_object("left"),
            SymbolicStateKey.held_object("right"),
        }
    )
    grounded = compiler.ground(workflow, 0, _context(registry, robot_dof=4))

    spec = grounded.effect_spec
    assert spec is not None
    assert spec.semantic_id == "hand_over"
    assert spec.effect_kind is SemanticEffectKind.RELEASE
    assert tuple(relation.expectation_id for relation in spec.state_expectations) == (
        "source",
        "destination",
    )
    source, destination = spec.state_expectations
    assert isinstance(source, HeldObjectStateExpectation)
    assert source.relation is HeldObjectRelation.DETACHED
    assert source.object_id == "cube"
    assert source.slot_id == "source"
    assert source.resource_id == "left"
    assert source.task_state_key == "left"
    source_constraint, destination_constraint = spec.clauses
    assert isinstance(source_constraint, BinaryEffectClause)
    assert source_constraint.expected is False
    assert isinstance(destination, HeldObjectStateExpectation)
    assert destination.relation is HeldObjectRelation.DETACHED
    assert destination.object_id == "cube"
    assert destination.slot_id == "destination"
    assert destination.resource_id == "right"
    assert destination.task_state_key == "right"
    assert isinstance(destination_constraint, BinaryEffectClause)
    assert destination_constraint.expected is False
    assert {
        clause["clause_id"]: clause["expected"]
        for clause in spec.to_metadata()["clauses"]
    } == {"source.constraint": False, "destination.constraint": False}
    assert type(grounded.invocation.goal) is HandOverGoal
    assert type(grounded.invocation.skill_options) is HandOverOptions
    assert grounded.invocation.skill_options.release_at_target is True
    assert tuple(guard.guard_id for guard in grounded.effect_guards) == (
        "source_attached",
        "destination_attached",
    )
    source_guard, destination_guard = grounded.effect_guards
    assert source_guard.active_segments == (
        "pickup_transport",
        "receive_approach",
        "receive_close",
    )
    assert source_guard.baseline is HeldObjectGuardBaseline.PLANNED_EFFECT
    assert source_guard.task_state_key == "left"
    assert source_guard.invalidation_task_state_keys == ("left",)
    assert source_guard.retry_action is retry_source_loss
    assert destination_guard.active_segments == ("handover_release", "place")
    assert destination_guard.baseline is HeldObjectGuardBaseline.PLANNED_EFFECT
    assert destination_guard.task_state_key == "right"
    assert destination_guard.invalidation_task_state_keys == ("left", "right")
    assert destination_guard.retry_action is True
    assert tuple(gate.gate_id for gate in grounded.effect_gates) == (
        "source_acquired",
        "destination_acquired",
        "source_released",
    )
    source_acquired, destination_acquired, source_released = grounded.effect_gates
    assert source_acquired.segment_name == "pickup_transport"
    assert destination_acquired.segment_name == "handover_release"
    assert source_released.segment_name == "place"
    assert all(gate.retry_action for gate in grounded.effect_gates)
    assert source_acquired.effect_monitor is not source_guard.effect_monitor
    assert destination_acquired.effect_monitor is not destination_guard.effect_monitor
    source_acquired_relation = source_acquired.effect_spec.state_expectations[0]
    destination_acquired_relation = destination_acquired.effect_spec.state_expectations[
        0
    ]
    assert isinstance(source_acquired_relation, HeldObjectStateExpectation)
    assert isinstance(destination_acquired_relation, HeldObjectStateExpectation)
    assert source_acquired_relation.relation is HeldObjectRelation.ATTACHED
    assert destination_acquired_relation.relation is HeldObjectRelation.ATTACHED
    for gate, expected in zip(grounded.effect_gates, (True, True, False), strict=True):
        assert [
            clause["expected"]
            for clause in gate.effect_spec.to_metadata()["clauses"]
            if clause.get("evidence_kind") == "constraint"
        ] == [expected]

    assert grounded.invocation.phase_effect_gates == tuple(
        gate.requirement for gate in grounded.effect_gates
    )


def test_handover_retention_requires_explicit_policy_and_verified_source() -> None:
    registry, _ = _scene_registry()
    provider = _DualCenterHandOverProvider()
    default_compiler, _ = _compiler(
        registry,
        profile=_dual_profile(),
        handover_pose_providers=(provider,),
    )
    with pytest.raises(SemanticValidationError) as mismatch:
        default_compiler.analyze(
            (
                Pick(object=SceneObjectRef("cube")),
                HandOver(object=SceneObjectRef("cube")),
            )
        )
    assert mismatch.value.diagnostic.code == "invalid_object_state_flow"
    templates = _skill_option_templates()
    templates["hand_over"] = replace(templates["hand_over"], release_at_target=False)
    compiler, _ = _compiler(
        registry,
        profile=_dual_profile(preset=_preset("safe", skill_option_templates=templates)),
        handover_pose_providers=(provider,),
    )
    workflow = compiler.analyze((HandOver(object=SceneObjectRef("cube")),))
    with pytest.raises(SemanticValidationError):
        compiler.ground(workflow, 0, _context(registry, robot_dof=4))
    pick_workflow = compiler.analyze((Pick(object=SceneObjectRef("cube")),))
    semantics = compiler.ground(
        pick_workflow,
        0,
        _context(registry, robot_dof=4),
    ).invocation.goal.semantics
    context = _held_context(
        registry,
        semantics,
        torch.eye(4).repeat(2, 1, 1),
        task_state_key="left",
        robot_dof=4,
    )

    grounded = compiler.ground(workflow, 0, context)

    assert workflow.calls[0].handover_from_held is True
    assert grounded.analyzed.handover_from_held is True
    assert grounded.analyzed.effect_kind is SemanticEffectKind.TRANSFER
    assert grounded.analyzed.requires_verified_held_object is True
    assert type(grounded.invocation.skill_options) is HandOverOptions
    assert grounded.invocation.skill_options.release_at_target is False
    assert (
        workflow.calls[0]
        .bound.preset.skill_option_template("hand_over")
        .release_at_target
        is False
    )
    assert tuple(gate.gate_id for gate in grounded.effect_gates) == (
        "destination_acquired",
    )
    assert tuple(gate.segment_name for gate in grounded.effect_gates) == (
        "handover_release",
    )
    source_guard, destination_guard = grounded.effect_guards
    assert source_guard.active_segments == (
        "transfer",
        "receive_approach",
        "receive_close",
        "receive_hold",
    )
    assert destination_guard.active_segments == (
        "handover_release",
        "source_retreat",
    )
    assert destination_guard.retry_action is False


def test_registered_call_without_monitor_has_no_effect_contract() -> None:
    registry, _ = _scene_registry()
    factory = _CountingRelationMonitorFactory()
    templates = _skill_option_templates(registered=True)
    templates["vendor.inspect"] = PickUpOptions(pre_grasp_distance=0.07)
    profile = _profile(
        preset=_preset(
            "safe",
            registered=True,
            skill_option_templates=templates,
        )
    )
    lowerer = _InspectLowerer()
    compiler, _ = _compiler(
        registry,
        registered=True,
        registered_lowerers=(lowerer,),
        profile=profile,
        effect_monitor_registry=EffectMonitorRegistry((factory,)),
    )
    workflow = compiler.analyze((RegisteredSemanticCall(call_id="vendor.inspect"),))

    mask = torch.tensor([True, False])
    grounded = compiler.ground(workflow, 0, _context(registry), eligible_mask=mask)
    assert torch.equal(lowerer.planning_masks[0], mask)

    assert workflow.calls[0].symbolic_writes == frozenset()
    assert workflow.calls[0].opaque_symbolic_effect
    assert workflow.calls[0].effect_monitor_ref is None
    assert grounded.effect_spec is None
    assert grounded.effect_monitor is None
    assert grounded.effect_gates == ()
    assert grounded.invocation.phase_effect_gates == ()
    options = grounded.invocation.skill_options
    assert type(options) is PickUpOptions
    assert options.pre_grasp_distance == 0.07
    assert len(lowerer.option_templates) == 1
    assert lowerer.option_templates[0] is not options
    assert factory.calls == 0


@pytest.mark.parametrize("preserving", [False, True])
def test_pick_lookahead_passes_another_arms_effectless_call(preserving: bool) -> None:
    """Parking the idle arm between pick and place keeps the place in view."""
    registry, _ = _scene_registry()
    lowerer = _StatePreservingInspectLowerer() if preserving else _InspectLowerer()
    compiler, _ = _compiler(
        registry,
        registered=True,
        registered_lowerers=(lowerer,),
        profile=_dual_profile(preset=_preset("safe", registered=True)),
    )
    drop = SemanticPose((0.3, 0.0, 0.2), (1.0, 0.0, 0.0, 0.0))
    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube"), resources={"primary": "left"}),
            RegisteredSemanticCall(
                call_id="vendor.inspect", resources={"primary": "right"}
            ),
            Place(
                object=SceneObjectRef("cube"), at=drop, resources={"primary": "left"}
            ),
        )
    )
    targets = workflow.calls[0].downstream_object_targets
    assert len(targets) == (1 if preserving else 0)


def test_registered_state_preserving_call_keeps_held_dependency() -> None:
    """An explicitly effectless extension does not erase verified held flow."""
    registry, _ = _scene_registry()
    compiler, _ = _compiler(
        registry,
        registered=True,
        registered_lowerers=(_StatePreservingInspectLowerer(),),
    )
    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube")),
            RegisteredSemanticCall(call_id="vendor.inspect"),
            Place(
                object=SceneObjectRef("cube"),
                at=SemanticPose((0.3, 0.0, 0.2), (1.0, 0.0, 0.0, 0.0)),
            ),
        )
    )

    assert not workflow.calls[1].opaque_symbolic_effect
    assert workflow.calls[1].symbolic_writes == frozenset()
    assert workflow.effect_dependencies[0].producer_index == 0
    assert workflow.calls[0].downstream_object_targets == ()


def test_cartesian_transit_requires_unoccupied_hand_in_eligible_rows() -> None:
    """Payload-free Cartesian transit cannot carry a verified held object."""
    from embodichain.lab.task_program.integrations._configured_services import (
        _MoveEndEffectorLowerer,
    )

    call_id = "simulation.move_end_effector"
    registry, _ = _scene_registry()
    templates = _skill_option_templates()
    templates[call_id] = MoveEndEffectorOptions()
    profile = _profile(preset=_preset("safe", skill_option_templates=templates))
    manifest = SemanticIntegrationManifest(
        scene=SceneManifest.from_registry(registry),
        robot_profile=profile,
        call_catalog=builtin_semantic_call_catalog().with_descriptor(
            SemanticCallDescriptor(
                call_id=call_id,
                spec_type=RegisteredSemanticCall,
                target_descriptor=MoveEndEffector.descriptor(),
            )
        ),
    )
    bound = manifest.bind(registry, _engine(profile))
    route = (("outside", (tuple(torch.eye(4).flatten().tolist()),)),)
    compiler = SemanticCallCompiler(
        bound, registered_lowerers=(_MoveEndEffectorLowerer(route),)
    )
    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube")),
            RegisteredSemanticCall(call_id=call_id, arguments={"target": "outside"}),
            Place(
                object=SceneObjectRef("cube"),
                at=SemanticPose((0.3, 0.0, 0.2), (0.0, 0.0, 0.0, 1.0)),
            ),
        )
    )
    held = _held_context(
        registry,
        ObjectSemantics(
            affordance=AntipodalAffordance(), geometry={}, entity_id="cube"
        ),
        torch.eye(4).repeat(2, 1, 1),
        env_mask=torch.tensor([False, True]),
    )

    with pytest.raises(SemanticValidationError) as error:
        compiler.ground(workflow, 1, held)

    assert error.value.diagnostic.code == "unoccupied_resource_required"
    assert error.value.diagnostic.path == (
        "workflow",
        1,
        "call",
        "resources",
        "primary",
    )
    assert error.value.diagnostic.candidates == ("1",)
    free_row = compiler.ground(
        workflow, 1, held, eligible_mask=torch.tensor([True, False])
    )
    assert free_row.invocation.goal.xpos.shape == (2, 1, 4, 4)
    compiler.ground(workflow, 1, _context(registry))

    class _UnknownSlotLowerer(_MoveEndEffectorLowerer):
        requires_unoccupied_slots = ("missing",)

    with pytest.raises(ValueError, match="requires_unoccupied_slots"):
        SemanticCallCompiler(bound, registered_lowerers=(_UnknownSlotLowerer(route),))


def test_cartesian_transit_rejects_object_held_through_manipulator_alias() -> None:
    """A composite alias of the holding manipulator cannot bypass occupancy."""
    from embodichain.lab.task_program.integrations._configured_services import (
        _MoveEndEffectorLowerer,
    )

    call_id = "simulation.move_end_effector"
    registry, _ = _scene_registry()
    templates = _skill_option_templates()
    templates[call_id] = MoveEndEffectorOptions()
    endpoints = {
        "motion": ControlPartEndpoint(
            control_part="arm", capabilities=_MOTION_CAPABILITIES
        ),
        "grasp": ControlPartEndpoint(
            control_part="hand", capabilities=frozenset({GRASP_CAPABILITY})
        ),
    }
    profile = RobotSkillProfile(
        profile_id="aliased_robot",
        resources={
            "manipulator": RobotResource("manipulator", endpoints=endpoints),
            "transit_arm": RobotResource(
                "transit_arm", endpoints=endpoints, members=("manipulator",)
            ),
        },
        command_profiles={
            "hand": ControlPartCommandProfile.joint_positions(
                open=torch.tensor([0.0]), grasp=torch.tensor([1.0])
            )
        },
        defaults={
            "pick_up": ResourceBinding({"primary": "manipulator"}),
            "place": ResourceBinding({"primary": "manipulator"}),
            "move_end_effector": ResourceBinding({"primary": "transit_arm"}),
        },
        presets={"safe": _preset("safe", skill_option_templates=templates)},
        default_preset="safe",
    )
    manifest = SemanticIntegrationManifest(
        scene=SceneManifest.from_registry(registry),
        robot_profile=profile,
        call_catalog=builtin_semantic_call_catalog().with_descriptor(
            SemanticCallDescriptor(
                call_id=call_id,
                spec_type=RegisteredSemanticCall,
                target_descriptor=MoveEndEffector.descriptor(),
            )
        ),
    )
    bound = manifest.bind(registry, _engine(profile))
    route = (("outside", (tuple(torch.eye(4).flatten().tolist()),)),)
    compiler = SemanticCallCompiler(
        bound, registered_lowerers=(_MoveEndEffectorLowerer(route),)
    )
    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube")),
            RegisteredSemanticCall(call_id=call_id, arguments={"target": "outside"}),
        )
    )
    held = _held_context(
        registry,
        ObjectSemantics(
            affordance=AntipodalAffordance(), geometry={}, entity_id="cube"
        ),
        torch.eye(4).repeat(2, 1, 1),
        env_mask=torch.tensor([False, True]),
    )

    with pytest.raises(SemanticValidationError) as error:
        compiler.ground(workflow, 1, held)

    assert error.value.diagnostic.code == "unoccupied_resource_required"
    assert "manipulator" in error.value.diagnostic.message


def test_cartesian_transit_ignores_auxiliary_endpoints_of_the_holding_resource() -> (
    None
):
    """A hold through one arm leaves transit with the other, disjoint arm free."""
    from embodichain.lab.task_program.integrations._configured_services import (
        _MoveEndEffectorLowerer,
    )

    call_id = "simulation.move_end_effector"
    registry, _ = _scene_registry()
    templates = _skill_option_templates()
    templates[call_id] = MoveEndEffectorOptions()

    def arm(side: str) -> dict[str, ControlPartEndpoint]:
        return {
            "motion": ControlPartEndpoint(
                control_part=f"{side}_arm", capabilities=_MOTION_CAPABILITIES
            ),
            "grasp": ControlPartEndpoint(
                control_part=f"{side}_hand",
                capabilities=frozenset({GRASP_CAPABILITY}),
            ),
        }

    profile = RobotSkillProfile(
        profile_id="bimanual_robot",
        resources={
            "left": RobotResource("left", endpoints=arm("left")),
            "right": RobotResource("right", endpoints=arm("right")),
            "bimanual": RobotResource(
                "bimanual",
                endpoints={
                    **arm("right"),
                    "support": ControlPartEndpoint(
                        control_part="left_arm", capabilities=_MOTION_CAPABILITIES
                    ),
                },
                members=("right", "left"),
            ),
        },
        command_profiles={
            f"{side}_hand": ControlPartCommandProfile.joint_positions(
                open=torch.tensor([0.0]), grasp=torch.tensor([1.0])
            )
            for side in ("left", "right")
        },
        defaults={
            "pick_up": ResourceBinding({"primary": "bimanual"}),
            "place": ResourceBinding({"primary": "bimanual"}),
            "move_end_effector": ResourceBinding({"primary": "left"}),
        },
        presets={"safe": _preset("safe", skill_option_templates=templates)},
        default_preset="safe",
    )
    manifest = SemanticIntegrationManifest(
        scene=SceneManifest.from_registry(registry),
        robot_profile=profile,
        call_catalog=builtin_semantic_call_catalog().with_descriptor(
            SemanticCallDescriptor(
                call_id=call_id,
                spec_type=RegisteredSemanticCall,
                target_descriptor=MoveEndEffector.descriptor(),
            )
        ),
    )
    bound = manifest.bind(registry, _engine(profile))
    route = (("outside", (tuple(torch.eye(4).flatten().tolist()),)),)
    compiler = SemanticCallCompiler(
        bound, registered_lowerers=(_MoveEndEffectorLowerer(route),)
    )
    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube")),
            RegisteredSemanticCall(call_id=call_id, arguments={"target": "outside"}),
        )
    )
    hold_key = (
        bound.robot_profile.resources["bimanual"].endpoints["motion"].task_state_key
    )
    held = _held_context(
        registry,
        ObjectSemantics(
            affordance=AntipodalAffordance(), geometry={}, entity_id="cube"
        ),
        torch.eye(4).repeat(2, 1, 1),
        env_mask=torch.tensor([True, True]),
        task_state_key=hold_key,
        robot_dof=4,
    )

    lowered = compiler.ground(workflow, 1, held)
    assert lowered.invocation.goal.xpos.shape == (2, 1, 4, 4)


def test_registered_monitor_without_effect_grounder_fails_during_analysis() -> None:
    registry, _ = _scene_registry()
    profile = _profile(
        preset=_preset(
            "safe",
            registered=True,
            effect_monitors={
                "vendor.inspect": EffectMonitorRef(
                    COMPOSITE_EFFECT_MONITOR_ID,
                    COMPOSITE_EFFECT_MONITOR_REVISION,
                )
            },
        )
    )
    compiler, _ = _compiler(
        registry,
        registered=True,
        registered_lowerers=(_InspectLowerer(),),
        profile=profile,
    )

    with pytest.raises(SemanticValidationError) as error:
        compiler.analyze((RegisteredSemanticCall(call_id="vendor.inspect"),))

    assert error.value.diagnostic.code == "registered_effect_contract_not_installed"
    assert error.value.diagnostic.path == ("workflow", 0, "effect_monitor")


def test_registered_effect_contract_is_grounded_by_compiler() -> None:
    """An extension declares intent while the compiler binds physical sources."""
    registry, _ = _scene_registry()
    templates = _skill_option_templates(registered=True)
    templates["vendor.inspect"] = PickUpOptions(pre_grasp_distance=0.07)
    profile = _profile(
        preset=_preset(
            "safe",
            registered=True,
            skill_option_templates=templates,
            effect_monitors={
                "vendor.inspect": EffectMonitorRef(
                    COMPOSITE_EFFECT_MONITOR_ID,
                    COMPOSITE_EFFECT_MONITOR_REVISION,
                )
            },
        )
    )
    compiler, _ = _compiler(
        registry,
        registered=True,
        registered_lowerers=(_EffectfulInspectLowerer(),),
        profile=profile,
    )

    workflow = compiler.analyze((RegisteredSemanticCall(call_id="vendor.inspect"),))
    grounded = compiler.ground(workflow, 0, _context(registry))

    assert grounded.effect_spec is not None
    assert grounded.effect_spec.effect_kind is SemanticEffectKind.ATTACH
    expectation = grounded.effect_spec.state_expectation("destination")
    assert type(expectation) is HeldObjectStateExpectation
    assert expectation.relation is HeldObjectRelation.ATTACHED
    assert expectation.slot_id == "primary"
    assert expectation.object_id == "cube"
    assert grounded.effect_monitor is not None
    assert grounded.effect_gates == ()
    assert grounded.effect_guards == ()


@pytest.mark.parametrize("expectation_id", ["destination", "primary"])
def test_registered_acquisition_phase_contract_uses_existing_gate_and_guard(
    expectation_id: str,
) -> None:
    registry, _ = _scene_registry()
    templates = _skill_option_templates(registered=True)
    templates["vendor.inspect"] = PickUpOptions(pre_grasp_distance=0.07)
    profile = _profile(
        preset=_preset(
            "safe",
            registered=True,
            skill_option_templates=templates,
            effect_monitors={
                "vendor.inspect": EffectMonitorRef(
                    COMPOSITE_EFFECT_MONITOR_ID, COMPOSITE_EFFECT_MONITOR_REVISION
                )
            },
        )
    )
    compiler, _ = _compiler(
        registry,
        registered=True,
        registered_lowerers=(_AcquiringInspectLowerer(expectation_id),),
        profile=profile,
    )
    workflow = compiler.analyze((RegisteredSemanticCall(call_id="vendor.inspect"),))
    first = compiler.ground(workflow, 0, _context(registry))
    repeated = compiler.ground(workflow, 0, _context(registry))
    assert len(first.effect_gates) == len(first.effect_guards) == 1
    gate, guard = first.effect_gates[0], first.effect_guards[0]
    assert gate.gate_id == f"{expectation_id}_acquired"
    assert gate.segment_name == "lift"
    assert gate.effect_spec.state_expectations[0].expectation_id == expectation_id
    assert first.invocation.phase_effect_gates == (gate.requirement,)
    assert guard.guard_id == f"{expectation_id}_attached"
    assert guard.active_segments == ("lift",)
    assert guard.baseline is HeldObjectGuardBaseline.PLANNED_EFFECT
    assert guard.invalidation_task_state_keys == ("manipulator",)
    assert guard.retry_action and gate.retry_action
    assert gate.effect_monitor is not first.effect_monitor
    assert guard.effect_monitor is not first.effect_monitor
    assert repeated.effect_gates[0].effect_monitor is not gate.effect_monitor
    assert repeated.effect_guards[0].effect_monitor is not guard.effect_monitor


@pytest.mark.parametrize(
    "updates",
    [
        {"acquire_before_segment": "lift"},
        {"relation": HeldObjectRelation.DETACHED, "retain_during_segments": ("lift",)},
        {
            "acquire_before_segment": "lift",
            "retain_during_segments": ("approach", "lift"),
        },
        {"acquire_before_segment": "lift", "retain_during_segments": ("lift", "lift")},
        {
            "relation": HeldObjectRelation.DETACHED,
            "acquire_before_segment": "lift",
            "retain_during_segments": ("lift",),
        },
    ],
)
def test_registered_acquisition_rejects_incomplete_or_inconsistent_schedule(
    updates: dict,
) -> None:
    with pytest.raises(ValueError):
        RegisteredHeldObjectEffect(
            expectation_id="primary",
            relation=updates.get("relation", HeldObjectRelation.ATTACHED),
            object_id="cube",
            slot_id="primary",
            **{key: value for key, value in updates.items() if key != "relation"},
        )


def test_registered_acquisition_cannot_silently_use_projected_effects() -> None:
    registry, _ = _scene_registry()
    templates = _skill_option_templates(registered=True)
    templates["vendor.inspect"] = PickUpOptions()
    profile = _profile(
        preset=_preset(
            "safe",
            registered=True,
            skill_option_templates=templates,
            effect_assurance=EffectAssurance.PROJECTED,
            effect_monitors={},
        )
    )
    compiler, _ = _compiler(
        registry,
        registered=True,
        registered_lowerers=(_AcquiringInspectLowerer(),),
        profile=profile,
    )
    workflow = compiler.analyze((RegisteredSemanticCall(call_id="vendor.inspect"),))
    with pytest.raises(SemanticValidationError) as error:
        compiler.ground(workflow, 0, _context(registry))
    assert (
        error.value.diagnostic.code == "registered_acquisition_requires_verified_effect"
    )


def test_registered_acquisition_rejects_string_and_multiple_phase_guards() -> None:
    effect = RegisteredHeldObjectEffect(
        expectation_id="primary",
        relation=HeldObjectRelation.ATTACHED,
        object_id="cube",
        slot_id="primary",
        acquire_before_segment="lift",
        retain_during_segments=("lift",),
    )
    with pytest.raises(TypeError, match="exact tuple"):
        replace(effect, retain_during_segments="lift")
    with pytest.raises(ValueError, match="one phased"):
        RegisteredSemanticEffect(
            effect_kind=SemanticEffectKind.ATTACH,
            held_objects=(
                effect,
                replace(effect, expectation_id="secondary", slot_id="secondary"),
            ),
        )


@pytest.mark.parametrize("phase_checks", [False, True])
def test_registered_release_requires_object_held_in_every_eligible_row(
    phase_checks: bool,
) -> None:
    """Registered release calls cannot consume inactive held-state rows."""
    registry, _ = _scene_registry()
    templates = _skill_option_templates(registered=True)
    templates["vendor.inspect"] = PickUpOptions(pre_grasp_distance=0.07)
    profile = _profile(
        preset=_preset(
            "safe",
            registered=True,
            skill_option_templates=templates,
            effect_monitors={
                "vendor.inspect": EffectMonitorRef(
                    COMPOSITE_EFFECT_MONITOR_ID,
                    COMPOSITE_EFFECT_MONITOR_REVISION,
                )
            },
        )
    )
    compiler, _ = _compiler(
        registry,
        registered=True,
        registered_lowerers=(_ReleasingInspectLowerer(phase_checks=phase_checks),),
        profile=profile,
    )
    pick_compiler, _ = _compiler(registry)
    pick_workflow = pick_compiler.analyze((Pick(object=SceneObjectRef("cube")),))
    semantics = pick_compiler.ground(
        pick_workflow,
        0,
        _context(registry),
    ).invocation.goal.semantics
    context = _held_context(
        registry,
        semantics,
        torch.eye(4).repeat(2, 1, 1),
        env_mask=torch.tensor([True, False]),
    )
    workflow = compiler.analyze((RegisteredSemanticCall(call_id="vendor.inspect"),))

    with pytest.raises(SemanticValidationError) as error:
        compiler.ground(workflow, 0, context)

    assert error.value.diagnostic.code == "verified_held_object_required"
    grounded = compiler.ground(
        workflow,
        0,
        context,
        eligible_mask=torch.tensor([True, False]),
    )
    assert grounded.eligible_mask.tolist() == [True, False]

    if phase_checks:
        gate, guard = grounded.effect_gates[0], grounded.effect_guards[0]
        assert gate.segment_name == "retract"
        assert grounded.invocation.phase_effect_gates == (gate.requirement,)
        assert (
            gate.effect_spec.state_expectations[0].relation
            is HeldObjectRelation.DETACHED
        )
        assert guard.active_segments == ("approach",)
        assert guard.baseline is HeldObjectGuardBaseline.VERIFIED_TASK_STATE
        assert not guard.retry_action
        assert (
            guard.effect_spec.state_expectations[0].relation
            is HeldObjectRelation.ATTACHED
        )
    else:
        assert grounded.effect_gates == grounded.effect_guards == ()


def test_registered_place_release_gate_checks_only_gripper_opening() -> None:
    """A call lowered to Place may retreat once the hand has opened.

    The object still sits between the open fingers at the landing pose, so the
    gate before ``retract`` cannot require the object to have moved away from
    the hand. Separation is verified by the terminal effect.
    """
    registry, _ = _scene_registry()
    templates = _skill_option_templates(registered=True)
    templates["vendor.inspect"] = PlaceOptions()
    profile = _profile(
        preset=_preset(
            "safe",
            registered=True,
            skill_option_templates=templates,
            effect_monitors={
                "vendor.inspect": EffectMonitorRef(
                    COMPOSITE_EFFECT_MONITOR_ID,
                    COMPOSITE_EFFECT_MONITOR_REVISION,
                )
            },
        )
    )
    compiler, _ = _compiler(
        registry,
        registered=True,
        registered_target=_PLACE_TARGET,
        registered_lowerers=(_PlacingInspectLowerer(),),
        profile=profile,
    )
    pick_compiler, _ = _compiler(registry)
    pick_workflow = pick_compiler.analyze((Pick(object=SceneObjectRef("cube")),))
    semantics = pick_compiler.ground(
        pick_workflow,
        0,
        _context(registry),
    ).invocation.goal.semantics
    context = _held_context(registry, semantics, torch.eye(4).repeat(2, 1, 1))
    workflow = compiler.analyze((RegisteredSemanticCall(call_id="vendor.inspect"),))

    grounded = compiler.ground(workflow, 0, context)

    assert grounded.effect_spec is not None
    assert grounded.effect_spec.skill_id == "place"
    assert any(
        isinstance(clause, PoseRelationClause)
        and clause.expectation is PoseRelationExpectation.SEPARATED
        for clause in grounded.effect_spec.clauses
    )
    (gate,) = grounded.effect_gates
    assert gate.gate_id == "primary_released"
    assert gate.segment_name == "retract"
    (gate_constraint,) = gate.effect_spec.clauses
    assert isinstance(gate_constraint, BinaryEffectClause)
    assert gate_constraint.expected is False


def test_ground_wraps_effect_monitor_factory_contract_failure_with_path() -> None:
    registry, _ = _scene_registry()
    compiler, _ = _compiler(
        registry,
        effect_monitor_registry=EffectMonitorRegistry(
            (_BadCreatingRelationMonitorFactory(),)
        ),
    )
    workflow = compiler.analyze((Pick(object=SceneObjectRef("cube")),))

    with pytest.raises(SemanticValidationError) as error:
        compiler.ground(workflow, 0, _context(registry))

    assert error.value.diagnostic.code == "effect_monitor_creation_failed"
    assert error.value.diagnostic.path == ("workflow", 0, "effect_monitor")


def test_analysis_is_provider_free_and_propagates_object_target() -> None:
    registry, providers = _scene_registry()
    templates = _skill_option_templates()
    templates["pick"] = PickUpOptions(
        pick_object_part="top",
        pre_grasp_distance=0.08,
    )
    compiler, engine = _compiler(
        registry,
        profile=_profile(
            preset=_preset("safe", skill_option_templates=templates),
        ),
    )
    drop = SemanticPose((0.4, 0.2, 0.3), (0.0, 0.0, 0.0, 1.0))

    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube")),
            Place(object=SceneObjectRef("cube"), at=drop),
        ),
        workflow_id="pick_place",
    )

    assert [provider.calls for provider in providers] == [0, 0]
    assert workflow.calls[0].downstream_object_targets[0].pose is not drop
    assert workflow.effect_dependencies[0].producer_index == 0
    context = _context(registry)
    grounded = compiler.ground(workflow, 0, context)
    assert type(grounded.invocation.goal) is GraspGoal
    assert grounded.invocation.goal.semantics.entity_id == "cube"
    options = grounded.invocation.skill_options
    assert type(options) is PickUpOptions
    assert options.pick_object_part == "top"
    assert options.pre_grasp_distance == 0.08
    torch.testing.assert_close(
        options.downstream_object_target_poses[0],
        drop.to_matrix(),
    )
    engine.resolve(grounded.invocation)


def test_pick_lookahead_reserves_the_opposite_handover_object_part() -> None:
    """A selected HandOver suffix, rather than Task Engine, chooses the grasp."""
    registry, _ = _scene_registry()
    provider = _DualCenterHandOverProvider()
    templates = _skill_option_templates()
    templates["hand_over"] = replace(templates["hand_over"], release_at_target=False)
    compiler, _ = _compiler(
        registry,
        profile=_dual_profile(preset=_preset("safe", skill_option_templates=templates)),
        handover_pose_providers=(provider,),
    )

    isolated = compiler.analyze((Pick(object=SceneObjectRef("cube")),))
    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube")),
            HandOver(object=SceneObjectRef("cube")),
        )
    )

    assert isolated.calls[0].handover_source_pick_object_part is None
    isolated_options = compiler.ground(
        isolated,
        0,
        _context(registry, robot_dof=4),
    ).invocation.skill_options
    assert type(isolated_options) is PickUpOptions
    assert isolated_options.pick_object_part == "center"
    assert workflow.calls[0].handover_source_pick_object_part == "top"
    handover_options = compiler.ground(
        workflow,
        0,
        _context(registry, robot_dof=4),
    ).invocation.skill_options
    assert type(handover_options) is PickUpOptions
    assert handover_options.pick_object_part == "top"
    # Without the downstream screen the handover exchange is not screened.
    assert handover_options.handover_exchange is None


@pytest.mark.parametrize("toward_arm_roots", [False, True])
def test_screened_pick_carries_the_following_handover_exchange(
    toward_arm_roots: bool,
) -> None:
    registry, _ = _scene_registry()
    templates = _skill_option_templates()
    templates["hand_over"] = replace(
        templates["hand_over"],
        release_at_target=False,
        exchange_toward_arm_roots=toward_arm_roots,
    )
    templates["pick"] = replace(templates["pick"], screen_downstream_approach=True)
    compiler, _ = _compiler(
        registry,
        profile=_dual_profile(preset=_preset("safe", skill_option_templates=templates)),
        handover_pose_providers=(_DualCenterHandOverProvider(),),
    )
    context = _context(registry, robot_dof=4)
    isolated = compiler.ground(
        compiler.analyze((Pick(object=SceneObjectRef("cube")),)), 0, context
    ).invocation.skill_options
    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube")),
            HandOver(object=SceneObjectRef("cube")),
        )
    )
    options = compiler.ground(workflow, 0, context).invocation.skill_options

    assert isolated.handover_exchange is None
    exchange = options.handover_exchange
    assert exchange is not None
    source = workflow.calls[1].bound.binding.resource_ids["source"]
    destination = workflow.calls[1].bound.binding.resource_ids["destination"]
    assert exchange.receiver_control_part == f"{destination}_arm" != f"{source}_arm"
    assert exchange.retreat_distance == templates["hand_over"].retreat_distance
    assert exchange.lift_height == templates["hand_over"].lift_height
    assert bool(torch.isfinite(exchange.minimum_height).all())
    assert exchange.toward_arm_roots is toward_arm_roots


def test_screened_handover_carries_the_receivers_following_placement() -> None:
    registry, _ = _scene_registry()
    templates = _skill_option_templates()
    templates["hand_over"] = replace(
        templates["hand_over"],
        release_at_target=False,
        screen_downstream_targets=True,
    )
    compiler, _ = _compiler(
        registry,
        profile=_dual_profile(preset=_preset("safe", skill_option_templates=templates)),
        handover_pose_providers=(_DualCenterHandOverProvider(),),
    )
    drop = SemanticPose((0.4, 0.2, 0.3), (0.0, 0.0, 0.0, 1.0))
    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube"), resources={"primary": "left"}),
            HandOver(
                object=SceneObjectRef("cube"),
                resources={"source": "left", "destination": "right"},
            ),
            Place(
                object=SceneObjectRef("cube"), at=drop, resources={"primary": "right"}
            ),
        )
    )
    receiver = workflow.calls[1].bound.binding.resource_ids["destination"]
    assert workflow.calls[2].bound.binding.resource_ids["primary"] == receiver
    pick = compiler.ground(workflow, 0, _context(registry, robot_dof=4))
    held = _held_context(
        registry,
        pick.invocation.goal.semantics,
        torch.eye(4).repeat(2, 1, 1),
        task_state_key="left",
        robot_dof=4,
    )
    options = compiler.ground(workflow, 1, held).invocation.skill_options

    assert len(workflow.calls[1].downstream_object_targets) == 1
    # The receiver sets the object down next, so it takes the top part and
    # the source the bottom.
    assert options.receive_pick_object_part == "top"
    assert workflow.calls[0].handover_source_pick_object_part == "bottom"
    poses = options.downstream_object_target_poses
    # The placement, preceded by the pose it is approached from when the
    # placement declares an approach clearance.
    torch.testing.assert_close(poses[-1], drop.to_matrix())


def test_pick_preserves_rigidized_articulation_root_frame_geometry() -> None:
    object_ref = SceneObjectRef("rubiks_cube")
    grasp_ref = SceneAffordanceRef("rubiks_cube_grasp")
    root_frame_vertices = torch.tensor(
        ((0.1, -0.2, 0.3), (0.2, -0.2, 0.3), (0.1, -0.1, 0.3)),
        dtype=torch.float32,
    )
    registry = SceneRegistry(
        (
            SceneEntityRegistration(
                ref=object_ref,
                state_provider=_PoseProvider(torch.eye(4).repeat(2, 1, 1)),
                default_affordances={GRASP_AFFORDANCE_CAPABILITY: grasp_ref},
            ),
            SceneEntityRegistration(
                ref=grasp_ref,
                parent=object_ref,
                native_name="lower_two_layers",
                affordance=AntipodalAffordance(
                    mesh_vertices=root_frame_vertices,
                    mesh_triangles=torch.tensor(((0, 1, 2),), dtype=torch.int64),
                ),
                affordance_capabilities=frozenset({GRASP_AFFORDANCE_CAPABILITY}),
                affordance_revision="1",
                relative_pose=torch.eye(4),
            ),
        )
    )
    compiler, _ = _compiler(registry)
    workflow = compiler.analyze(
        (Pick(object=SceneObjectRef("rubiks_cube")),),
        workflow_id="pick_rubiks_cube",
    )

    grounded = compiler.ground(workflow, 0, _context(registry))

    goal = grounded.invocation.goal
    assert isinstance(goal, GraspGoal)
    assert goal.semantics.entity_id == "rubiks_cube"
    assert isinstance(goal.semantics.affordance, AntipodalAffordance)
    assert torch.allclose(
        goal.semantics.affordance.mesh_vertices,
        root_frame_vertices,
    )


def test_pick_lookahead_uses_downstream_place_orientation_policy() -> None:
    """Pickup feasibility must screen the object pose that Place will use."""
    registry, providers = _scene_registry()
    object_pose = torch.eye(4).repeat(2, 1, 1)
    object_pose[:, :3, :3] = torch.tensor(
        (
            (0.0, -1.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
        )
    )
    providers[0].pose = object_pose
    templates = _skill_option_templates()
    templates["place"] = PlaceOptions(preserve_current_object_orientation=True)
    compiler, _ = _compiler(
        registry,
        profile=_profile(
            preset=_preset("safe", skill_option_templates=templates),
        ),
    )
    drop = SemanticPose((0.4, 0.2, 0.3), (0.0, 0.0, 0.0, 1.0))
    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube")),
            Place(object=SceneObjectRef("cube"), at=drop),
        )
    )

    analyzed_target = workflow.calls[0].downstream_object_targets[0]
    grounded = compiler.ground(workflow, 0, _context(registry))
    options = grounded.invocation.skill_options

    assert analyzed_target.preserve_current_object_orientation is True
    assert type(options) is PickUpOptions
    downstream = options.downstream_object_target_poses[0]
    assert isinstance(downstream, torch.Tensor)
    torch.testing.assert_close(
        downstream[:, :3, 3], drop.to_matrix()[:3, 3].repeat(2, 1)
    )
    torch.testing.assert_close(downstream[:, :3, :3], object_pose[:, :3, :3])


@pytest.mark.parametrize(
    ("screen", "max_approach_retract_z", "heights"),
    [
        (False, None, [0.3]),
        # The pose above the target comes first, as Place visits it first.
        (True, None, [0.4, 0.3]),
        # A capped approach height is not an object-space clearance.
        (True, 1.0, [0.3]),
    ],
)
def test_pick_lookahead_screens_the_downstream_place_approach_on_request(
    screen: bool, max_approach_retract_z: float | None, heights: list[float]
) -> None:
    registry, _ = _scene_registry()
    templates = _skill_option_templates()
    templates["pick"] = PickUpOptions(screen_downstream_approach=screen)
    templates["place"] = PlaceOptions(
        lift_height=0.1, max_approach_retract_z=max_approach_retract_z
    )
    compiler, _ = _compiler(
        registry,
        profile=_profile(
            preset=_preset("safe", skill_option_templates=templates),
        ),
    )
    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube")),
            Place(
                object=SceneObjectRef("cube"),
                at=SemanticPose((0.4, 0.2, 0.3), (0.0, 0.0, 0.0, 1.0)),
            ),
        )
    )

    options = compiler.ground(workflow, 0, _context(registry)).invocation.skill_options

    assert type(options) is PickUpOptions
    assert [
        float(pose[..., 2, 3].reshape(-1)[0])
        for pose in options.downstream_object_target_poses
    ] == pytest.approx(heights)


def test_grounded_safe_invocation_requires_registered_dynamic_collision() -> None:
    registry, _ = _scene_registry(dynamic_collision=True)
    profile = _profile(
        preset=_preset(
            "safe",
            motion_policy=MotionPolicy(strategy="motion_gen"),
            tracking_policy=TrackingPolicy.joint_position(
                in_flight_max_abs_error=0.125,
                terminal_max_abs_error=0.125,
            ),
        )
    )
    compiler, engine = _compiler(
        registry,
        profile=profile,
        supports_dynamic_collision_world=True,
    )
    workflow = compiler.analyze((Pick(object=SceneObjectRef("cube")),))

    grounded = compiler.ground(workflow, 0, _context(registry))

    assert (
        grounded.invocation.motion_policy.dynamic_collision_mode
        is DynamicCollisionMode.REQUIRED
    )
    assert (
        engine.resolve(grounded.invocation).motion_policy.dynamic_collision_mode
        is DynamicCollisionMode.REQUIRED
    )
    invocation_tracking = grounded.invocation.tracking_policy.in_flight
    resolved_tracking = engine.resolve(grounded.invocation).tracking_policy.in_flight
    assert invocation_tracking is not None
    assert resolved_tracking is not None
    assert isinstance(invocation_tracking.metrics[0], JointPositionTrackingMetric)
    assert isinstance(resolved_tracking.metrics[0], JointPositionTrackingMetric)
    assert invocation_tracking.metrics[0].tolerance == 0.125
    assert resolved_tracking.metrics[0].tolerance == 0.125


def test_pick_relation_lookahead_is_not_an_active_scene_dependency() -> None:
    registry, _ = _scene_registry()
    compiler, engine = _compiler(registry)
    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube")),
            Place(
                object=SceneObjectRef("cube"),
                on=SceneObjectRef("table"),
            ),
        )
    )

    grounded = compiler.ground(workflow, 0, _context(registry))

    options = grounded.invocation.skill_options
    assert type(options) is PickUpOptions
    assert len(options.downstream_object_target_poses) == 1
    downstream = options.downstream_object_target_poses[0]
    assert type(downstream) is SceneEntityPose
    assert downstream.entity_id == "table_top"
    request = engine.resolve(grounded.invocation)
    action = engine.skill_implementations["pick_up"]
    # The suffix still guides grasp selection, but Place observes and grounds
    # its destination again after Pick reaches a verified semantic boundary.
    assert action._scene_dependencies(request) == ("cube",)


def test_pick_replan_resolves_downstream_target_from_latest_snapshot() -> None:
    registry, providers = _scene_registry()
    compiler, engine = _compiler(registry)
    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube")),
            Place(
                object=SceneObjectRef("cube"),
                on=SceneObjectRef("table"),
            ),
        )
    )
    first_context = _context(registry, timestamp=0.0)
    invocation = compiler.ground(workflow, 0, first_context).invocation
    action = engine.skill_implementations["pick_up"]
    captured: list[torch.Tensor] = []

    def fail_after_capture(
        self: object,
        semantics: object,
        object_pose: torch.Tensor,
        start_qpos: torch.Tensor,
        manipulator: object,
        grasp_target_id: str,
        options: PickUpOptions,
        approach_direction: torch.Tensor,
        context: PlanningContext,
        *,
        hand_commands: tuple[torch.Tensor, torch.Tensor],
        sample_key: str,
        check_selection: object = None,
    ) -> AffordanceSample:
        del (
            check_selection,
            self,
            semantics,
            start_qpos,
            manipulator,
            approach_direction,
            context,
            hand_commands,
            sample_key,
        )
        target = options.downstream_object_target_poses[0]
        assert isinstance(target, torch.Tensor)
        captured.append(target.clone())
        return AffordanceSample(
            success=torch.zeros(2, dtype=torch.bool),
            poses=object_pose.clone(),
            metadata={},
        )

    action._resolve_grasp_pose = MethodType(  # type: ignore[method-assign]
        fail_after_capture,
        action,
    )
    request = engine.resolve(invocation)
    engine.plan_request(request, first_context)
    moved_table_pose = torch.eye(4).repeat(2, 1, 1)
    moved_table_pose[:, 0, 3] = 0.9
    providers[1].pose = moved_table_pose
    second_context = _context(registry, timestamp=1.0)
    engine.plan_request(request, second_context)

    assert captured[0][0, 0, 3].item() == pytest.approx(0.6)
    assert captured[1][0, 0, 3].item() == pytest.approx(0.9)


def test_handover_uses_profile_selected_provider_for_unified_goal() -> None:
    registry, providers = _scene_registry()
    profile = _dual_profile()
    manifest = SemanticIntegrationManifest(
        scene=SceneManifest.from_registry(registry),
        robot_profile=profile,
        call_catalog=builtin_semantic_call_catalog(),
    )
    engine = _engine(profile)
    provider = _DualCenterHandOverProvider()
    compiler = SemanticCallCompiler(
        manifest.bind(registry, engine),
        relation_grounders=(_FrameRelationGrounder(),),
        handover_pose_providers=(provider,),
    )
    workflow = compiler.analyze((HandOver(object=SceneObjectRef("cube")),))

    assert provider.calls == 0
    assert [scene_provider.calls for scene_provider in providers] == [0, 0]
    assert workflow.calls[0].downstream_object_targets == ()
    handover = compiler.ground(workflow, 0, _context(registry, robot_dof=4))
    assert provider.calls == 1
    goal = handover.invocation.goal
    assert type(goal) is HandOverGoal
    assert type(goal.target_pose) is SceneEntityPose
    assert goal.target_pose.entity_id == "table_top"
    options = handover.invocation.skill_options
    assert type(options) is HandOverOptions
    request = engine.resolve(handover.invocation)
    action = engine.skill_implementations["hand_over"]
    assert action._scene_dependencies(request) == ("cube", "table_top")


def test_handover_requires_profile_selection_and_installed_provider() -> None:
    registry, _ = _scene_registry()
    call = HandOver(object=SceneObjectRef("cube"))

    unconfigured_profile = _dual_profile(provider_id=None)
    unconfigured_manifest = SemanticIntegrationManifest(
        scene=SceneManifest.from_registry(registry),
        robot_profile=unconfigured_profile,
        call_catalog=builtin_semantic_call_catalog(),
    )
    unconfigured_engine = _engine(unconfigured_profile)
    unconfigured = SemanticCallCompiler(
        unconfigured_manifest.bind(registry, unconfigured_engine)
    )
    with pytest.raises(SemanticValidationError) as unconfigured_error:
        unconfigured.analyze((call,))
    assert unconfigured_error.value.diagnostic.code == "handover_grounding_unconfigured"

    missing_profile = _dual_profile(provider_id="not_installed")
    missing_manifest = SemanticIntegrationManifest(
        scene=SceneManifest.from_registry(registry),
        robot_profile=missing_profile,
        call_catalog=builtin_semantic_call_catalog(),
    )
    missing_engine = _engine(missing_profile)
    missing = SemanticCallCompiler(missing_manifest.bind(registry, missing_engine))
    with pytest.raises(SemanticValidationError) as missing_error:
        missing.analyze((call,))
    assert (
        missing_error.value.diagnostic.code
        == "handover_grounding_provider_not_installed"
    )


def test_relation_call_requires_exact_typed_versioned_grounder() -> None:
    registry, _ = _scene_registry()
    compiler, _ = _compiler(registry, relation_grounders=())

    with pytest.raises(SemanticValidationError) as error:
        compiler.analyze(
            (
                Place(
                    object=SceneObjectRef("cube"),
                    on=SceneObjectRef("table"),
                ),
            )
        )

    assert error.value.diagnostic.code == "relation_grounder_not_installed"


def test_place_uses_verified_object_to_eef_transform() -> None:
    registry, _ = _scene_registry()
    templates = _skill_option_templates()
    templates["place"] = PlaceOptions(
        lift_height=0.22,
        cartesian_waypoint_count=3,
    )
    compiler, engine = _compiler(
        registry,
        profile=_profile(
            preset=_preset("safe", skill_option_templates=templates),
        ),
    )
    drop = SemanticPose((0.5, -0.2, 0.4), (0.0, 0.0, 0.0, 1.0))
    workflow = compiler.analyze((Place(object=SceneObjectRef("cube"), at=drop),))
    pick_workflow = compiler.analyze((Pick(object=SceneObjectRef("cube")),))
    semantics = compiler.ground(
        pick_workflow,
        0,
        _context(registry),
    ).invocation.goal.semantics
    object_to_eef = torch.eye(4).repeat(2, 1, 1)
    object_to_eef[:, 2, 3] = 0.12
    context = _held_context(registry, semantics, object_to_eef)

    grounded = compiler.ground(workflow, 0, context)

    assert type(grounded.invocation.goal) is PlaceGoal
    options = grounded.invocation.skill_options
    assert type(options) is PlaceOptions
    assert options.lift_height == 0.22
    assert options.cartesian_waypoint_count == 3
    expected = torch.bmm(drop.to_matrix().repeat(2, 1, 1), object_to_eef)
    torch.testing.assert_close(grounded.invocation.goal.xpos, expected)
    engine.resolve(grounded.invocation)


def test_place_can_keep_observed_object_orientation_at_target() -> None:
    registry, (cube_provider, _) = _scene_registry()
    cube_pose = torch.eye(4).repeat(2, 1, 1)
    cube_pose[:, :3, :3] = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    cube_provider.pose = cube_pose
    templates = _skill_option_templates()
    templates["place"] = PlaceOptions(preserve_current_object_orientation=True)
    compiler, _ = _compiler(
        registry,
        profile=_profile(
            preset=_preset("safe", skill_option_templates=templates),
        ),
    )
    pick_workflow = compiler.analyze((Pick(object=SceneObjectRef("cube")),))
    semantics = compiler.ground(
        pick_workflow,
        0,
        _context(registry),
    ).invocation.goal.semantics
    object_to_eef = torch.eye(4).repeat(2, 1, 1)
    object_to_eef[:, 2, 3] = 0.12
    context = _held_context(registry, semantics, object_to_eef)
    drop = SemanticPose((0.5, -0.2, 0.4), (0.0, 0.0, 0.0, 1.0))
    workflow = compiler.analyze((Place(object=SceneObjectRef("cube"), at=drop),))

    grounded = compiler.ground(workflow, 0, context)

    goal = grounded.invocation.goal
    assert type(goal) is PlaceGoal
    assert isinstance(goal.xpos, torch.Tensor)
    target = drop.to_matrix().repeat(2, 1, 1)
    target[:, :3, :3] = cube_pose[:, :3, :3]
    torch.testing.assert_close(goal.xpos, torch.bmm(target, object_to_eef))
    assert goal.supports == ()


def test_relation_place_composes_late_target_with_verified_transform() -> None:
    registry, _ = _scene_registry()
    compiler, _ = _compiler(registry)
    pick_workflow = compiler.analyze((Pick(object=SceneObjectRef("cube")),))
    semantics = compiler.ground(
        pick_workflow,
        0,
        _context(registry),
    ).invocation.goal.semantics
    object_to_eef = torch.eye(4).repeat(2, 1, 1)
    object_to_eef[:, 0, 3] = 0.08
    context = _held_context(registry, semantics, object_to_eef)
    workflow = compiler.analyze(
        (
            Place(
                object=SceneObjectRef("cube"),
                on=SceneObjectRef("table"),
            ),
        )
    )

    grounded = compiler.ground(workflow, 0, context)

    goal = grounded.invocation.goal
    assert type(goal) is PlaceGoal
    assert type(goal.xpos) is SceneEntityPose
    assert goal.xpos.entity_id == "table_top"
    torch.testing.assert_close(goal.xpos.relative_pose, object_to_eef)
    # The pose refers to the support affordance; the table itself is set on.
    assert goal.supports == ("table",)


def test_place_rejects_wrong_or_inactive_verified_holder() -> None:
    registry, _ = _scene_registry()
    compiler, _ = _compiler(registry)
    workflow = compiler.analyze(
        (
            Place(
                object=SceneObjectRef("cube"),
                at=SemanticPose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
            ),
        )
    )
    wrong = ObjectSemantics(
        affordance=AntipodalAffordance(),
        geometry={},
        entity_id="other",
    )
    wrong_context = _held_context(
        registry,
        wrong,
        torch.eye(4).repeat(2, 1, 1),
    )

    with pytest.raises(SemanticValidationError) as wrong_error:
        compiler.ground(workflow, 0, wrong_context)
    assert wrong_error.value.diagnostic.code == "verified_held_object_required"

    pick_workflow = compiler.analyze((Pick(object=SceneObjectRef("cube")),))
    semantics = compiler.ground(
        pick_workflow,
        0,
        _context(registry),
    ).invocation.goal.semantics
    partial_context = _held_context(
        registry,
        semantics,
        torch.eye(4).repeat(2, 1, 1),
        env_mask=torch.tensor([True, False]),
    )
    with pytest.raises(SemanticValidationError) as inactive_error:
        compiler.ground(workflow, 0, partial_context)
    assert inactive_error.value.diagnostic.code == "verified_held_object_required"

    grounded = compiler.ground(
        workflow,
        0,
        partial_context,
        eligible_mask=torch.tensor([True, False]),
    )
    assert grounded.eligible_mask.tolist() == [True, False]
    with pytest.raises(TypeError, match="created by"):
        GroundedSemanticCall(
            analyzed=grounded.analyzed,
            invocation=grounded.invocation,
            eligible_mask=torch.tensor([True, False]),
        )


def test_registered_lowerer_is_explicit_and_opaque_to_lookahead() -> None:
    registry, _ = _scene_registry()
    without_lowerer, _ = _compiler(registry, registered=True)
    registered = RegisteredSemanticCall(call_id="vendor.inspect")

    with pytest.raises(SemanticValidationError) as error:
        without_lowerer.analyze((registered,))
    assert error.value.diagnostic.code == "semantic_lowerer_not_installed"

    compiler, engine = _compiler(
        registry,
        registered=True,
        registered_lowerers=(_InspectLowerer(),),
    )
    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube")),
            registered,
            Place(
                object=SceneObjectRef("cube"),
                at=SemanticPose((0.3, 0.0, 0.2), (0.0, 0.0, 0.0, 1.0)),
            ),
        )
    )

    assert workflow.calls[0].downstream_object_targets == ()
    assert workflow.effect_dependencies[0].producer_index is None
    grounded = compiler.ground(workflow, 1, _context(registry))
    assert grounded.invocation.skill_id == "pick_up"
    engine.resolve(grounded.invocation)


def test_registered_lowerer_can_certify_retained_object_lookahead() -> None:
    """A safe registered bridge contributes targets without executable code."""
    registry, _ = _scene_registry()
    registered_target = SemanticPose(
        (0.25, 0.1, 0.4),
        (0.0, 0.0, 0.0, 1.0),
    )
    place_target = SemanticPose(
        (0.3, 0.0, 0.2),
        (0.0, 0.0, 0.0, 1.0),
    )
    compiler, _ = _compiler(
        registry,
        registered=True,
        registered_lowerers=(_RetainingInspectLowerer(registered_target),),
    )
    workflow = compiler.analyze(
        (
            Pick(object=SceneObjectRef("cube")),
            RegisteredSemanticCall(call_id="vendor.inspect"),
            Place(object=SceneObjectRef("cube"), at=place_target),
        )
    )

    targets = workflow.calls[0].downstream_object_targets

    assert len(targets) == 2
    torch.testing.assert_close(
        targets[0].pose.to_matrix(), registered_target.to_matrix()
    )
    torch.testing.assert_close(targets[1].pose.to_matrix(), place_target.to_matrix())


@pytest.mark.parametrize(
    ("output", "message"),
    (("goal", "produced"), ("options", "must not return skill_options")),
)
def test_registered_lowerer_cannot_replace_owned_contracts(
    output: str,
    message: str,
) -> None:
    registry, _ = _scene_registry()
    compiler, _ = _compiler(
        registry,
        registered=True,
        registered_lowerers=(_SubclassOutputLowerer(output),),
    )
    workflow = compiler.analyze((RegisteredSemanticCall(call_id="vendor.inspect"),))

    with pytest.raises(TypeError, match=message):
        compiler.ground(workflow, 0, _context(registry))


def test_configured_press_point_compiles_with_its_measured_stroke() -> None:
    """A press point's own stroke reaches the press through its target.

    The selected preset owns the press options, so the compiler grounds the
    configured lowerer's goal and keeps the preset's options unchanged.
    """
    from embodichain.lab.sim.atomic_skills import Press, PressAffordance, PressOptions
    from embodichain.lab.task_program.integrations.configured import (
        _decode_registered_lowerer,
    )

    registry, _ = _scene_registry()
    templates = _skill_option_templates()
    templates["simulation.press"] = PressOptions()
    profile = _profile(preset=_preset("safe", skill_option_templates=templates))
    manifest = SemanticIntegrationManifest(
        scene=SceneManifest.from_registry(registry),
        robot_profile=profile,
        call_catalog=builtin_semantic_call_catalog().with_descriptor(
            SemanticCallDescriptor(
                call_id="simulation.press",
                spec_type=RegisteredSemanticCall,
                target_descriptor=Press.descriptor(),
            )
        ),
    )
    engine = _engine(profile)
    factory = _decode_registered_lowerer(
        dict(
            kind="press",
            press_points=[
                dict(
                    object="cube",
                    press_axis=[0, 0, -1],
                    press_position=[0, 0, 0.01],
                    press_distance=0.013,
                ),
                dict(object="table", press_axis=[0, 0, -1], press_position=[0, 0, 0]),
            ],
        ),
        path="lowerer",
    )
    compiler = SemanticCallCompiler(
        manifest.bind(registry, engine),
        registered_lowerers=(
            factory.create(
                simulation=None,
                robot=engine.robot,
                scene_registry=registry,
                engine=engine,
            ),
        ),
    )
    workflow = compiler.analyze(
        tuple(
            RegisteredSemanticCall(
                call_id="simulation.press", arguments=dict(object=object_id)
            )
            for object_id in ("cube", "table")
        )
    )

    for index, stroke in enumerate((0.013, None)):
        invocation = compiler.ground(workflow, index, _context(registry)).invocation
        affordance = invocation.goal.semantics.affordance
        assert type(affordance) is PressAffordance
        assert affordance.press_distance == (
            None if stroke is None else pytest.approx(stroke)
        )
        assert invocation.skill_options.press_distance == PressOptions().press_distance


def test_workflow_is_factory_owned_and_cannot_cross_compilers() -> None:
    registry, _ = _scene_registry()
    first, _ = _compiler(registry)
    second, _ = _compiler(registry)
    workflow = first.analyze((Pick(object=SceneObjectRef("cube")),))

    with pytest.raises(TypeError, match="created by"):
        SemanticWorkflow()
    with pytest.raises(SemanticValidationError) as error:
        second.ground(workflow, 0, _context(registry))
    assert error.value.diagnostic.code in {
        "semantic_program_stale",
        "semantic_workflow_owner_mismatch",
    }


def test_deployment_discovers_bound_hands_and_objects_for_sampled_grasps(tmp_path):
    from types import SimpleNamespace
    from embodichain.lab.gym.envs.task_program._grasp_preparation import (
        _prepare_program_grasps,
        _program_grasp_inputs,
    )
    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache
    from embodichain.lab.sim.atomic_skills.control import (
        JointPositionCommand,
        SkillControlOverrides,
    )

    registry, _ = _scene_registry(
        grasp_geometry=AntipodalAffordance(
            mesh_vertices=torch.eye(3),
            mesh_triangles=torch.tensor([[0, 1, 2]]),
            validation_attrs={"mass_props": {"mass": 0.05}},
        )
    )
    second_object = SceneObjectRef("large_cube")
    second_grasp = SceneAffordanceRef("large_cube_grasp")
    registry = SceneRegistry(
        (
            *registry.registrations,
            replace(
                registry["cube"],
                ref=second_object,
                default_affordances={GRASP_AFFORDANCE_CAPABILITY: second_grasp},
            ),
            replace(
                registry["cube_grasp"],
                ref=second_grasp,
                parent=second_object,
                affordance=AntipodalAffordance(
                    mesh_vertices=2 * torch.eye(3),
                    mesh_triangles=torch.tensor([[0, 1, 2]]),
                ),
            ),
        )
    )
    semantics = registry.object_semantics("cube", affordance="cube_grasp")
    closed = torch.tensor([0.35])

    class Override(_InspectLowerer):
        def lower(self, call, *, context, bound, option_template):
            return SemanticLowering(
                goal=GraspGoal(semantics=semantics),
                control_overrides=SkillControlOverrides(
                    endpoints={
                        "primary": {"grasp": {"grasp": JointPositionCommand(closed)}}
                    }
                ),
            )

    templates = _skill_option_templates(registered=True)
    templates["vendor.inspect"] = PickUpOptions(
        grasp_variant="mirrored",
        approach_direction=torch.tensor([1.0, 0.0, 0.0]),
        approach_alignment_max_angle=torch.pi / 6,
    )
    compiler, engine = _compiler(
        registry,
        registered=True,
        registered_lowerers=(Override(),),
        profile=_dual_profile(
            preset=_preset("safe", registered=True, skill_option_templates=templates),
        ),
    )
    left_cache, right_cache = Mock(spec=ValidatedGraspCache), Mock(
        spec=ValidatedGraspCache
    )
    left_cache.precompute.return_value = tmp_path / "left.pt"
    right_cache.precompute.return_value = tmp_path / "right.pt"
    host_engine = Mock(wraps=engine)
    host_engine.skill_implementations = engine.skill_implementations
    host_engine.grasp_pose_generators = {
        "left_hand": SimpleNamespace(validated_labels=left_cache),
        "right_hand": SimpleNamespace(validated_labels=right_cache),
    }
    context = _context(registry, robot_dof=engine.robot.dof)
    assembly = SimpleNamespace(
        scene_registry=registry,
        engine=host_engine,
        compiler=compiler,
        observation_provider=Mock(observe=Mock(return_value=context)),
        runtime=SimpleNamespace(task_state=context.task),
    )
    custom = RegisteredSemanticCall(
        call_id="vendor.inspect", resources={"primary": "left"}
    )
    calls = (
        custom,
        Pick(object=second_object, resources={"primary": "right"}),
        custom,
    )
    program = Mock()
    program.preflight_analyses.return_value = (
        SimpleNamespace(calls=calls, analysis_id="test", source_path=("test",)),
    )
    inspected, _, _ = _program_grasp_inputs(assembly, program, for_visualization=True)
    approach = inspected.approach
    torch.testing.assert_close(
        approach.directions,
        torch.tensor([1.0, 0.0, 0.0]).expand_as(approach.directions),
    )
    assert approach.tcp_tolerance_deg == pytest.approx(30)
    assert list(_prepare_program_grasps(assembly, program, output_dir=tmp_path)) == [
        ("left_hand", "cube", left_cache.precompute.return_value),
        ("right_hand", "large_cube", right_cache.precompute.return_value),
    ]
    right_cache.precompute.assert_called_once()
    torch.testing.assert_close(
        right_cache.precompute.call_args.args[0], 2 * torch.eye(3)
    )
    prepared = left_cache.precompute.call_args
    assert prepared.kwargs["output_dir"] == tmp_path
    assert prepared.args[2] == semantics.affordance.validation_attrs
    assert prepared.kwargs["pose_adjustment"] == {"mirrored": True}
    first, second = prepared.kwargs["hand_commands"]
    torch.testing.assert_close(first, torch.zeros_like(closed))
    torch.testing.assert_close(second, closed)
    live = compiler.ground(compiler.analyze(calls), 0, context).invocation
    endpoint = engine.resolve(live).binding.endpoint("primary", "grasp")
    torch.testing.assert_close(second, endpoint.command("grasp").positions)
    del host_engine.grasp_pose_generators["right_hand"]
    with pytest.raises(KeyError, match="right_hand"):
        list(_prepare_program_grasps(assembly, program, output_dir=tmp_path))


def test_deployment_with_fixed_pick_creates_empty_labels_directory(tmp_path) -> None:
    from embodichain.lab.gym.envs.task_program._grasp_preparation import (
        _prepare_program_grasps,
    )

    registry, _ = _scene_registry()
    templates = _skill_option_templates()
    templates["pick"] = PickUpOptions(fixed_object_to_eef=torch.eye(4))
    compiler, engine = _compiler(
        registry,
        profile=_profile(preset=_preset("safe", skill_option_templates=templates)),
    )
    assembly = Mock(compiler=compiler, engine=engine)
    assembly.observation_provider.observe.return_value = _context(registry)
    program = Mock()
    program.preflight_analyses.return_value = (
        Mock(
            calls=(Pick(object=SceneObjectRef("cube")),),
            analysis_id="fixed",
            source_path=("fixed",),
        ),
    )
    output_dir = tmp_path / "labels"
    assert list(_prepare_program_grasps(assembly, program, output_dir=output_dir)) == []
    assert list(output_dir.iterdir()) == []


@pytest.mark.parametrize(
    ("retained", "sampled_hands"),
    [(True, ("left_hand",)), (False, ("left_hand", "right_hand"))],
)
def test_deployment_prepares_only_hands_that_sample_handover_grasps(
    tmp_path: Path, retained: bool, sampled_hands: tuple[str, ...]
) -> None:
    from embodichain.lab.gym.envs.task_program._grasp_preparation import (
        _prepare_program_grasps,
    )
    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache

    registry, _ = _scene_registry()
    templates = _skill_option_templates()
    templates["pick"] = PickUpOptions(fixed_object_to_eef=torch.eye(4))
    templates["hand_over"] = HandOverOptions(
        release_at_target=not retained, grasp_retract_distance=0.02
    )
    profile = _dual_profile(preset=_preset("safe", skill_option_templates=templates))
    receiver_open, receiver_closed = torch.tensor([0.2]), torch.tensor([0.6])
    profile = replace(
        profile,
        command_profiles={
            **profile.command_profiles,
            "left_hand": ControlPartCommandProfile.joint_positions(
                open=receiver_open, grasp=receiver_closed
            ),
        },
    )
    compiler, engine = _compiler(
        registry,
        profile=profile,
        handover_pose_providers=(_DualCenterHandOverProvider(),),
    )
    host = Mock(wraps=engine)
    caches = {part: Mock(spec=ValidatedGraspCache) for part in sampled_hands}
    for part, cache in caches.items():
        cache.precompute.return_value = tmp_path / f"{part}.pt"
    host.grasp_pose_generators = {
        part: Mock(validated_labels=cache) for part, cache in caches.items()
    }
    assembly = Mock(engine=host, compiler=compiler)
    assembly.observation_provider.observe.return_value = _context(
        registry, robot_dof=engine.robot.dof
    )
    cube = SceneObjectRef("cube")
    handover = HandOver(
        object=cube, resources={"source": "right", "destination": "left"}
    )
    calls = (
        (Pick(object=cube, resources={"primary": "right"}), handover)
        if retained
        else (handover,)
    )
    program = Mock()
    program.preflight_analyses.return_value = (
        Mock(calls=calls, analysis_id="handover", source_path=("handover",)),
    )

    prepared = set(_prepare_program_grasps(assembly, program, output_dir=tmp_path))

    assert prepared == {
        (part, "cube", tmp_path / f"{part}.pt") for part in sampled_hands
    }
    receiver = caches["left_hand"].precompute
    receiver.assert_called_once()
    assert receiver.call_args.kwargs["pose_adjustment"] == {"retract": 0.02}
    opened, closed = receiver.call_args.kwargs["hand_commands"]
    torch.testing.assert_close(opened, receiver_open)
    torch.testing.assert_close(closed, receiver_closed)


def test_occurrence_policy_is_relinked_before_grounding_and_revisions() -> None:
    from dataclasses import replace

    registry, providers = _scene_registry()
    base = _profile()
    options = _skill_option_templates()
    options["pick"] = PickUpOptions(lift_height=0.23)
    profile = replace(
        base,
        presets={
            **base.presets,
            "careful": _preset(
                "careful",
                motion_policy=MotionPolicy(sample_count=81),
                skill_option_templates=options,
            ),
        },
    )
    compiler, _ = _compiler(registry, profile=profile)
    call = Pick(object=SceneObjectRef("cube"))
    workflow = compiler.analyze((call,), preset_ids=("careful",))
    assert providers[0].calls == 0
    analyzed = workflow.calls[0]
    assert (
        analyzed.bound.linked.preset_id == analyzed.bound.preset.preset_id == "careful"
    )
    assert analyzed.policy_preset_id == "careful"
    for revision in (0, 1):
        invocation = compiler.ground(
            workflow,
            0,
            _context(registry),
            invocation_id="task/repeat_1:0",
            revision=revision,
        ).invocation
        assert invocation.invocation_id == "task/repeat_1:0"
        assert invocation.revision == revision
        assert invocation.motion_policy.sample_count == 81
        assert invocation.skill_options.lift_height == pytest.approx(0.23)
    default = compiler.analyze((call,))
    assert default.calls[0].bound.preset.preset_id == "safe"
    assert default.calls[0].policy_preset_id is None


@pytest.mark.parametrize("preset_id", ["absent", "projected"])
def test_occurrence_policy_rejects_unknown_preset_and_assurance_changes(
    preset_id: str,
) -> None:
    from dataclasses import replace

    registry, providers = _scene_registry()
    base = _profile()
    projected = _preset(
        "projected", effect_assurance=EffectAssurance.PROJECTED, effect_monitors={}
    )
    compiler, _ = _compiler(
        registry,
        profile=replace(base, presets={**base.presets, "projected": projected}),
    )
    with pytest.raises(SemanticValidationError):
        compiler.analyze(
            (Pick(object=SceneObjectRef("cube")),), preset_ids=(preset_id,)
        )
    assert all(provider.calls == 0 for provider in providers)


def test_place_grounds_scene_relative_pose_from_current_observation() -> None:
    from embodichain.lab.task_program.semantics.calls import SemanticRelativePose

    registry, (_, table) = _scene_registry()
    compiler, _ = _compiler(registry)
    pick = compiler.analyze((Pick(object=SceneObjectRef("cube")),))
    semantics = compiler.ground(pick, 0, _context(registry)).invocation.goal.semantics
    object_to_eef = torch.eye(4).repeat(2, 1, 1)
    object_to_eef[:, 2, 3] = 0.12
    target = SemanticRelativePose("table", (0.1, 0.0, 0.02), (0, 0, 0, 1))
    workflow = compiler.analyze((Place(object=SceneObjectRef("cube"), at=target),))
    first = compiler.ground(
        workflow, 0, _held_context(registry, semantics, object_to_eef)
    )
    expected = table.pose.clone()
    expected[:, 0, 3] += 0.1
    expected[:, 2, 3] += 0.14
    torch.testing.assert_close(first.invocation.goal.xpos, expected)
    table.pose[:, 1, 3] += 0.2
    second = compiler.ground(
        workflow, 0, _held_context(registry, semantics, object_to_eef)
    )
    expected[:, 1, 3] += 0.2
    torch.testing.assert_close(second.invocation.goal.xpos, expected)
    assert not torch.equal(first.invocation.goal.xpos, second.invocation.goal.xpos)
