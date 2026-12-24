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

"""Tests for provider-free Task Program compilation and lazy expansion."""

from __future__ import annotations

from itertools import islice
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest
import torch

from embodichain.lab.task_program import (
    ArticulationJointPositionValidatorCfg,
    CyclicPoseTargetCfg,
    CompiledTaskProgram,
    TaskProgramCfg,
    TaskProgramCompileError,
    TaskProgramCompiler,
    TaskProgramIntegrationCfg,
    HandOverCfg,
    InvokeCfg,
    ObjectNearRelativeTargetValidatorCfg,
    ObjectNearTargetValidatorCfg,
    ObjectLiftedValidatorCfg,
    ObjectRelativePositionValidatorCfg,
    ObjectUprightValidatorCfg,
    ObjectAxisAlignedValidatorCfg,
    PickCfg,
    PlaceCfg,
    PoseCfg,
    RegisteredSemanticCallCfg,
    RepeatCfg,
    SegmentCfg,
    SequenceCfg,
    TargetRefCfg,
    WaitStablePostCfg,
    load_task_program,
)
from embodichain.lab.sim.atomic_skills import Affordance, EntityState
from embodichain.lab.task_program.semantics.calls import (
    HandOver,
    Pick,
    Place,
    RegisteredSemanticCall,
    SemanticCallSpec,
    SemanticPose,
)
from embodichain.lab.task_program.semantics.scene import (
    SceneAffordanceRef,
    SceneArticulationRef,
    SceneEntityRegistration,
    SceneLinkRef,
    SceneObjectRef,
    SceneRegistry,
)


class _NeverObserveProvider:
    """Record and reject every attempted dynamic scene observation."""

    def __init__(self) -> None:
        self.calls = 0

    def observe(
        self,
        *,
        timestamp: float,
        env_ids: torch.Tensor,
    ) -> EntityState:
        del timestamp, env_ids
        self.calls += 1
        raise AssertionError("Task Program compilation must not observe state.")


def _scene_registry() -> tuple[SceneRegistry, _NeverObserveProvider]:
    """Return static identities backed by a provider that must stay unused."""
    provider = _NeverObserveProvider()
    cube = SceneObjectRef("cube")
    tray = SceneObjectRef("tray")
    arm = SceneArticulationRef("arm")
    registry = SceneRegistry(
        (
            SceneEntityRegistration(
                ref=cube,
                state_provider=provider,
                aliases=("sim_cube",),
            ),
            SceneEntityRegistration(ref=tray, state_provider=provider),
            SceneEntityRegistration(ref=arm, state_provider=provider),
            SceneEntityRegistration(
                ref=SceneLinkRef("arm_tcp"),
                state_provider=provider,
                parent=arm,
                native_name="tcp",
            ),
            SceneEntityRegistration(
                ref=SceneAffordanceRef("cube_grasp"),
                aliases=("external_grasp",),
                parent=cube,
                native_name="grasp",
                affordance=Affordance(),
                relative_pose=torch.eye(4),
            ),
            SceneEntityRegistration(
                ref=SceneAffordanceRef("tray_top"),
                parent=tray,
                native_name="top",
                affordance=Affordance(),
                relative_pose=torch.eye(4),
            ),
        )
    )
    return registry, provider


def _integration() -> TaskProgramIntegrationCfg:
    """Return one static integration selection."""
    return TaskProgramIntegrationCfg(
        robot_profile="auto",
        scene_registry="env",
        runtime_preset="safe",
    )


def _pose(x: float, y: float = 0.0, z: float = 0.2) -> PoseCfg:
    """Build one target pose with an identity XYZW quaternion."""
    return PoseCfg(
        position=(x, y, z),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
    )


def _program(
    node: InvokeCfg | SequenceCfg | RepeatCfg | SegmentCfg,
    *,
    targets: dict[str, CyclicPoseTargetCfg] | None = None,
    program_id: str = "test_program",
) -> TaskProgramCfg:
    """Build one valid Task Program around a supplied node."""
    return TaskProgramCfg(
        program_id=program_id,
        integration=_integration(),
        program=node,
        targets={} if targets is None else targets,
    )


def _assert_pose_equal(actual: SemanticPose, expected: SemanticPose) -> None:
    """Compare owned pose tensor values."""
    assert torch.allclose(actual.position, expected.position)
    assert torch.allclose(actual.quaternion_xyzw, expected.quaternion_xyzw)


@pytest.mark.parametrize("instruction", [None, "Pick up the cube."])
def test_compiled_program_owns_immutable_overall_instruction(
    instruction: str | None,
) -> None:
    registry, _ = _scene_registry()
    config = _program(InvokeCfg(call=PickCfg(object="cube")))
    config.instruction = instruction
    compiled = TaskProgramCompiler.from_scene_registry(registry).compile(config)
    config.instruction = "Changed after compilation."
    assert compiled.instruction == instruction
    with pytest.raises(FrozenInstanceError):
        compiled.instruction = "Change the compiled snapshot."


@pytest.mark.parametrize("instruction", [" padded "])
def test_compiler_rejects_mutated_invalid_overall_instruction(
    instruction: object,
) -> None:
    registry, _ = _scene_registry()
    config = _program(InvokeCfg(call=PickCfg(object="cube")))
    config.instruction = instruction
    with pytest.raises(TaskProgramCompileError) as error:
        TaskProgramCompiler.from_scene_registry(registry).compile(config)
    assert error.value.path == ("instruction",)


def test_loaded_program_compilation_snapshots_overall_instruction(
    tmp_path: Path,
) -> None:
    path = tmp_path / "program.yaml"
    path.write_text(
        "program_id: pick_cube\n"
        "instruction: Pick up the cube.\n"
        "targets: {}\n"
        "program: {kind: invoke, call: {kind: pick, object: cube}}\n"
    )
    config = load_task_program(path, integration=_integration())
    registry, _ = _scene_registry()
    compiled = TaskProgramCompiler.from_scene_registry(registry).compile(config)
    config.instruction = "Changed after compilation."
    path.write_text("invalid replacement after compilation")
    assert compiled.instruction == "Pick up the cube."


def _assert_semantic_call_equal(
    actual: SemanticCallSpec,
    expected: SemanticCallSpec,
) -> None:
    """Compare exact semantic call values whose public classes use eq=False."""
    assert type(actual) is type(expected)
    assert dict(actual.resources) == dict(expected.resources)
    if type(actual) is Pick and type(expected) is Pick:
        assert actual.object == expected.object
        assert actual.grasp == expected.grasp
    elif type(actual) is Place and type(expected) is Place:
        assert actual.object == expected.object
        assert actual.on == expected.on
        assert actual.inside == expected.inside
        assert (actual.at is None) == (expected.at is None)
        if actual.at is not None and expected.at is not None:
            _assert_pose_equal(actual.at, expected.at)
    elif type(actual) is HandOver and type(expected) is HandOver:
        assert actual.object == expected.object
        assert (actual.final_target is None) == (expected.final_target is None)
        if actual.final_target is not None and expected.final_target is not None:
            _assert_pose_equal(actual.final_target, expected.final_target)
    elif (
        type(actual) is RegisteredSemanticCall
        and type(expected) is RegisteredSemanticCall
    ):
        assert actual.call_id == expected.call_id
        assert actual.arguments == expected.arguments
    else:  # pragma: no cover - exact supported union is exhausted above
        raise AssertionError(f"Unsupported call type {type(actual).__name__}.")


def test_compiler_matches_direct_python_semantic_calls_and_sequence_order() -> None:
    registry, provider = _scene_registry()
    target = _pose(0.5, 0.1)
    config = _program(
        SequenceCfg(
            items=(
                InvokeCfg(
                    call=PickCfg(
                        object="sim_cube",
                        grasp="external_grasp",
                        resources={"primary": "left_actor"},
                    )
                ),
                InvokeCfg(call=PlaceCfg(object="sim_cube", on="tray_top")),
                InvokeCfg(
                    call=HandOverCfg(
                        object="sim_cube",
                        final_target=TargetRefCfg(target="handover_pose"),
                        resources={"destination": "right_actor"},
                    )
                ),
                InvokeCfg(
                    call=RegisteredSemanticCallCfg(
                        call_id="example.inspect",
                        arguments={
                            "labels": ["front", "back"],
                            "options": {"confidence": 0.9},
                        },
                    )
                ),
            )
        ),
        targets={"handover_pose": CyclicPoseTargetCfg(values=(target,))},
    )

    compiled = TaskProgramCompiler.from_scene_registry(registry).compile(config)
    segments = list(compiled)

    expected = (
        Pick(
            object=SceneObjectRef("cube"),
            grasp=SceneAffordanceRef("cube_grasp"),
            resources={"primary": "left_actor"},
        ),
        Place(
            object=SceneObjectRef("cube"),
            on=SceneAffordanceRef("tray_top"),
        ),
        HandOver(
            object=SceneObjectRef("cube"),
            final_target=SemanticPose(target.position, target.quaternion_xyzw),
            resources={"destination": "right_actor"},
        ),
        RegisteredSemanticCall(
            call_id="example.inspect",
            arguments={
                "labels": ("front", "back"),
                "options": {"confidence": 0.9},
            },
        ),
    )
    assert len(segments) == len(expected)
    assert all(segment.implicit for segment in segments)
    assert [segment.segment_index for segment in segments] == list(range(4))
    assert [segment.calls[0].call_index for segment in segments] == list(range(4))
    assert len({segment.segment_id for segment in segments}) == 4
    for segment, expected_call in zip(segments, expected, strict=True):
        _assert_semantic_call_equal(segment.calls[0].call, expected_call)
    assert provider.calls == 0


def test_repeat_expands_independent_segments_with_cyclic_targets() -> None:
    registry, provider = _scene_registry()
    poses = (_pose(0.45, -0.2), _pose(0.45, 0.0), _pose(0.45, 0.2))
    body = SegmentCfg(
        name="move_cube",
        instruction="Pick up the cube and move it to the next target.",
        steps=SequenceCfg(
            items=(
                InvokeCfg(call=PickCfg(object="cube")),
                InvokeCfg(
                    call=PlaceCfg(
                        object="cube",
                        at=TargetRefCfg(target="drop_pose"),
                    )
                ),
            )
        ),
        post=(WaitStablePostCfg(entity="cube"),),
        validators=(ObjectNearTargetValidatorCfg(object="cube", target="drop_pose"),),
    )
    config = _program(
        RepeatCfg(count=3, body=body),
        targets={"drop_pose": CyclicPoseTargetCfg(values=poses)},
        program_id="repeated_cube",
    )

    compiled = TaskProgramCompiler.from_scene_registry(registry).compile(config)
    body.instruction = "Changed after compilation."
    segments = list(compiled)
    assert {segment.instruction for segment in segments} == {
        "Pick up the cube and move it to the next target."
    }
    second_pass = list(compiled)

    assert [segment.segment_id for segment in segments] == [
        segment.segment_id for segment in second_pass
    ]
    assert len(segments) == 3
    assert len({segment.segment_id for segment in segments}) == 3
    assert [segment.segment_index for segment in segments] == [0, 1, 2]
    assert [call.call_index for segment in segments for call in segment.calls] == list(
        range(6)
    )
    assert all(not segment.implicit for segment in segments)
    assert segments == second_pass
    for index, (segment, pose) in enumerate(zip(segments, poses, strict=True)):
        assert len(segment.repeat_frames) == 1
        assert segment.repeat_frames[0].path == ("program",)
        assert segment.repeat_frames[0].iteration_index == index
        assert segment.repeat_frames[0].count == 3
        place = segment.calls[1]
        assert type(place.call) is Place
        assert place.call.at is not None
        _assert_pose_equal(
            place.call.at,
            SemanticPose(pose.position, pose.quaternion_xyzw),
        )
        assert place.target_selections[0].value_index == index
        validator = segment.validators[0]
        _assert_pose_equal(validator.target_pose, place.call.at)
        assert validator.target_selection == place.target_selections[0]
        assert segment.post_policies[0].entity == SceneObjectRef("cube")
    assert provider.calls == 0


def test_compiler_resolves_articulation_joint_validator_provider_free() -> None:
    """Compilation owns the bounds and resolves only the articulation ID."""
    registry, provider = _scene_registry()
    config = _program(
        SegmentCfg(
            name="open_drawer",
            steps=InvokeCfg(
                call=RegisteredSemanticCallCfg(
                    call_id="example.slide",
                    arguments={},
                )
            ),
            validators=(
                ArticulationJointPositionValidatorCfg(
                    articulation="arm",
                    joint="drawer_slide",
                    minimum_position=0.10,
                ),
            ),
        )
    )

    compiled = TaskProgramCompiler.from_scene_registry(registry).compile(config)
    segment = next(compiled.iter_segments())
    validator = segment.validators[0]

    assert validator.articulation == SceneArticulationRef("arm")
    assert validator.cfg.joint == "drawer_slide"
    assert validator.cfg.minimum_position == pytest.approx(0.10)
    assert validator.cfg.maximum_position is None
    assert provider.calls == 0


def test_compiler_resolves_relative_validator_provider_free() -> None:
    """Compilation resolves both identities without observing either pose."""
    registry, provider = _scene_registry()
    config = _program(
        SegmentCfg(
            name="place_relative",
            steps=InvokeCfg(call=PickCfg(object="cube")),
            validators=(
                ObjectNearRelativeTargetValidatorCfg(
                    object="cube",
                    reference="tray",
                    displacement=(0.0, -0.1, 0.04),
                    position_tolerance=0.05,
                ),
            ),
        )
    )

    segment = next(
        TaskProgramCompiler.from_scene_registry(registry)
        .compile(config)
        .iter_segments()
    )
    validator = segment.validators[0]

    assert validator.object == SceneObjectRef("cube")
    assert validator.reference == SceneObjectRef("tray")
    assert validator.cfg.displacement == pytest.approx((0.0, -0.1, 0.04))
    assert validator.cfg.position_tolerance == pytest.approx(0.05)
    assert provider.calls == 0
    assert replace(validator).cfg == validator.cfg
    config.program.validators[0].position_tolerance = float("inf")
    config.program.validators[0].displacement = (99.0, 0.0, 0.0)
    assert validator.cfg.position_tolerance == pytest.approx(0.05)
    assert validator.cfg.displacement == pytest.approx((0.0, -0.1, 0.04))


def test_repeat_expansion_is_bounded_and_never_observes_scene_providers() -> None:
    registry, provider = _scene_registry()
    config = _program(
        RepeatCfg(
            count=1_000,
            body=InvokeCfg(call=PickCfg(object="sim_cube")),
        )
    )

    compiled = TaskProgramCompiler.from_scene_registry(registry).compile(config)
    iterator = iter(compiled)

    assert provider.calls == 0
    first_two = list(islice(iterator, 2))
    assert [segment.segment_index for segment in first_two] == [0, 1]
    assert [segment.repeat_frames[0].iteration_index for segment in first_two] == [
        0,
        1,
    ]
    assert provider.calls == 0


def test_compiled_program_builds_cross_segment_analysis_windows_provider_free() -> None:
    registry, provider = _scene_registry()
    config = _program(
        SequenceCfg(
            items=(
                SegmentCfg(
                    name="pick",
                    steps=InvokeCfg(call=PickCfg(object="cube")),
                ),
                SegmentCfg(
                    name="place",
                    steps=InvokeCfg(
                        call=PlaceCfg(
                            object="cube",
                            at=TargetRefCfg(target="drop_pose"),
                        )
                    ),
                ),
            )
        ),
        targets={"drop_pose": CyclicPoseTargetCfg(values=(_pose(0.5),))},
    )

    compiled = TaskProgramCompiler.from_scene_registry(registry).compile(config)
    preflight = compiled.preflight_analyses()
    execution = compiled.sequential_execution_analysis(0)

    assert type(compiled) is CompiledTaskProgram
    assert compiled.segment_count == 2
    assert len(tuple(compiled.iter_segments())) == 2
    assert len(preflight) == 1
    assert preflight[0].kind == "sequential_stretch"
    assert [type(call) for call in preflight[0].calls] == [Pick, Place]
    assert execution.kind == "sequential_suffix"
    assert execution.execution_prefix_length == 1
    assert [type(call) for call in execution.calls] == [Pick, Place]
    assert provider.calls == 0


def test_compilation_rechecks_expanded_call_bound_after_config_mutation() -> None:
    registry, provider = _scene_registry()
    inner = RepeatCfg(count=1, body=InvokeCfg(call=PickCfg(object="cube")))
    config = _program(RepeatCfg(count=1, body=inner))
    assert type(config.program) is RepeatCfg
    assert type(config.program.body) is RepeatCfg
    config.program.count = 1_000
    config.program.body.count = 1_000
    with pytest.raises(TaskProgramCompileError) as error:
        TaskProgramCompiler.from_scene_registry(registry).compile(config)

    assert error.value.code == "expanded_call_limit"
    assert provider.calls == 0


def test_wait_stable_accepts_every_canonical_scene_entity_subtype() -> None:
    registry, provider = _scene_registry()
    config = _program(
        SegmentCfg(
            name="link_settle",
            steps=InvokeCfg(call=PickCfg(object="cube")),
            post=(WaitStablePostCfg(entity="arm_tcp"),),
        )
    )

    segment = next(
        iter(TaskProgramCompiler.from_scene_registry(registry).compile(config))
    )

    assert segment.post_policies[0].entity == SceneLinkRef("arm_tcp")
    assert provider.calls == 0


def test_compiled_program_owns_source_and_each_emitted_mutable_config() -> None:
    registry, _ = _scene_registry()
    target = CyclicPoseTargetCfg(values=(_pose(0.4), _pose(0.5)))
    registered = RegisteredSemanticCallCfg(
        call_id="example.inspect",
        arguments={"settings": {"enabled": True}},
    )
    repeat = RepeatCfg(
        count=2,
        body=SegmentCfg(
            name="inspect_and_place",
            steps=SequenceCfg(
                items=(
                    InvokeCfg(call=registered),
                    InvokeCfg(
                        call=PlaceCfg(
                            object="cube",
                            at=TargetRefCfg(target="drop_pose"),
                        )
                    ),
                )
            ),
            post=(WaitStablePostCfg(entity="cube", preset="rigid_object"),),
            validators=(
                ObjectNearTargetValidatorCfg(
                    object="cube",
                    target="drop_pose",
                    position_tolerance=0.03,
                ),
            ),
        ),
    )
    config = _program(repeat, targets={"drop_pose": target})
    compiled = TaskProgramCompiler.from_scene_registry(registry).compile(config)

    compiled_source = config.program
    assert type(compiled_source) is RepeatCfg
    source_segment = compiled_source.body
    assert type(source_segment) is SegmentCfg
    source_steps = source_segment.steps
    assert type(source_steps) is SequenceCfg
    source_registered = source_steps.items[0].call
    assert type(source_registered) is RegisteredSemanticCallCfg
    compiled_source.count = 1
    config.targets["drop_pose"].values = (_pose(9.0),)
    source_registered.arguments["settings"]["enabled"] = False
    source_segment.post[0].preset = "changed"
    source_segment.validators[0].position_tolerance = 9.0

    first_pass = list(compiled)
    assert len(first_pass) == 2
    first_registered = first_pass[0].calls[0].call
    assert type(first_registered) is RegisteredSemanticCall
    assert first_registered.arguments["settings"]["enabled"] is True
    first_place = first_pass[0].calls[1].call
    assert type(first_place) is Place and first_place.at is not None
    assert first_place.at.position[0].item() == pytest.approx(0.4)
    assert first_pass[0].post_policies[0].cfg.preset == "rigid_object"
    assert first_pass[0].validators[0].cfg.position_tolerance == pytest.approx(0.03)

    second_pass = list(compiled)
    assert second_pass[0].post_policies[0].cfg.preset == "rigid_object"
    assert second_pass[0].validators[0].cfg.position_tolerance == pytest.approx(0.03)


def test_compiled_acceptance_and_post_policy_values_are_frozen() -> None:
    registry, _ = _scene_registry()
    config = _program(
        SegmentCfg(
            name="checked",
            steps=InvokeCfg(call=PickCfg(object="cube")),
            post=(WaitStablePostCfg(entity="cube"),),
            validators=(
                ObjectNearTargetValidatorCfg(object="cube", target="drop"),
                ArticulationJointPositionValidatorCfg(
                    articulation="arm", joint="joint", minimum_position=0.0
                ),
                ObjectNearRelativeTargetValidatorCfg(
                    object="cube", reference="tray", displacement=(0.1, 0.0, 0.0)
                ),
            ),
        ),
        targets={"drop": CyclicPoseTargetCfg(values=(_pose(0.4),))},
    )
    compiled = TaskProgramCompiler.from_scene_registry(registry).compile(config)
    segment = next(iter(compiled))
    for values, field_name, replacement in (
        (segment.post_policies[0].cfg, "preset", "changed"),
        (segment.validators[0].cfg, "position_tolerance", float("inf")),
        (segment.validators[1].cfg, "minimum_position", None),
        (segment.validators[2].cfg, "position_tolerance", float("inf")),
        (segment.validators[2].cfg, "displacement", (99.0, 0.0, 0.0)),
    ):
        with pytest.raises(FrozenInstanceError):
            setattr(values, field_name, replacement)
    assert next(iter(compiled)).validators[0].cfg.position_tolerance == 0.03
    assert next(iter(compiled)).validators[2].cfg.displacement == (0.1, 0.0, 0.0)


def test_compiler_rejects_nested_segment_at_exact_path() -> None:
    registry, _ = _scene_registry()
    config = _program(
        SegmentCfg(
            name="outer",
            steps=SegmentCfg(
                name="inner",
                steps=InvokeCfg(call=PickCfg(object="cube")),
            ),
        )
    )

    with pytest.raises(TaskProgramCompileError) as error:
        TaskProgramCompiler.from_scene_registry(registry).compile(config)

    assert error.value.code == "nested_segment"
    assert error.value.path == ("program", "steps")


def test_compiler_reports_typed_scene_mismatch_at_reference_site() -> None:
    registry, _ = _scene_registry()
    config = _program(
        InvokeCfg(call=PickCfg(object="tray_top")),
    )

    with pytest.raises(TaskProgramCompileError) as error:
        TaskProgramCompiler.from_scene_registry(registry).compile(config)

    assert error.value.code == "scene_reference_type_mismatch"
    assert error.value.path == ("program", "call", "object")


def test_compiler_rechecks_mutated_repeat_and_target_bounds() -> None:
    registry, _ = _scene_registry()
    repeat = RepeatCfg(count=1, body=InvokeCfg(call=PickCfg(object="cube")))
    target = CyclicPoseTargetCfg(values=(_pose(0.4),))
    config = _program(repeat, targets={"drop_pose": target})
    assert type(config.program) is RepeatCfg
    config.program.count = 0

    with pytest.raises(TaskProgramCompileError) as repeat_error:
        TaskProgramCompiler.from_scene_registry(registry).compile(config)
    assert repeat_error.value.code == "invalid_repeat_count"
    assert repeat_error.value.path == ("program", "count")

    config.program.count = 1
    config.targets["drop_pose"].values = ()
    with pytest.raises(TaskProgramCompileError) as target_error:
        TaskProgramCompiler.from_scene_registry(registry).compile(config)
    assert target_error.value.code == "empty_target_values"
    assert target_error.value.path == ("targets", "drop_pose", "values")


@pytest.mark.parametrize("frame", ["world_axes", "parent"])
@pytest.mark.parametrize("reference", ["tray", "arm_tcp"])
def test_measured_object_validators_compile_without_observation_and_own_values(
    frame: str,
    reference: str,
) -> None:
    registry, provider = _scene_registry()
    relative = ObjectRelativePositionValidatorCfg(
        object="sim_cube",
        reference=reference,
        position_offset=[-0.08, 0.0, 0.0],
        position_tolerance=[0.035, 0.03, None],
        reference_frame=frame,
    )
    config = _program(
        SegmentCfg(
            name="checked",
            steps=InvokeCfg(call=PickCfg(object="cube")),
            validators=(
                ObjectLiftedValidatorCfg(object="cube"),
                relative,
                ObjectUprightValidatorCfg(object="tray"),
            ),
        )
    )
    compiled = TaskProgramCompiler.from_scene_registry(registry).compile(config)
    relative.position_offset = (9.0, 9.0, 9.0)
    relative.position_tolerance = (9.0, 9.0, 9.0)
    relative.reference_frame = "parent" if frame == "world_axes" else "world_axes"
    for _ in range(2):
        segment = next(iter(compiled))
        assert provider.calls == 0
        assert segment.validators[1].object == SceneObjectRef("cube")
        expected_reference = (
            SceneObjectRef("tray") if reference == "tray" else SceneLinkRef("arm_tcp")
        )
        assert segment.validators[1].reference == expected_reference
        assert segment.validators[1].cfg.position_offset == (-0.08, 0.0, 0.0)
        assert segment.validators[1].cfg.position_tolerance == (0.035, 0.03, None)
        assert segment.validators[1].cfg.reference_frame == frame
        with pytest.raises(FrozenInstanceError):
            segment.validators[0].cfg.minimum_lift = 99.0


def test_axis_aligned_validator_keeps_existing_validator_identities() -> None:
    from embodichain.lab.task_program.integrations.catalog import _canonical_value

    registry, _ = _scene_registry()
    config = _program(
        SegmentCfg(
            name="checked",
            steps=InvokeCfg(call=PickCfg(object="cube")),
            validators=(
                ObjectUprightValidatorCfg(object="tray"),
                ObjectAxisAlignedValidatorCfg(
                    object="cube", axis=[1, 0, 0], target_axis=(0.0, 1.0, 0.0)
                ),
            ),
        )
    )
    compiled = TaskProgramCompiler.from_scene_registry(registry).compile(config)
    upright, aligned = next(iter(compiled)).validators
    added = {"axis", "target_axis", "maximum_angle_degrees"}
    assert not added & set(_canonical_value(upright.cfg)["fields"])
    assert aligned.cfg.axis == (1.0, 0.0, 0.0)
    assert aligned.cfg.target_axis == (0.0, 1.0, 0.0)
    assert aligned.cfg.maximum_angle_degrees == 15.0


def test_relative_position_validator_rejects_unresolved_reference_at_compile() -> None:
    registry, provider = _scene_registry()
    config = _program(
        SegmentCfg(
            name="checked",
            steps=InvokeCfg(call=PickCfg(object="cube")),
            validators=(
                ObjectRelativePositionValidatorCfg(object="cube", reference="missing"),
            ),
        )
    )
    with pytest.raises(TaskProgramCompileError, match="reference"):
        TaskProgramCompiler.from_scene_registry(registry).compile(config)
    assert provider.calls == 0
