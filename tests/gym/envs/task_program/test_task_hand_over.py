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

"""Tests for the configuration-defined dual-UR5 hand-over task."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch

from embodichain.lab.task_program import ObjectNearTargetValidatorCfg, SegmentCfg
from embodichain.lab.gym.envs import EmbodiedEnv
from embodichain.lab.gym.envs.demo import execute_demo_episode
from embodichain.lab.task_program.integrations import ConfiguredHandOverPoseProvider
from embodichain.lab.task_program.integrations._configured_services import (
    _JointPositionConstraintEvidenceProviderFactory,
    _JointPositionConstraintObserver,
)
from embodichain.lab.task_program.integrations._configured_composition import (
    _load_configured_task_program_deployment,
)
from embodichain.lab.gym.utils._component_composition import _resolve_gym_components
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import REGISTERED_ENVS
from embodichain.lab.sim.atomic_skills import (
    AntipodalAffordance,
    EntityState,
    HandOverOptions,
)
from embodichain.lab.sim.cfg import (
    DefaultPhysicsCfg,
    NewtonCollisionPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RobotCfg,
)
from embodichain.lab.task_program.semantics import (
    BinaryEffectClause,
    BinaryEffectEvidenceQuery,
    BinaryEvidenceKind,
    CONSTRAINT_EFFECT_CHANNEL,
    CONTROL_PART_EVIDENCE_PROVIDER_ID,
    CONTROL_PART_EVIDENCE_PROVIDER_REVISION,
    ControlPartEvidenceAddress,
    EffectEvidenceCollectionContext,
    EffectEvidenceSourceRef,
    GRASP_AFFORDANCE_CAPABILITY,
    HandOver,
    HeldObjectRelation,
    HeldObjectStateExpectation,
    SceneAffordanceRef,
    SceneEntityRegistration,
    SceneObjectRef,
    SceneRegistry,
)
from embodichain.utils.utility import load_config

_ENV_ID = "HandOver-v1"
_CAN_ID = "can"
_CAN_SIMULATION_UID = "handover_object"
_SUPPORT_SURFACE_UID = "support_surface"
_SCENE_ID = "dual_ur5_handover_v1"
_PROFILE_ID = "dual_ur5_dh_pgi_140_80"
_OPEN_QPOS = 0.0
_GRASP_QPOS = 0.04
_CONSTRAINT_QPOS_THRESHOLD = 0.004
_PRODUCTION_POSITION_TOLERANCE = 0.12
_REPOSITORY_ROOT = Path(__file__).parents[4]
_SUBPROCESS_TIMEOUT_SECONDS = 180
_RUN_REAL_SIM_EPISODE = (
    "import json, os, runpy, sys; "
    "from pathlib import Path; "
    "module = runpy.run_path(sys.argv[1]); "
    "metadata = module['_run_real_sim_expert_episode'](); "
    "Path(sys.argv[2]).write_text(json.dumps(metadata), encoding='utf-8'); "
    "sys.stdout.flush(); sys.stderr.flush(); os._exit(0)"
)


def _gym_config_path() -> Path:
    """Return the installed-source dual-UR5 Gym config path."""
    return (
        Path(__file__).parents[4]
        / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/hand_over/"
        "task.dual_ur5_dh_pgi_140_80.yaml"
    )


def _gym_payload() -> dict[str, object]:
    """Load the runnable HandOver Gym config as inert YAML data."""
    payload = load_config(_gym_config_path())
    assert type(payload) is dict
    return payload


def _integration():
    """Compose a fresh HandOver integration from its deployment."""
    payload = _gym_payload()
    physical = _resolve_gym_components(payload, base_dir=_gym_config_path().parent)
    assert physical.embodiment_skill_profile is not None
    return _load_configured_task_program_deployment(
        task_program=physical.config["task_program"],
        skill_profile=physical.embodiment_skill_profile,
        base_dir=_gym_config_path().parent,
    ).integration


def _configured_env_cfg():
    """Parse the production config and ensure its integration ID is registered."""
    return config_to_cfg(_gym_payload(), source_path=_gym_config_path())


def test_hand_over_registers_plain_embodied_env_from_config() -> None:
    """The runnable ID needs no task module or environment subclass."""
    cfg = _configured_env_cfg()
    spec = REGISTERED_ENVS[_ENV_ID]

    from embodichain.extensions.tasks.manipulation import __all__

    assert __all__ == []
    assert (
        importlib.util.find_spec("embodichain.extensions.tasks.manipulation.hand_over")
        is None
    )
    assert spec.cls is EmbodiedEnv
    assert spec.max_episode_steps == 3600
    assert spec.task_program_registration is not None
    assert spec.task_program_adapter_factory is not None
    assert spec.task_program_adapter_factory.registration is (
        spec.task_program_registration
    )
    assert cfg.task_program is not None


def test_hand_over_gym_config_selects_packaged_program_without_contact_sensor() -> None:
    """Normal startup selects the semantic program and needs no contact sensor."""
    payload = _gym_payload()
    environment = load_config(_gym_config_path().parent / "env.yaml")

    assert payload["id"] == _ENV_ID
    assert payload["task_program"] == {
        "program": "task_program/program.yaml",
        "integration": "task_program/integration.yaml",
        "execution_policy": (
            "../../../components/execution_policies/sequential_ik_verified.yaml"
        ),
    }
    assert payload["environment"] == {"component": "env.yaml"}
    assert payload["embodiment"]["component"] == (
        "../../../components/embodiments/dual_ur5_dh_pgi_140_80.yaml"
    )
    assert set(payload["embodiment"]["overrides"]) == {"init_qpos"}
    assert list(_configured_env_cfg().robot.init_qpos) == (
        payload["embodiment"]["overrides"]["init_qpos"]
    )
    embodiment = load_config(
        _gym_config_path().parent / payload["embodiment"]["component"]
    )
    evidence = embodiment["skill_profile"]["runtime_services"]["control_part_evidence"]
    assert embodiment["embodiment_id"] == _PROFILE_ID
    assert "object_ids" not in evidence
    assert "task_program" not in environment
    assert environment["physics"] == "default"
    assert environment["physics_config"] == {"enable_ccd": True}
    assert environment["env"]["extensions"] == {}
    settle = environment["env"]["events"]["settle_can_on_reset"]
    assert settle["func"] == "wait_for_dynamic_objects_to_settle"
    assert settle["params"]["entity_cfgs"] == [{"uid": _CAN_SIMULATION_UID}]


def test_hand_over_gym_config_uses_declared_default_backend() -> None:
    """The reusable physical environment owns its backend selection."""
    cfg = config_to_cfg(_gym_payload(), source_path=_gym_config_path())

    assert isinstance(cfg.sim_cfg.physics_config, DefaultPhysicsCfg)
    assert cfg.sim_cfg.physics_config.enable_ccd is True


def test_robotiq_handover_calibrates_both_ur5_endpoints() -> None:
    """The two UR solvers and grasp generators must agree on the mounted TCP."""
    from embodichain.lab.sim.utility.gripper_binding import prepare_robot_grippers

    path = _gym_config_path().with_name("task.dual_ur5_robotiq_arg2f_140.yaml")
    robot = config_to_cfg(load_config(path), source_path=path).robot
    prepare_robot_grippers(robot)
    expected_tcp = torch.tensor(
        [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0.21], [0, 0, 0, 1]]
    )
    for side in ("left", "right"):
        solver = robot.solver_cfg[f"{side}_arm"]
        assert solver.ur_type == "ur5"
        torch.testing.assert_close(torch.tensor(solver.tcp), expected_tcp)
        hand = robot.gripper_bindings[f"{side}_eef"]["defaults"]
        assert hand["model_id"] == "robotiq_arg2f_140"
        torch.testing.assert_close(
            torch.tensor(hand["root_from_contact_frame"]), expected_tcp
        )
        assert set(hand["joint_commands"]["open"].values()) == {0.0}
        for joint, target in hand["joint_commands"]["grasp"].items():
            assert target == (-0.5 if "knuckle" in joint else 0.5)


def test_hand_over_gym_config_builds_dual_ur5_pgi_scene() -> None:
    """Config parsing preserves the tutorial robot, can, and support geometry."""
    cfg = _configured_env_cfg()

    assert type(cfg.robot) is RobotCfg
    assert cfg.robot.uid == "DualUR5"
    assert cfg.robot.control_parts["left_arm"] == ["left_joint[0-9]"]
    assert cfg.robot.control_parts["right_arm"] == ["right_joint[0-9]"]
    assert cfg.robot.control_parts["left_eef"] == ["left_gripper_finger1_joint_1"]
    assert cfg.robot.control_parts["right_eef"] == ["right_gripper_finger1_joint_1"]
    assert set(cfg.robot.urdf_cfg.components) == {
        "left_arm",
        "right_arm",
        "left_hand",
        "right_hand",
    }
    assert cfg.robot.solver_cfg["left_arm"].ik_nearest_weight == [
        1.0,
        4.0,
        1.0,
        1.0,
        1.0,
        1.0,
    ]
    assert cfg.robot.solver_cfg["left_arm"].root_link_name == "left_base_link"
    assert cfg.robot.solver_cfg["left_arm"].end_link_name == "left_ee_link"
    assert cfg.robot.solver_cfg["right_arm"].root_link_name == "right_base_link"
    assert cfg.robot.solver_cfg["right_arm"].end_link_name == "right_ee_link"
    from embodichain.lab.sim.utility.gripper_binding import prepare_robot_grippers

    prepare_robot_grippers(cfg.robot)
    assert cfg.robot.solver_cfg["right_arm"].tcp[2][3] == pytest.approx(0.155)
    assert list(cfg.robot.init_qpos) == pytest.approx(
        [
            0.0,
            0.0,
            -1.57,
            -1.57,
            1.57,
            1.57,
            -1.57,
            -1.57,
            -1.57,
            -1.57,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    )
    assert [item.uid for item in cfg.background] == [_SUPPORT_SURFACE_UID]
    assert [item.uid for item in cfg.rigid_object] == [_CAN_SIMULATION_UID]
    assert cfg.rigid_object[0].shape.collision.max_hulls == 16
    assert cfg.task_program is not None
    assert cfg.task_program.program_id == "dual_ur5_hand_over"


def test_hand_over_config_owns_tuned_can_and_pgi_physics() -> None:
    """The sole config source retains the tuned object and gripper dynamics."""
    cfg = _configured_env_cfg()

    assert cfg.rigid_object[0].attrs.mass_props.mass == pytest.approx(0.33)
    drive = cfg.robot.joint_drive_props
    expected_values = {
        "stiffness": 1e3,
        "damping": 1e2,
        "max_effort": 1e4,
    }
    for property_name, master_value in expected_values.items():
        values = getattr(drive, property_name)
        for side in ("left", "right"):
            assert values[f"{side}_gripper_finger1_joint_1"] == pytest.approx(
                master_value
            )
            assert values[f"{side}_gripper_finger2_joint_1"] == pytest.approx(0.0)
    finger_attrs = cfg.robot.link_attrs["gripper_fingers"].attrs
    assert finger_attrs.material_props.dynamic_friction == pytest.approx(2.0)
    assert finger_attrs.material_props.static_friction == pytest.approx(2.0)
    assert isinstance(finger_attrs.collision_props, NewtonCollisionPropertiesCfg)
    assert finger_attrs.collision_props.condim == 4
    assert isinstance(finger_attrs.material_props, NewtonRigidBodyMaterialCfg)
    assert finger_attrs.material_props.ke == pytest.approx(4.0e4)
    assert finger_attrs.material_props.kd == pytest.approx(4.0e2)
    assert finger_attrs.material_props.torsional_friction == pytest.approx(0.1)
    assert finger_attrs.material_props.rolling_friction == pytest.approx(0.01)


def test_hand_over_composition_owns_scene_pose_and_evidence_services() -> None:
    """The composed registration exposes task and embodiment services."""
    registration = _integration().registration
    scene = registration.scene_binding
    grasp = scene.antipodal_grasps[0]

    assert scene.registry_id == _SCENE_ID
    assert [item.entity_id for item in scene.rigid_objects] == [
        _CAN_ID,
        _SUPPORT_SURFACE_UID,
    ]
    assert scene.rigid_objects[0].simulation_uid == _CAN_SIMULATION_UID
    assert grasp.object_id == _CAN_ID
    assert grasp.native_name == "can_antipodal_grasp"
    assert grasp.revision == "1"
    assert len(registration.handover_pose_providers) == 1
    provider = registration.handover_pose_providers[0]
    assert type(provider) is ConfiguredHandOverPoseProvider
    assert provider.final_position == pytest.approx((0.0, -0.2, 0.6))

    declaration = registration.catalog.control_part_evidence_declaration
    assert declaration is not None
    assert declaration.provider_id == CONTROL_PART_EVIDENCE_PROVIDER_ID
    assert declaration.revision == CONTROL_PART_EVIDENCE_PROVIDER_REVISION


def test_dual_ur5_evidence_scope_follows_graspable_scene_objects() -> None:
    """The generic embodiment derives object scope from the selected task scene."""
    factory = _integration().registration.control_part_evidence_factory
    assert type(factory) is _JointPositionConstraintEvidenceProviderFactory
    assert factory.object_ids is None

    class StateProvider:
        @staticmethod
        def observe(*, timestamp: float, env_ids: torch.Tensor) -> EntityState:
            del timestamp
            return EntityState(torch.eye(4).repeat(env_ids.numel(), 1, 1))

    state_provider = StateProvider()
    bottle = SceneObjectRef("bottle")
    registry = SceneRegistry(
        (
            SceneEntityRegistration(ref=bottle, state_provider=state_provider),
            SceneEntityRegistration(
                ref=SceneObjectRef("support_surface"),
                state_provider=state_provider,
            ),
            SceneEntityRegistration(
                ref=SceneAffordanceRef("bottle_grasp"),
                parent=bottle,
                native_name="bottle_grasp",
                affordance=AntipodalAffordance(),
                affordance_capabilities=frozenset({GRASP_AFFORDANCE_CAPABILITY}),
                affordance_revision="1",
                relative_pose=torch.eye(4),
            ),
        )
    )

    assert factory._resolve_object_ids(registry) == ("bottle",)


def test_hand_over_joint_position_evidence_uses_measured_aperture() -> None:
    """Configured constraint evidence reads only the requested environment rows."""

    class FakeRobot:
        @staticmethod
        def get_qpos(*, name: str) -> torch.Tensor:
            assert name == "left_eef"
            return torch.tensor(
                [
                    [_OPEN_QPOS],
                    [_CONSTRAINT_QPOS_THRESHOLD - 1.0e-4],
                    [_CONSTRAINT_QPOS_THRESHOLD + 1.0e-4],
                ],
                dtype=torch.float32,
            )

    expectation = HeldObjectStateExpectation(
        expectation_id="source",
        relation=HeldObjectRelation.ATTACHED,
        object_id=_CAN_ID,
        slot_id="source",
        resource_id="left",
        task_state_key="left",
    )
    query = BinaryEffectEvidenceQuery(
        BinaryEffectClause(
            clause_id="source.constraint",
            expectation_id="source",
            source=EffectEvidenceSourceRef(
                CONTROL_PART_EVIDENCE_PROVIDER_ID,
                CONTROL_PART_EVIDENCE_PROVIDER_REVISION,
                ControlPartEvidenceAddress(
                    "left_eef",
                    CONSTRAINT_EFFECT_CHANNEL,
                ),
            ),
            evidence_kind=BinaryEvidenceKind.CONSTRAINT,
            expected=True,
        ),
        expectation,
    )
    context = EffectEvidenceCollectionContext(
        timestamp=0.1,
        observation_revision=2,
        env_ids=torch.tensor([2, 0], dtype=torch.long),
    )
    observer = _JointPositionConstraintObserver(
        FakeRobot(),
        control_parts=("left_eef", "right_eef"),
        object_ids=(_CAN_ID,),
        open_qpos=(_OPEN_QPOS,),
        minimum_displacement=_CONSTRAINT_QPOS_THRESHOLD,
    )

    observation = observer(query, context)

    assert observation.values.tolist() == [True, False]
    assert observation.valid is not None
    assert observation.valid.tolist() == [True, True]


def test_hand_over_profile_binds_unified_left_to_right_transfer() -> None:
    """The decoded profile retains both participants and its tuned policy."""
    binding = _integration().registration.robot_profile_binding

    assert binding.profile_id == _PROFILE_ID
    resources = {resource.resource_id: resource for resource in binding.resources}
    assert set(resources) == {
        "left",
        "right",
        "primary_manipulator",
        "secondary_manipulator",
    }
    assert resources["primary_manipulator"].members == ("right",)
    assert resources["secondary_manipulator"].members == ("left",)
    assert [
        endpoint.control_part
        for resource in (resources["left"], resources["right"])
        for endpoint in resource.endpoints
    ] == ["left_arm", "left_eef", "right_arm", "right_eef"]
    assert dict(binding.defaults["hand_over"]) == {
        "source": "left",
        "destination": "right",
    }
    preset = binding.presets[0]
    assert preset.preset_id == "safe"
    assert preset.motion_policy.strategy == "ik_interp"
    assert preset.motion_policy.sample_count == 220
    assert preset.tracking_policy.in_flight is not None
    assert preset.tracking_policy.in_flight.metrics[0].tolerance == pytest.approx(1.0)
    assert preset.tracking_policy.terminal.metrics[0].tolerance == pytest.approx(1.0)
    assert preset.recovery_policy.max_skill_retries == 0
    assert preset.recovery_policy.goal_rotation_threshold == pytest.approx(0.5)
    assert preset.workflow_recovery_policy.max_recovery_attempts == 2
    assert preset.runner_cfg.minimum_cycle_time == pytest.approx(0.04)
    assert preset.runner_cfg.hold_during_effect_verification is False
    assert preset.runner_cfg.hold_on_completion is False
    assert preset.effect_monitors["hand_over"].params["consecutive_samples"] == 10
    hand_over_options = preset.skill_option_templates["hand_over"]
    assert type(hand_over_options) is HandOverOptions
    assert hand_over_options.pre_grasp_distance == pytest.approx(0.08)
    assert hand_over_options.lift_height == pytest.approx(0.08)
    assert hand_over_options.hand_interp_steps == 40
    assert dict(binding.grounding_providers) == {
        "hand_over": ConfiguredHandOverPoseProvider.provider_id,
    }
    for side, command_preset in zip(("left", "right"), binding.command_presets):
        assert command_preset.control_part == f"{side}_eef"
        assert tuple(command_preset.commands["open"]) == (_OPEN_QPOS,)
        assert tuple(command_preset.commands["grasp"]) == (_GRASP_QPOS,)


def test_hand_over_program_preflights_against_configured_registration() -> None:
    """The packaged semantic program statically links through its integration."""
    cfg = _configured_env_cfg()
    assert cfg.task_program is not None
    registration = _integration().registration

    compiled = registration.catalog.preflight(cfg.task_program)
    segments = tuple(compiled)

    assert len(segments) == 1
    assert segments[0].name == "hand_over_can"
    assert [type(call.call) for call in segments[0].calls] == [HandOver]
    hand_over = segments[0].calls[0].call
    assert hand_over.final_target is not None
    pose_provider = registration.handover_pose_providers[0]
    assert hand_over.final_target.position.tolist() == pytest.approx(
        pose_provider.final_position
    )
    assert len(segments[0].post_policies) == 1
    assert len(segments[0].validators) == 1


def _initialize_child_sim_engine() -> None:
    """Match the real-simulation pytest fixture's explicit engine setup."""
    from embodichain.lab.sim import cfg as sim_cfg

    import dexsim
    import dexsim.types

    sim_cfg.DEFAULT_RENDERER = "hybrid"
    if dexsim.get_world_num() != 0:
        return

    engine_cfg = dexsim.WorldConfig()
    engine_cfg.renderer = dexsim.types.Renderer.HYBRID
    engine_cfg.backend = dexsim.types.Backend.VULKAN
    engine_cfg.open_windows = False
    dexsim.init_sim_engine(engine_cfg)


def _recorded_can_grasps(cache, vertices, triangles, attrs, pose_adjustment):
    """Supply the validated DH/can labels used by this episode's two arms."""
    fixture = load_config(Path(__file__).parent / "fixtures/dh_can_grasps.yaml")
    # Preserve the closing policy used to record the can fixture.
    cache.closing_mode = "fixed"
    key, _, _, algorithm = cache._label_job(vertices, triangles, attrs, pose_adjustment)
    assert key.split("-")[0] == fixture["source_cache"].split("-")[0]
    torch.testing.assert_close(
        torch.stack((vertices.amin(0), vertices.amax(0))),
        vertices.new_tensor(fixture["mesh_bounds"]),
        atol=1e-6,
        rtol=0,
    )
    labels = {
        name: torch.tensor(fixture[name], dtype=torch.float32)
        for name in ("grasp_pose", "open_length")
    }
    fixed = cache.hand["joint_commands"]["grasp"]
    labels.update(
        joint_names=list(fixed),
        close_qpos=torch.tensor(list(fixed.values())).repeat(
            len(labels["grasp_pose"]), 1
        ),
    )
    return labels, key, algorithm


def _run_real_sim_expert_episode() -> dict[str, object]:
    """Run one production hand-over episode and return JSON-safe metadata.

    This helper is intentionally invoked by the child process below. DexSim can
    abort during interpreter teardown after a successful in-process episode.
    """
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache

    _initialize_child_sim_engine()
    cfg = _configured_env_cfg()
    cfg.seed = 0
    cfg.num_envs = 1
    cfg.sim_cfg = SimulationManagerCfg(
        headless=True,
        sim_device="cpu",
        num_envs=1,
    )
    cfg.sensor = []
    cfg.observations = None
    cfg.dataset = None
    cfg.init_rollout_buffer = False
    cfg.record_trajectory = False
    cfg.filter_dataset_saving = True
    assert cfg.task_program is not None
    program = cfg.task_program.program
    assert type(program) is SegmentCfg
    assert len(program.validators) == 1
    validator = program.validators[0]
    assert type(validator) is ObjectNearTargetValidatorCfg
    assert validator.position_tolerance == pytest.approx(_PRODUCTION_POSITION_TOLERANCE)

    env: EmbodiedEnv | None = None
    try:
        env = REGISTERED_ENVS[_ENV_ID].make(cfg=cfg)
        env.reset(seed=0)
        with patch.object(ValidatedGraspCache, "_lookup", _recorded_can_grasps):
            return execute_demo_episode(env).to_metadata()
    finally:
        if env is not None:
            env.close(exit_process=False)
        SimulationManager.flush_cleanup_queue()


def _assert_transfer_constraint_evidence(
    transfer_effect: dict[str, object], *, runtime_succeeded: bool
) -> None:
    """Validate the serialized evidence for a hand-over effect boundary."""
    assert transfer_effect["effect_spec"]["semantic_id"] == "hand_over"
    evidence_ids = set(transfer_effect["evidence"])
    # Acquisition gates and the final delivery/release have different clauses.
    # Read this boundary's grounded contract rather than inferring attachment
    # from a participant's name or the call's overall status.
    expected_constraint_values = {
        clause["clause_id"]: clause["expected"]
        for clause in transfer_effect["effect_spec"]["clauses"]
        if clause.get("evidence_kind") == "constraint"
    }
    expected_evidence_ids = set(expected_constraint_values)
    assert expected_evidence_ids <= {"source.constraint", "destination.constraint"}
    assert evidence_ids
    if runtime_succeeded:
        assert transfer_effect["boundary"] == {"kind": "terminal"}
        assert expected_evidence_ids == {"source.constraint", "destination.constraint"}
        assert evidence_ids == expected_evidence_ids
    else:
        assert evidence_ids <= expected_evidence_ids
    for evidence_id, evidence in transfer_effect["evidence"].items():
        assert evidence["valid_mask"] == [True]
        assert evidence["acquisition_errors"] == [None]
        assert evidence["env_ids"] == [0]
        assert len(evidence["values"]) == 1
        assert type(evidence["values"][0]) is bool
        if runtime_succeeded:
            assert evidence["values"] == [expected_constraint_values[evidence_id]]


@pytest.mark.no_sim
@pytest.mark.parametrize(
    ("boundary", "observed", "runtime_succeeded", "should_pass"),
    [
        ("terminal", (False, False), True, True),
        ("terminal", (False, True), True, False),
        ("terminal", (True, False), True, False),
        ("terminal", (True, True), False, True),
        ("phase_effect_gate", (True,), False, True),
        ("phase_effect_gate", (False,), False, True),
        ("phase_effect_gate", (True,), True, False),
        ("terminal", (0, False), False, False),
    ],
    ids=[
        "completed_delivery_releases_both_grippers",
        "completed_delivery_cannot_retain_destination_grasp",
        "completed_delivery_cannot_retain_source_grasp",
        "failed_transfer_can_retain_both_grasps",
        "failed_acquisition_can_end_with_closed_source",
        "failed_acquisition_can_end_with_open_source",
        "completed_delivery_requires_a_terminal_effect",
        "evidence_must_remain_boolean",
    ],
)
def test_hand_over_constraint_evidence_matches_its_boundary_contract(
    boundary: str,
    observed: tuple[bool | int, ...],
    runtime_succeeded: bool,
    should_pass: bool,
) -> None:
    """Exercise successful delivery and partial failures without GPU variation."""
    expected = (
        {"source.constraint": False, "destination.constraint": False}
        if boundary == "terminal"
        else {"source.constraint": True}
    )
    transfer_effect = {
        "boundary": {"kind": boundary},
        "effect_spec": {
            "semantic_id": "hand_over",
            "clauses": [
                {"clause_id": key, "evidence_kind": "constraint", "expected": value}
                for key, value in expected.items()
            ],
        },
        "evidence": {
            key: {
                "valid_mask": [True],
                "acquisition_errors": [None],
                "env_ids": [0],
                "values": [value],
            }
            for key, value in zip(expected, observed)
        },
    }
    if should_pass:
        _assert_transfer_constraint_evidence(
            transfer_effect, runtime_succeeded=runtime_succeeded
        )
    else:
        with pytest.raises(AssertionError):
            _assert_transfer_constraint_evidence(
                transfer_effect, runtime_succeeded=runtime_succeeded
            )


@pytest.mark.requires_sim
@pytest.mark.subprocess_sim
@pytest.mark.gpu
@pytest.mark.slow
def test_real_sim_expert_episode_reports_runtime_and_validation(
    tmp_path: Path,
) -> None:
    """Validate the production hand-over integration and final outcome.

    Grasp acquisition, object settling, and the final pose can land on either
    side of their physical thresholds across supported GPU/physics backends.
    Every observed terminal path must still be a diagnosed physical outcome,
    and the semantic runtime and validator accounting must remain consistent.
    """
    metadata_path = tmp_path / "hand_over_episode.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            _RUN_REAL_SIM_EPISODE,
            str(Path(__file__).resolve()),
            str(metadata_path),
        ],
        cwd=_REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=_SUBPROCESS_TIMEOUT_SECONDS,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    episode = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert type(episode) is dict
    segments = episode["segments"]
    assert type(segments) is list
    assert len(segments) == 1
    segment = segments[0]
    assert segment["name"] == "hand_over_can"
    metadata = segment["metadata"]
    runtime = metadata["runtime"]
    assert runtime["kind"] == "skill_result"
    assert runtime["status"] in {"completed", "failed"}
    runtime_succeeded = runtime["status"] == "completed"
    assert runtime["masks"]["success"] == [runtime_succeeded]
    assert runtime["masks"]["failure"] == [not runtime_succeeded]
    assert [call["semantic_id"] for call in runtime["calls"]] == ["hand_over"]
    for call in runtime["calls"]:
        assert call["status"] == ("completed" if runtime_succeeded else "failed")
        assert call["masks"] == {
            "entered": [True],
            "completed": [runtime_succeeded],
            "failed": [not runtime_succeeded],
        }
        assert call["plan_attempts"]
        assert call["plan_attempts"][-1]["plan_success_mask"] == [True]
        assert call["effects"]
        decision = call["effects"][-1]["decision"]
        assert decision["success_mask"] == [runtime_succeeded]
        assert decision["failure_mask"] == [not runtime_succeeded]
        if runtime_succeeded:
            assert {
                expectation["expectation_id"]
                for expectation in decision["expectations"]
                if expectation["satisfied_mask"] == [True]
            } == {"source", "destination"}
        else:
            # Physical failure may be reported by the phase gate, the terminal
            # effect verifier, or the held-object guard depending on when the
            # backend observes the failed transfer.  All paths must still
            # provide a diagnosed failure and an explicit recovery outcome.
            terminal_event_kinds = {event["kind"] for event in runtime["events"]}
            assert terminal_event_kinds & {
                "phase_effect_gate_failed",
                "effect_verification_failed",
                "held_object_lost",
            }
            assert terminal_event_kinds & {
                "recovery_required",
                "recovery_exhausted",
            }

    transfer_effect = runtime["calls"][0]["effects"][-1]
    _assert_transfer_constraint_evidence(
        transfer_effect, runtime_succeeded=runtime_succeeded
    )

    post_policies = metadata["post_policies"]
    post_policy_succeeded = False
    if runtime_succeeded:
        assert len(post_policies) == 1
        post_policy = post_policies[0]
        assert post_policy["kind"] == "wait_stable"
        assert post_policy["result"]["status"] in {"settled", "timed_out"}
        post_policy_succeeded = post_policy["result"]["status"] == "settled"
        assert post_policy["result_mask"] == [post_policy_succeeded]
        assert post_policy["result"]["state"]["settled_mask"] == [post_policy_succeeded]
        assert post_policy["result"]["state"]["timeout_mask"] == [
            not post_policy_succeeded
        ]
    else:
        assert post_policies == []

    validation = metadata["validation"]
    assert validation["runtime_success_mask"] == [runtime_succeeded]
    assert validation["eligible_mask_before_validation"] == [runtime_succeeded]
    assert validation["post_policy_success_mask"] == (
        [post_policy_succeeded] if runtime_succeeded else None
    )
    assert len(validation["validators"]) == 1
    validator = validation["validators"][0]
    assert validator["kind"] == "object_near_target"
    result = validator["result"]
    tolerance = result["position_tolerance"]
    assert result["accepted_mask"] in ([True], [False])
    validator_succeeded = result["accepted_mask"] == [True]
    accepted = runtime_succeeded and post_policy_succeeded and validator_succeeded
    assert tolerance == pytest.approx(_PRODUCTION_POSITION_TOLERANCE)
    assert validator["result_mask"] == [validator_succeeded]
    assert validation["accepted_mask"] == [accepted]
    assert episode["completed"] is accepted
    assert episode["success"] == [accepted]
    assert segment["success"] is accepted
    assert episode["terminal_reason"] == (
        "success" if accepted else "segment_validation_failed"
    )
    assert segment["outcome_kind"] == (
        "succeeded"
        if accepted
        else (
            "runtime_failed"
            if not runtime_succeeded
            else (
                "post_policy_failed"
                if not post_policy_succeeded
                else "validation_failed"
            )
        )
    )
    if validator_succeeded:
        assert result["position_error"][0] <= tolerance
    else:
        assert result["position_error"][0] > tolerance


__all__: list[str] = []
