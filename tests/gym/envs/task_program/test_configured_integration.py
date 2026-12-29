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

"""Tests for config-created Task Program environment integrations."""

from __future__ import annotations

from embodichain.robot_registry import resolve_gripper_defaults
from embodichain.lab.sim.utility.gripper_geometry import (
    build_gripper_collision_geometry,
)

from collections.abc import Iterator
from copy import deepcopy
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

from gymnasium.envs.registration import registry as gym_registry
import pytest
import torch

from embodichain.lab.task_program import load_task_program
from embodichain.lab.gym.envs import EmbodiedEnv
from embodichain.lab.gym.envs.task_program.bridge import RuntimeCommandFrameEncoder
from embodichain.lab.task_program.integrations import (
    ConfiguredTaskProgramDeployment,
    ConfiguredTaskProgramIntegration,
    TaskProgramAdapterFactory,
    load_configured_task_program_deployment,
)
from embodichain.lab.task_program.integrations._configured_services import (
    _AxisAlignLowerer,
    _CoordinatedTransportLowerer,
    _CoordinatedTransportRoute,
    _MoveHeldObjectLowerer,
    _ParkLowerer,
    _PourLowerer,
    _RelativePlaceLowerer,
    _RelativePlaceRoute,
)
from embodichain.lab.task_program.integrations.configured import (
    _decode_skill_options,
    _decode_configured_task_program_integration,
    _decode_grasp_generator,
    _decode_registered_lowerer,
    _decode_motion_policy,
    _decode_policy_preset,
    _decode_recovery_policy,
)
from embodichain.lab.task_program.integrations._configured_composition import (
    _compose_integration_payload,
    _decode_planner_config,
    _load_configured_task_program_deployment,
    _resolve_task_program_components,
)
from embodichain.lab.gym.utils.composition import (
    ResolvedGymComponents,
    resolve_gym_components,
)
from embodichain.lab.gym.envs.task_program.registration import (
    _register_configured_task_program_integration,
)
from embodichain.lab.sim.atomic_skills import (
    AntipodalAffordance,
    AxisAlignAffordance,
    AxisAlignGoal,
    AxisAlignOptions,
    CoordinatedPickGoal,
    CoordinatedPickmentOptions,
    EntityState,
    HandOverOptions,
    HeldObjectState,
    HeldObjectPoseGoal,
    JointPositionGoal,
    MoveEndEffectorOptions,
    MoveHeldObjectOptions,
    MoveJoints,
    MoveJointsOptions,
    ObjectSemantics,
    PARK_COMMAND,
    PickUpOptions,
    PlanningContext,
    PlaceOptions,
    PlaceGoal,
    PourGoal,
    PourOptions,
    RobotObservation,
    SceneEntityPose,
    SceneSnapshot,
    TaskState,
)
from embodichain.lab.sim.atomic_skills.goals import (
    collect_scene_dependencies,
    resolve_pose_goal,
)
from embodichain.lab.sim.atomic_skills.bindings import JointPositionTarget
from embodichain.lab.sim.atomic_skills.runtime_commands import (
    EndpointCommand,
    JointPositionPayload,
    RuntimeCommandFrame,
)
from embodichain.lab.sim.motion.planners.trapezoidal_planner import (
    TrapezoidalPlanOptions,
)
from embodichain.lab.sim.sensors import CameraCfg
from embodichain.extensions.robots import TianjiMarvinCfg
from embodichain.lab.task_program.semantics import (
    HeldObjectRelation,
    RegisteredSemanticCall,
    SceneObjectRef,
    SemanticEffectKind,
)
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import REGISTERED_ENVS
from embodichain.utils.utility import load_config
from embodichain.toolkits.graspkit.pg_grasp import (
    AntipodalGraspPoseGeneratorCfg,
    GraspAnnotationCfg,
    ParallelJawGraspCollisionCfg,
)

_REPOSITORY_ROOT = Path(__file__).parents[4]
_CONFIG_DIRECTORY = (
    _REPOSITORY_ROOT
    / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation"
)
_TABLEWARE_CONFIG_DIRECTORY = _CONFIG_DIRECTORY / "tableware"
_TASKS = {
    "rubiks_cube_pick_place": (
        "task_program_rubiks_cube_pick_place",
        "ur5_dh_pgi_140_80",
        frozenset({"pick", "place", "hand_over"}),
    ),
    "repeated_pick_place": (
        "task_program_repeated_pick_place",
        "ur5_dh_pgi_140_80",
        frozenset({"pick", "place", "hand_over"}),
    ),
    "open_drawer": (
        "task_program_open_drawer",
        "ur5_dh_pgi_140_80",
        frozenset(
            {
                "pick",
                "place",
                "hand_over",
                "simulation.articulation_link_slide",
            }
        ),
    ),
    "hand_over": (
        "dual_ur5_handover_v1",
        "dual_ur5_dh_pgi_140_80",
        frozenset({"pick", "place", "hand_over"}),
    ),
}
_TEST_ENV_ID = "ConfiguredTaskProgramIntegrationTest-v1"
_TABLEWARE_TASKS = {
    "stack_blocks_two": (
        "task_program_stack_blocks_two",
        "cobotmagic",
        frozenset({"pick", "place", "hand_over"}),
    ),
    "blocks_ranking_rgb": (
        "task_program_blocks_ranking_rgb",
        "cobotmagic",
        frozenset({"pick", "place", "hand_over"}),
    ),
    "pour_water": (
        "task_program_pour_water",
        "cobotmagic",
        frozenset(
            {
                "pick",
                "place",
                "hand_over",
                "simulation.move_held_object",
                "simulation.pour",
            }
        ),
    ),
}


def _config_path(task_name: str) -> Path:
    """Return one official task's Gym config path."""
    filename = (
        "task.dual_ur5_dh_pgi_140_80.yaml"
        if task_name == "hand_over"
        else "task.ur5.yaml"
    )
    return _CONFIG_DIRECTORY / task_name / filename


def _gym_config(task_name: str) -> dict[str, object]:
    """Return an independently owned production Gym configuration."""
    payload = load_config(_config_path(task_name))
    assert type(payload) is dict
    return payload


def _physical_components(
    path: Path,
    config: dict[str, object],
) -> ResolvedGymComponents:
    """Resolve one deployment's reusable physical components."""
    return resolve_gym_components(config, base_dir=path.parent)


def _integration_payload(task_name: str) -> dict[str, object]:
    """Compose one production integration into its strict decoder payload."""
    path = _config_path(task_name)
    config = _gym_config(task_name)
    physical = _physical_components(path, config)
    _, task, policy = _resolve_task_program_components(
        physical.config["task_program"], base_dir=path.parent
    )
    assert physical.embodiment_skill_profile is not None
    scene_binding = task["scene_binding"]
    assert type(scene_binding) is dict
    return _compose_integration_payload(
        task=task,
        policy=policy,
        skill_profile=physical.embodiment_skill_profile,
        scene=scene_binding,
    )


def _deployment_from_path(
    path: Path, *, execution_policy: str | None = None
) -> ConfiguredTaskProgramDeployment:
    """Return one fully composed production deployment."""
    config = load_config(path)
    if execution_policy is not None:
        config["task_program"]["execution_policy"] = execution_policy
    physical = _physical_components(path, config)
    assert physical.embodiment_skill_profile is not None
    return load_configured_task_program_deployment(
        task_program=physical.config["task_program"],
        skill_profile=physical.embodiment_skill_profile,
        base_dir=path.parent,
        evaluation=physical.evaluation,
    )


def _robosyn_condition(task: str, robot: str, ref: str, checkpoints: tuple[str, ...]):
    from embodichain.lab.task_program.compiler import CompiledConditionValidator

    path = _CONFIG_DIRECTORY.parent / "gensim/robosyn" / task / f"task.{robot}.yaml"
    deployment = _deployment_from_path(path)
    registration = deployment.integration.registration
    assert ref in registration.evaluation_final_refs
    program = registration.catalog.preflight(deployment.load_program())
    checked_at = tuple(
        segment.name
        for segment in program.iter_segments()
        for validator in segment.validators
        if isinstance(validator, CompiledConditionValidator)
        and validator.cfg.ref == ref
    )
    assert checked_at == checkpoints
    return registration.evaluation_conditions[ref]


@pytest.mark.parametrize("robot", ["franka", "tianji"])
def test_robosyn_utensils_must_be_parallel_after_release_and_return(robot: str) -> None:
    from embodichain.lab.evaluation import EvaluationStatus

    ref = "utensils_parallel"
    condition = _robosyn_condition("task04", robot, ref, ("place_both", "return_right"))
    fork = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).repeat(5, 1)
    spoon = fork.clone()
    yaw = torch.deg2rad(torch.tensor([7.0, 9.0, 90.0, 180.0])) / 2
    spoon[:4, 5] = yaw.sin()
    spoon[:4, 6] = yaw.cos()
    spoon[4, 4:] = torch.tensor([0.5**0.5, 0.0, 0.5**0.5])  # Vertical axis
    result = condition.evaluate(
        {"rigid_objects/fork/frame": fork, "rigid_objects/spoon/frame": spoon},
        batch_size=len(fork),
    )
    assert result[ref].status.tolist() == [
        EvaluationStatus.SATISFIED,
        EvaluationStatus.FAILED,
        EvaluationStatus.FAILED,
        EvaluationStatus.SATISFIED,
        EvaluationStatus.UNAVAILABLE,
    ]


@pytest.mark.parametrize("robot", ["franka", "tianji"])
def test_robosyn_connectors_require_engagement_in_socket_frame(robot: str) -> None:
    from embodichain.lab.evaluation import EvaluationStatus

    ref = "connectors_axial"
    last = "right" if robot == "franka" else "left"
    condition = _robosyn_condition(
        "task08", robot, ref, ("dock_left_tube", f"release_seated_{last}_tube")
    )
    socket = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).repeat(6, 1)
    plug = socket.clone()
    plug[:, 0] = 0.166
    quarter_turn = torch.tensor([0.5**0.5, 0.5**0.5])
    socket[1, 5:] = plug[1, 5:] = quarter_turn
    plug[1, :2] = torch.tensor([0.0, 0.166])  # Assembly rotated together
    plug[2, 5:] = quarter_turn  # Disconnected despite correct origin spacing
    plug[2, 2] = 0.00346
    plug[3, 0] = 0.173  # Shallow
    plug[4, 0] = 0.160  # Beyond socket floor
    plug[5, 1] = 0.004  # Off axis
    result = condition.evaluate(
        {"rigid_objects/guijiao2/frame": plug, "rigid_objects/guijiao1/frame": socket},
        batch_size=len(plug),
    )
    assert result[ref].status.tolist() == [
        EvaluationStatus.SATISFIED,
        EvaluationStatus.SATISFIED,
        EvaluationStatus.FAILED,
        EvaluationStatus.FAILED,
        EvaluationStatus.FAILED,
        EvaluationStatus.FAILED,
    ]


def _tableware_config_path(task_name: str, *, variant: str = "cobotmagic") -> Path:
    """Return one config-defined tableware task's Gym config path."""
    return _TABLEWARE_CONFIG_DIRECTORY / task_name / f"task.{variant}.yaml"


def _tableware_gym_config(task_name: str) -> dict[str, object]:
    """Return an independently owned tableware Gym configuration."""
    payload = load_config(_tableware_config_path(task_name))
    assert type(payload) is dict
    return payload


def _tableware_integration_payload(
    task_name: str, *, variant: str = "cobotmagic"
) -> dict[str, object]:
    """Return one tableware task's independently owned integration."""
    path = _tableware_config_path(task_name, variant=variant)
    physical = _physical_components(path, load_config(path))
    _, task, policy = _resolve_task_program_components(
        physical.config["task_program"], base_dir=path.parent
    )
    assert physical.embodiment_skill_profile is not None
    scene_binding = task["scene_binding"]
    assert type(scene_binding) is dict
    return _compose_integration_payload(
        task=task,
        policy=policy,
        skill_profile=physical.embodiment_skill_profile,
        scene=scene_binding,
    )


def _tableware_deployment(
    task_name: str, *, variant: str = "cobotmagic"
) -> ConfiguredTaskProgramDeployment:
    """Return one fully composed tableware deployment."""
    path = _tableware_config_path(task_name, variant=variant)
    physical = _physical_components(path, load_config(path))
    assert physical.embodiment_skill_profile is not None
    return load_configured_task_program_deployment(
        task_program=physical.config["task_program"],
        skill_profile=physical.embodiment_skill_profile,
        base_dir=path.parent,
        evaluation=physical.evaluation,
    )


def test_public_composition_owns_declarations_and_defers_live_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.task_program.integrations import (
        SimulationTaskProgramAdapterFactory,
    )

    def unexpected_live_creation(*args: object, **kwargs: object) -> None:
        raise AssertionError(
            "Composition must not create simulation or a live adapter."
        )

    monkeypatch.setattr(SimulationManager, "__init__", unexpected_live_creation)
    monkeypatch.setattr(
        SimulationTaskProgramAdapterFactory, "create_adapter", unexpected_live_creation
    )
    registered_before = dict(REGISTERED_ENVS)
    gym_before = dict(gym_registry)
    path = _config_path("hand_over")
    config = _gym_config("hand_over")
    config["task_program"][
        "execution_policy"
    ] = "../../../components/execution_policies/motion_gen_verified.yaml"
    input_snapshot = deepcopy(config)
    physical = _physical_components(path, config)
    other = _physical_components(path, config)
    assert isinstance(physical, ResolvedGymComponents)
    assert physical.config == other.config
    other.config["robot"]["uid"] = "changed_physical_copy"
    assert physical.config["robot"]["uid"] != "changed_physical_copy"
    assert config == input_snapshot
    assert physical.embodiment_skill_profile is not None
    selectors = physical.config["task_program"]
    profile = physical.embodiment_skill_profile
    original = deepcopy((selectors, profile))
    first = load_configured_task_program_deployment(
        task_program=selectors, skill_profile=profile, base_dir=path.parent
    )
    second = load_configured_task_program_deployment(
        task_program=selectors, skill_profile=profile, base_dir=path.parent
    )
    assert isinstance(first, ConfiguredTaskProgramDeployment)
    assert isinstance(first.integration, ConfiguredTaskProgramIntegration)
    assert isinstance(first.integration.adapter_factory, TaskProgramAdapterFactory)
    assert first.program_path.is_file()
    assert (
        first.integration.integration_fingerprint
        == second.integration.integration_fingerprint
    )
    assert first.scene_binding == second.scene_binding
    assert (
        first.planner_config
        == second.planner_config
        == {"type": "toppra", "config": {}}
    )
    first.scene_binding["registry_id"] = "changed_by_caller"
    first.planner_config["config"]["grid_size"] = 127
    assert second.scene_binding["registry_id"] != "changed_by_caller"
    assert second.planner_config == {"type": "toppra", "config": {}}
    assert (selectors, profile) == original
    assert REGISTERED_ENVS == registered_before
    assert gym_registry == gym_before


@pytest.mark.parametrize("owner", ["task_program", "skill_profile"])
def test_public_composition_retains_closed_declaration_fields(owner: str) -> None:
    path = _config_path("hand_over")
    physical = _physical_components(path, _gym_config("hand_over"))
    assert physical.embodiment_skill_profile is not None
    values = {
        "task_program": deepcopy(physical.config["task_program"]),
        "skill_profile": deepcopy(physical.embodiment_skill_profile),
    }
    values[owner]["unexpected_override"] = True
    with pytest.raises(ValueError, match="unsupported fields.*unexpected_override"):
        load_configured_task_program_deployment(**values, base_dir=path.parent)


@pytest.fixture
def registered_test_ids() -> Iterator[list[str]]:
    """Track and remove exact test-owned integration registrations."""
    identifiers: list[str] = []
    yield identifiers
    for env_id in identifiers:
        REGISTERED_ENVS.pop(env_id, None)
        gym_registry.pop(env_id, None)


@pytest.mark.parametrize(
    ("task_name", "expected_scene", "expected_profile", "expected_calls"),
    tuple(
        (task_name, scene_id, profile_id, calls)
        for task_name, (scene_id, profile_id, calls) in _TASKS.items()
    ),
)
def test_all_examples_decode_through_one_composable_integration_schema(
    task_name: str,
    expected_scene: str,
    expected_profile: str,
    expected_calls: frozenset[str],
) -> None:
    """Each official example uses the same scene/profile/services decoder."""
    integration = _decode_configured_task_program_integration(
        _integration_payload(task_name)
    )
    registration = integration.registration

    assert registration.scene_binding.registry_id == expected_scene
    assert registration.robot_profile_binding.profile_id == expected_profile
    assert frozenset(registration.call_catalog.descriptors) == expected_calls
    assert integration.adapter_factory.registration is registration


def _handover_trial_commands(job, poses, contact_pose=None):
    """Model the worker's tested rows without starting a second simulator."""
    from embodichain.lab.sim.affordance.grasp.cache import _target_digest

    count = len(poses)
    config = job["config"]
    hand = config["gripper"]
    names = list(hand["open_qpos"])
    targets = dict(
        grasp_pose=poses,
        closing_mode=config["closing_mode"],
        preload_ratio=config["preload_ratio"],
        authored_mask=torch.ones(count, dtype=torch.bool),
        joint_names=names,
        open_length=torch.full((count,), 0.05),
        close_qpos=torch.tensor([hand["close_qpos"][name] for name in names]).repeat(
            count, 1
        ),
    )
    if config["closing_mode"] == "open_length":
        if contact_pose is not None:
            targets["contact_pose"] = contact_pose
        targets.update(
            target_gap=torch.full((count,), 0.05 - config["preload_ratio"] * 0.08),
            gap_range=[0.0, 0.08],
            saturated=torch.zeros(count, dtype=torch.bool),
            calibration_fingerprint="recorded",
        )
        targets["target_digest"] = _target_digest(job["label_key"], targets)
    return targets


@pytest.fixture
def handover_label_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import json
    import xml.etree.ElementTree as ET

    from embodichain.lab.sim.affordance.grasp import cache as _validated_grasps
    from embodichain.lab.sim.utility.gripper_binding import prepare_robot_grippers
    from embodichain.lab.gym.utils.gym_utils import _robot_cfg_from_dict

    physical = _physical_components(_config_path("hand_over"), _gym_config("hand_over"))
    cfg = _robot_cfg_from_dict(physical.config["robot"])
    prepare_robot_grippers(cfg)
    urdf = ET.parse(cfg.fpath)
    robot = SimpleNamespace(
        cfg=cfg,
        all_joint_names=[j.get("name") for j in urdf.findall("joint")],
        link_names=[link.get("name") for link in urdf.findall("link")],
    )
    adapter_factory = _deployment_from_path(
        _config_path("hand_over")
    ).integration.adapter_factory.delegate
    monkeypatch.setattr(
        "embodichain.lab.task_program.integrations.simulation.environment.create_simulation_task_program_adapter",
        lambda environment, *, grasp_pose_generators, **kwargs: grasp_pose_generators,
    )
    jobs = []

    def run_label_worker(argv, *, check):
        work = Path(argv[-1])
        import trimesh

        job = json.loads((work / "job.json").read_text())
        mesh = trimesh.load_mesh(job["mesh"], process=False)
        torch.testing.assert_close(torch.tensor(mesh.vertices).float(), vertices)
        assert mesh.faces.tolist() == [[0, 1, 2]]
        jobs.append(job)
        torch.save(
            {
                "variant_pairs": torch.empty(0, 2, dtype=torch.long),
                **_handover_trial_commands(job, torch.empty(0, 4, 4)),
            },
            work / "labels.pt",
        )

    monkeypatch.setattr(
        _validated_grasps, "subprocess", SimpleNamespace(run=run_label_worker)
    )
    monkeypatch.setattr(_validated_grasps, "_LABEL_CACHE_DIR", tmp_path / "labels")

    vertices = torch.eye(3) * 0.02

    def cache_for(part):
        generators = adapter_factory.create_adapter(SimpleNamespace(robot=robot))
        return generators[part].validated_labels

    def key(part, *, cache=None, adjustment=None):
        cache = cache or cache_for(part)
        faces = torch.tensor([[0, 1, 2]])
        prepared = cache.precompute(vertices, faces, pose_adjustment=adjustment)
        _, _, key = cache(
            vertices,
            faces,
            None,
            torch.eye(4)[None],
            torch.tensor([[0.0, 0.0, -1.0]]),
            pose_adjustment=adjustment,
        )
        assert prepared.stem == key
        return key

    return SimpleNamespace(robot=robot, jobs=jobs, key=key, cache_for=cache_for)


def test_handover_physical_labels_use_mounted_drives_and_pad_contacts(
    tmp_path: Path,
    handover_label_jobs,
) -> None:
    import re
    from embodichain.lab.sim.affordance.grasp.labeling import _resolve_hand
    from embodichain.lab.sim.affordance.grasp.grasp_validation import _stage

    cfg = handover_label_jobs.robot.cfg
    cache_for, key, jobs = (
        handover_label_jobs.cache_for,
        handover_label_jobs.key,
        handover_label_jobs.jobs,
    )
    baseline = key("left_eef")
    assert key("right_eef") == baseline
    assert len(jobs) == 1
    from dataclasses import replace

    refresh = replace(cache_for("left_eef"), force_refresh=True)
    assert key("left_eef", cache=refresh) == key("left_eef", cache=refresh) == baseline
    assert len(jobs) == 2
    offset = torch.eye(4)
    offset[0, 3] = 0.05
    adjustment = {"grasp_frame_to_eef": offset.tolist()}
    calibrated = key("left_eef", adjustment=adjustment)
    assert calibrated != baseline
    assert jobs[-1]["pose_adjustment"] == adjustment
    assert key("left_eef", cache=refresh, adjustment=adjustment) == calibrated
    assert key("left_eef", cache=refresh, adjustment=adjustment) == calibrated
    assert len(jobs) == 4

    hand, _ = _resolve_hand(jobs[0]["config"]["gripper"], Path(jobs[0]["urdf"]))
    _stage(hand, tmp_path, "default")
    leader, follower = "gripper_finger1_joint_1", "gripper_finger2_joint_1"
    for field, expected in (
        ("stiffness", (1000.0, 0.0, 30000.0)),
        ("damping", (100.0, 0.0, 350.0)),
        ("max_effort", (10000.0, 0.0, 2000.0)),
    ):
        rules = getattr(hand.joint_drive_props, field)
        (stage_value,) = (
            v for pattern, v in rules.items() if re.fullmatch(pattern, "stage_0")
        )
        assert (rules[leader], rules[follower], stage_value) == expected
    for pad in hand.pad_links:
        group = hand.link_attrs[pad]
        assert group.link_names_expr == [pad]
        assert group.attrs.material_props.static_friction == 2.0
        assert group.attrs.material_props.dynamic_friction == 2.0
        assert group.attrs.collision_props.condim == 4

    cfg.joint_drive_props.max_effort["right_" + leader] = 30.0
    assert key("left_eef") == baseline
    lower_effort = key("right_eef")
    assert lower_effort != baseline
    cfg.link_attrs["gripper_fingers"].attrs.material_props.dynamic_friction = 0.5
    assert key("right_eef") != lower_effort
    assert key("left_eef") != baseline


def test_handover_labels_follow_mounted_leader_and_follower_limits(
    handover_label_jobs,
) -> None:
    from embodichain.lab.sim.utility.gripper_binding import prepare_robot_grippers

    robot, key, jobs = (
        handover_label_jobs.robot,
        handover_label_jobs.key,
        handover_label_jobs.jobs,
    )
    leader, follower = "gripper_finger1_joint_1", "gripper_finger2_joint_1"
    robot.cfg.qpos_limits = {"left_gripper_finger[12]_joint_1": [0.0, 0.045]}
    prepare_robot_grippers(robot.cfg)
    baseline = key("right_eef")
    limited = key("left_eef")
    assert limited != baseline
    assert jobs[-1]["config"]["gripper"]["description"]["qpos_limits"] == {
        leader: [0.0, 0.045],
        follower: [0.0, 0.045],
    }

    # The runtime state can reorder joints and override just the follower.
    robot.joint_names = [
        "right_" + leader,
        "left_" + follower,
        "left_" + leader,
        "right_" + follower,
    ]
    bounds = torch.tensor([[[0.0, 0.04], [0.0, 0.045], [0.0, 0.045], [0.0, 0.04]]])
    robot.body_data = SimpleNamespace(is_newton_backend=False, qpos_limits=bounds)
    assert key("left_eef") == limited
    bounds[0, 1, 1] = 0.041
    assert key("left_eef") != limited
    limits = jobs[-1]["config"]["gripper"]["description"]["qpos_limits"]
    assert limits[leader] == [0.0, 0.045]
    assert limits[follower] == pytest.approx([0.0, 0.041])
    assert key("right_eef") == baseline
    robot.body_data.qpos_limits = bounds.repeat(2, 1, 1)
    robot.body_data.qpos_limits[1, 1, 1] = 0.04
    with pytest.raises(ValueError, match="identical hand limits"):
        key("left_eef")


def test_exported_grasp_labels_use_planning_key_in_external_directory(
    tmp_path: Path, handover_label_jobs
) -> None:
    from dataclasses import replace
    from embodichain.lab.sim.affordance.grasp.cache import _external_grasp_label_files

    cache = handover_label_jobs.cache_for("left_eef")
    vertices = torch.eye(3) * 0.02
    faces = torch.tensor([[0, 1, 2]])
    output_dir = tmp_path / "external"
    external = replace(cache, tcp_symmetry="none").precompute(
        vertices, faces, output_dir=output_dir
    )
    jobs = handover_label_jobs.jobs
    assert len(jobs) == 1 and jobs[0]["save_evidence"] is False
    assert jobs[0]["tcp_symmetry"] == "z_roll_180"
    assert cache.precompute(vertices, faces, output_dir=output_dir) == external
    import json

    preview = tmp_path / "preview"
    replace(cache, export_dir=preview).precompute(
        vertices, faces, output_dir=output_dir
    )
    hand_config = json.loads((preview / external.stem / "hand.json").read_text())
    assert Path(hand_config["labels"]) == external
    assert (
        Path(hand_config["mesh"]).is_file()
        and Path(hand_config["gripper_urdf"]).is_file()
    )
    assert hand_config["closing_mode"] == "open_length"
    assert len(jobs) == 1
    other_hand = handover_label_jobs.cache_for("right_eef")
    heavy_target = {"mass_props": {"mass": 0.5}}
    other = other_hand.precompute(vertices, faces, heavy_target, output_dir=output_dir)
    assert other != external
    with _external_grasp_label_files(sorted(output_dir.glob("*.pt"))):
        for hand, attrs, path in (
            (cache, None, external),
            (other_hand, heavy_target, other),
        ):
            _, _, key = hand(
                vertices,
                faces,
                attrs,
                torch.eye(4)[None],
                torch.tensor([[0.0, 0.0, -1.0]]),
            )
            assert path.stem == key
    internal = cache.precompute(vertices, faces)
    assert len(jobs) == 3 and jobs[-1]["save_evidence"] is True
    assert external == output_dir / internal.name
    with pytest.raises(ValueError, match="external --output-dir"):
        cache.precompute(vertices, faces, output_dir=internal.parent)


@pytest.fixture
def handover_video_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handover_label_jobs
):
    import json
    import trimesh
    from embodichain.lab.sim.affordance.grasp import cache as labels
    from embodichain.lab.sim.atomic_skills._grasp_selection import (
        _GraspApproach,
        _GraspLabelInput,
    )

    sources, label_rows, expected = [], {}, {}
    # Deployment discovery exposes the scaled vertices of the imported GLB.
    glb = tmp_path / "target.glb"
    trimesh.Trimesh(vertices=torch.eye(3), faces=[[0, 1, 2]], process=False).export(glb)
    imported = trimesh.load_mesh(glb, process=False)
    vertices = torch.from_numpy(imported.vertices.copy()).float() * 0.02
    triangles = torch.from_numpy(imported.faces.copy())
    up = _GraspApproach(torch.tensor([[0.0, 0.0, 1.0]]), None)
    for part, target, mass, count in (
        ("left_eef", "light_cube", 0.05, 134),
        ("left_eef", "wide_cube", 0.12, 0),
        ("right_eef", "side_cube", 0.2, 2),
        ("right_eef", "heavy_cube", 0.5, 3),
    ):
        cache = handover_label_jobs.cache_for(part)
        affordance = AntipodalAffordance(
            mesh_vertices=vertices * mass,
            mesh_triangles=triangles,
            validation_attrs={"mass_props": {"mass": mass}},
        )
        names = cache.hand["binding"]["control_joint_names"]
        commands = torch.tensor(
            [
                [cache.hand["joint_commands"][cmd][n] for n in names]
                for cmd in ("open", "grasp")
            ]
        )
        if target == "heavy_cube":
            commands[1] = (commands[0] + commands[1]) / 2
        source = _GraspLabelInput(
            part, target, cache, affordance, commands[None], None, up
        )
        sources.append(source)
        contact = torch.eye(4).repeat(count, 1, 1)
        retained = slice(None)
        if target == "light_cube":
            # The first 70 contacts fail the filter. The two calls accept opposite
            # approaches from the remaining 64 grasps.
            contact[:70, :3, :3] = torch.tensor([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
            contact[71::2, 1, 1] = contact[71::2, 2, 2] = -1
            retained = slice(70, None)
        elif target == "side_cube":
            contact[:, 1, 1] = contact[:, 2, 2] = -1
            retained = slice(0)
        calibration = torch.tensor(cache.geometry.provenance["grasp_from_tcp"])
        poses = contact @ calibration.to(contact)
        poses[:, 0, 3] = mass + torch.arange(count) / 1000
        if target == "light_cube":
            # A corrected TCP can pass the cone while the sampled closing axis
            # still rules the grasp out. The recorder must read the saved contact.
            poses[0, :3, :3] = poses[70, :3, :3]
        label_rows[mass] = poses, contact if target == "light_cube" else None
        expected[mass] = poses[retained]

    validation_assets = {}

    def label(argv, *, check):
        work = Path(argv[-1])
        job = json.loads((work / "job.json").read_text())
        mass = job["config"]["rigid"]["attrs"]["mass_props"]["mass"]
        # Repeated invocations and recording retries reuse the published labels.
        assert mass not in validation_assets
        validation_assets[mass] = (
            job["config"]["gripper"],
            Path(job["urdf"]).read_bytes(),
            Path(job["mesh"]).read_bytes(),
        )
        poses, contact = label_rows[mass]
        originals = torch.arange(len(poses))
        torch.save(
            {
                **_handover_trial_commands(job, poses, contact),
                "variant_pairs": torch.stack(
                    (originals, torch.full_like(originals, -1)), dim=1
                ),
            },
            work / "labels.pt",
        )

    monkeypatch.setattr(labels.subprocess, "run", label)
    return sources, expected, validation_assets


@pytest.mark.parametrize(
    "label_and_record", [False, True], ids=["cache", "after-labeling"]
)
def test_grasp_videos_replay_one_cached_batch_for_each_deployment_pair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    handover_video_jobs,
    label_and_record: bool,
) -> None:
    from contextlib import contextmanager
    from dataclasses import replace
    import subprocess
    import sys
    from unittest.mock import patch
    from embodichain.lab.gym.envs.task_program import _grasp_preparation as deployment
    from embodichain.lab.sim.affordance.grasp import (
        _video,
        _video_worker,
        visualization,
    )
    from embodichain.lab.sim.atomic_skills._grasp_selection import _GraspApproach

    sources, expected, validation_assets = handover_video_jobs
    external, videos = tmp_path / "labels:handover", tmp_path / "videos:handover"
    down = _GraspApproach(torch.tensor([[0.0, 0.0, -1.0]]), None)
    discovery = []

    @contextmanager
    def discover(*_, renderer="no-render"):
        assert renderer == "no-render"
        discovery.append("open")
        try:
            yield None, None, frozenset()
        finally:
            discovery.append("close")

    monkeypatch.setattr(deployment, "_deployment_program", discover)
    # Repeated calls share a single video even when their approach cones differ.
    monkeypatch.setattr(
        deployment,
        "_program_grasp_inputs",
        lambda *_, **__: [*sources, replace(sources[0], approach=down), sources[0]],
    )
    recorded = []

    def record(
        config,
        mesh_path,
        urdf,
        poses,
        video,
        *,
        placements=None,
        contact_pose=None,
        approach_filter,
        close_qpos,
        calibration_fingerprint,
    ):
        assert close_qpos.shape[0] == len(poses)
        if config["closing_mode"] == "open_length":
            assert calibration_fingerprint == "recorded"
        mass = config["rigid"]["attrs"]["mass_props"]["mass"]
        assert ":" not in str(mesh_path)
        assert (
            config["gripper"],
            urdf.read_bytes(),
            mesh_path.read_bytes(),
        ) == validation_assets[mass]
        ids = approach_filter.select(poses, torch.eye(4), 64, contact_pose=contact_pose)
        torch.testing.assert_close(poses[ids], expected[mass])
        if not len(ids):
            return 0
        recorded.append(mass)
        video.write_bytes(b"encoded")
        return len(ids)

    monkeypatch.setattr(_video, "record_grasp_video", record)
    fail_recording = label_and_record

    def playback(argv, **_):
        assert argv[:-1] == [sys.executable, "-m", _video_worker.__name__]
        assert discovery == ["open", "close"]
        files = set(external.glob("*.pt"))
        assert len(files) == len(sources)
        if fail_recording:
            return subprocess.CompletedProcess(argv, 1)
        with patch.object(
            _video_worker, "_video_rows", wraps=_video_worker._video_rows
        ) as load:
            _video_worker._record_manifest(Path(argv[-1]))
        assert {call.args[0] for call in load.call_args_list} == files
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(visualization, "subprocess", SimpleNamespace(run=playback))
    if label_and_record:
        with pytest.raises(subprocess.CalledProcessError):
            list(visualization._label_and_record_grasps("task.yaml", external))
        fail_recording = False
        discovery.clear()
        results = list(visualization._label_and_record_grasps("task.yaml", external))
    else:
        files = [path for source in sources for path in source.prepare(external)]
        # Changing the runtime side selection uses the same external label file.
        sources[0] = replace(
            sources[0], cache=replace(sources[0].cache, tcp_symmetry="none")
        )
        # Explicit file order is independent of the order of the deployment's calls.
        results = list(
            visualization.visualize_grasp_labels("task.yaml", files[::-1], videos)
        )
        assert results[0][2].stem.endswith("_" + files[0].stem)
    assert [(hand, target) for hand, target, _ in results] == [
        ("left_eef", "light_cube"),
        ("right_eef", "heavy_cube"),
    ]
    assert recorded == [0.05, 0.5]
    notices = capsys.readouterr().out
    assert "wide_cube" in notices and "side_cube" in notices
    assert len({path for _, _, path in results}) == 2
    assert all(path.read_bytes() == b"encoded" for _, _, path in results)

    if not label_and_record:
        with pytest.raises(FileNotFoundError, match=files[-1].stem):
            list(visualization.visualize_grasp_labels("task.yaml", files[:-1], videos))
    assert len(validation_assets) == len(sources)


def test_mounted_leader_override_moves_native_mimic_in_validation(
    handover_label_jobs,
) -> None:
    cache = handover_label_jobs.cache_for("left_eef")
    names = cache.hand["binding"]["control_joint_names"]
    assert names == ["gripper_finger1_joint_1"]
    opened = torch.tensor([cache.hand["joint_commands"]["open"][n] for n in names])
    bound = cache.with_commands(torch.stack((opened, opened)))
    assert bound.hand["joint_commands"]["grasp"] == cache.hand["joint_commands"]["open"]
    assert handover_label_jobs.key("left_eef", cache=bound) != handover_label_jobs.key(
        "left_eef", cache=cache
    )
    # Opening changes must update the surfaces used for live support filtering.
    closed = torch.tensor([cache.hand["joint_commands"]["grasp"][n] for n in names])
    narrower = cache.with_commands(torch.stack(((opened + closed) / 2, closed)))
    assert (
        narrower.geometry.provenance["points_sha256"]
        != cache.geometry.provenance["points_sha256"]
    )
    assert (
        narrower.geometry.provenance["joint_positions"]
        == narrower.hand["joint_commands"]["open"]
    )


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        # Robotiq 85 equality settings must work independently of the stabilizer.
        ("newton_mimic_solref", (0.005, 1.0)),
        ("newton_mimic_solimp", (0.999, 0.9999, 0.001, 0.5, 2.0)),
        ("newton_mimic_stabilizer", True),
    ],
)
def test_mounted_mimic_settings_reach_only_newton_label_jobs(
    handover_label_jobs,
    setting: str,
    value: tuple[float, ...] | bool,
) -> None:
    from embodichain.lab.sim.affordance.grasp.labeling import _resolve_hand
    from embodichain.lab.sim.cfg import ArticulationRootPropertiesCfg

    robot, key, jobs = (
        handover_label_jobs.robot,
        handover_label_jobs.key,
        handover_label_jobs.jobs,
    )
    default_key = key("left_eef")
    assert "root_props" not in jobs[-1]["config"]["gripper"]["description"]
    robot.body_data = SimpleNamespace(is_newton_backend=True)
    baseline = key("left_eef")
    assert "root_props" not in jobs[-1]["config"]["gripper"]["description"]

    setattr(robot.cfg.root_props, setting, value)
    assert key("left_eef") != baseline
    job = jobs[-1]
    hand, _ = _resolve_hand(job["config"]["gripper"], Path(job["urdf"]))
    assert isinstance(hand.root_props, ArticulationRootPropertiesCfg)
    assert hand.root_props.fixed_base is True
    actual = getattr(hand.root_props, setting)
    if isinstance(value, tuple):
        assert tuple(actual) == value
        assert hand.root_props.newton_mimic_stabilizer is False
    else:
        assert actual is value

    robot.body_data.is_newton_backend = False
    assert key("left_eef") == default_key


def test_validation_worker_compiles_newton_passive_damping(
    handover_label_jobs,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import xml.etree.ElementTree as ET
    from embodichain.lab.sim.affordance.grasp.grasp_validation import _stage
    from embodichain.lab.sim.affordance.grasp import labeling as label_grasps
    from embodichain.lab.sim.cfg import JointDrivePropertiesCfg
    from embodichain.lab.sim.spawn.descriptors import _compile_joint_properties

    robot, key, jobs = (
        handover_label_jobs.robot,
        handover_label_jobs.key,
        handover_label_jobs.jobs,
    )
    cfg = robot.cfg
    leader = "gripper_finger1_joint_1"
    physx_key = key("left_eef")
    robot.body_data = SimpleNamespace(is_newton_backend=True)
    assert key("left_eef") != physx_key
    cfg.joint_drive_props = JointDrivePropertiesCfg.from_dict(
        cfg.joint_drive_props.to_dict()
        | {"backend": "newton", "passive_damping": {"left_" + leader: 7.0}}
    )
    key("left_eef")
    job = jobs[-1]
    assert job["config"]["physics"] == "newton"

    class Compiled(Exception):
        pass

    def compile_worker(
        obj, hand, *, physics, gripper_urdf, close_qpos, open_qpos, **kwargs
    ):
        assert physics == "newton"
        stage_dir = tmp_path / "newton"
        stage_dir.mkdir()
        _stage(hand, stage_dir, physics, close_qpos, open_qpos=open_qpos)
        joints = [
            SimpleNamespace(name=n.attrib["name"])
            for n in ET.parse(hand.fpath).findall("joint")
        ]
        drives, *_ = _compile_joint_properties(
            SimpleNamespace(joints=joints), hand, newton_solver_type="dexuni"
        )
        assert drives[leader][1].damping == 7.0
        raise Compiled

    monkeypatch.setattr(label_grasps, "GraspValidator", compile_worker)
    mesh_path = tmp_path / "mesh.obj"
    mesh_path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    with pytest.raises(Compiled):
        label_grasps.label_grasps(
            job["config"],
            label_grasps.GraspSamplingCfg(),
            mesh_path,
            Path(job["urdf"]),
            tmp_path / "result.pt",
            tmp_path,
            1,
            False,
        )


def test_execution_policy_planner_config_reaches_configured_adapter() -> None:
    """The policy-owned planner selection stays outside semantic payloads."""
    deployment = _deployment_from_path(
        _CONFIG_DIRECTORY / "hand_over" / "task.dual_ur5_dh_pgi_140_80.yaml",
        execution_policy="../../../components/execution_policies/motion_gen_verified.yaml",
    )

    assert deployment.planner_config == {"type": "toppra", "config": {}}
    delegate = deployment.integration.adapter_factory.delegate
    assert delegate._planner_config == deployment.planner_config
    assert (
        deployment.integration.registration.robot_profile_binding.presets[
            0
        ].required_planner
        == "toppra"
    )


@pytest.mark.parametrize("base_key", ["skill_timeout", "action_timeout"])
@pytest.mark.parametrize("override_key", ["skill_timeout", "action_timeout"])
def test_execution_policy_overrides_reach_runtime_without_changing_the_base(
    tmp_path: Path,
    base_key: str,
    override_key: str,
) -> None:
    """A relative selector patches tuning while retaining the policy contract."""
    path = _config_path("hand_over")
    config = _gym_config("hand_over")
    config["task_program"][
        "execution_policy"
    ] = "../../../components/execution_policies/motion_gen_verified.yaml"
    physical = _physical_components(path, config)
    program, task, base_policy = _resolve_task_program_components(
        config["task_program"], base_dir=path.parent
    )
    from embodichain.utils.utility import save_config

    component_policy = deepcopy(base_policy)
    if base_key == "action_timeout":
        component_policy["recovery"][base_key] = component_policy["recovery"].pop(
            "skill_timeout", 30.0
        )
    save_config(tmp_path / "policy.yaml", component_policy)
    save_config(tmp_path / "integration.yaml", task)
    original = (tmp_path / "policy.yaml").read_bytes()
    selection = {
        "program": str(program),
        "integration": "integration.yaml",
        "execution_policy": {
            "component": "policy.yaml",
            "overrides": {
                "motion": {
                    "sample_count": 160,
                    "velocity_limit": 0.35,
                    "acceleration_limit": 0.4,
                    "dynamic_collision_mode": "off",
                },
                "recovery": {
                    override_key: 90.0,
                    "goal_rotation_threshold": 0.75,
                },
            },
        },
    }
    deployment = _load_configured_task_program_deployment(
        task_program=selection,
        skill_profile=physical.embodiment_skill_profile,
        base_dir=tmp_path,
    )
    preset = deployment.integration.registration.robot_profile_binding.presets[0]
    assert preset.motion_policy.sample_count == 160
    assert preset.motion_policy.velocity_limit == 0.35
    assert preset.motion_policy.acceleration_limit == 0.4
    assert preset.motion_policy.dynamic_collision_mode.value == "off"
    assert preset.recovery_policy.skill_timeout == 90.0
    assert preset.recovery_policy.goal_rotation_threshold == 0.75
    assert preset.recovery_policy.max_replans == 3
    assert preset.effect_assurance.value == "verified"
    assert deployment.planner_config == {"type": "toppra", "config": {}}
    assert (tmp_path / "policy.yaml").read_bytes() == original
    _, _, unmodified = _resolve_task_program_components(
        config["task_program"], base_dir=path.parent
    )
    assert unmodified == base_policy


@pytest.mark.parametrize(
    "overrides,error,message",
    (
        (
            {"effect_assurance": "projected"},
            ValueError,
            "unsupported fields.*effect_assurance",
        ),
        (
            {"motion": {"strategy": "ik_interp"}},
            ValueError,
            "unsupported fields.*strategy",
        ),
        ({"motion": {"velocity_limit": float("nan")}}, ValueError, "velocity_limit"),
        ({"motion": {"sample_count": True}}, ValueError, "sample_count"),
        (
            {"motion": {"dynamic_collision_mode": "disabled"}},
            ValueError,
            "dynamic_collision_mode",
        ),
        ({"recovery": {"skill_timeout": 0.0}}, ValueError, "skill_timeout"),
        (None, TypeError, "overrides must be a mapping"),
    ),
)
def test_execution_policy_overrides_are_closed_and_use_existing_value_validation(
    overrides: object, error: type[Exception], message: str
) -> None:
    """Deployment tuning cannot replace semantics or bypass typed decoders."""
    path = _config_path("hand_over")
    config = _gym_config("hand_over")
    config["task_program"]["execution_policy"] = {
        "component": "../../../components/execution_policies/motion_gen_verified.yaml",
        "overrides": overrides,
    }
    with pytest.raises(error, match=message):
        _resolve_task_program_components(config["task_program"], base_dir=path.parent)


@pytest.mark.parametrize(
    "filename", ("task.so101_follower.yaml", "task.so101_follower.dexuni.yaml")
)
def test_configured_workbench_program_overrides(filename: str) -> None:
    """Both SO101 deployments calibrate the workbench's three-round program."""
    path = _CONFIG_DIRECTORY / "repeated_pick_place" / filename
    scene = load_config(path)
    config = scene["task_program"]
    selector = config["program"]
    assert selector["component"] == "task_program/program.workbench.yaml"
    assert config["execution_policy"] == "task_program/execution_policy.so101.yaml"
    deployment = _deployment_from_path(path)
    program = deployment.load_program()
    workbench = load_task_program(
        path.parent / selector["component"],
        integration=deployment.selection,
        validation_context=deployment.integration.registration.catalog,
    )

    assert program.program_id == workbench.program_id
    assert program.program.count == workbench.program.count == 3
    # The hinged jaw tilts the TCP. Both stations must be straight ahead
    # for the five-axis arm to reach them with that tilt.
    robot = _physical_components(path, scene).config["robot"]
    assert tuple(robot["init_rot"]) == (0.0, 0.0, 90.0)
    base_x, base_y, _ = robot["init_pos"]
    for pose in program.targets["rest_pose"].values:
        assert pose.position[0] == base_x
        assert pose.position[1] > base_y
    for name, z in (("drop_pose", 0.0995), ("rest_pose", 0.0925)):
        assert [pose.position for pose in program.targets[name].values] == [
            (0.239, 0.052, z),
            (0.239, -0.052, z),
        ]
    pick, place = program.program.body.items
    assert (pick.name, place.name) == ("pick_cube", "place_cube")
    assert pick.validators[0].minimum_lift == 0.025
    assert place.validators[0].position_tolerance == 0.012
    assert place.validators[1].maximum_tilt_degrees == 12.0

    workbench_pick, workbench_place = workbench.program.body.items
    assert workbench.targets["rest_pose"].values[0].position == (0.6, 0.22, 0.925)
    assert workbench_pick.validators[0].minimum_lift == 0.04
    assert workbench_place.validators[0].position_tolerance == 0.02
    assert workbench_place.validators[1].maximum_tilt_degrees == 15.0


@pytest.mark.parametrize(
    "overrides,message",
    (
        (
            {"targets": {"absent": {}}},
            r"overrides\.targets contains unsupported.*absent",
        ),
        (
            {"validators": {"pick_cube": {"object_lifted": {"object": "other"}}}},
            r"pick_cube\.object_lifted contains unsupported.*object",
        ),
        (
            {
                "validators": {
                    "pick_cube": {"object_upright": {"maximum_tilt_degrees": 5}}
                }
            },
            r"pick_cube\.object_upright must identify one existing validator",
        ),
        (
            {"validators": {"pick_cube": {"object_lifted": {"minimum_lift": -0.01}}}},
            r"program\.repeat\.body\[0\]\.validators\[0\]\.object_lifted: minimum_lift must be positive",
        ),
    ),
)
def test_configured_program_overrides_validate_fields_and_values(
    overrides: dict[str, object], message: str
) -> None:
    """Overrides only tune existing nodes and use the ordinary value validation."""
    path = _CONFIG_DIRECTORY / "repeated_pick_place" / "task.so101_follower.yaml"
    config = load_config(path)
    config["task_program"]["program"]["overrides"] = overrides
    physical = _physical_components(path, config)
    with pytest.raises(ValueError, match=message):
        load_configured_task_program_deployment(
            task_program=physical.config["task_program"],
            skill_profile=physical.embodiment_skill_profile,
            base_dir=path.parent,
        ).load_program()


def test_planner_policy_decoder_validates_backend_and_options() -> None:
    """Planner backends remain closed while typed options stay configurable."""
    assert _decode_planner_config(
        {"type": "toppra", "config": {"grid_size": 127}},
        path="execution policy.planner",
    ) == {"type": "toppra", "config": {"grid_size": 127}}

    with pytest.raises(ValueError, match="execution policy.planner.type"):
        _decode_planner_config(
            {"type": "custom_callable", "config": {}},
            path="execution policy.planner",
        )

    for field_name in ("world", "auto_gen"):
        with pytest.raises(TypeError, match="must be a mapping"):
            _decode_planner_config(
                {"type": "curobo", "config": {field_name: None}},
                path="execution policy.planner",
            )


@pytest.mark.parametrize("task_name", ("repeated_pick_place", "open_drawer"))
def test_single_task_program_composes_with_ur5_and_franka(
    task_name: str,
) -> None:
    """Share the program and integration while keeping approach limits local."""
    task_dir = _CONFIG_DIRECTORY / task_name
    ur5_config = load_config(task_dir / "task.ur5.yaml")
    franka_config = load_config(task_dir / "task.franka.yaml")
    ur5 = _deployment_from_path(task_dir / "task.ur5.yaml")
    franka = _deployment_from_path(task_dir / "task.franka.yaml")

    ur5_program = load_task_program(
        ur5.program_path,
        integration=ur5.selection,
        validation_context=ur5.integration.registration.catalog,
    )
    franka_program = load_task_program(
        franka.program_path,
        integration=franka.selection,
        validation_context=franka.integration.registration.catalog,
    )

    assert (
        ur5_config["environment"]
        == franka_config["environment"]
        == {
            "default": "envs/default.yaml",
            "newton": "envs/newton.yaml",
        }
    )
    franka_integration = franka_config["task_program"]["integration"]
    if task_name == "repeated_pick_place":
        franka_integration = franka_integration["component"]
        for deployment, degrees in ((franka, 5), (ur5, 20)):
            binding = deployment.integration.registration.robot_profile_binding
            pick = binding.presets[0].skill_option_templates["pick"]
            assert pick.approach_alignment_max_angle == pytest.approx(
                math.radians(degrees)
            )
    assert ur5_config["task_program"]["integration"] == franka_integration
    assert ur5.program_path == franka.program_path
    assert ur5.program_id == franka.program_id == ur5_program.program_id
    assert franka_program.program_id == ur5_program.program_id
    assert ur5.selection.scene_registry == franka.selection.scene_registry
    assert ur5.selection.robot_profile == "ur5_dh_pgi_140_80"
    assert franka.selection.robot_profile == "franka_panda"


def test_shared_embodiment_uses_actual_hand_geometry_without_box_overrides() -> None:
    """Tasks share actual hand geometry instead of obsolete scalar box margins."""
    repeated_config = _gym_config("repeated_pick_place")
    drawer_config = _gym_config("open_drawer")
    repeated = _integration_payload("repeated_pick_place")
    drawer = _integration_payload("open_drawer")

    repeated_generator = repeated["runtime_services"]["grasp_pose_generators"]["eef"]
    drawer_generator = drawer["runtime_services"]["grasp_pose_generators"]["eef"]

    repeated_embodiment = repeated_config["embodiment"]
    drawer_embodiment = drawer_config["embodiment"]
    assert type(repeated_embodiment) is dict
    assert type(drawer_embodiment) is dict
    assert repeated_embodiment["component"] == drawer_embodiment["component"]
    repeated_environment = load_config(
        _config_path("repeated_pick_place").parent / "envs/default.yaml"
    )
    drawer_environment = load_config(
        _config_path("open_drawer").parent / "envs/default.yaml"
    )
    assert (
        repeated_environment["environment_id"] != drawer_environment["environment_id"]
    )
    assert "task_program" not in repeated_environment
    assert "task_program" not in drawer_environment
    assert repeated_generator["point_spacing"] == pytest.approx(0.012)
    assert drawer_generator == {
        **repeated_generator,
        "validation_support_up_axis": [0.0, -1.0, 0.0],
        "validation_approach_directions": [[0.0, 0.0, -1.0]],
    }
    assert "opening_margin" not in drawer_generator


def test_task_rejects_embodiment_with_an_incompatible_contract() -> None:
    """Composition fails before program decoding when capabilities differ."""
    path = _config_path("repeated_pick_place")
    config = _gym_config("repeated_pick_place")
    physical = _physical_components(path, config)
    _, task, policy = _resolve_task_program_components(
        physical.config["task_program"], base_dir=path.parent
    )
    assert physical.embodiment_skill_profile is not None
    scene_binding = task["scene_binding"]
    assert type(scene_binding) is dict
    incompatible_skill_profile = dict(physical.embodiment_skill_profile)
    incompatible_skill_profile["contract_id"] = "dual_arm_only_v1"

    with pytest.raises(ValueError, match="Embodiment contract.*does not satisfy"):
        _compose_integration_payload(
            task=task,
            policy=policy,
            skill_profile=incompatible_skill_profile,
            scene=scene_binding,
        )


def test_embodiment_and_robot_compose_the_deployed_sensor_suite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Independent and robot-mounted cameras retain the deployed sensor suite."""
    monkeypatch.setattr("embodichain.data.get_data_path", lambda value: value)
    path = _tableware_config_path("pour_water")
    config = _tableware_gym_config("pour_water")
    physical = _physical_components(path, config)
    sensor_config = physical.config["sensor"]
    assert type(sensor_config) is list
    assert type(sensor_config[0]) is dict
    cfg = config_to_cfg(config, source_path=path)

    assert [sensor["sensor_type"] for sensor in sensor_config] == ["Camera"]
    assert [sensor["uid"] for sensor in sensor_config] == ["cam_high"]
    assert cfg.robot.enable_sensor is True
    assert [sensor.uid for sensor in [*cfg.sensor, *cfg.robot.sensors]] == [
        "cam_high",
        "cam_right_wrist",
        "cam_left_wrist",
    ]
    assert all(
        type(sensor) is CameraCfg for sensor in [*cfg.sensor, *cfg.robot.sensors]
    )


def test_pour_water_commands_preserve_idle_left_arm_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh measured holds for full actions must not retarget the idle arm."""
    monkeypatch.setattr("embodichain.data.get_data_path", lambda value: value)
    path = _tableware_config_path("pour_water")
    cfg = config_to_cfg(_tableware_gym_config("pour_water"), source_path=path)
    parts = {
        "left_arm": [0, 2, 4, 6, 8, 10],
        "left_eef": [12],
        "right_arm": [1, 3, 5, 7, 9, 11],
        "right_eef": [13],
    }
    measured = torch.zeros(1, 16)
    targets = measured.clone()

    def set_qpos(*, qpos: torch.Tensor, joint_ids: list[int]) -> None:
        targets[:, joint_ids] = qpos

    env = object.__new__(EmbodiedEnv)
    env.cfg = cfg
    env.sim = SimpleNamespace(device=torch.device("cpu"))
    env.robot = SimpleNamespace(
        control_parts=parts,
        get_joint_ids=lambda *, name, remove_mimic: parts[name],
        build_pk_serial_chain=lambda: None,
        body_data=SimpleNamespace(qpos_limits=torch.tensor([[[-3.0, 3.0]] * 16])),
        get_qpos=lambda: measured.clone(),
        set_qpos=set_qpos,
    )
    env._setup_robot()
    assert len(env.active_joint_ids) == 14
    encoder = RuntimeCommandFrameEncoder(
        SimpleNamespace(current_qpos=lambda env_ids: measured.clone())
    )

    for step in range(6):
        # Reproduce gravity deflection entering the bridge's observed-qpos base.
        if step:
            measured[:, parts["left_arm"]] -= 0.001
        frame = RuntimeCommandFrame(
            commands=(
                EndpointCommand(
                    target=JointPositionTarget(
                        control_part="right_arm", joint_ids=tuple(parts["right_arm"])
                    ),
                    payload=JointPositionPayload(
                        positions=torch.full((1, 6), step * 0.1)
                    ),
                ),
            ),
            active_mask=torch.tensor([True]),
            env_ids=torch.tensor([0]),
            hold_duration=torch.tensor([0.04]),
        )
        env._apply_controller_action(encoder.encode(frame))

    assert torch.equal(targets[:, parts["left_arm"]], torch.zeros(1, 6))
    assert torch.equal(targets[:, parts["left_eef"]], torch.zeros(1, 1))
    assert torch.equal(targets[:, parts["right_arm"]], torch.full((1, 6), 0.5))


@pytest.mark.parametrize(
    ("task_name", "expected_scene", "expected_profile", "expected_calls"),
    tuple(
        (task_name, scene_id, profile_id, calls)
        for task_name, (scene_id, profile_id, calls) in _TABLEWARE_TASKS.items()
    ),
)
def test_tableware_programs_decode_and_preflight_without_task_environment_code(
    task_name: str,
    expected_scene: str,
    expected_profile: str,
    expected_calls: frozenset[str],
) -> None:
    """Migrated tableware tasks use the common configured integration end to end."""
    deployment = _tableware_deployment(task_name)
    integration = deployment.integration
    registration = integration.registration
    program = load_task_program(
        deployment.program_path,
        integration=deployment.selection,
        validation_context=registration.catalog,
    )
    registration.catalog.preflight(program)

    assert registration.scene_binding.registry_id == expected_scene
    assert registration.robot_profile_binding.profile_id == expected_profile
    assert frozenset(registration.call_catalog.descriptors) == expected_calls


@pytest.mark.parametrize(
    ("variant", "grasp_z", "tilt_degrees"),
    [("cobotmagic", -0.010, -60), ("cobotmagic.fluid", -0.010, -105)],
    ids=["rigid", "fluid"],
)
def test_pour_water_integration_declares_live_transport_and_axis_aware_pour(
    variant: str, grasp_z: float, tilt_degrees: int
) -> None:
    """Pouring policy owns its calibrated grasp, cup offset, axis, and tilt."""
    integration_payload = _tableware_integration_payload("pour_water", variant=variant)
    integration = _decode_configured_task_program_integration(integration_payload)
    registration = integration.registration
    grasp = registration.scene_binding.antipodal_grasps[0]
    preset = registration.robot_profile_binding.presets[0]
    options = preset.skill_option_templates
    factories = registration.registered_semantic_lowerer_factories

    grasp_rotation = options["pick"].fixed_object_to_eef[:3, :3]
    wrist_roll_axis = grasp_rotation[:, 2] / torch.linalg.norm(grasp_rotation[:, 2])
    assert grasp.internal_axis == pytest.approx(wrist_roll_axis.tolist())
    assert type(options["pick"]) is PickUpOptions
    assert options["pick"].hand_interp_steps == 44
    assert options["pick"].grasp_settle_steps == 100
    assert options["pick"].rotate_upright is None
    assert options["pick"].fixed_object_to_eef is not None
    assert options["pick"].fixed_object_to_eef == pytest.approx(
        torch.tensor(
            (
                (-0.0530918874, 0.4963395894, 0.8665033579, 0.035870254),
                (-0.0525476672, -0.8679134846, 0.4939277470, 0.0204655528),
                (0.9972059727, -0.0193091929, 0.0721606836, grasp_z),
                (0.0, 0.0, 0.0, 1.0),
            )
        ),
    )
    assert type(options["simulation.move_held_object"]) is MoveHeldObjectOptions
    assert type(options["simulation.pour"]) is PourOptions
    assert options["simulation.pour"].rotate_angle == pytest.approx(
        tilt_degrees * torch.pi / 180
    )
    assert type(options["place"]) is PlaceOptions
    assert options["place"].hand_interp_steps == 44
    assert options["place"].release_settle_steps == 60
    assert options["place"].preserve_current_object_orientation is True
    assert {factory.call_id for factory in factories} == {
        "simulation.move_held_object",
        "simulation.pour",
    }
    services = integration_payload["runtime_services"]["grasp_pose_generators"]
    assert set(services) == {"left_eef", "right_eef"}
    for generator in services.values():
        assert generator["kind"] == "antipodal_parallel_jaw"
        assert generator["gripper"]["model_id"] == "cobotmagic_v100_gripper"


@pytest.mark.parametrize(
    "variant", ["cobotmagic", "cobotmagic.fluid"], ids=["rigid", "fluid"]
)
def test_pour_water_mouth_alignment_and_measured_checkpoints(variant: str) -> None:
    """The tilted mouth clears the cup and a missed grasp stops before pouring."""
    deployment = _tableware_deployment("pour_water", variant=variant)
    program = load_task_program(
        deployment.program_path,
        integration=deployment.selection,
        validation_context=deployment.integration.registration.catalog,
    )
    picking, positioning, pouring, returning = program.program.items
    checkpoint = positioning.validators[0]
    assert checkpoint.ref == "bottle_above_cup"
    catalog = deployment.integration.registration.catalog
    compiled = catalog.preflight(program, strict_contracts=True)
    segments = tuple(compiled.iter_segments())
    assert segments[1].validators[0].spec is segments[2].contract.prerequisites[1].spec
    predicate = segments[1].validators[0].spec.parameters["bottle_above_cup"]
    assert predicate["tolerance"] == 0.01
    assert picking.validators[0].ref == "bottle_lifted"
    assert picking.steps.call.kind == "pick"
    assert positioning.steps.call.call_id == "simulation.move_held_object"
    assert pouring.steps.call.call_id == "simulation.pour"
    placement = returning.steps.call
    release_position = program.targets[placement.at.target].position
    rest_position = program.targets["bottle_return_pose"].position
    assert release_position[:2] == rest_position[:2]
    assert 0.006 <= release_position[2] - rest_position[2] <= 0.01
    cup_check = next(check for check in returning.validators if check.object == "cup")
    assert cup_check.position_tolerance <= 0.002

    integration = _tableware_integration_payload("pour_water", variant=variant)
    lowerer = integration["runtime_services"]["registered_semantic_lowerers"][0]
    decoded = _decode_registered_lowerer(lowerer, path="transport")
    relative = torch.tensor(decoded.relative_pose, dtype=torch.float64).reshape(4, 4)
    registration = deployment.integration.registration
    axis = torch.tensor(
        registration.scene_binding.antipodal_grasps[0].internal_axis,
        dtype=torch.float64,
    )
    angle = (
        registration.robot_profile_binding.presets[0]
        .skill_option_templates["simulation.pour"]
        .rotate_angle
    )
    mouth = torch.tensor([0.0, 0.0, 0.069724626839], dtype=torch.float64)
    theta = mouth.new_tensor(angle)
    rotated = (
        mouth * torch.cos(theta)
        + torch.linalg.cross(axis, mouth) * torch.sin(theta)
        + axis * torch.dot(axis, mouth) * (1 - torch.cos(theta))
    )
    mouth_target = relative[:3, 3] + rotated
    if variant == "cobotmagic.fluid":
        # Leave room for the stream to travel from the lip into the cup.
        assert float(torch.dot(mouth_target[:2], rotated[:2])) < 0
        assert 0.01 < float(mouth_target[:2].norm()) < 0.04
        assert 0.045 < float(mouth_target[2]) < 0.095
    else:
        torch.testing.assert_close(
            mouth_target[:2], torch.zeros(2, dtype=torch.float64), atol=1e-7, rtol=0
        )
        assert float(mouth_target[2]) >= 0.21
    assert predicate["displacement"] == pytest.approx(relative[:3, 3].tolist())
    condition = segments[1].validators[0].spec
    qualified_cup = torch.tensor([[0.75, 0.1, 0.921, 0.0, 0.0, 0.5**0.5, 0.5**0.5]])
    displacement = relative[:3, 3].float()
    rotated_displacement = torch.stack(
        (-displacement[1], displacement[0], displacement[2])
    )
    measured = qualified_cup[:, :3] + rotated_displacement
    result = condition.evaluate(
        {
            "rigid_objects/bottle/pose": measured,
            "rigid_objects/cup/frame": qualified_cup,
        },
        batch_size=1,
    )
    from embodichain.lab.evaluation import EvaluationStatus

    assert result[checkpoint.ref].status.tolist() == [EvaluationStatus.SATISFIED]


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (lambda segment: setattr(segment, "instruction", None), "instruction"),
        (lambda segment: setattr(segment, "contract", None), "contract"),
        (
            lambda segment: setattr(
                segment.contract.outcomes[0], "assurance", "verified"
            ),
            "contract.outcomes[0].assurance",
        ),
        (
            lambda segment: setattr(segment.contract.outcomes[0], "ref", 9),
            "contract.outcomes[0].ref",
        ),
    ],
)
def test_pour_water_strict_contract_reports_exact_paths(change, field):
    deployment = _tableware_deployment("pour_water")
    catalog = deployment.integration.registration.catalog
    program = load_task_program(
        deployment.program_path,
        integration=deployment.selection,
        validation_context=catalog,
    )
    change(program.program.items[0])
    if field in ("instruction", "contract"):
        catalog.preflight(program)
    with pytest.raises(ValueError) as error:
        catalog.preflight(program, strict_contracts=True)
    assert str(error.value).startswith(f"$.program[0].{field}:")


def test_pour_water_uses_shared_calibrated_embodiment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pouring reuses the base robot with its qualified force and control cadence."""
    from embodichain.utils.config_paths import resolve_component_path

    monkeypatch.setattr("embodichain.data.get_data_path", lambda value: value)
    path = _tableware_config_path("pour_water")
    config = _tableware_gym_config("pour_water")
    cfg = config_to_cfg(config, source_path=path)
    emb = config["embodiment"]
    emb_ref = emb if isinstance(emb, str) else emb["component"]
    assert (
        resolve_component_path(
            emb_ref, category="embodiments", base_dir=path.parent
        ).name
        == "cobotmagic.yaml"
    )
    assert cfg.robot.joint_drive_props.max_effort["right_joint[7-8]"] == 40.0
    assert cfg.robot.joint_drive_props.max_effort["left_joint[7-8]"] == 40.0
    assert cfg.robot.joint_drive_props.max_velocity["right_joint[7-8]"] == 0.25
    assert cfg.robot.joint_drive_props.stiffness["right_joint6"] == 4000.0
    assert cfg.target_control_frequency == 100
    assert cfg.expert_trajectory.joint_command_mode == "position"
    preset = _tableware_deployment(
        "pour_water"
    ).integration.registration.robot_profile_binding.presets[0]
    assert preset.motion_policy.sample_count == 160
    assert preset.effect_assurance.value == "projected"


def test_pour_water_registered_lowerers_build_only_typed_goals() -> None:
    """Task arguments select configured values while presets own motion policy."""
    relative_pose = (
        1.0,
        0.0,
        0.0,
        0.05,
        0.0,
        1.0,
        0.0,
        -0.1,
        0.0,
        0.0,
        1.0,
        0.125,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    transport = _MoveHeldObjectLowerer(
        "cup_pour_pose",
        "cup",
        relative_pose,
    ).lower(
        RegisteredSemanticCall(
            call_id="simulation.move_held_object",
            arguments={"target": "cup_pour_pose"},
        ),
        context=None,  # type: ignore[arg-type]
        bound=None,  # type: ignore[arg-type]
        option_template=MoveHeldObjectOptions(),
    )
    pour = _PourLowerer("bottle").lower(
        RegisteredSemanticCall(
            call_id="simulation.pour",
            arguments={"object": "bottle"},
        ),
        context=None,  # type: ignore[arg-type]
        bound=None,  # type: ignore[arg-type]
        option_template=PourOptions(),
    )

    assert type(transport.goal) is HeldObjectPoseGoal
    assert transport.goal.object_target_pose.entity_id == "cup"
    assert torch.equal(
        transport.goal.object_target_pose.relative_pose,
        torch.tensor(relative_pose, dtype=torch.float32).reshape(4, 4),
    )
    assert type(pour.goal) is PourGoal

    transport_targets = _MoveHeldObjectLowerer(
        "cup_pour_pose",
        "cup",
        relative_pose,
    ).pick_lookahead_targets(
        RegisteredSemanticCall(
            call_id="simulation.move_held_object",
            arguments={"target": "cup_pour_pose"},
        ),
        picked_object=SceneObjectRef("bottle"),
        bound=None,  # type: ignore[arg-type]
        previous_target=None,
    )
    assert transport_targets is not None
    pour_targets = _PourLowerer("bottle").pick_lookahead_targets(
        RegisteredSemanticCall(
            call_id="simulation.pour",
            arguments={"object": "bottle"},
        ),
        picked_object=SceneObjectRef("bottle"),
        bound=SimpleNamespace(
            preset=SimpleNamespace(
                skill_option_template=lambda semantic_id: PourOptions(
                    rotate_angle=-torch.pi / 3
                )
            )
        ),  # type: ignore[arg-type]
        previous_target=transport_targets[0],
    )

    assert len(transport_targets) == 1
    assert transport_targets[0].pose.entity_id == "cup"
    assert pour_targets is not None
    assert len(pour_targets) == 2
    tilted = pour_targets[0].pose.relative_pose
    assert tilted is not None
    assert tilted[:3, :3] == pytest.approx(
        torch.tensor(
            (
                (1.0, 0.0, 0.0),
                (0.0, 0.5, 0.8660254),
                (0.0, -0.8660254, 0.5),
            )
        )
    )


def test_move_held_object_lowerer_rejects_non_se3_relative_pose() -> None:
    """Configured live-relative transport fails closed on malformed transforms."""
    payload = deepcopy(_tableware_integration_payload("pour_water"))
    services = payload["runtime_services"]
    lowerer = services["registered_semantic_lowerers"][0]
    malformed = torch.eye(4, dtype=torch.float64).flatten().tolist()
    malformed[-1] = 2.0
    lowerer["relative_pose"] = malformed

    with pytest.raises(ValueError, match="bottom row"):
        _decode_configured_task_program_integration(payload)


def test_coordinated_transport_lowerer_builds_one_releasing_atomic_goal() -> None:
    """A registered transport owns no arm names, goals, or trajectory data."""
    relative_pose = (
        1.0,
        0.0,
        0.0,
        0.2,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(),
        geometry={},
        label="tray",
        entity_id="tray",
    )
    lowerer = _CoordinatedTransportLowerer(
        (("tray", "tray_forward", "tray", relative_pose),),
        (semantics,),
    )

    lowering = lowerer.lower(
        RegisteredSemanticCall(
            call_id="simulation.coordinated_transport",
            arguments={"object": "tray", "target": "tray_forward"},
        ),
        context=None,  # type: ignore[arg-type]
        bound=None,  # type: ignore[arg-type]
        option_template=CoordinatedPickmentOptions(release=True),
    )

    assert type(lowering.goal) is CoordinatedPickGoal
    assert lowering.goal.object_initial_pose is None
    assert lowering.goal.object_target_pose.entity_id == "tray"
    assert lowering.goal.object_target_pose.relative_pose == pytest.approx(
        torch.tensor(relative_pose, dtype=torch.float32).reshape(4, 4)
    )
    assert lowering.registered_effect is not None
    assert lowering.registered_effect.effect_kind is SemanticEffectKind.RELEASE
    assert tuple(
        (effect.slot_id, effect.relation, effect.object_id)
        for effect in lowering.registered_effect.held_objects
    ) == (
        ("left", HeldObjectRelation.DETACHED, "tray"),
        ("right", HeldObjectRelation.DETACHED, "tray"),
    )
    with pytest.raises(ValueError, match="enable coordinated release"):
        lowerer.lower(
            RegisteredSemanticCall(
                call_id="simulation.coordinated_transport",
                arguments={"object": "tray", "target": "tray_forward"},
            ),
            context=None,  # type: ignore[arg-type]
            bound=None,  # type: ignore[arg-type]
            option_template=CoordinatedPickmentOptions(),
        )


def test_axis_align_registered_call_builds_typed_goal_and_attach_effect() -> None:
    """The semantic call exposes AxisAlign without duplicating its planner."""
    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(internal_axis=torch.tensor([0.0, 0.0, 1.0])),
        geometry={},
        label="can",
        entity_id="can",
    )
    lowerer = _AxisAlignLowerer((semantics,))

    lowering = lowerer.lower(
        RegisteredSemanticCall(
            call_id="simulation.axis_align",
            arguments={"object": "can"},
            resources={"primary": "right"},
        ),
        context=None,  # type: ignore[arg-type]
        bound=None,  # type: ignore[arg-type]
        option_template=AxisAlignOptions(),
    )

    assert type(lowering.goal) is AxisAlignGoal
    assert lowering.goal.semantics is semantics
    assert lowering.skill_options is None
    assert lowering.registered_effect is not None
    assert lowering.registered_effect.effect_kind is SemanticEffectKind.ATTACH
    assert tuple(
        (effect.slot_id, effect.relation, effect.object_id)
        for effect in lowering.registered_effect.held_objects
    ) == (
        ("primary", HeldObjectRelation.ATTACHED, "can"),
    )
    with pytest.raises(ValueError, match="contain only 'object'"):
        lowerer.lower(
            RegisteredSemanticCall(
                call_id="simulation.axis_align",
                arguments={"object": "can", "target_axis": [0.0, 0.0, 1.0]},
            ),
            context=None,  # type: ignore[arg-type]
            bound=None,  # type: ignore[arg-type]
            option_template=AxisAlignOptions(),
        )


def test_relative_place_uses_fresh_reference_pose_and_verified_grasp() -> None:
    """Relative placement is grounded from the latest scene and TaskState."""
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(),
        geometry={},
        label="can",
        entity_id="can",
    )
    object_to_eef = torch.eye(4).unsqueeze(0)
    object_to_eef[:, 2, 3] = 0.2
    held = HeldObjectState(
        semantics=semantics,
        object_to_eef=object_to_eef,
        grasp_xpos=torch.eye(4).unsqueeze(0),
    )
    object_pose = torch.eye(4).unsqueeze(0)
    object_pose[:, 1, 3] = -0.3
    reference_pose = torch.eye(4).unsqueeze(0)
    reference_pose[:, :3, 3] = torch.tensor(((0.4, 0.1, 1.05),))
    qpos = torch.zeros((1, 1))
    context = PlanningContext(
        robot=RobotObservation(timestamp=1.0, qpos=qpos, qvel=torch.zeros_like(qpos)),
        task=TaskState(
            batch_size=1,
            device="cpu",
            held_objects={"right_arm": held},
        ),
        scene=SceneSnapshot(
            timestamp=1.0,
            version=1,
            entities={
                "can": EntityState(object_pose),
                "notebook": EntityState(reference_pose),
            },
        ),
        env_ids=torch.tensor((0,), dtype=torch.long),
    )
    options = PlaceOptions(preserve_current_object_orientation=True)
    bound = SimpleNamespace(
        binding=SimpleNamespace(
            resources={
                "primary": SimpleNamespace(
                    endpoints={"motion": SimpleNamespace(task_state_key="right_arm")}
                )
            }
        ),
        preset=SimpleNamespace(skill_option_template=lambda _semantic_id: options),
    )
    lowerer = _RelativePlaceLowerer(
        (
            _RelativePlaceRoute(
                object_id="can",
                reference_entity_id="notebook",
                relation="behind",
                world_displacement=(0.18, 0.0, 0.02),
            ),
        )
    )

    call = RegisteredSemanticCall(
        call_id="simulation.place_relative",
        arguments={
            "object": "can",
            "reference": "notebook",
            "relation": "behind",
        },
        resources={"primary": "right"},
    )
    lowering = lowerer.lower(
        call,
        context=context,
        bound=bound,  # type: ignore[arg-type]
        option_template=options,
    )

    assert type(lowering.goal) is PlaceGoal
    assert type(lowering.goal.xpos) is SceneEntityPose
    assert lowering.goal.xpos.entity_id == "notebook"
    assert collect_scene_dependencies(lowering.goal) == ("notebook",)
    resolved = resolve_pose_goal(lowering.goal.xpos, context, name="xpos")
    torch.testing.assert_close(
        resolved[:, :3, 3],
        torch.tensor(((0.58, 0.1, 1.27),)),
    )
    moved_reference_pose = reference_pose.clone()
    moved_reference_pose[:, :3, :3] = torch.tensor(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    moved_reference_pose[:, 1, 3] = 0.4
    moved_context = PlanningContext(
        robot=context.robot,
        task=context.task,
        scene=SceneSnapshot(
            timestamp=2.0,
            version=2,
            entities={
                "can": EntityState(object_pose),
                "notebook": EntityState(moved_reference_pose),
            },
        ),
        env_ids=context.env_ids,
    )
    moved_resolved = resolve_pose_goal(
        lowering.goal.xpos,
        moved_context,
        name="xpos",
    )
    torch.testing.assert_close(
        moved_resolved[:, :3, 3],
        torch.tensor(((0.58, 0.4, 1.27),)),
    )
    torch.testing.assert_close(moved_resolved[:, :3, :3], torch.eye(3).unsqueeze(0))
    assert lowering.registered_effect is not None
    assert lowering.registered_effect.effect_kind is SemanticEffectKind.RELEASE
    assert lowering.registered_effect.held_objects[0].relation is (
        HeldObjectRelation.DETACHED
    )

    assert (
        lowering.registered_effect.held_objects[0].release_before_segment == "retract"
    )
    assert lowering.registered_effect.held_objects[0].retain_during_segments == (
        "approach",
    )
    lookahead = lowerer.pick_lookahead_targets(
        call,
        picked_object=SceneObjectRef("can"),
        bound=bound,  # type: ignore[arg-type]
        previous_target=None,
    )
    assert lookahead is not None and len(lookahead) == 1
    assert type(lookahead[0].pose) is SceneEntityPose
    assert lookahead[0].pose.entity_id == "notebook"
    torch.testing.assert_close(
        lookahead[0].pose.world_displacement,
        torch.tensor((0.18, 0.0, 0.02)),
    )
    assert lookahead[0].preserve_current_object_orientation


def test_relative_place_rejects_unmigrated_local_service_kind() -> None:
    """Do not retain a second factory contract for the same semantic call."""
    with pytest.raises(ValueError, match="Unsupported.*relative_place"):
        _decode_registered_lowerer({"kind": "relative_place"}, path="lowerer")


def test_relative_place_rejects_call_owned_world_offset() -> None:
    """Only the trusted integration may declare relative placement geometry."""
    lowerer = _RelativePlaceLowerer(
        (
            _RelativePlaceRoute(
                object_id="cube",
                reference_entity_id="table",
                relation="on",
                world_displacement=(0.0, 0.0, 0.1),
            ),
        )
    )
    with pytest.raises(ValueError, match="arguments must contain only"):
        lowerer.lower(
            RegisteredSemanticCall(
                call_id="simulation.place_relative",
                arguments={
                    "object": "cube",
                    "reference": "table",
                    "relation": "on",
                    "world_offset": [0.0, 0.0, 0.1],
                },
            ),
            context=None,  # type: ignore[arg-type]
            bound=None,  # type: ignore[arg-type]
            option_template=PlaceOptions(),
        )


def test_axis_align_and_relative_place_configs_use_closed_decoders() -> None:
    """Both generated extensions contribute typed options and descriptors."""
    axis_factory = _decode_registered_lowerer(
        {"kind": "axis_align", "object_ids": ["can"]},
        path="integration.runtime_services.registered_semantic_lowerers[0]",
    )
    place_factory = _decode_registered_lowerer(
        {
            "kind": "place_relative",
            "routes": [
                {
                    "object_id": "can",
                    "reference_entity_id": "notebook",
                    "relation": "on",
                    "world_displacement": [0.0, 0.0, 0.04],
                }
            ],
        },
        path="integration.runtime_services.registered_semantic_lowerers[1]",
    )
    axis_options = _decode_skill_options(
        {
            "kind": "axis_align",
            "target_axis": [0.0, 0.0, 1.0],
            "pre_grasp_distance": 0.12,
        },
        path="policy.skill_options.simulation.axis_align",
    )

    assert axis_factory.call_id == "simulation.axis_align"
    assert axis_factory.object_ids == ("can",)
    assert place_factory.call_id == "simulation.place_relative"
    assert place_factory.routes[0].relation == "on"
    assert type(axis_options) is AxisAlignOptions
    assert axis_options.pre_grasp_distance == pytest.approx(0.12)
    torch.testing.assert_close(axis_options.target_axis, torch.tensor((0.0, 0.0, 1.0)))


def test_initial_lift_is_pickup_only() -> None:
    options = _decode_skill_options(
        {"kind": "pick_up", "initial_lift_height": 0.20}, path="options"
    )
    assert options.initial_lift_height == pytest.approx(0.20)

    with pytest.raises(ValueError, match="initial_lift_height"):
        _decode_skill_options(
            {"kind": "axis_align", "initial_lift_height": 0.20}, path="options"
        )
    with pytest.raises(ValueError, match="initial_lift_height"):
        AxisAlignOptions(initial_lift_height=0.20)


def test_coordinated_transport_config_decodes_closed_routes_and_options() -> None:
    """Configured transport data round-trips through the strict allowlist."""
    identity = [
        1.0,
        0.0,
        0.0,
        0.2,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    factory = _decode_registered_lowerer(
        {
            "kind": "coordinated_transport",
            "routes": [
                {
                    "object_id": "tray",
                    "target_id": "tray_forward",
                    "reference_entity_id": "tray",
                    "relative_pose": identity,
                }
            ],
        },
        path="integration.runtime_services.registered_semantic_lowerers[0]",
    )
    options = _decode_skill_options(
        {
            "kind": "coordinated_pickment",
            "release": True,
            "release_steps": 6,
            "retreat_steps": 8,
            "grasp_seed": 17393,
        },
        path="policy.skill_options.simulation.coordinated_transport",
    )

    assert factory.call_id == "simulation.coordinated_transport"
    assert type(options) is CoordinatedPickmentOptions
    assert options.release is True
    assert options.release_steps == 6
    assert options.retreat_steps == 8
    assert options.grasp_seed == 17393


def test_slide_clearance_options_decode() -> None:
    options = _decode_skill_options(
        {
            "kind": "slide",
            "preshape_fraction": 0.85,
            "release_retreat_distance": 0.04,
            "approach_along_grasp_axis": True,
        },
        path="options",
    )
    assert options.preshape_fraction == 0.85
    assert options.release_retreat_distance == 0.04
    assert options.approach_along_grasp_axis is True
    default = _decode_skill_options({"kind": "slide"}, path="options")
    assert default.preshape_fraction == 0.0
    assert default.release_retreat_distance == 0.0
    assert default.approach_along_grasp_axis is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("preshape_fraction", True),
        ("preshape_fraction", 1.1),
        ("release_retreat_distance", -0.1),
        ("approach_along_grasp_axis", "true"),
    ],
)
def test_slide_clearance_options_reject_invalid_values(
    field: str, value: object
) -> None:
    with pytest.raises((ValueError, TypeError)):
        _decode_skill_options({"kind": "slide", field: value}, path="options")


def test_move_end_effector_options_decode_without_task_specific_fields() -> None:
    options = _decode_skill_options({"kind": "move_end_effector"}, path="options")
    assert type(options) is MoveEndEffectorOptions
    with pytest.raises(ValueError):
        _decode_skill_options(
            {"kind": "move_end_effector", "withdraw_distance": 0.1}, path="options"
        )


def test_park_lowerer_and_config_keep_joint_values_in_the_profile() -> None:
    """Semantic Park reuses MoveJoints while profile data continues to own qpos."""
    lowerer = _ParkLowerer()
    lowering = lowerer.lower(
        RegisteredSemanticCall(
            call_id="simulation.park",
            arguments={},
            resources={"primary": "left"},
        ),
        context=None,  # type: ignore[arg-type]
        bound=None,  # type: ignore[arg-type]
        option_template=MoveJointsOptions(),
    )
    factory = _decode_registered_lowerer(
        {"kind": "park"},
        path="integration.runtime_services.registered_semantic_lowerers[0]",
    )
    options = _decode_skill_options(
        {"kind": "move_joints"},
        path="policy.skill_options.simulation.park",
    )

    assert type(lowering.goal) is JointPositionGoal
    assert lowering.goal.target == PARK_COMMAND
    assert factory.call_id == "simulation.park"
    assert factory.target_descriptor == MoveJoints.descriptor()
    assert type(options) is MoveJointsOptions
    with pytest.raises(ValueError, match="arguments must be empty"):
        lowerer.lower(
            RegisteredSemanticCall(
                call_id="simulation.park",
                arguments={"qpos": [0.0]},
                resources={"primary": "left"},
            ),
            context=None,  # type: ignore[arg-type]
            bound=None,  # type: ignore[arg-type]
            option_template=MoveJointsOptions(),
        )


def test_configured_handover_decodes_source_retreat_clearance() -> None:
    """The semantic profile may tune physical source-hand clearance."""
    options = _decode_skill_options(
        {
            "kind": "hand_over",
            "retreat_distance": 0.12,
            "retreat_steps": 28,
            "pickup_approach_tolerance_deg": 15,
            "receive_approach_tolerance_deg": 30,
        },
        path="policy.skill_options.hand_over",
    )

    assert type(options) is HandOverOptions
    assert options.retreat_distance == pytest.approx(0.12)
    assert options.retreat_steps == 28
    assert options.pickup_approach_tolerance_deg == 15
    assert options.receive_approach_tolerance_deg == 30


@pytest.mark.parametrize(
    "kind,key",
    [
        ("hand_over", "source_hold_mode"),
        ("move_held_object", "hand_source"),
        ("place", "hand_source"),
        ("pour", "hand_source"),
    ],
)
def test_shared_action_decoders_reject_retired_hand_policy_fields(
    kind: str,
    key: str,
) -> None:
    with pytest.raises(ValueError, match=key):
        _decode_skill_options(
            {"kind": kind, key: "grasp_command"},
            path="policy.skill_options",
        )


def test_coordinated_transport_world_displacement_uses_fresh_object_pose() -> None:
    """A relative task motion keeps live orientation and robot-frame direction."""
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(),
        geometry={},
        label="tray",
        entity_id="tray",
    )
    lowerer = _CoordinatedTransportLowerer(
        (
            _CoordinatedTransportRoute(
                object_id="tray",
                target_id="tray_forward",
                world_displacement=(-0.16, 0.0, 0.0),
            ),
        ),
        (semantics,),
    )
    pose = torch.eye(4).unsqueeze(0)
    pose[:, :3, :3] = torch.tensor(
        (((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),)
    )
    pose[:, :3, 3] = torch.tensor(((0.03, -0.02, 0.68),))
    qpos = torch.zeros((1, 1))
    context = PlanningContext(
        robot=RobotObservation(timestamp=1.0, qpos=qpos, qvel=torch.zeros_like(qpos)),
        task=TaskState(batch_size=1, device="cpu"),
        scene=SceneSnapshot(
            timestamp=1.0,
            version=1,
            entities={"tray": EntityState(pose)},
        ),
        env_ids=torch.tensor((0,), dtype=torch.long),
    )

    lowering = lowerer.lower(
        RegisteredSemanticCall(
            call_id="simulation.coordinated_transport",
            arguments={"object": "tray", "target": "tray_forward"},
        ),
        context=context,
        bound=None,  # type: ignore[arg-type]
        option_template=CoordinatedPickmentOptions(release=True),
    )

    assert type(lowering.goal) is CoordinatedPickGoal
    assert isinstance(lowering.goal.object_target_pose, torch.Tensor)
    torch.testing.assert_close(
        lowering.goal.object_target_pose[:, :3, :3],
        pose[:, :3, :3],
    )
    torch.testing.assert_close(
        lowering.goal.object_target_pose[:, :3, 3],
        torch.tensor(((-0.13, -0.02, 0.68),)),
    )


def test_coordinated_transport_config_decodes_world_displacement() -> None:
    factory = _decode_registered_lowerer(
        {
            "kind": "coordinated_transport",
            "routes": [
                {
                    "object_id": "tray",
                    "target_id": "tray_forward",
                    "world_displacement": [-0.16, 0.0, 0.0],
                }
            ],
        },
        path="integration.runtime_services.registered_semantic_lowerers[0]",
    )

    assert factory.routes[0].world_displacement == (-0.16, 0.0, 0.0)


def test_pick_option_rejects_malformed_fixed_object_to_eef() -> None:
    """Configured fixed grasps must contain exactly one SE(3) transform."""
    payload = deepcopy(_tableware_integration_payload("pour_water"))
    pick_options = payload["robot_profile"]["presets"][0]["skill_options"]["pick"]
    pick_options["fixed_object_to_eef"] = [1.0] * 15

    with pytest.raises(ValueError, match="exactly 16 values"):
        _decode_configured_task_program_integration(payload)


@pytest.mark.parametrize("task_name", tuple(_TASKS))
def test_all_examples_register_plain_embodied_env_under_config_selected_ids(
    task_name: str,
    registered_test_ids: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Config loading creates a runnable ID without a task environment class."""
    env_id = f"Configured-{task_name.replace('_', '-')}-v1"
    registered_test_ids.append(env_id)
    config = _gym_config(task_name)
    config["id"] = env_id
    if task_name == "rubiks_cube_pick_place":
        monkeypatch.setattr("embodichain.data.get_data_path", lambda value: value)

    cfg = config_to_cfg(config, source_path=_config_path(task_name))
    spec = REGISTERED_ENVS[env_id]

    assert spec.cls is EmbodiedEnv
    assert spec.max_episode_steps == cfg.max_episode_steps
    assert spec.task_program_adapter_factory is not None
    assert spec.task_program_registration is not None
    assert spec.task_program_adapter_factory.registration is (
        spec.task_program_registration
    )
    assert cfg.task_program is not None
    assert cfg.task_program.integration.scene_registry == (
        spec.task_program_registration.scene_binding.registry_id
    )
    assert cfg.task_program.integration.robot_profile == (
        spec.task_program_registration.robot_profile_binding.profile_id
    )
    assert env_id in gym_registry


def test_rubiks_cube_example_registers_rigidized_articulation_scene(
    registered_test_ids: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _config_path("rubiks_cube_pick_place")
    config = _gym_config("rubiks_cube_pick_place")
    env_id = config["id"]
    assert type(env_id) is str
    registered_test_ids.append(env_id)
    monkeypatch.setattr("embodichain.data.get_data_path", lambda value: value)

    config_to_cfg(config, source_path=path)
    spec = REGISTERED_ENVS[env_id]
    registration = spec.task_program_registration

    assert gym_registry[env_id].id == "TaskProgramRubiksCubePickPlace-v1"
    assert registration is not None
    assert (
        registration.scene_binding.rigidized_articulations[0].simulation_uid
        == "rubiks_cube"
    )
    assert (
        registration.scene_binding.rigidized_articulation_grasps[0].grasp_link
        == "lower_two_layers"
    )


def test_rubiks_cube_physical_config_applies_declared_joint_lock(
    registered_test_ids: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The runtime applies the coincident limits required by scene binding."""
    path = _config_path("rubiks_cube_pick_place")
    config = _gym_config("rubiks_cube_pick_place")
    env_id = config["id"]
    assert type(env_id) is str
    registered_test_ids.append(env_id)
    monkeypatch.setattr("embodichain.data.get_data_path", lambda value: value)

    cfg = config_to_cfg(config, source_path=path)
    cube_cfg = next(item for item in cfg.articulation if item.uid == "rubiks_cube")

    assert cube_cfg.asset_physics_mode == "overlay"
    assert cube_cfg.qpos_limits == {"top_turn": [0.0, 0.0]}


def test_grasp_generator_resolves_named_model_and_library_defaults() -> None:
    """Serialized services name reusable geometry and omit policy defaults."""
    factory = _decode_grasp_generator(
        {
            "kind": "antipodal_parallel_jaw",
            "gripper": {"class_type": "DHPGI14080"},
        },
        path="generator",
    )

    assert factory.model_id == "dh_pgi_140_80"
    assert factory.min_opening_width == pytest.approx(0.005)
    assert factory.max_opening_width == pytest.approx(0.1)
    assert factory.sample_count is None
    assert factory.approach_direction_samples is None
    assert factory.angle_weight is None
    assert factory.center_weight is None
    assert factory.point_spacing == pytest.approx(0.012)
    assert factory.root_from_tcp is None
    assert factory.filter_ground_collision is None
    assert factory.force_refresh is None
    assert not hasattr(factory, "viser_port")


def test_grasp_generator_factory_defers_to_toolkit_policy_defaults() -> None:
    """Omitted integration policy fields remain owned by the grasp toolkit."""
    generator = _decode_grasp_generator(
        {
            "kind": "antipodal_parallel_jaw",
            "gripper": {"class_type": "DHPGI14080"},
        },
        path="generator",
    )()

    assert generator.algorithm_cfg.sample_count == 20_000
    assert generator.algorithm_cfg.approach_direction_samples == 4
    assert generator.algorithm_cfg.angle_weight == 0.5
    assert generator.algorithm_cfg.center_weight == 0.5
    assert generator.collision_geometry.provenance["point_spacing_m"] == pytest.approx(
        0.012
    )
    assert generator.collision_geometry.provenance["model_id"] == "dh_pgi_140_80"
    assert generator.collision_cfg.filter_ground_collision is True
    assert generator.annotation_cfg.selection_mode == "whole_mesh"
    assert generator.annotation_cfg.force_refresh is False


def test_declared_grasp_search_options_reach_the_existing_generator(monkeypatch):
    from types import SimpleNamespace
    import embodichain.toolkits.graspkit.pg_grasp as grasp
    import embodichain.lab.sim.utility.gripper_geometry as geometry

    marker = object()
    geometry_values = {}
    contact = [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0.21], [0, 0, 0, 1]]
    monkeypatch.setattr(
        geometry,
        "build_gripper_collision_geometry",
        lambda defaults, **kw: (geometry_values.update(defaults), marker)[1],
    )
    monkeypatch.setattr(
        grasp,
        "AntipodalGraspPoseGenerator",
        lambda **kw: SimpleNamespace(
            model={
                k: kw[k] for k in ("model_id", "min_opening_width", "max_opening_width")
            },
            **kw,
        ),
    )
    generator = _decode_grasp_generator(
        {
            "kind": "antipodal_parallel_jaw",
            "gripper": {"class_type": "RobotiqArg2F140"},
            "approach_deviation_angle": 0.3490658503988659,
            "max_candidates": 500,
            "center_mode": "centroid",
            "angle_weight": 2.0,
            "center_weight": 3.0,
            "tcp_symmetry": "z_roll_180",
            "root_from_contact_frame": contact,
        },
        path="generator",
    )()
    assert generator.collision_geometry is marker
    assert generator.algorithm_cfg.approach_deviation_angle == 0.3490658503988659
    assert generator.algorithm_cfg.max_candidates == 500
    assert generator.algorithm_cfg.center_mode == "centroid"
    assert generator.algorithm_cfg.angle_weight == 2.0
    assert generator.algorithm_cfg.center_weight == 3.0
    assert generator.validated_labels.tcp_symmetry == "z_roll_180"

    assert geometry_values["root_from_contact_frame"] == contact


@pytest.mark.parametrize(
    "value",
    [
        {"approach_deviation_angle": -0.1},
        {"approach_deviation_angle": float("nan")},
        {"max_candidates": 0},
        {"max_candidates": True},
        {"center_mode": "guessed"},
        {"tcp_symmetry": "world_z"},
        {"validation_support_up_axis": [0.0, 0.0, 0.0]},
        {"validation_support_up_axis": [1.0, 0.0]},
        {"closing_mode": "unknown"},
        {"preload_ratio": -0.1},
        {"preload_ratio": float("nan")},
        {"angle_weight": -0.1},
        {"center_weight": float("inf")},
        {"opening_weight": 1.0},
        {"angle_weight": 0, "center_weight": 0},
        {"root_from_contact_frame": [[0.0] * 4 for _ in range(4)]},
    ],
)
def test_grasp_search_declarations_reject_invalid_values_before_construction(value):
    with pytest.raises((TypeError, ValueError)):
        _decode_grasp_generator(
            {
                "kind": "antipodal_parallel_jaw",
                "gripper": {"class_type": "RobotiqArg2F140"},
                **value,
            },
            path="generator",
        )


@pytest.mark.parametrize(
    ("override", "changes_identity"),
    [
        ({"angle_weight": 0.25, "center_weight": 0.5, "max_candidates": 200}, True),
        ({"validation_approach_directions": [[0.0, 0.0, -1.0]]}, True),
        ({"validation_support_up_axis": [0.0, -1.0, 0.0]}, True),
        ({"validation_physics_config": {"num_substeps": 8}}, True),
        ({"closing_mode": "fixed"}, True),
        ({"preload_ratio": 0.15}, True),
        ({"tcp_symmetry": "z_roll_180"}, False),
        ({"tcp_symmetry": "none"}, True),
    ],
)
def test_task_grasp_overrides_identify_effective_policy(
    override: dict[str, object], changes_identity: bool
) -> None:
    path = _config_path("hand_over")
    config = _gym_config("hand_over")
    physical = _physical_components(path, config)
    original = load_configured_task_program_deployment(
        task_program=config["task_program"],
        skill_profile=physical.embodiment_skill_profile,
        base_dir=path.parent,
    )
    _, declaration, _ = _resolve_task_program_components(
        config["task_program"], base_dir=path.parent
    )
    declaration["runtime_services"]["grasp_pose_generator_overrides"][
        "left_eef"
    ].update(override)
    tuned = load_configured_task_program_deployment(
        task_program={**config["task_program"], "integration": {"inline": declaration}},
        skill_profile=physical.embodiment_skill_profile,
        base_dir=path.parent,
    )
    assert (
        tuned.integration.integration_fingerprint
        != original.integration.integration_fingerprint
    ) == changes_identity


@pytest.mark.parametrize("policy", [None, "none", "z_roll_180"])
def test_deployment_tcp_symmetry_reaches_both_handover_arms(policy: str | None) -> None:
    path = _config_path("hand_over")
    config = _gym_config("hand_over")
    if policy is not None:
        config["task_program"]["tcp_symmetry"] = policy
    physical = _physical_components(path, config)
    deployment = load_configured_task_program_deployment(
        task_program=config["task_program"],
        skill_profile=physical.embodiment_skill_profile,
        base_dir=path.parent,
    )
    factories = (
        deployment.integration.adapter_factory.delegate._grasp_pose_generator_factories
    )
    for arm in ("left_eef", "right_eef"):
        assert factories[arm]().validated_labels.tcp_symmetry == (
            policy or "z_roll_180"
        )


@pytest.mark.parametrize(
    "profile,component",
    [
        ("dual_franka", "dual_franka_robotiq_arg2f_140"),
        ("dual_ur10", "dual_ur10_robotiq_arg2f_140"),
    ],
)
def test_migrated_robotiq_embodiments_preserve_frozen_physical_declarations(
    profile, component
):
    from copy import deepcopy
    import json

    frozen = json.loads(
        (Path(__file__).parent / "data/robotiq_embodiments_b0.json").read_text()
    )[profile]["embodiment"]
    path = _config_path("hand_over")
    config = _gym_config("hand_over")
    config["embodiment"] = {
        "component": f"../../../components/embodiments/{component}.yaml"
    }
    physical = _physical_components(path, config)
    expected = deepcopy(frozen["simulation"])
    actual = deepcopy(physical.config["robot"])
    # Scene placement is an explicit deployment input, separate from the component's reference pose.
    actual["init_pos"] = expected["init_pos"]
    bindings = actual.pop("gripper_bindings")
    for side in ("left", "right"):
        from embodichain.lab.sim.cfg import RobotCfg
        from embodichain.lab.sim.utility.gripper_binding import prepare_robot_grippers

        runtime = RobotCfg.from_dict(deepcopy(physical.config["robot"]))
        prepare_robot_grippers(runtime)
        import numpy as np

        np.testing.assert_allclose(
            runtime.solver_cfg[f"{side}_arm"].tcp,
            expected["solver_cfg"][f"{side}_arm"]["tcp"],
            rtol=0,
            atol=1e-6,
        )
        expected["solver_cfg"][f"{side}_arm"].pop("tcp")

    def components(values):
        result = deepcopy(values)
        result["urdf_cfg"]["components"] = sorted(
            [
                {
                    k: v
                    for k, v in c.items()
                    if k not in {"source_root_link", "mesh_paths"}
                }
                for c in result["urdf_cfg"]["components"]
            ],
            key=lambda c: c["component_type"],
        )
        for item in result["urdf_cfg"]["components"]:
            item.setdefault(
                "transform",
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            )
        return json.loads(json.dumps(result))

    expected["joint_drive_props"].setdefault("drive_type", "force")
    assert components(actual) == components(expected)
    declaration = physical.embodiment_skill_profile
    assert declaration is not None
    services = declaration["runtime_services"]
    for part, generator in services["grasp_pose_generators"].items():
        previous = deepcopy(
            frozen["skill_profile"]["runtime_services"]["grasp_pose_generators"][part]
        )
        previous.pop("model")
        previous.pop("root_from_tcp", None)
        previous.pop("root_from_contact_frame", None)
        assert {
            key: value
            for key, value in generator.items()
            if key not in {"gripper", "min_opening_width", "max_opening_width"}
        } == previous
        old_presets = frozen["skill_profile"]["command_presets"]
        old_commands = next(
            x["commands"] for x in old_presets if x["control_part"] == part
        )
        assert (
            next(
                x["commands"]
                for x in declaration["command_presets"]
                if x["control_part"] == part
            )
            == old_commands
        )
    for side in ("left", "right"):
        hand = services["hand_geometries"][f"{side}_eef"]
        assert (
            hand["sample_count"],
            hand["body_max_edge"],
            hand["pad_max_edge"],
            hand["max_subdivisions"],
        ) == (65, 0.01, 0.004, 10)
    deployment = _load_configured_task_program_deployment(
        task_program=physical.config["task_program"],
        skill_profile=declaration,
        base_dir=path.parent,
    )
    assert (
        deployment.integration.registration.robot_profile_binding.profile_id
        == component
    )


@pytest.mark.parametrize("field", ["opening_margin", "point_sample_density"])
def test_grasp_generator_rejects_removed_box_collision_fields(field: str) -> None:
    with pytest.raises(ValueError, match=f"unsupported fields.*{field}"):
        _decode_grasp_generator(
            {
                "kind": "antipodal_parallel_jaw",
                "gripper": {"class_type": "DHPGI14080"},
                field: 0.01,
            },
            path="generator",
        )


def test_inline_builtin_aperture_matches_registered_model_and_rejects_unknown() -> None:
    payload = {
        "kind": "antipodal_parallel_jaw",
        "gripper": {"class_type": "FrankaPandaHand"},
    }
    factory = _decode_grasp_generator(payload, path="generator")
    assert factory.min_opening_width == 0.001
    assert factory.max_opening_width == 0.08
    payload["gripper"] = {"class_type": "custom"}
    with pytest.raises(
        ValueError,
        match="no parallel-jaw description",
    ):
        _decode_grasp_generator(payload, path="generator")


@pytest.mark.parametrize(
    ("relative_path", "control_part", "model_id"),
    [
        (
            "repeated_pick_place/task.franka.yaml",
            "eef",
            "franka_panda_hand",
        ),
        ("open_drawer/task.franka.yaml", "eef", "franka_panda_hand"),
        (
            "tableware/pour_water/task.cobotmagic.yaml",
            "right_eef",
            "cobotmagic_v100_gripper",
        ),
    ],
)
def test_embodiment_grasp_defaults_reach_composed_deployments(
    relative_path: str, control_part: str, model_id: str
) -> None:
    """Embodiments select geometry; tasks can still override collision policy."""
    path = _CONFIG_DIRECTORY / relative_path
    physical = _physical_components(path, load_config(path))
    profile = physical.embodiment_skill_profile
    assert profile is not None
    declaration = profile["runtime_services"]["grasp_pose_generators"][control_part]
    assert declaration["kind"] == "antipodal_parallel_jaw"
    assert declaration["gripper"]["model_id"] == model_id

    deployment = _deployment_from_path(path)
    delegate = deployment.integration.adapter_factory.delegate
    factory = delegate._grasp_pose_generator_factories[control_part]
    generator = factory()

    assert generator.gripper_data["model_id"] == model_id
    assert generator.validated_labels.tcp_symmetry == "z_roll_180"
    assert generator.algorithm_cfg == AntipodalGraspPoseGeneratorCfg()
    assert generator.collision_cfg == ParallelJawGraspCollisionCfg(
        filter_ground_collision=not relative_path.startswith("open_drawer/")
    )
    assert generator.collision_geometry.provenance["model_id"] == model_id
    assert generator.annotation_cfg == GraspAnnotationCfg()
    assert factory() is not generator


@pytest.mark.parametrize("side", ["left", "right"])
def test_marvin_embodiment_grasp_defaults_compose_with_bimanual_task(
    side: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both Marvin hands use source joint commands and toolkit policy defaults."""
    monkeypatch.setattr(
        "embodichain.extensions.robots.tianji.marvin.cfg.get_data_path",
        lambda value: value,
    )
    path = _CONFIG_DIRECTORY / "hand_over" / "task.tianji_marvin.yaml"
    config = load_config(path)
    physical = _physical_components(path, config)
    robot_values = dict(physical.config["robot"])
    assert robot_values.pop("class_type") == "TianjiMarvin"
    robot = TianjiMarvinCfg.from_dict(robot_values)
    assert robot.with_gripper is True
    assert len(robot.control_parts[f"{side}_arm"]) == 7
    assert len(robot.control_parts[f"{side}_eef"]) == 2
    assert [sensor["uid"] for sensor in physical.config["sensor"]] == ["cam_high"]

    profile = physical.embodiment_skill_profile
    assert profile is not None
    assert profile["profile_id"] == "tianji_marvin"
    resource = next(
        resource for resource in profile["resources"] if resource["resource_id"] == side
    )
    assert {
        endpoint["endpoint_id"]: endpoint["control_part"]
        for endpoint in resource["endpoints"]
    } == {"motion": f"{side}_arm", "grasp": f"{side}_eef"}
    commands = next(
        preset["commands"]
        for preset in profile["command_presets"]
        if preset["control_part"] == f"{side}_eef"
    )
    # Both source prismatic joints span [-0.05, 0]; decreasing qpos closes.
    assert commands == {"open": [0.0, 0.0], "grasp": [-0.05, -0.05]}
    services = profile["runtime_services"]["grasp_pose_generators"]
    assert set(services) == {"left_eef", "right_eef"}
    declaration = services[f"{side}_eef"]
    assert declaration["kind"] == "antipodal_parallel_jaw"
    assert declaration["gripper"]["model_id"] == "tianji_marvin_gripper"
    assert declaration["gripper"]["binding"]["variant"] == side
    deployment = _load_configured_task_program_deployment(
        task_program=physical.config["task_program"],
        skill_profile=profile,
        base_dir=path.parent,
    )
    registration = deployment.integration.registration
    program = load_task_program(
        deployment.program_path,
        integration=deployment.selection,
        validation_context=registration.catalog,
    )
    registration.catalog.preflight(program)
    delegate = deployment.integration.adapter_factory.delegate
    factory = delegate._grasp_pose_generator_factories[f"{side}_eef"]
    generator = factory()
    assert generator.gripper_data["model_id"] == "tianji_marvin_gripper"
    assert (
        generator.collision_geometry.provenance["root_link"] == f"{side}_hand_base_link"
    )
    # Resolve the real rounded URDF tool joint and this deployment's solver
    # override independently; the model's default TCP differs from this one.
    import xml.etree.ElementTree as ET
    import numpy as np
    from scipy.spatial.transform import Rotation
    from embodichain.data import get_data_path

    origin = ET.parse(get_data_path("TianjiMarvin/robot_with_ee_acd.urdf")).find(
        f"./joint[@name='{side.upper()}_HAND_TOOL']/origin"
    )
    root_from_tool = np.eye(4)
    root_from_tool[:3, :3] = Rotation.from_euler(
        "xyz", np.fromstring(origin.attrib["rpy"], sep=" ")
    ).as_matrix()
    root_from_tool[:3, 3] = np.fromstring(origin.attrib["xyz"], sep=" ")
    # This embodiment selects its calibrated root TCP through the hand binding.
    root_from_tcp = np.asarray(declaration["gripper"]["default_root_from_tcp"])
    np.testing.assert_allclose(
        root_from_tcp[:3, 3], [0.0, -3.0144258464370744e-09, 0.1125], rtol=0, atol=1e-12
    )
    geometry = generator.collision_geometry
    default = build_gripper_collision_geometry(
        resolve_gripper_defaults("TianjiMarvinGripper", variant=side)
    )
    torch.testing.assert_close(geometry.points, default.points, rtol=0, atol=1e-8)
    canonical = torch.eye(4, dtype=torch.float64).unsqueeze(0)
    actual_pose = geometry.canonical_to_tcp_poses(canonical)[0].numpy()
    np.testing.assert_allclose(
        np.asarray(geometry.provenance["root_from_contact_frame"]) @ actual_pose,
        root_from_tcp,
        rtol=0,
        atol=1e-12,
    )
    assert not np.allclose(
        actual_pose, default.canonical_to_tcp_poses(canonical)[0].numpy()
    )
    assert generator.algorithm_cfg == AntipodalGraspPoseGeneratorCfg()
    assert generator.collision_cfg == ParallelJawGraspCollisionCfg()
    assert generator.annotation_cfg == GraspAnnotationCfg()


def test_grasp_generator_rejects_unknown_models_and_removed_viser_port() -> None:
    """The integration keeps a closed model catalog and no interactive port."""
    with pytest.raises(ValueError, match="no parallel-jaw description"):
        _decode_grasp_generator(
            {
                "kind": "antipodal_parallel_jaw",
                "gripper": {"class_type": "missing_gripper"},
            },
            path="generator",
        )

    with pytest.raises(ValueError, match="unsupported fields.*viser_port"):
        _decode_grasp_generator(
            {
                "kind": "antipodal_parallel_jaw",
                "gripper": {"class_type": "DHPGI14080"},
                "viser_port": 11_801,
            },
            path="generator",
        )


def test_scene_shorthand_derives_native_ids_and_affordance_metadata() -> None:
    """Common scene identities need not be repeated in serialized bindings."""
    payload = deepcopy(_integration_payload("repeated_pick_place"))
    scene = payload["scene"]
    assert type(scene) is dict
    rigid_object = scene["rigid_objects"][0]
    grasp = rigid_object["affordances"][0]
    for field in ("simulation_uid", "default_grasp_affordance"):
        rigid_object.pop(field, None)
    for field in ("native_name", "revision"):
        grasp.pop(field, None)

    binding = _decode_configured_task_program_integration(
        payload
    ).registration.scene_binding

    assert binding.rigid_objects[0].simulation_uid == "cube"
    assert binding.rigid_objects[0].default_grasp_affordance is None
    assert binding.antipodal_grasps[0].native_name == "cube_grasp"
    assert binding.antipodal_grasps[0].revision == "1"
    assert binding.antipodal_grasps[0].object_id == "cube"


def _rigidized_articulation_payload() -> dict[str, object]:
    """Return an integration whose object is a locked native articulation."""
    payload = deepcopy(_integration_payload("repeated_pick_place"))
    scene = payload["scene"]
    assert type(scene) is dict
    scene["rigidized_articulations"] = [
        {
            "entity_id": "rubiks_cube",
            "simulation_uid": "cube_articulation",
            "locked_qpos": {"top_turn": 0.0},
            "dynamics": "dynamic",
            "semantic_type": "rubiks_cube",
            "affordances": [
                {
                    "kind": "antipodal_grasp",
                    "entity_id": "rubiks_cube_grasp",
                    "grasp_link": "lower_two_layers",
                }
            ],
        }
    ]
    return payload


def test_rigidized_articulation_scene_decodes_link_backed_grasp() -> None:
    binding = _decode_configured_task_program_integration(
        _rigidized_articulation_payload()
    ).registration.scene_binding

    assert dict(binding.rigidized_articulations[0].locked_qpos) == {"top_turn": 0.0}
    assert binding.rigidized_articulation_grasps[0].grasp_link == "lower_two_layers"


@pytest.mark.parametrize("collision_role", ("static", "dynamic"))
def test_rigidized_articulation_config_rejects_unavailable_collision_geometry(
    collision_role: str,
) -> None:
    """Configured articulation objects cannot claim a planner collision role."""
    payload = _rigidized_articulation_payload()
    payload["scene"]["rigidized_articulations"][0]["collision_role"] = collision_role

    with pytest.raises(ValueError, match="rigidized.*collision_role.*none"):
        _decode_configured_task_program_integration(payload)


def test_rigidized_articulation_requires_locked_qpos() -> None:
    payload = _rigidized_articulation_payload()
    root = payload["scene"]["rigidized_articulations"][0]
    root.pop("locked_qpos")

    with pytest.raises(ValueError, match="missing required fields.*locked_qpos"):
        _decode_configured_task_program_integration(payload)


@pytest.mark.parametrize(
    ("locked_qpos", "exception", "message"),
    [
        ({}, ValueError, "must not be empty"),
        ([], TypeError, "must be a mapping"),
        ({"top_turn": True}, TypeError, "finite number"),
        ({"top_turn": float("inf")}, ValueError, "must be finite"),
    ],
)
def test_rigidized_articulation_rejects_invalid_locked_qpos(
    locked_qpos: object,
    exception: type[Exception],
    message: str,
) -> None:
    payload = _rigidized_articulation_payload()
    payload["scene"]["rigidized_articulations"][0]["locked_qpos"] = locked_qpos

    with pytest.raises(exception, match=message):
        _decode_configured_task_program_integration(payload)


@pytest.mark.parametrize(
    "field_name",
    ("joint_position_tolerance", "link_transform_tolerance"),
)
def test_rigidized_articulation_rejects_unsafe_large_tolerance(
    field_name: str,
) -> None:
    payload = _rigidized_articulation_payload()
    root = payload["scene"]["rigidized_articulations"][0]
    root[field_name] = 10.0

    with pytest.raises(ValueError, match=f"{field_name}.*at most"):
        _decode_configured_task_program_integration(payload)


def test_rigidized_articulation_grasp_requires_grasp_link() -> None:
    payload = _rigidized_articulation_payload()
    grasp = payload["scene"]["rigidized_articulations"][0]["affordances"][0]
    grasp.pop("grasp_link")

    with pytest.raises(ValueError, match="missing required fields.*grasp_link"):
        _decode_configured_task_program_integration(payload)


@pytest.mark.parametrize("field_name", ("mesh_env_id", "internal_axis"))
def test_rigidized_articulation_grasp_rejects_rigid_object_fields(
    field_name: str,
) -> None:
    payload = _rigidized_articulation_payload()
    grasp = payload["scene"]["rigidized_articulations"][0]["affordances"][0]
    grasp[field_name] = 0 if field_name == "mesh_env_id" else [1.0, 0.0, 0.0]

    with pytest.raises(ValueError, match=f"unsupported fields.*{field_name}"):
        _decode_configured_task_program_integration(payload)


def test_rigid_object_grasp_rejects_grasp_link() -> None:
    payload = deepcopy(_integration_payload("repeated_pick_place"))
    grasp = payload["scene"]["rigid_objects"][0]["affordances"][0]
    grasp["grasp_link"] = "lower_two_layers"

    with pytest.raises(ValueError, match="unsupported fields.*grasp_link"):
        _decode_configured_task_program_integration(payload)


def test_rigidized_articulation_accepts_nested_placement_affordance() -> None:
    payload = _rigidized_articulation_payload()
    root = payload["scene"]["rigidized_articulations"][0]
    root["affordances"].append(
        {
            "kind": "support_surface",
            "entity_id": "rubiks_cube_top",
            "native_name": "top",
        }
    )

    binding = _decode_configured_task_program_integration(
        payload
    ).registration.scene_binding

    assert binding.support_surfaces[0].parent_id == "rubiks_cube"


def test_scene_rejects_flat_rigidized_articulation_grasps() -> None:
    payload = _rigidized_articulation_payload()
    payload["scene"]["rigidized_articulation_grasps"] = []

    with pytest.raises(
        ValueError,
        match="unsupported fields.*rigidized_articulation_grasps",
    ):
        _decode_configured_task_program_integration(payload)


def test_rigidized_articulation_rejects_unknown_root_field() -> None:
    payload = _rigidized_articulation_payload()
    payload["scene"]["rigidized_articulations"][0]["unexpected"] = True

    with pytest.raises(ValueError, match="unsupported fields.*unexpected"):
        _decode_configured_task_program_integration(payload)


def test_scene_entity_nesting_derives_all_affordance_parents() -> None:
    """Affordance ownership comes only from the containing scene entity."""
    payload = deepcopy(_integration_payload("repeated_pick_place"))
    scene = payload["scene"]
    assert type(scene) is dict
    rigid_object = scene["rigid_objects"][0]
    affordances = rigid_object["affordances"]
    affordances.extend(
        (
            {
                "entity_id": "cube_top",
                "kind": "support_surface",
                "native_name": "top",
            },
            {
                "entity_id": "cube_inside",
                "kind": "container",
                "native_name": "inside",
                "release_clearance": 0.12,
            },
        )
    )

    binding = _decode_configured_task_program_integration(
        payload
    ).registration.scene_binding

    assert binding.antipodal_grasps[0].object_id == "cube"
    assert binding.support_surfaces[0].parent_id == "cube"
    assert binding.containers[0].parent_id == "cube"
    assert binding.containers[0].release_clearance == pytest.approx(0.12)


def test_placement_affordances_can_belong_to_articulations_and_links() -> None:
    """Placement ownership supports every scene parent accepted by the registry."""
    payload = deepcopy(_integration_payload("repeated_pick_place"))
    scene = payload["scene"]
    assert type(scene) is dict
    scene["articulations"] = [
        {
            "entity_id": "fixture",
            "affordances": [
                {
                    "entity_id": "fixture_container",
                    "kind": "container",
                    "native_name": "interior",
                }
            ],
        }
    ]
    scene["links"] = [
        {
            "entity_id": "fixture_shelf",
            "articulation_id": "fixture",
            "native_link_name": "shelf",
            "affordances": [
                {
                    "entity_id": "shelf_surface",
                    "kind": "support_surface",
                    "native_name": "top",
                }
            ],
        }
    ]

    binding = _decode_configured_task_program_integration(
        payload
    ).registration.scene_binding

    assert binding.containers[0].parent_id == "fixture"
    assert binding.support_surfaces[0].parent_id == "fixture_shelf"


@pytest.mark.parametrize(
    "field_name",
    ("antipodal_grasps", "support_surfaces", "containers"),
)
def test_scene_rejects_flat_affordance_collections(field_name: str) -> None:
    """Configured scenes expose affordances only beneath their owner entity."""
    payload = deepcopy(_integration_payload("repeated_pick_place"))
    scene = payload["scene"]
    assert type(scene) is dict
    scene[field_name] = []

    with pytest.raises(ValueError, match=f"unsupported fields.*{field_name}"):
        _decode_configured_task_program_integration(payload)


@pytest.mark.parametrize("field_name", ("object_id", "parent_id"))
def test_nested_affordance_rejects_repeated_parent_fields(field_name: str) -> None:
    """A nested affordance cannot restate or redirect its structural parent."""
    payload = deepcopy(_integration_payload("repeated_pick_place"))
    scene = payload["scene"]
    assert type(scene) is dict
    rigid_object = scene["rigid_objects"][0]
    grasp = rigid_object["affordances"][0]
    grasp[field_name] = "cube"

    with pytest.raises(ValueError, match=f"unsupported fields.*{field_name}"):
        _decode_configured_task_program_integration(payload)


def test_nested_affordance_rejects_unknown_kind() -> None:
    """The configured affordance discriminator is a closed allowlist."""
    payload = deepcopy(_integration_payload("repeated_pick_place"))
    scene = payload["scene"]
    assert type(scene) is dict
    rigid_object = scene["rigid_objects"][0]
    rigid_object["affordances"][0]["kind"] = "suction_grasp"

    with pytest.raises(ValueError, match="kind must be one of"):
        _decode_configured_task_program_integration(payload)


def test_antipodal_grasp_rejects_non_object_owner() -> None:
    """Mesh-backed antipodal grasps belong only to rigid objects."""
    payload = deepcopy(_integration_payload("repeated_pick_place"))
    scene = payload["scene"]
    assert type(scene) is dict
    rigid_object = scene["rigid_objects"][0]
    affordances = rigid_object.pop("affordances")
    scene["articulations"] = [
        {
            "entity_id": "drawer",
            "affordances": affordances,
        }
    ]

    with pytest.raises(ValueError, match="only under a rigid object"):
        _decode_configured_task_program_integration(payload)


def test_official_generators_use_named_models_without_default_fields() -> None:
    """Reference configs expose only task-specific grasp-generator tuning."""
    forbidden = {"force_refresh", "viser_port"}
    for task_name in _TASKS:
        services = _integration_payload(task_name)["runtime_services"]
        generators = services["grasp_pose_generators"]
        for generator in generators.values():
            assert generator["gripper"]["model_id"] == "dh_pgi_140_80"
            assert forbidden.isdisjoint(generator)
            if task_name == "hand_over":
                assert generator["approach_direction_samples"] == 1
            else:
                assert "approach_direction_samples" not in generator


def test_open_drawer_trajectory_integration_selects_a_snapshot_target() -> None:
    """The showcase does not install dynamic-target recovery monitoring."""
    integration = _decode_configured_task_program_integration(
        _integration_payload("open_drawer")
    )
    factories = integration.registration.registered_semantic_lowerer_factories

    assert len(factories) == 1
    assert factories[0].target_pose_mode == "snapshot"


def test_integration_config_rejects_unknown_slide_target_pose_mode() -> None:
    """Configured lowerers accept only explicit live or snapshot targets."""
    payload = deepcopy(_integration_payload("open_drawer"))
    services = payload["runtime_services"]
    assert type(services) is dict
    lowerers = services["registered_semantic_lowerers"]
    assert type(lowerers) is list
    lowerer = lowerers[0]
    assert type(lowerer) is dict
    lowerer["target_pose_mode"] = "moving"

    with pytest.raises(ValueError, match="target_pose_mode"):
        _decode_configured_task_program_integration(payload)


def test_integration_config_rejects_unknown_fields_before_live_construction() -> None:
    """Misspelled or unsupported integration fields fail closed."""
    payload = _integration_payload("repeated_pick_place")
    payload["unexpected"] = True

    with pytest.raises(ValueError, match="unsupported fields.*unexpected"):
        _decode_configured_task_program_integration(payload)


def test_integration_config_rejects_removed_schema_version() -> None:
    """The integration declaration has no development-history version field."""
    payload = _integration_payload("repeated_pick_place")
    payload["schema_version"] = 1

    with pytest.raises(ValueError, match="unsupported fields.*schema_version"):
        _decode_configured_task_program_integration(payload)


def test_integration_registration_is_idempotent_for_the_same_config(
    registered_test_ids: list[str],
) -> None:
    """Loading the same config twice preserves its exact integration registration."""
    registered_test_ids.append(_TEST_ENV_ID)
    config = _gym_config("repeated_pick_place")
    config["id"] = _TEST_ENV_ID

    first_cfg = config_to_cfg(config, source_path=_config_path("repeated_pick_place"))
    first = REGISTERED_ENVS[_TEST_ENV_ID]
    second_cfg = config_to_cfg(
        deepcopy(config),
        source_path=_config_path("repeated_pick_place"),
    )

    assert REGISTERED_ENVS[_TEST_ENV_ID] is first
    assert first_cfg.task_program is not None
    assert second_cfg.task_program is not None


def test_invalid_config_does_not_leave_an_integration_registration(
    registered_test_ids: list[str],
) -> None:
    """Registration occurs only after program and environment parsing succeeds."""
    registered_test_ids.append(_TEST_ENV_ID)
    config = _gym_config("repeated_pick_place")
    config["id"] = _TEST_ENV_ID
    task_program = config["task_program"]
    assert type(task_program) is dict
    task_program["execution_policy"] = "missing-execution-policy.yaml"

    with pytest.raises(FileNotFoundError):
        config_to_cfg(config, source_path=_config_path("repeated_pick_place"))

    assert _TEST_ENV_ID not in REGISTERED_ENVS
    assert _TEST_ENV_ID not in gym_registry


def test_integration_registration_rejects_reusing_an_id_for_changed_config(
    registered_test_ids: list[str],
) -> None:
    """Changing integration data requires a distinct ID instead of silent override."""
    registered_test_ids.append(_TEST_ENV_ID)
    integration = _decode_configured_task_program_integration(
        _integration_payload("repeated_pick_place")
    )
    _register_configured_task_program_integration(
        _TEST_ENV_ID,
        integration,
        max_episode_steps=321,
    )
    changed_payload = deepcopy(_integration_payload("repeated_pick_place"))
    profile = changed_payload["robot_profile"]
    assert type(profile) is dict
    presets = profile["presets"]
    assert type(presets) is list
    preset = presets[0]
    assert type(preset) is dict
    motion = preset["motion"]
    assert type(motion) is dict
    motion["sample_count"] = 41
    changed_integration = _decode_configured_task_program_integration(changed_payload)

    with pytest.raises(ValueError, match="different environment or integration"):
        _register_configured_task_program_integration(
            _TEST_ENV_ID,
            changed_integration,
            max_episode_steps=321,
        )


def test_examples_have_no_importable_task_environment_modules() -> None:
    """Pure configuration-defined examples do not need Python task modules.

    ``repeated_pick_place`` also ships import-registered RLinf variants, so
    its task module is intentional even though the original Task Program
    deployments remain configuration-defined.
    """
    for task_name in ("open_drawer", "hand_over"):
        module_name = f"embodichain.extensions.tasks.manipulation.{task_name}"
        assert importlib.util.find_spec(module_name) is None


__all__: list[str] = []


@pytest.mark.parametrize("kind", ["release_safe_pick", "move_held_object_upright"])
def test_configured_services_reject_task_specific_e2_kinds(kind: str) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        _decode_registered_lowerer({"kind": kind, "routes": []}, path="lowerer")


@pytest.mark.parametrize("mode", ["auto", "zero"])
def test_motion_velocity_target_policy_decodes(mode: str) -> None:
    from embodichain.lab.task_program.integrations.configured import (
        _decode_motion_policy,
    )

    policy = _decode_motion_policy(
        {"sample_count": 40, "velocity_targets": mode}, path="motion"
    )
    assert policy.velocity_targets == mode
    assert policy.strategy == "ik_interp"


@pytest.mark.parametrize("mode", ["keep_old", "required"])
def test_motion_velocity_target_policy_rejects_unknown_mode(mode: str) -> None:
    from embodichain.lab.task_program.integrations.configured import (
        _decode_motion_policy,
    )

    with pytest.raises(ValueError, match="velocity_targets"):
        _decode_motion_policy(
            {"sample_count": 40, "velocity_targets": mode}, path="motion"
        )


def test_motion_limit_policy_decodes() -> None:
    from embodichain.lab.task_program.integrations.configured import (
        _decode_motion_policy,
    )

    policy = _decode_motion_policy(
        {
            "sample_count": 40,
            "velocity_limit": 0.2,
            "acceleration_limit": 0.5,
        },
        path="motion",
    )

    assert policy.velocity_limit == pytest.approx(0.2)
    assert policy.acceleration_limit == pytest.approx(0.5)


def test_motion_limit_policy_preserves_omitted_velocity_limit() -> None:
    from embodichain.lab.task_program.integrations.configured import (
        _decode_motion_policy,
    )

    policy = _decode_motion_policy(
        {"sample_count": 40, "acceleration_limit": 0.5},
        path="motion",
    )

    assert policy.velocity_limit is None


@pytest.mark.parametrize("field", ["velocity_limit", "acceleration_limit"])
@pytest.mark.parametrize("value", [0.0, -0.1, float("inf")])
def test_motion_limit_policy_rejects_nonpositive_or_nonfinite_values(
    field: str,
    value: float,
) -> None:
    from embodichain.lab.task_program.integrations.configured import (
        _decode_motion_policy,
    )

    with pytest.raises(ValueError, match=field):
        _decode_motion_policy(
            {"sample_count": 40, field: value},
            path="motion",
        )


def test_pour_dwell_duration_decodes() -> None:
    from embodichain.lab.task_program.integrations.configured import (
        _decode_skill_options,
    )

    options = _decode_skill_options(
        {"kind": "pour", "dwell_duration": 0.75},
        path="options",
    )

    assert isinstance(options, PourOptions)
    assert options.dwell_duration == pytest.approx(0.75)


def test_pour_rotation_duration_decodes() -> None:
    from embodichain.lab.task_program.integrations.configured import (
        _decode_skill_options,
    )

    options = _decode_skill_options(
        {"kind": "pour", "rotation_duration": 3.0},
        path="options",
    )
    assert isinstance(options, PourOptions)
    assert options.rotation_duration == pytest.approx(3.0)


@pytest.mark.parametrize("value", [0.0, -0.1, float("inf")])
def test_pour_rotation_duration_rejects_nonpositive_or_nonfinite_values(
    value: float,
) -> None:
    from embodichain.lab.task_program.integrations.configured import (
        _decode_skill_options,
    )

    with pytest.raises(ValueError, match="rotation_duration"):
        _decode_skill_options(
            {"kind": "pour", "rotation_duration": value},
            path="options",
        )


def test_configured_pour_target_lowers_live_geometry_and_is_closed() -> None:
    from embodichain.lab.task_program.integrations.configured import (
        _decode_registered_lowerer,
    )

    source = torch.eye(4)
    source[2, 3] = 0.07
    receiver = torch.eye(4)
    receiver[2, 3] = 0.04
    payload = {
        "kind": "pour",
        "object_id": "bottle",
        "target": {
            "receiver_id": "cup",
            "source_mouth_pose": source.flatten().tolist(),
            "receiver_mouth_pose": receiver.flatten().tolist(),
            "receiver_radius": 0.03,
            "mouth_radius": 0.01,
        },
    }
    factory = _decode_registered_lowerer(payload, path="lowerer")
    result = _PourLowerer("bottle", target=factory.target).lower(
        RegisteredSemanticCall(
            call_id="simulation.pour", arguments={"object": "bottle"}
        ),
        context=None,
        bound=None,
        option_template=PourOptions(),
    )
    assert result.goal.target.receiver_pose.entity_id == "cup"
    torch.testing.assert_close(result.goal.target.receiver_pose.relative_pose, receiver)
    torch.testing.assert_close(result.goal.target.source_mouth_pose, source)
    invalid = deepcopy(payload)
    invalid["target"]["world_bottle_pose"] = source.flatten().tolist()
    with pytest.raises(ValueError, match="unsupported fields"):
        _decode_registered_lowerer(invalid, path="lowerer")
    invalid = deepcopy(payload)
    invalid["target"]["receiver_id"] = "bottle"
    with pytest.raises(ValueError, match="distinct"):
        _decode_registered_lowerer(invalid, path="lowerer")


@pytest.mark.parametrize("value", [-0.1, float("inf")])
def test_pour_dwell_duration_rejects_negative_or_nonfinite_values(
    value: float,
) -> None:
    from embodichain.lab.task_program.integrations.configured import (
        _decode_skill_options,
    )

    with pytest.raises(ValueError, match="dwell_duration"):
        _decode_skill_options(
            {"kind": "pour", "dwell_duration": value},
            path="options",
        )


@pytest.mark.parametrize(
    ("variant", "arm_dof", "velocity"),
    [("dual_ur5", 6, 0.5), ("tianji_marvin", 7, 0.2)],
)
def test_configured_motion_budgets_reach_planner_options_and_metadata(
    variant: str, arm_dof: int, velocity: float
) -> None:
    """The qualified speed budget survives deployment decoding and reporting."""
    from embodichain.lab.task_program.runtime.results import _motion_policy_to_metadata

    deployment = _deployment_from_path(
        _CONFIG_DIRECTORY / "hand_over" / f"task.{variant}.yaml"
    )
    policy = deployment.integration.registration.robot_profile_binding.presets[
        0
    ].motion_policy
    options = policy.to_motion_gen_options(
        start_qpos=torch.zeros(1, arm_dof), control_part="left_arm"
    )
    assert options.velocity_limit == velocity
    assert options.acceleration_limit == 0.5
    metadata = _motion_policy_to_metadata(policy)
    assert metadata["velocity_limit"] == velocity
    assert metadata["acceleration_limit"] == 0.5


@pytest.mark.parametrize("field", ["velocity_limit", "acceleration_limit"])
@pytest.mark.parametrize("value", [0, -0.1, True, float("nan"), float("inf"), "fast"])
def test_configured_motion_budgets_reject_invalid_values(
    field: str, value: object
) -> None:
    from embodichain.lab.task_program.integrations.configured import (
        _decode_motion_policy,
    )

    with pytest.raises((TypeError, ValueError), match=field):
        _decode_motion_policy(
            {"strategy": "motion_gen", "sample_count": 140, field: value},
            path="motion",
        )


@pytest.mark.parametrize(
    ("task_name", "backend"),
    [
        ("rubiks_cube_pick_place", "default"),
        ("repeated_pick_place", "default"),
        ("repeated_pick_place", "newton"),
        ("open_drawer", "default"),
        ("open_drawer", "newton"),
        ("hand_over", "default"),
        ("pour_water", "default"),
        ("pour_water", "newton"),
    ],
)
def test_segmented_examples_preserve_overall_and_segment_instructions(
    task_name: str,
    backend: str,
    registered_test_ids: list[str],
) -> None:
    """Production composition retains both language levels for every backend."""
    from embodichain.lab.sim.cfg import DefaultPhysicsCfg, NewtonPhysicsCfg

    variant = (
        "cobotmagic.fluid"
        if task_name == "pour_water" and backend == "newton"
        else "cobotmagic"
    )
    path = (
        _tableware_config_path(task_name, variant=variant)
        if task_name in _TABLEWARE_TASKS
        else _config_path(task_name)
    )
    config = load_config(path)
    if backend in config["environment"]:
        config["environment"] = {"component": config["environment"][backend]}
    config["id"] = _TEST_ENV_ID
    registered_test_ids.append(_TEST_ENV_ID)
    cfg = config_to_cfg(config, source_path=path)
    assert isinstance(
        cfg.sim_cfg.physics_cfg,
        NewtonPhysicsCfg if backend == "newton" else DefaultPhysicsCfg,
    )
    assert cfg.task_program is not None
    overall = cfg.task_program.instruction
    assert "instruction" not in cfg.dataset.lerobot.params
    assert isinstance(overall, str) and overall.strip()
    assert overall != "unknown_task"

    physical = _physical_components(path, config)
    deployment = _load_configured_task_program_deployment(
        task_program=physical.config["task_program"],
        skill_profile=physical.embodiment_skill_profile,
        base_dir=path.parent,
        evaluation=physical.evaluation,
    )
    catalog = deployment.integration.registration.catalog
    program = load_task_program(
        deployment.program_path,
        integration=deployment.selection,
        validation_context=catalog,
    )
    compiled = catalog.preflight(program)
    assert compiled.instruction == overall
    segments = tuple(compiled.iter_segments())
    expected_names = {
        "rubiks_cube_pick_place": ["pick_rubiks_cube", "place_rubiks_cube"] * 3,
        "repeated_pick_place": ["pick_cube", "place_cube"] * 3,
        "open_drawer": ["open_drawer"],
        "hand_over": ["hand_over_can"],
        "pour_water": [
            "pick_bottle",
            "move_bottle_above_cup",
            "pour_water",
            "return_bottle",
        ],
    }
    assert [segment.name for segment in segments] == expected_names[task_name]
    if task_name == "pour_water":
        assert [len(segment.post_policies) for segment in segments] == [0, 0, 0, 2]
        assert [len(segment.validators) for segment in segments] == [1, 1, 0, 2]
    for segment in segments:
        assert isinstance(segment.instruction, str) and segment.instruction.strip()
        assert segment.instruction != overall


def test_trapezoidal_motion_options_reach_the_runtime_policy() -> None:
    payload = _integration_payload("repeated_pick_place")
    preset = payload["robot_profile"]["presets"][0]
    preset.pop("required_planner", None)
    preset["motion"] = {
        "strategy": "motion_gen",
        "sample_count": 120,
        "plan_opts": {
            "kind": "trapezoidal",
            "stop_at_waypoints": False,
            "blend_tolerance": 0.001,
            "collinearity_tolerance": 0.0001,
        },
    }
    integration = _decode_configured_task_program_integration(payload)
    decoded = integration.registration.robot_profile_binding.presets[0]
    options = decoded.motion_policy.to_motion_gen_options(
        start_qpos=torch.zeros(1, 6), control_part="arm", interpolation_dt=0.01
    )
    assert decoded.required_planner == "trapezoidal"
    assert isinstance(options.plan_opts, TrapezoidalPlanOptions)
    assert not options.plan_opts.stop_at_waypoints
    assert options.plan_opts.blend_tolerance == 0.001
    assert options.plan_opts.collinearity_tolerance == 0.0001
    assert options.plan_opts.sample_interval == options.sample_count == 120
    # Resolve robot speed caps and the planner acceleration default at planning time.
    assert options.plan_opts.constraints["velocity"] is None
    assert options.plan_opts.constraints["acceleration"] is None


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"kind": "unknown"}, ValueError, "kind"),
        ({"kind": "trapezoidal", "unknown": 1}, ValueError, "unsupported"),
        ({"kind": "trapezoidal", "stop_at_waypoints": "false"}, TypeError, "bool"),
        ({"kind": "trapezoidal", "blend_tolerance": True}, TypeError, "number"),
        ({"kind": "trapezoidal", "blend_tolerance": -0.1}, ValueError, "finite"),
        (
            {"kind": "trapezoidal", "blend_tolerance": float("nan")},
            ValueError,
            "finite",
        ),
        (
            {"kind": "trapezoidal", "blend_tolerance": float("inf")},
            ValueError,
            "finite",
        ),
        (
            {"kind": "trapezoidal", "blend_tolerance": 0.001},
            ValueError,
            "stop_at_waypoints",
        ),
        (
            {"kind": "trapezoidal", "collinearity_tolerance": 1.0},
            ValueError,
            "collinearity",
        ),
    ],
)
def test_trapezoidal_motion_options_reject_invalid_configuration(
    options: dict[str, object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        _decode_motion_policy(
            {"strategy": "motion_gen", "sample_count": 120, "plan_opts": options},
            path="motion",
        )


def test_trapezoidal_motion_options_require_backend_planning() -> None:
    with pytest.raises(ValueError, match="requires strategy='motion_gen'"):
        _decode_motion_policy(
            {"sample_count": 120, "plan_opts": {"kind": "trapezoidal"}}, path="motion"
        )
    payload = _integration_payload("repeated_pick_place")
    preset = payload["robot_profile"]["presets"][0]
    preset["required_planner"] = "toppra"
    preset["motion"] = {
        "strategy": "motion_gen",
        "sample_count": 120,
        "plan_opts": {"kind": "trapezoidal"},
    }
    with pytest.raises(ValueError, match="requires the trapezoidal planner"):
        _decode_configured_task_program_integration(payload)


@pytest.mark.parametrize(
    "limits",
    [
        {"velocity_limit": 0.05},
        {"acceleration_limit": 0.1},
        {"velocity_limit": 0.05, "acceleration_limit": 0.1},
    ],
)
def test_motion_limits_reach_explicit_blended_planner_options(
    limits: dict[str, float],
) -> None:
    """Configured scalar budgets still constrain explicitly selected blending."""
    policy = _decode_motion_policy(
        {
            "strategy": "motion_gen",
            "sample_count": 40,
            **limits,
            "plan_opts": {
                "kind": "trapezoidal",
                "stop_at_waypoints": False,
                "blend_tolerance": 0.001,
            },
        },
        path="motion",
    )
    options = policy.to_motion_gen_options(
        start_qpos=torch.zeros(1, 6), control_part="arm", interpolation_dt=0.01
    )
    assert isinstance(options.plan_opts, TrapezoidalPlanOptions)
    assert options.plan_opts.constraints["velocity"] == limits.get("velocity_limit")
    assert options.plan_opts.constraints["acceleration"] == limits.get(
        "acceleration_limit"
    )
    assert TrapezoidalPlanOptions().constraints["velocity"] is None
    assert TrapezoidalPlanOptions().constraints["acceleration"] is None


def test_configured_nominal_source_preflights_content_and_revision(tmp_path):
    import hashlib
    import numpy as np

    from embodichain.data_pipeline.real2sim import (
        JointSpec,
        PhaseAnnotation,
        Real2SimTrajectory,
        prepare_prototype,
    )
    from embodichain.lab.task_program.integrations.configured import (
        _decode_runtime_services,
    )

    source = Real2SimTrajectory(
        source_id="synthetic",
        source_revision="1",
        unit_id="pick",
        skill_id="pick_up",
        origin="synthetic_reference",
        joint_names=("arm",),
        joint_units=("rad",),
        qpos=np.zeros((6, 1)),
        timestamps=np.arange(6) * 0.02,
        time_unit="s",
        phases=(
            PhaseAnnotation("approach", 0, 2, "free", "object"),
            PhaseAnnotation("close", 2, 4, "contact", "object"),
            PhaseAnnotation("lift", 4, 6, "hold", "gravity"),
        ),
        object_pose=np.eye(4),
    )
    manifest = prepare_prototype(
        source,
        joints=(JointSpec("arm", "revolute"),),
        control_dt=0.02,
        directory=tmp_path / "prototype",
    )
    declaration = {
        "call_index": 0,
        "program_fingerprint": "a" * 64,
        "provider_id": "real2sim.prototype",
        "revision": "1",
        "prototype_manifest": str(manifest),
        "prototype_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "object_entity_id": "cube",
    }
    services = _decode_runtime_services({"nominal_motion_sources": [declaration]})
    assert services.nominal_motion_sources[0].call_index == 0
    refined = _decode_runtime_services(
        {
            "nominal_motion_sources": [
                {
                    **declaration,
                    "authority": "eef_pose",
                    "refinement": {
                        "max_translation_m": 0.015,
                        "project_pick_lift": True,
                    },
                }
            ]
        }
    )
    assert refined.nominal_motion_sources[0].refinement.max_translation_m == 0.015
    assert refined.nominal_motion_sources[0].refinement.project_pick_lift is True
    with pytest.raises(ValueError, match="eef_pose authority"):
        _decode_runtime_services(
            {"nominal_motion_sources": [{**declaration, "refinement": {}}]}
        )
    with pytest.raises(ValueError, match="unknown|unexpected|unsupported"):
        _decode_runtime_services(
            {
                "nominal_motion_sources": [
                    {
                        **declaration,
                        "authority": "eef_pose",
                        "refinement": {"silently_change_time": True},
                    }
                ]
            }
        )
    with pytest.raises(ValueError, match="unknown provider or revision"):
        _decode_runtime_services(
            {"nominal_motion_sources": [{**declaration, "revision": "2"}]}
        )
    with pytest.raises(ValueError, match="changed"):
        _decode_runtime_services(
            {"nominal_motion_sources": [{**declaration, "prototype_sha256": "b" * 64}]}
        )


@pytest.mark.parametrize("asset_backed", [False, True])
def test_real2sim_collection_profile_rejects_ambiguous_limits_and_recipes(
    tmp_path, monkeypatch, asset_backed
):
    import yaml
    from embodichain.lab.task_program.integrations.simulation.real2sim_collection import (
        load_real2sim_tabletop_profile,
    )

    payload = {
        "kind": "tabletop_box_v1",
        "scene_revision": "scene-v1",
        "object_uid": "cube",
        "target_uid": "platform",
        "object_entity_id": "cube",
        "target_entity_id": "platform",
        "base_link": "base",
        "finger_links": ["finger"],
        "finger_joints": ["finger_joint"],
        "closing_directions": [1],
        "velocity_limits": [1.0, 2.0],
        "velocity_limit_origin": "simulated",
        "acceleration_limits": [1.0, 2.0],
        "acceleration_limit_origin": "simulated",
        "layouts": [
            {"id": "baseline", "object_xyyaw": [0, 0, 0], "target_xyyaw": [0, 0, 0]}
        ],
        "recipes": ["nominal", "time_130"],
    }
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(payload))
    profile = load_real2sim_tabletop_profile(path)
    assert profile.recipes == ("nominal", "time_130")
    assert profile.layouts[0]["object_xyyaw"] == (0.0, 0.0, 0.0)
    assert profile.motion_headroom_fraction is None

    artifacts = {
        "original_recording": {"path": "original.h5", "sha256": "a" * 64},
        "source_evidence": {"path": "source.npz", "sha256": "b" * 64},
    }
    if asset_backed:
        from types import SimpleNamespace

        for item in artifacts.values():
            (tmp_path / item["path"]).write_text("fixture")
            item["path"] = {"asset": "DemoInputs", "path": item["path"]}
        monkeypatch.setattr(
            "embodichain.data.get_data_class",
            lambda _: lambda: SimpleNamespace(extract_dir=str(tmp_path)),
        )
    json_path = tmp_path / "profile.json"
    import json

    json_path.write_text(
        json.dumps(
            {
                **payload,
                "source_artifacts": {0: artifacts},
                "retime_phase_allowlist": {"place": ["approach"]},
            }
        )
    )
    decoded = load_real2sim_tabletop_profile(json_path)
    assert list(decoded.source_artifacts) == [0]
    assert decoded.source_artifacts[0]["original_recording"]["path"] == str(
        tmp_path / "original.h5"
    )
    assert decoded.retime_phase_allowlist == {"place": ("approach",)}
    for keys in ({"00": artifacts}, {0: artifacts, "0": artifacts}, {True: artifacts}):
        path.write_text(yaml.safe_dump({**payload, "source_artifacts": keys}))
        with pytest.raises(ValueError, match="call indices"):
            load_real2sim_tabletop_profile(path)

    path.write_text(yaml.safe_dump({**payload, "motion_headroom_fraction": 0.95}))
    assert load_real2sim_tabletop_profile(path).motion_headroom_fraction == 0.95
    for invalid in (True, 0, 1):
        path.write_text(
            yaml.safe_dump({**payload, "motion_headroom_fraction": invalid})
        )
        with pytest.raises(ValueError, match="motion_headroom_fraction"):
            load_real2sim_tabletop_profile(path)

    path.write_text(yaml.safe_dump({**payload, "acceleration_limits": [True, 2.0]}))
    with pytest.raises(ValueError, match="cannot be booleans"):
        load_real2sim_tabletop_profile(path)
    path.write_text(yaml.safe_dump({**payload, "recipes": ["nominal", "nominal"]}))
    with pytest.raises(ValueError, match="duplicate"):
        load_real2sim_tabletop_profile(path)
    path.write_text(yaml.safe_dump({**payload, "unexpected": 1}))
    with pytest.raises(ValueError, match="unknown Real2Sim profile field"):
        load_real2sim_tabletop_profile(path)


@pytest.mark.parametrize("relative", [False, True])
def test_routed_transport_is_declared_owned_and_lowered_without_live_reads(relative):
    from types import SimpleNamespace
    from embodichain.lab.task_program.semantics import (
        SceneEntityRegistration,
        SceneRegistry,
        SemanticEffectKind,
    )
    from embodichain.lab.task_program.integrations.simulation.transport import (
        RoutedMoveHeldObjectLowererFactory,
    )

    pose = (
        {
            "kind": "scene_entity",
            "entity_id": "cup",
            "relative_pose": torch.eye(4).reshape(-1).tolist(),
            "world_orientation": torch.eye(3).reshape(-1).tolist(),
        }
        if relative
        else {
            "kind": "pose",
            "position": [0.1, 0.2, 0.3],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 2.0],
        }
    )
    raw = {
        "kind": "move_held_object",
        "routes": [{"object_id": "bottle", "target_id": "destination", "pose": pose}],
    }
    payload = _tableware_integration_payload("pour_water")
    lowerers = payload["runtime_services"]["registered_semantic_lowerers"]
    index = next(
        i for i, item in enumerate(lowerers) if item["kind"] == "move_held_object"
    )
    lowerers[index] = raw
    configured = _decode_configured_task_program_integration(payload)
    factory = next(
        f
        for f in configured.registration.registered_semantic_lowerer_factories
        if f.call_id == "simulation.move_held_object"
    )
    assert type(factory) is RoutedMoveHeldObjectLowererFactory
    fingerprint = configured.registration.fingerprint_payload()
    raw["routes"][0]["object_id"] = "mutated"
    if relative:
        pose["relative_pose"][3] = 99.0
    else:
        pose["position"][0] = 99.0
    assert configured.registration.fingerprint_payload() == fingerprint
    robot = object()
    registry = SceneRegistry(
        [
            SceneEntityRegistration(
                SceneObjectRef(name),
                state_provider=SimpleNamespace(
                    observe=lambda **kwargs: pytest.fail("lowering read live state")
                ),
            )
            for name in ("bottle", "cup")
        ]
    )
    lowerer = factory.create(
        simulation=None,
        robot=robot,
        scene_registry=registry,
        engine=SimpleNamespace(robot=robot),
    )
    other = factory.create(
        simulation=None,
        robot=robot,
        scene_registry=registry,
        engine=SimpleNamespace(robot=robot),
    )
    assert other is not lowerer
    arguments = {"target": "destination", "object": "bottle"}
    if relative:
        arguments["reference"] = "cup"
    call = RegisteredSemanticCall(call_id=factory.call_id, arguments=arguments)
    lowered = lowerer.lower(
        call, context=None, bound=None, option_template=MoveHeldObjectOptions()
    )
    assert lowered.registered_effect.effect_kind is SemanticEffectKind.ATTACH
    assert lowered.registered_effect.held_objects[0].object_id == "bottle"
    target = lowered.goal.object_target_pose
    if relative:
        assert target.entity_id == "cup"
        torch.testing.assert_close(target.relative_pose, torch.eye(4))
        torch.testing.assert_close(target.world_orientation, torch.eye(3))
    else:
        torch.testing.assert_close(target[:3, 3], torch.tensor([0.1, 0.2, 0.3]))
        torch.testing.assert_close(target[:3, :3], torch.eye(3))
    lookahead = lowerer.pick_lookahead_targets(
        call, picked_object=SceneObjectRef("bottle"), bound=None, previous_target=None
    )
    assert len(lookahead) == 1
    assert (
        lowerer.pick_lookahead_targets(
            call, picked_object=SceneObjectRef("cup"), bound=None, previous_target=None
        )
        is None
    )
    target_matrix = target.relative_pose if relative else target
    target_matrix.fill_(99)
    again = lowerer.lower(
        call, context=None, bound=None, option_template=MoveHeldObjectOptions()
    ).goal.object_target_pose
    assert not torch.equal(again.relative_pose if relative else again, target_matrix)
    with pytest.raises(ValueError, match="object-target route"):
        lowerer.lower(
            RegisteredSemanticCall(
                call_id=factory.call_id,
                arguments={"target": "destination", "object": "cup"},
            ),
            context=None,
            bound=None,
            option_template=MoveHeldObjectOptions(),
        )


@pytest.mark.parametrize(
    "damage", ["mixed", "duplicate", "unknown_pose_field", "nonrigid"]
)
def test_routed_transport_rejects_ambiguous_or_invalid_declarations(damage):
    route = {
        "object_id": "bottle",
        "target_id": "destination",
        "pose": {
            "kind": "scene_entity",
            "entity_id": "cup",
            "relative_pose": torch.eye(4).reshape(-1).tolist(),
        },
    }
    raw = {"kind": "move_held_object", "routes": [route]}
    if damage == "mixed":
        raw["target_id"] = "legacy"
    elif damage == "duplicate":
        raw["routes"].append(deepcopy(route))
    elif damage == "unknown_pose_field":
        route["pose"]["planner"] = "arbitrary"
    else:
        route["pose"]["relative_pose"][0] = 2.0
    with pytest.raises((TypeError, ValueError)):
        _decode_registered_lowerer(raw, path="lowerer")


@pytest.mark.parametrize("missing", ["object", "reference"])
def test_routed_transport_missing_entities_reject_before_runtime_assembly(missing):
    payload = _tableware_integration_payload("pour_water")
    routes = [
        {
            "object_id": "missing" if missing == "object" else "bottle",
            "target_id": "destination",
            "pose": {
                "kind": "scene_entity",
                "entity_id": "missing" if missing == "reference" else "cup",
            },
        }
    ]
    lowerers = payload["runtime_services"]["registered_semantic_lowerers"]
    index = next(
        i for i, item in enumerate(lowerers) if item["kind"] == "move_held_object"
    )
    lowerers[index] = {"kind": "move_held_object", "routes": routes}
    with pytest.raises(ValueError, match="missing"):
        _decode_configured_task_program_integration(payload)


@pytest.mark.parametrize("value", [(True,) * 16, ("invalid",) * 16])
def test_public_scene_target_rejects_non_numeric_matrix_with_type_error(value):
    from embodichain.lab.task_program.integrations.simulation.targets import (
        SceneEntityTarget,
    )

    with pytest.raises(TypeError, match="relative_pose.*sixteen|relative_pose.*16"):
        SceneEntityTarget("cup", relative_pose=value)


def test_configured_settle_table_is_closed_owned_and_uses_the_standard_registration():
    from embodichain.lab.task_program.integrations.simulation.stability import (
        SimulationStabilityConditionCfg,
    )
    from embodichain.lab.task_program.integrations.simulation.policies import (
        SimulationSettleMonitorCfg,
    )
    from embodichain.lab.task_program.integrations.catalog import (
        IntegrationFingerprintMismatch,
    )
    from embodichain.lab.task_program import WaitStablePostCfg

    payload = _integration_payload("repeated_pick_place")
    payload.setdefault("runtime_services", {})["settle_presets"] = {
        "position_check": {
            "kind": "placement",
            "entity": "cube",
            "target_position": [0.5, 0.0, 0.1],
            "duration": 0.08,
            "timeout": 0.4,
        },
        "pose_speed": {"measurement": "pose_delta", "min_steps": 1},
    }
    value = _decode_configured_task_program_integration(payload)
    presets = value.registration.settle_presets
    assert type(presets["position_check"]) is SimulationStabilityConditionCfg
    assert type(presets["pose_speed"]) is SimulationSettleMonitorCfg
    assert set(value.registration.catalog.settle_preset_ids) == set(presets)
    value.registration.catalog.validate_post_policy(
        WaitStablePostCfg(entity="cube", preset="position_check"), path=("post",)
    )
    payload["runtime_services"]["settle_presets"]["position_check"]["target_position"][
        0
    ] = 2.0
    assert presets["position_check"].target_position == (0.5, 0.0, 0.1)
    presets["position_check"].duration = 0.16
    with pytest.raises(IntegrationFingerprintMismatch):
        value.registration.assert_unchanged()


@pytest.mark.parametrize(
    "change",
    ["unknown_field", "missing_sensor", "unbound_reference", "unknown_measurement"],
)
def test_configured_stability_rejects_unsupported_combinations_before_runtime(change):
    payload = _integration_payload("repeated_pick_place")
    cfg = {"kind": "placement", "entity": "cube", "target_position": [0.0, 0.0, 0.0]}
    if change == "unknown_field":
        cfg["constraints"] = {}
    elif change == "missing_sensor":
        cfg = {"kind": "supported_region", "entity": "cube", "reference": "cube"}
    elif change == "unbound_reference":
        cfg = {
            "kind": "supported_region",
            "entity": "cube",
            "reference": "missing_link",
            "support_sensor": {"uid": "contacts"},
        }
    else:
        cfg = {"measurement": "auto_by_task_name"}
    payload.setdefault("runtime_services", {})["settle_presets"] = {"check": cfg}
    with pytest.raises((TypeError, ValueError)):
        _decode_configured_task_program_integration(payload)


def test_settle_component_ownership_is_disjoint_without_a_second_constraint_table():
    from embodichain.lab.task_program.integrations._configured_composition import (
        _merge_runtime_services,
    )

    monitor = {"measurement": "pose_delta"}
    condition = {"kind": "upright", "entity": "cube", "local_axis": [0.0, 0.0, 1.0]}
    value = _merge_runtime_services(
        {"settle_presets": {"slow": monitor}},
        {"settle_presets": {"upright": condition}},
    )
    assert set(value["settle_presets"]) == {"slow", "upright"}
    condition["local_axis"][2] = 5.0
    assert value["settle_presets"]["upright"]["local_axis"] == [0.0, 0.0, 1.0]
    with pytest.raises(ValueError, match="Duplicate settle-preset"):
        _merge_runtime_services(
            {"settle_presets": {"same": monitor}}, {"settle_presets": {"same": monitor}}
        )
    with pytest.raises(ValueError):
        _merge_runtime_services({}, {"constraints": {}})


def test_condition_snapshot_is_idempotent_and_plain_matching_data_has_no_sensor_object():
    from embodichain.lab.task_program.integrations.simulation.stability import (
        SimulationStabilityConditionCfg,
        SupportSensorDeclarationCfg,
    )

    cfg = SimulationStabilityConditionCfg(
        entity="cube",
        kind="stack",
        reference="table",
        local_axis=(1.0, 1.0, 1.0),
        reference_axis=(0.0, 0.0, 1.0),
        reference_half_extents=(0.1, 0.1),
        support_sensor=SupportSensorDeclarationCfg(uid="support"),
    )
    owned = cfg.snapshot()
    assert owned.to_dict() == owned.snapshot().to_dict()
    cfg.support_sensor.uid = "changed"
    assert owned.support_sensor.uid == "support"
    plain = owned.to_condition_dict()
    assert "support_sensor" not in plain
    assert plain["kind"] == "stack"
    owned.local_axis = (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="zero"):
        owned.snapshot()


def test_generic_planning_budget_decodes_without_source_recovery_factories():
    from embodichain.lab.task_program.integrations.configured import (
        _decode_recovery_policy,
    )
    from embodichain.lab.sim.atomic_skills import PlanningBudget

    config = dict(
        max_replans=0,
        max_skill_retries=0,
        planning_budget={"wall_seconds": 0.25},
        retry_all_failed_plans=False,
    )
    policy = _decode_recovery_policy(config, path="recovery")
    assert policy.planning_budget == PlanningBudget(0.25)
    assert policy.retry_all_failed_plans is False
    with pytest.raises(ValueError, match="planning_recovery"):
        _decode_recovery_policy(
            {**config, "planning_recovery": {"kind": "not_installed"}}, path="recovery"
        )


def test_configured_joint_stability_owns_target_and_requires_articulation():
    from embodichain.lab.task_program.integrations.simulation.stability import (
        SimulationJointStabilityConditionCfg,
    )
    from embodichain.lab.task_program.integrations.catalog import (
        IntegrationFingerprintMismatch,
    )
    from embodichain.lab.task_program import WaitStablePostCfg

    payload = _integration_payload("open_drawer")
    declaration = {
        "kind": "joint_position_and_stability",
        "entity": "drawer",
        "joint": "cabinet_to_drawer",
        "target": 0.1,
        "tolerance": 0.03,
    }
    payload.setdefault("runtime_services", {})["settle_presets"] = {
        "retained": declaration,
    }
    value = _decode_configured_task_program_integration(payload)
    cfg = value.registration.settle_presets["retained"]
    assert type(cfg) is SimulationJointStabilityConditionCfg
    assert (cfg.duration, cfg.timeout, cfg.position_drift) == (1.0, 5.0, 0.001)
    value.registration.catalog.validate_post_policy(
        WaitStablePostCfg(entity="drawer", preset="retained"), path=("post",)
    )
    declaration["target"] = 0.2
    assert cfg.target == 0.1
    cfg.target = 0.3
    with pytest.raises(IntegrationFingerprintMismatch):
        value.registration.assert_unchanged()
    declaration["entity"] = "drawer_handle"
    with pytest.raises(ValueError, match="explicit articulation binding"):
        _decode_configured_task_program_integration(payload)


@pytest.mark.parametrize("change", ["missing_tolerance", "unknown_field", "bad_window"])
def test_configured_joint_stability_rejects_incomplete_policy(change):
    payload = _integration_payload("open_drawer")
    declaration = {
        "kind": "joint_position_and_stability",
        "entity": "drawer",
        "joint": "cabinet_to_drawer",
        "target": 0.1,
        "tolerance": 0.03,
    }
    if change == "missing_tolerance":
        del declaration["tolerance"]
    elif change == "unknown_field":
        declaration["infer_target"] = True
    else:
        declaration["timeout"] = 0.5
    payload.setdefault("runtime_services", {})["settle_presets"] = {
        "retained": declaration,
    }
    with pytest.raises((TypeError, ValueError)):
        _decode_configured_task_program_integration(payload)


@pytest.mark.parametrize(
    "changes",
    [
        {"invalid_observation_policy": "ignore"},
        {"max_observation_samples": 1},
        {"max_observation_samples": True},
    ],
)
def test_joint_window_configuration_rejects_unknown_runtime_modes(changes):
    payload = _integration_payload("open_drawer")
    declaration = dict(
        kind="joint_position_and_stability",
        entity="drawer",
        joint="cabinet_to_drawer",
        target=0.1,
        tolerance=0.03,
        **changes,
    )
    payload.setdefault("runtime_services", {})["settle_presets"] = {
        "retained": declaration
    }
    with pytest.raises((ValueError, TypeError)):
        _decode_configured_task_program_integration(payload)


def test_joint_window_runtime_settings_do_not_redefine_normative_condition_data():
    from embodichain.lab.task_program.integrations.simulation.stability import (
        SimulationJointStabilityConditionCfg,
    )

    baseline = SimulationJointStabilityConditionCfg(
        entity="drawer", joint="cabinet_to_drawer", target=0.1, tolerance=0.03
    )
    changed = baseline.snapshot()
    changed.invalid_observation_policy = "isolate_rows"
    changed.max_observation_samples = 128
    assert baseline.to_condition_dict() == changed.to_condition_dict()
    payload = _integration_payload("open_drawer")
    payload.setdefault("runtime_services", {})["settle_presets"] = {
        "retained": dict(kind="joint_position_and_stability", **baseline.to_dict())
    }
    first = _decode_configured_task_program_integration(payload).registration
    payload["runtime_services"]["settle_presets"]["retained"] = dict(
        kind="joint_position_and_stability", **changed.to_dict()
    )
    second = _decode_configured_task_program_integration(payload).registration
    assert first.fingerprint != second.fingerprint


def test_segment_motion_policy_is_closed_forwarded_and_reported_separately():
    from embodichain.lab.task_program.integrations.configured import (
        _decode_motion_policy,
    )
    from embodichain.lab.task_program.runtime.results import _motion_policy_to_metadata

    declaration = {
        "sample_count": 140,
        "interpolation_mode": "fixed_grid",
        "ik_seed_mode": "sequential",
        "acceleration_limit": None,
        "sample_count_retries": [260, 320],
        "segment_sample_count_retries": [260, 320],
        "segment_continuous_ik_recovery": True,
    }
    policy = _decode_motion_policy(declaration, path="motion")
    options = policy.to_motion_gen_options(
        start_qpos=torch.zeros(1, 3),
        control_part="arm",
        interpolation_dt=0.04,
        cartesian_keyframes=True,
    )
    assert (
        options.segment_sample_count_retries == (260, 320)
        and options.segment_continuous_ik_recovery
    )
    report = _motion_policy_to_metadata(policy)
    assert report["sample_count_retries"] == [260, 320] and report[
        "segment_sample_count_retries"
    ] == [260, 320]
    assert report["segment_continuous_ik_recovery"] is True
    for invalid in (
        {"segment_sample_count_retries": [320, 260]},
        {"segment_continuous_ik_recovery": 1},
        {"strategy": "motion_gen"},
    ):
        with pytest.raises((TypeError, ValueError)):
            _decode_motion_policy({**declaration, **invalid}, path="motion")


def test_final_velocity_rejection_representation_is_explicit_and_default_identity_stable():
    from embodichain.lab.task_program.integrations.configured import (
        _decode_motion_policy,
    )
    from embodichain.lab.task_program.integrations.catalog import _canonical_value
    from embodichain.lab.sim.atomic_skills import MotionPolicy

    assert "final_velocity_rejection" not in _canonical_value(MotionPolicy())["fields"]
    selected = _decode_motion_policy(
        {
            "sample_count": 50,
            "require_final_velocity": True,
            "final_velocity_rejection": "mask_only",
        },
        path="motion",
    )
    assert (
        selected.final_velocity_rejection == "mask_only"
        and selected.require_final_velocity
    )
    assert (
        _canonical_value(selected)["fields"]["final_velocity_rejection"] == "mask_only"
    )
    with pytest.raises((TypeError, ValueError)):
        _decode_motion_policy(
            {"sample_count": 50, "final_velocity_rejection": "unknown"}, path="motion"
        )


def test_physical_component_snapshot_matches_files_without_component_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from embodichain.lab.gym.utils import _component_composition as composition
    from embodichain.utils.config_paths import resolve_config_path

    path = _config_path("hand_over")
    config = _gym_config("hand_over")
    expected = resolve_gym_components(config, base_dir=path.parent)
    binding = _deployment_from_path(path).scene_binding
    selected = deepcopy(config)
    sources = {}
    from embodichain.utils.config_paths import resolve_component_path

    for owner in ("environment", "embodiment", "scene"):
        if owner not in selected:
            continue
        declaration = selected[owner]
        if isinstance(declaration, str):
            reference = declaration
            declaration = {"component": declaration}
        else:
            reference = declaration.get("component", declaration.get("default"))
            if isinstance(reference, dict):
                reference = reference["component"]
        if owner == "embodiment":
            component = resolve_component_path(
                reference, category="embodiments", base_dir=path.parent
            ).resolve()
        else:
            component = resolve_config_path(reference, base_dir=path.parent).resolve()
        sources[str(component)] = load_config(component)
        selected[owner] = {"component": str(component)}
        if "overrides" in declaration:
            selected[owner]["overrides"] = deepcopy(declaration["overrides"])
    original = deepcopy(sources)
    physical_only = deepcopy(selected)
    physical_only.pop("task_program")
    expected_cfg = config_to_cfg(physical_only, source_path=path)

    def forbidden(*args, **kwargs):
        raise AssertionError("Snapshot parsing reopened a component file")

    monkeypatch.setattr(composition, "load_config", forbidden)
    monkeypatch.setattr(composition, "resolve_config_path", forbidden)
    actual = resolve_gym_components(
        selected, base_dir=path.parent, component_sources=sources
    )
    assert actual == expected
    actual_cfg = config_to_cfg(
        physical_only, source_path=path, component_sources=sources
    )
    import numpy as np

    np.testing.assert_equal(actual_cfg.to_dict(), expected_cfg.to_dict())
    actual.validate_scene_bindings(binding)
    with pytest.raises(ValueError, match="not declared"):
        actual.validate_scene_bindings(
            {"rigid_objects": [{"entity_id": "missing_native_root"}]}
        )
    assert sources == original
    sources[next(iter(sources))].clear()
    assert actual == expected
    missing = dict(original)
    missing.pop(next(iter(missing)))
    with pytest.raises(ValueError, match="absent from"):
        resolve_gym_components(
            selected, base_dir=path.parent, component_sources=missing
        )
    duplicate = deepcopy(selected)
    duplicate["robot"] = {"uid": "duplicate_owner"}
    with pytest.raises(ValueError, match="owns robot"):
        resolve_gym_components(
            duplicate, base_dir=path.parent, component_sources=original
        )


@pytest.mark.parametrize("inline", [False, True])
def test_demo_skill_registered_calls_and_occurrence_sources_are_content_pinned(
    tmp_path,
    inline,
):
    import numpy as np
    from embodichain.data_pipeline.real2sim import (
        RobotDemonstration,
        DemoSkillSpec,
        DemoSkillPhase,
        DemoSkillConstraint,
        JointSpec,
        build_demo_skill,
        save_demo_skill,
    )
    from embodichain.lab.task_program.integrations.configured import (
        _decode_runtime_services,
    )
    from embodichain.lab.sim.atomic_skills import ExecuteDemoSkill, SkillOptions

    artifact = build_demo_skill(
        RobotDemonstration(
            "teleop",
            "1",
            "specialized",
            ("a",),
            ("rad",),
            np.zeros((6, 1)),
            np.arange(6) * 0.02,
            "s",
            "a" * 64,
            "b" * 64,
        ),
        DemoSkillSpec(
            asset_id="task.contour",
            instruction="Trace contour",
            phases=(DemoSkillPhase("continuous", 0, 6),),
            constraints=(DemoSkillConstraint("done", "metric", "terminal"),),
        ),
        joints=(JointSpec("a", "revolute"),),
        control_dt=0.02,
    )
    manifest = save_demo_skill(artifact, tmp_path / "skill")
    declaration = {
        "kind": "demo_skill",
        "call_id": "task.contour",
        "asset_manifest": str(manifest),
        "asset_sha256": artifact.content_sha256,
    }
    source = {
        "provider_id": "demo_skill",
        "revision": "1",
        "call_index": 1,
        "program_fingerprint": "c" * 64,
        "call_id": "task.contour",
        "asset_manifest": str(manifest),
        "asset_sha256": artifact.content_sha256,
    }
    # File integrations resolve assets from the component directory; inline
    # integrations resolve them from their owning deployment directory.
    config_path = _config_path("repeated_pick_place")
    program, task, policy = _resolve_task_program_components(
        _gym_config("repeated_pick_place")["task_program"], base_dir=config_path.parent
    )
    from embodichain.utils.utility import save_config

    save_config(tmp_path / "policy.yaml", policy)
    relative_manifest = (
        "skill/demo_skill.json" if inline else "../skill/demo_skill.json"
    )
    task["runtime_services"] = {
        "registered_semantic_lowerers": [
            {**declaration, "asset_manifest": relative_manifest}
        ],
        "nominal_motion_sources": [{**source, "asset_manifest": relative_manifest}],
    }
    original_task = deepcopy(task)
    if inline:
        selected = {"inline": task}
    else:
        components = tmp_path / "components"
        components.mkdir()
        save_config(components / "integration.yaml", task)
        selected = "components/integration.yaml"
    _, resolved_task, _ = _resolve_task_program_components(
        {
            "program": str(program),
            "integration": selected,
            "execution_policy": "policy.yaml",
        },
        base_dir=tmp_path,
    )
    assert task == original_task
    resolved = resolved_task["runtime_services"]
    assert resolved["registered_semantic_lowerers"][0]["asset_manifest"] == str(
        manifest
    )
    assert resolved["nominal_motion_sources"][0]["asset_manifest"] == str(manifest)
    services = _decode_runtime_services(resolved)
    factory = services.registered_semantic_lowerers[0]
    assert factory.call_id == "task.contour"
    assert factory.target_descriptor == ExecuteDemoSkill.descriptor()
    assert (
        type(_decode_skill_options({"kind": "execute_demo_skill"}, path="options"))
        is SkillOptions
    )
    payload = _integration_payload("repeated_pick_place")
    payload.setdefault("runtime_services", {})["registered_semantic_lowerers"] = [
        declaration
    ]
    integration = _decode_configured_task_program_integration(payload)
    assert "task.contour" in integration.registration.catalog.call_catalog.descriptors
    assert services.nominal_motion_sources[0].call_index == 1
    with pytest.raises(ValueError, match="unsupported fields|unknown|requires kind"):
        _decode_runtime_services(
            {
                "registered_semantic_lowerers": [
                    {**declaration, "class_type": "arbitrary"}
                ]
            }
        )
    with pytest.raises(ValueError, match="digest|changed"):
        _decode_runtime_services(
            {"nominal_motion_sources": [{**source, "asset_sha256": "e" * 64}]}
        )

    # Named registration binds each expanded occurrence automatically.
    selected_program = {
        "program_id": task["program_id"],
        "targets": {},
        "program": {
            "repeat": {
                "count": 2,
                "body": [{"demo_skill": {"skill": "trace", "roles": {}}}],
            }
        },
    }
    named_task = deepcopy(task)
    named_task["runtime_services"] = {
        "demo_skills": {
            "trace": {
                "call_id": declaration["call_id"],
                "asset_manifest": "skill/demo_skill.json",
                "asset_sha256": artifact.content_sha256,
                "contact_sensor_uid": "contacts",
                "tcp_contact_links": ["left_pad", "right_pad"],
            }
        }
    }
    physical = _physical_components(config_path, _gym_config("repeated_pick_place"))
    named_profile = deepcopy(physical.embodiment_skill_profile)
    named_profile["resources"][0]["endpoints"][0]["capabilities"].append(
        "motion.joint_position"
    )
    selectors = {
        "program": {"inline": selected_program},
        "integration": {"inline": named_task},
        "execution_policy": "policy.yaml",
    }
    deployment = load_configured_task_program_deployment(
        task_program=selectors,
        skill_profile=named_profile,
        base_dir=tmp_path,
    )
    bound_sources = deployment.integration.adapter_factory.nominal_motion_sources
    assert [item.call_index for item in bound_sources] == [0, 1]
    assert all(
        item.tcp_contact_links == ("left_pad", "right_pad") for item in bound_sources
    )
    assert len({item.program_fingerprint for item in bound_sources}) == 1
    assert all(item.asset_sha256 == artifact.content_sha256 for item in bound_sources)
    assert all(item.asset_manifest == str(manifest) for item in bound_sources)
    catalog = deployment.integration.registration.catalog
    assert catalog.demo_skill_calls == {"trace": declaration["call_id"]}
    assert (
        catalog.semantic_planning_catalog()["calls"][declaration["call_id"]]["required"]
        == {}
    )
    assert "demo_skills" in named_task["runtime_services"]
    selected_program["program"]["repeat"]["count"] = 3
    second = load_configured_task_program_deployment(
        task_program=selectors,
        skill_profile=named_profile,
        base_dir=tmp_path,
    )
    assert [
        item.call_index
        for item in second.integration.adapter_factory.nominal_motion_sources
    ] == [0, 1, 2]
    named_task["runtime_services"]["nominal_motion_sources"] = [
        {
            **source,
            "call_index": 0,
            "program_fingerprint": bound_sources[0].program_fingerprint,
        }
    ]
    with pytest.raises(ValueError, match="both automatic and explicit"):
        load_configured_task_program_deployment(
            task_program=selectors,
            skill_profile=named_profile,
            base_dir=tmp_path,
        )


@pytest.mark.parametrize("legacy", [False, True])
def test_recovery_policy_migration_normalizes_field_names(legacy: bool) -> None:
    retry_key = "max_action_retries" if legacy else "max_skill_retries"
    timeout_key = "action_timeout" if legacy else "skill_timeout"
    policy = _decode_recovery_policy(
        {"max_replans": 1, retry_key: 4, timeout_key: 12.5}, path="recovery"
    )
    assert policy.max_replans == 1
    assert policy.max_skill_retries == 4
    assert policy.skill_timeout == 12.5


@pytest.mark.parametrize(
    "legacy, canonical",
    [("max_action_retries", "max_skill_retries"), ("action_timeout", "skill_timeout")],
)
def test_recovery_policy_rejects_mixed_migration_names(
    legacy: str, canonical: str
) -> None:
    config = {"max_replans": 1, "max_skill_retries": 0, legacy: 2, canonical: 2}
    with pytest.raises(ValueError, match="cannot specify both"):
        _decode_recovery_policy(config, path="recovery")


def test_legacy_skill_options_key_decodes_without_mutating_input() -> None:
    payload = _integration_payload("repeated_pick_place")["robot_profile"]["presets"][0]
    payload["action_options"] = payload.pop("skill_options")
    preset = _decode_policy_preset(payload, path="preset")
    assert isinstance(preset.skill_option_template("pick"), PickUpOptions)
    assert "action_options" in payload
    assert "skill_options" not in payload


def test_skill_options_migration_rejects_both_config_keys() -> None:
    payload = _integration_payload("repeated_pick_place")["robot_profile"]["presets"][0]
    payload["action_options"] = payload["skill_options"]
    with pytest.raises(ValueError, match="cannot specify both"):
        _decode_policy_preset(payload, path="preset")


@pytest.mark.parametrize("mixed", [False, True])
def test_component_composition_normalizes_legacy_skill_options(mixed: bool) -> None:
    path = _config_path("repeated_pick_place")
    physical = _physical_components(path, _gym_config("repeated_pick_place"))
    _, task, policy = _resolve_task_program_components(
        physical.config["task_program"], base_dir=path.parent
    )
    task = deepcopy(task)
    profile = task.setdefault("profile", {})
    profile.setdefault(
        "skill_options",
        {"pick": {"kind": "pick_up"}, "place": {"kind": "place"}},
    )
    profile["action_options"] = deepcopy(profile["skill_options"])
    if not mixed:
        profile.pop("skill_options")
    kwargs = dict(
        task=task,
        policy=policy,
        skill_profile=physical.embodiment_skill_profile,
        scene=task["scene_binding"],
    )
    if mixed:
        with pytest.raises(ValueError, match="cannot specify both"):
            _compose_integration_payload(**kwargs)
    else:
        payload = _compose_integration_payload(**kwargs)
        _decode_configured_task_program_integration(payload)
        assert "skill_options" in payload["robot_profile"]["presets"][0]
        assert "action_options" in profile
        assert "skill_options" not in profile


def test_demo_skill_can_publish_verified_attachment_without_pick_affordance() -> None:
    from embodichain.lab.task_program.integrations.demo_skill import (
        _DemoSkillLowererFactory,
    )
    from embodichain.lab.task_program.semantics import (
        SceneEntityRegistration,
        SceneRegistry,
        RegisteredSemanticCall,
    )
    from embodichain.lab.sim.atomic_skills import SkillOptions

    native = SimpleNamespace(uid="native_item")

    def never_observe(**kwargs):
        pytest.fail("lowering observed state")

    scene = SceneRegistry(
        (
            SceneEntityRegistration(
                SceneObjectRef("item"),
                state_provider=SimpleNamespace(entity=native, observe=never_observe),
            ),
        )
    )
    robot = object()
    factory = _DemoSkillLowererFactory("a" * 64, ("item",), terminal_held_role="item")
    lowerer = factory.create(
        simulation=SimpleNamespace(get_rigid_object=lambda uid: native),
        robot=robot,
        scene_registry=scene,
        engine=SimpleNamespace(robot=robot),
    )
    lowered = lowerer.lower(
        RegisteredSemanticCall(call_id=factory.call_id, arguments={"item": "item"}),
        context=None,
        bound=None,
        option_template=SkillOptions(),
    )
    assert lowered.goal.terminal_semantics.entity_id == "item"
    assert lowered.registered_effect.held_objects[0].object_id == "item"


def test_effective_catalog_uses_the_selected_handover_policy_and_resource_defaults() -> (
    None
):
    deployment = _deployment_from_path(_config_path("hand_over"))
    catalog = deployment.integration.registration.catalog
    preset = catalog.robot_profile.presets[deployment.selection.runtime_preset]
    metadata = catalog.semantic_planning_catalog()["calls"]["hand_over"]
    assert metadata["available"]
    assert (
        metadata["required_policy"]["release_at_target"]
        == preset.skill_option_template("hand_over").release_at_target
    )
    catalog.validate_call_payload(
        {"kind": "hand_over", "object": "can", "final_target": None}
    )
    single = _deployment_from_path(
        _config_path("repeated_pick_place")
    ).integration.registration.catalog
    single.validate_call_payload({"kind": "pick", "object": "cube", "grasp": None})
    with pytest.raises(ValueError, match="not enabled"):
        single.validate_call_payload({"kind": "hand_over", "object": "cube"})


@pytest.mark.parametrize("assurance", ["projected", "verified"])
def test_effective_transport_contract_matches_required_assurance(
    assurance: str,
) -> None:
    payload = _integration_payload("repeated_pick_place")
    preset = payload["robot_profile"]["presets"][0]
    preset["effect_assurance"] = assurance
    preset["skill_options"]["move_held_object"] = {"kind": "move_held_object"}
    if assurance == "verified":
        preset["effect_monitors"]["move_held_object"] = {
            "monitor_id": "builtin.composite_effect",
            "revision": "1",
            "params": {},
        }
    configured = _decode_configured_task_program_integration(payload)
    catalog = configured.registration.catalog
    metadata = catalog.semantic_planning_catalog()["calls"]["move_held_object"]
    assert metadata["required_effect_assurance"] == "verified"
    assert metadata["available"] == (assurance == "verified")
    call = {
        "kind": "move_held_object",
        "object": "cube",
        "at": {"kind": "target_ref", "target": "destination"},
    }
    if assurance == "verified":
        catalog.validate_call_payload(call)
    else:
        with pytest.raises(ValueError, match="not enabled"):
            catalog.validate_call_payload(call)


@pytest.fixture
def evaluation_deployment(tmp_path: Path, registered_test_ids: list[str]):
    import yaml

    source = _config_path("hand_over")
    config = _gym_config("hand_over")
    env_id = "ConfiguredEvaluationConditionTest-v1"
    config["id"] = env_id
    registered_test_ids.append(env_id)
    from embodichain.utils.config_paths import resolve_component_path

    for owner in ("environment", "embodiment"):
        selector = config[owner]
        if isinstance(selector, str):
            selector = {"component": selector}
            config[owner] = selector
        if owner == "embodiment":
            selector["component"] = str(
                resolve_component_path(
                    selector["component"],
                    category="embodiments",
                    base_dir=source.parent,
                ).resolve()
            )
        else:
            selector["component"] = str(
                (source.parent / selector["component"]).resolve()
            )
    config["task_program"]["integration"] = str(
        (source.parent / config["task_program"]["integration"]).resolve()
    )
    config["task_program"]["execution_policy"] = str(
        resolve_component_path(
            config["task_program"]["execution_policy"],
            category="execution_policies",
            base_dir=source.parent,
        ).resolve()
    )
    program = load_config(source.parent / config["task_program"]["program"])
    program["program"]["validators"].append({"kind": "condition", "ref": "delivered"})
    program_path = tmp_path / "program.yaml"
    program_path.write_text(yaml.safe_dump(program))
    config["task_program"]["program"] = program_path.name
    evaluation = {
        "graph": {
            "roots": ["delivered"],
            "rules": {
                "near": {
                    "kind": "near_target",
                    "bindings": {
                        "position": "rigid_objects/can/pose",
                        "target": "rigid_objects/support_surface/pose",
                    },
                    "params": {"tolerance": 0.12},
                },
                "delivered": {"kind": "hold_for", "ref": "near", "steps": 2, "end": 3},
            },
        }
    }
    evaluation_path = tmp_path / "evaluation.yaml"
    evaluation_path.write_text(yaml.safe_dump(evaluation))
    config["evaluation"] = {"component": evaluation_path.name}
    deployment_path = tmp_path / "task.yaml"
    deployment_path.write_text(yaml.safe_dump(config))
    return deployment_path, evaluation_path, program_path


def test_evaluation_component_binds_named_and_legacy_validators(evaluation_deployment):
    import runpy

    import yaml

    from embodichain.lab.gym.utils.trajectory_state import _evaluation_observation_cfgs
    from embodichain.lab.task_program.compiler import (
        CompiledConditionValidator,
        CompiledObjectNearTargetValidator,
    )

    path, rule_path, program_path = evaluation_deployment
    config = load_config(path)
    inspect = runpy.run_path(
        str(
            _REPOSITORY_ROOT
            / ".agents/skills/add-task-program/scripts/inspect_deployment.py"
        )
    )["inspect_deployment"]
    assert inspect(path)["environment_id"] == config["id"]
    cfg = config_to_cfg(config, source_path=path)
    registered = REGISTERED_ENVS[config["id"]]
    registration = registered.task_program_registration
    compiled = registration.catalog.preflight(cfg.task_program)
    legacy, named = next(compiled.iter_segments()).validators
    assert type(legacy) is CompiledObjectNearTargetValidator
    assert type(named) is CompiledConditionValidator
    assert named.cfg.ref == "delivered"
    assert named.spec.required_fields == (
        "rigid_objects/handover_object/pose",
        "rigid_objects/support_surface/pose",
    )
    assert named.spec.stateful
    assert tuple(
        cfg.name for cfg in _evaluation_observation_cfgs(registration).values()
    ) == (named.spec.required_fields)
    payload = registration.fingerprint_payload()["evaluation"]
    assert payload["conditions"]["delivered"]["evaluation_graph"] == named.spec.identity

    sources = {
        config[owner]["component"]: load_config(
            path.parent / config[owner]["component"]
        )
        for owner in ("environment", "embodiment", "evaluation")
    }
    replacement = load_config(program_path)
    replacement["program"]["validators"][-1]["ref"] = "unregistered"
    override = path.parent / "override.yaml"
    override.write_text(yaml.safe_dump(replacement))
    with pytest.raises(ValueError, match="Unknown deployment evaluation condition"):
        config_to_cfg(config, source_path=path, task_program_path_override=override)

    # A sealed snapshot can load independently of the selected file's live bytes.
    rule_path.unlink()
    config_to_cfg(config, source_path=path, component_sources=sources)
    assert REGISTERED_ENVS[config["id"]] is registered
    rule = sources["evaluation.yaml"]["graph"]["rules"]["near"]
    rule["params"]["tolerance"] = 0.2
    rule_path.write_text(yaml.safe_dump(sources["evaluation.yaml"]))
    with pytest.raises(ValueError, match="already registered with a different"):
        config_to_cfg(config, source_path=path)
    assert REGISTERED_ENVS[config["id"]] is registered


def test_registered_predicate_is_shared_by_configured_consumers(evaluation_deployment):
    import yaml

    from embodichain.lab.evaluation import (
        EvaluationStatus,
        PredicateDefinition,
        PredicateMeasurement,
        RuleSession,
        builtin_predicates,
        evaluate_recorded_rules,
    )
    from embodichain.lab.gym.envs.managers import ConditionCfg, RLTaskCfg
    from embodichain.lab.gym.envs.managers.conditions import evaluation_condition
    from embodichain.lab.gym.envs.managers.termination_manager import TerminationManager
    from embodichain.lab.gym.envs.objectives import (
        MeasuredRigidObjectState,
        OrderedPlacementObjective,
    )

    def clearance(values, params):
        height = values["position"][:, 2]
        return PredicateMeasurement(
            height >= params["minimum"], torch.isfinite(height), {"height": height}
        )

    registry = builtin_predicates()
    registry.register(
        "clearance_test",
        PredicateDefinition(1, ("position",), dict, clearance, ("position",)),
    )
    path, rule_path, _ = evaluation_deployment
    config = load_config(path)
    component = load_config(rule_path)
    objective_path = path.parent / "objective.yaml"
    objective_path.write_text(
        yaml.safe_dump(
            {
                "type": "ordered_stable_regions",
                "object_uid": "handover_object",
                "regions": [
                    {"name": "region", "lower": [-1, -1, -1], "upper": [1, 1, 1]}
                ],
                "hold_seconds": 0.1,
                "max_linear_speed": 0.1,
                "max_angular_speed": 0.1,
                "condition": "delivered",
            }
        )
    )
    config["objective"] = {"component": objective_path.name}
    rule = {
        "kind": "clearance_test",
        "bindings": {"position": "rigid_objects/can/pose"},
        "params": {"minimum": 0.1},
    }
    component["graph"]["rules"]["near"] = rule
    component["graph"]["roots"].append("near")
    component["final_acceptance"] = ["near"]
    rule_path.write_text(yaml.safe_dump(component))
    cfg = config_to_cfg(config, source_path=path, evaluation_registry=registry)
    registration = REGISTERED_ENVS[config["id"]].task_program_registration
    segment = next(registration.catalog.preflight(cfg.task_program).iter_segments())
    hold = segment.validators[-1].spec
    final = registration.evaluation_conditions[registration.evaluation_final_refs[0]]
    (field,) = final.required_fields
    position = torch.tensor([[0, 0, 0.2], [0, 0, 0.0]])
    values = {field: position}
    session = RuleSession(hold, env_ids=(0, 1), episode_ids=(1, 1), scope="pick")
    for slot in (0, 1):
        session.advance(
            slot, values, revisions=torch.full((2,), slot), episode_ids=(1, 1)
        )
    assert final.evaluate(values, batch_size=2, device="cpu")[
        "near"
    ].status.tolist() == [
        EvaluationStatus.SATISFIED,
        EvaluationStatus.FAILED,
    ]
    pose = torch.cat((position, torch.tensor([[0, 0, 0, 1]]).expand(2, -1)), dim=1)
    recorded = {
        "schema_version": 1,
        "env_ids": (0, 1),
        "episode_ids": (1, 1),
        "revisions": torch.tensor([[0, 1], [0, 1]]),
        "lengths": torch.tensor([1, 1]),
        "fields": {
            field: {
                "descriptor": {
                    "entity_uid": "handover_object",
                    "quantity": "pose",
                    "coordinate_frame": "arena",
                    "representation": "xyz_xyzw",
                    "units": ("m", "unitless"),
                    "shape": (7,),
                    "dtype": "torch.float32",
                },
                "values": pose[:, None, :].expand(-1, 2, -1),
                "valid": torch.ones(2, 2, dtype=torch.bool),
            }
        },
    }
    offline = evaluate_recorded_rules(
        hold,
        {"raw_observations": recorded},
        env_ids=(0, 1),
        episode_ids=(1, 1),
        scope="pick",
    )
    torch.testing.assert_close(
        offline.rules["delivered"].status,
        session.snapshot(closed=True).rules["delivered"].status,
    )
    assert offline.rules["delivered"].status.tolist() == [
        EvaluationStatus.SATISFIED,
        EvaluationStatus.UNAVAILABLE,
    ]
    assert cfg.objective.condition == "delivered"
    objective = OrderedPlacementObjective(
        cfg.objective,
        2,
        "cpu",
        condition=registration.evaluation_conditions[cfg.objective.condition],
    )
    state = MeasuredRigidObjectState(
        position, torch.zeros_like(position), torch.zeros_like(position)
    )
    objective.update(state, 0.1)
    assert objective.snapshot()["success"].tolist() == [False, False]
    objective.update(state, 0.1)
    assert objective.snapshot()["success"].tolist() == [True, False]
    objective.reset([0])
    objective.update(state, 0.1)
    assert objective.snapshot()["success"].tolist() == [False, False]
    native_pose = torch.eye(4).expand(2, -1, -1).clone()
    native_pose[:, :3, 3] = position
    host = SimpleNamespace(
        num_envs=2,
        device=torch.device("cpu"),
        sim=SimpleNamespace(
            get_rigid_object=lambda uid: SimpleNamespace(
                get_local_pose=lambda **kwargs: native_pose
            )
        ),
    )
    manager = TerminationManager(
        RLTaskCfg(
            success={
                "delivered": ConditionCfg(
                    func=evaluation_condition,
                    params={
                        "root": "delivered",
                        "rules": {
                            **component["graph"]["rules"],
                            "near": {**rule, "bindings": {"position": field}},
                        },
                        "sources": {field: {"rigid_object": "can"}},
                        "registry": registry,
                    },
                )
            }
        ),
        host,
    )
    manager.compute()
    pending = manager.snapshot()
    assert manager.task_state()[0].tolist() == [False, False]
    assert manager.terminated.tolist() == [False, False]
    assert pending["conditions"]["success.delivered"]["rules"]["delivered"][
        "status"
    ].tolist() == [EvaluationStatus.UNKNOWN, EvaluationStatus.UNKNOWN]
    manager.snapshot()
    manager.compute()
    assert manager.task_state()[0].tolist() == [True, False]
    assert manager.terminated.tolist() == [True, False]
    outcome = manager.snapshot()["conditions"]["success.delivered"]
    assert outcome["evaluation_identity"]
    torch.testing.assert_close(
        outcome["rules"]["delivered"]["witness_revisions"],
        session.snapshot().rules["delivered"].witness_revisions,
    )
    manager.reset([0])
    manager.compute()
    assert manager.task_state()[0].tolist() == [False, False]
    assert outcome["rules"]["delivered"]["witness_revisions"][0].tolist() == [0, 1]


def test_typed_evaluation_reads_link_frames_and_native_control_parts():
    from embodichain.lab.gym.envs.episode_context import EpisodeContext
    from embodichain.lab.gym.envs.task_program._final_acceptance import (
        _measure_final_conditions,
    )
    from embodichain.lab.gym.utils.trajectory_state import (
        _evaluation_observation_cfgs,
        _validate_evaluation_observation_bindings,
    )
    from embodichain.lab.task_program.integrations.configured import _decode_evaluation
    from embodichain.lab.task_program.integrations.simulation.bindings import (
        ControlPartCommandPreset,
        ControlPartEndpointBinding,
        ControlPartResourceBinding,
        SimulationArticulationBinding,
        SimulationArticulationLinkBinding,
        SimulationRigidObjectBinding,
        SimulationRobotSkillProfileBinding,
        SimulationSceneBinding,
    )

    scene = SimulationSceneBinding(
        "scene",
        rigid_objects=(SimulationRigidObjectBinding("payload", "native_cube"),),
        articulations=(SimulationArticulationBinding("drawer", "cabinet"),),
        links=(SimulationArticulationLinkBinding("tray", "drawer", "tray_link"),),
    )
    profile = SimulationRobotSkillProfileBinding(
        "robot",
        (
            ControlPartResourceBinding(
                "hand",
                (
                    ControlPartEndpointBinding(
                        "gripper", "eef", frozenset(), "hand_commands"
                    ),
                    ControlPartEndpointBinding("other", "other_part", frozenset()),
                ),
            ),
        ),
        command_presets=(
            ControlPartCommandPreset("hand_commands", "eef", {"open": (0.2, 0.5)}),
        ),
    )
    component = {
        "graph": {
            "roots": ["accept"],
            "rules": {
                "inside": {
                    "kind": "corner_containment",
                    "bindings": {
                        "pose": "rigid_objects/payload/frame",
                        "frame": "links/tray/frame",
                    },
                    "params": {
                        "corners": [[0, 0, 0], [0.05, 0.05, 0.05]],
                        "lower": [-0.1, -0.1, -0.1],
                        "upper": [0.1, 0.1, 0.1],
                    },
                },
                "near": {
                    "kind": "link_object_distance",
                    "bindings": {
                        "position": "links/tray/position",
                        "target": "rigid_objects/payload/pose",
                    },
                    "params": {"tolerance": 0.1},
                },
                "matched": {
                    "kind": "command_position_match",
                    "bindings": {
                        "position": "robot/hand/gripper/qpos",
                        "command": "robot/hand/gripper/command",
                    },
                    "params": {"tolerance": 0.02},
                },
                "open": {
                    "kind": "command_preset_match",
                    "bindings": {"position": "robot/hand/gripper/qpos"},
                    "params": {"preset": "open", "tolerance": 0.02},
                },
                "finger_close": {
                    "kind": "link_object_distance",
                    "bindings": {
                        "position": "robot_links/finger/position",
                        "target": "rigid_objects/payload/pose",
                    },
                    "params": {"tolerance": 0.1},
                },
                "finger_clear": {"kind": "not", "refs": ["finger_close"]},
                "accept": {
                    "kind": "all",
                    "refs": ["inside", "near", "open", "finger_clear"],
                },
            },
        },
        "final_acceptance": ["accept"],
    }
    robot_links = {"finger": "finger_tip"}
    rules, refs, _ = _decode_evaluation(
        component, scene, robot_profile=profile, robot_links=robot_links
    )
    arm_calls = []
    pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).expand(2, -1)
    payload_pose = pose.clone()
    payload_pose[1, 0] = 0.08
    obj = SimpleNamespace(get_local_pose=lambda **kwargs: payload_pose)
    drawer = SimpleNamespace(link_names=["tray_link"], get_link_pose=lambda name: pose)
    finger = pose.clone()
    finger[:, 0] = 0.25
    robot = SimpleNamespace(
        control_parts={"eef": ["joint_b", "joint_a"]},
        joint_names=["joint_a", "joint_b"],
        link_names=["finger_tip"],
        get_link_pose=lambda name: finger,
        get_joint_ids=lambda *, name: [1, 0],
        get_qpos=lambda *, name, target: (
            arm_calls.append((name, target))
            or torch.tensor([[0.2, 0.5], [0.2, 0.7 if target else 0.4]])
        ),
    )
    env = SimpleNamespace(
        num_envs=2,
        device=torch.device("cpu"),
        robot=robot,
        episode_context=EpisodeContext(2),
        sim=SimpleNamespace(
            asset_uids={"native_cube"},
            get_asset=lambda uid: obj,
            get_articulation=lambda uid: drawer if uid == "cabinet" else None,
        ),
        _evaluation_recording=_evaluation_observation_cfgs(
            SimpleNamespace(scene_binding=scene, evaluation_conditions=rules)
        ),
    )
    _validate_evaluation_observation_bindings(env, env._evaluation_recording)
    from embodichain.lab.task_program.integrations.simulation.bindings import (
        _bind_evaluation_joint_names,
    )

    unbound_identity = rules[refs[0]].identity
    rules = _bind_evaluation_joint_names(rules, robot)
    assert rules[refs[0]].identity != unbound_identity
    assert rules[refs[0]].parameters["open"]["joint_names"] == ("joint_b", "joint_a")
    measured = _measure_final_conditions(env, tuple((ref, rules[ref]) for ref in refs))
    assert measured.satisfied.tolist() == [True, False]
    assert measured.conditions[0].metrics["inside.inside_count"].tolist() == [2, 1]
    assert measured.conditions[0].metrics["near.distance"].tolist() == pytest.approx(
        [0.0, 0.08]
    )
    assert arm_calls == [("eef", False)]
    assert measured.conditions[0].metrics[
        "open.maximum_error"
    ].tolist() == pytest.approx([0.0, 0.1])
    assert measured.conditions[0].metrics[
        "finger_close.distance"
    ].tolist() == pytest.approx([0.25, 0.17])
    assert measured.frame.fields["robot/eef/qpos"].descriptor.joint_names == (
        "joint_b",
        "joint_a",
    )

    component["graph"]["rules"]["matched"]["bindings"][
        "command"
    ] = "robot/hand/other/command"
    with pytest.raises(ValueError, match="one joint layout"):
        _decode_evaluation(
            component, scene, robot_profile=profile, robot_links=robot_links
        )


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("absent_library", "Unknown deployment evaluation condition"),
        ("unknown_ref", "Unknown deployment evaluation condition"),
        ("inline_override", "Unknown field.*tolerance"),
        ("unbound_target", "Unresolved evaluation field"),
        ("short_window", "Invalid bounded temporal rule"),
        ("unknown_predicate", "Unknown predicate"),
        ("invalid_input_type", "requires .*joint_positions"),
    ],
)
def test_invalid_evaluation_deployment_fails_before_registration(
    evaluation_deployment, damage, message
):
    import yaml

    path, rule_path, program_path = evaluation_deployment
    config = load_config(path)
    evaluation = load_config(rule_path)
    program = load_config(program_path)
    validator = program["program"]["validators"][-1]
    rules = evaluation["graph"]["rules"]
    rule = rules["near"]
    if damage == "absent_library":
        config.pop("evaluation")
    elif damage == "unknown_ref":
        validator["ref"] = "unregistered"
    elif damage == "inline_override":
        validator["tolerance"] = 1.0
    elif damage == "unbound_target":
        rule["bindings"]["target"] = "rigid_objects/can_antipodal_grasp/pose"
    elif damage == "short_window":
        rules["delivered"]["end"] = 0
    elif damage == "invalid_input_type":
        rule["kind"] = "command_position_match"
        rule["bindings"]["command"] = rule["bindings"].pop("target")
    else:
        rule["kind"] = "unregistered"
    program_path.write_text(yaml.safe_dump(program))
    rule_path.write_text(yaml.safe_dump(evaluation))
    with pytest.raises(ValueError, match=message):
        config_to_cfg(config, source_path=path)
    assert config["id"] not in REGISTERED_ENVS
    assert config["id"] not in gym_registry


def test_unrelated_task_program_identities_keep_pre_cable_program_values():
    from embodichain.lab.task_program.integrations import task_program_fingerprint

    path = _config_path("hand_over")
    config = _gym_config("hand_over")
    config["task_program"][
        "execution_policy"
    ] = "../../../components/execution_policies/motion_gen_verified.yaml"
    physical = _physical_components(path, config)
    _, declaration, _ = _resolve_task_program_components(
        config["task_program"], base_dir=path.parent
    )
    # Pin the published pre-repair options to protect disabled-extension identity.
    config["task_program"]["tcp_symmetry"] = "none"
    options = declaration["profile"]["skill_options"]["hand_over"]
    options["hand_interp_steps"] = 10
    options["hold_steps"] = 4
    options["grasp_retract_distance"] = 0.0
    options.pop("pickup_approach_tolerance_deg", None)
    options.pop("receive_approach_tolerance_deg", None)
    declaration["runtime_services"]["grasp_pose_generator_overrides"] = {
        part: {"closing_mode": "fixed"} for part in ("left_eef", "right_eef")
    }
    # Both grasp generators include the PGI URDF digest in the integration
    # fingerprint. Keep the pre-cable asset identity with the archived options.
    profile = deepcopy(physical.embodiment_skill_profile)
    assert profile is not None
    generators = profile["runtime_services"]["grasp_pose_generators"]
    pgi_sha256 = "09997a476916af8a9bca51d2cb110bd044275eec6a0707ab84d4bc67c2476b1f"
    for part in ("left_eef", "right_eef"):
        generators[part]["gripper"]["source_sha256"] = pgi_sha256
    config["task_program"]["integration"] = {"inline": declaration}
    deployment = _load_configured_task_program_deployment(
        task_program=config["task_program"],
        skill_profile=profile,
        base_dir=path.parent,
    )
    integration = deployment.integration
    registration = integration.registration
    assert "evaluation" not in registration.fingerprint_payload()
    # Extending the accepted PickUp/Place goal descriptors intentionally changes
    # registration identity. The handover program and inactive options stay fixed.
    assert (
        registration.fingerprint
        == "d9cd591643cf8c29cbad04e532c6743208b78315a484796e90595d03ad98e6a8"
    )
    assert (
        integration.integration_fingerprint
        == "785a9307300d193082e945cee747d37a688b0a7ba3a09d6569b418553b44379e"
    )
    compiled = registration.catalog.preflight(deployment.load_program())
    assert (
        task_program_fingerprint(compiled)
        == "6a003a01768251ee76d19a489760437f0f3f0c7ccbee780d1a511def7466c040"
    )


def test_final_acceptance_is_registered_independently_of_program_override(
    evaluation_deployment,
):
    import yaml

    path, rule_path, program_path = evaluation_deployment
    config = load_config(path)
    component = load_config(rule_path)
    component["graph"]["roots"].append("near")
    component["final_acceptance"] = ["near"]
    rule_path.write_text(yaml.safe_dump(component))
    replacement = load_config(program_path)
    replacement["program"].pop("validators")
    override = path.parent / "replacement.yaml"
    override.write_text(yaml.safe_dump(replacement))

    cfg = config_to_cfg(config, source_path=path, task_program_path_override=override)
    registration = REGISTERED_ENVS[config["id"]].task_program_registration
    assert not next(
        registration.catalog.preflight(cfg.task_program).iter_segments()
    ).validators
    assert registration.evaluation_final_refs == ("near",)
    assert registration.fingerprint_payload()["evaluation"]["final_acceptance"] == [
        "near"
    ]

    component.pop("final_acceptance")
    rule_path.write_text(yaml.safe_dump(component))
    with pytest.raises(ValueError, match="already registered with a different"):
        config_to_cfg(config, source_path=path, task_program_path_override=override)


def test_configured_graph_shares_named_rules_and_protects_process_selection(
    evaluation_deployment,
):
    import yaml

    path, rule_path, program_path = evaluation_deployment
    config = load_config(path)
    component = {
        "graph": {
            "roots": ["delivered", "safe"],
            "rules": {
                "low": {
                    "kind": "below_height",
                    "bindings": {"position": "rigid_objects/can/pose"},
                    "params": {"height": 0.4},
                },
                "safe": {"kind": "not", "refs": ["low"]},
                "delivered": {"kind": "hold_for", "ref": "safe", "end": 3, "steps": 2},
            },
        },
        "final_acceptance": ["safe"],
        "process_constraints": ["safe"],
    }
    rule_path.write_text(yaml.safe_dump(component))
    cfg = config_to_cfg(config, source_path=path)
    registration = REGISTERED_ENVS[config["id"]].task_program_registration
    validator = next(
        registration.catalog.preflight(cfg.task_program).iter_segments()
    ).validators[-1]
    assert validator.spec.stateful
    assert validator.spec.required_fields == ("rigid_objects/handover_object/pose",)
    assert (
        registration.evaluation_final_refs
        == registration.evaluation_process_refs
        == ("safe",)
    )
    assert registration.fingerprint_payload()["evaluation"]["process_constraints"] == [
        "safe"
    ]

    replacement = load_config(program_path)
    replacement["program"].pop("validators")
    program_path.write_text(yaml.safe_dump(replacement))
    override = config_to_cfg(
        config, source_path=path, task_program_path_override=program_path
    )
    assert not next(
        registration.catalog.preflight(override.task_program).iter_segments()
    ).validators
    assert REGISTERED_ENVS[config["id"]].task_program_registration is registration


@pytest.mark.parametrize(
    ("refs", "message"),
    [
        ([], "must be a nonempty list"),
        (["unregistered"], "Unknown evaluation.final_acceptance ref"),
        (["near", "near"], "refs must be unique"),
        (["delivered"], "requires instantaneous roots"),
    ],
)
def test_final_acceptance_rejects_invalid_refs_before_registration(
    evaluation_deployment, refs, message
):
    import yaml

    path, rule_path, _ = evaluation_deployment
    component = load_config(rule_path)
    component["graph"]["roots"].append("near")
    component["final_acceptance"] = refs
    rule_path.write_text(yaml.safe_dump(component))
    config = load_config(path)
    with pytest.raises(ValueError, match=message):
        config_to_cfg(config, source_path=path)
    assert config["id"] not in REGISTERED_ENVS


@pytest.mark.parametrize("kind", ("press", "twist", "open_door"))
def test_configured_control_factory_preserves_the_registered_identity(
    kind: str,
) -> None:
    """Live lowerers expose the exact class-level identity required by the compiler."""
    from embodichain.lab.sim.atomic_skills import OpenDoor, Press, Twist
    from embodichain.lab.sim.affordance.interactions import (
        OpenDoorAffordance,
        PressAffordance,
        TwistAffordance,
    )

    skill, affordance = {
        "press": (Press, PressAffordance()),
        "twist": (Twist, TwistAffordance(grasp_position=(0.0, 0.0, 0.0))),
        "open_door": (
            OpenDoor,
            OpenDoorAffordance(
                mesh_vertices=torch.tensor(
                    [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]
                ),
                mesh_triangles=torch.tensor([[0, 1, 2]]),
                rotation_axis=torch.tensor([0.0, 0.0, 1.0]),
                axis_origin=(0.0, 0.0, 0.0),
                joint_name="hinge",
            ),
        ),
    }[kind]

    factory = _decode_registered_lowerer(
        {
            "kind": kind,
            "object_affordances": [{"object": "device", "affordance": "contact"}],
        },
        path="lowerer",
    )
    robot = object()
    semantics = ObjectSemantics(
        affordance=affordance,
        geometry={},
        label="device",
        entity_id="device",
    )
    registry = SimpleNamespace(object_semantics=lambda *args, **kwargs: semantics)
    lowerer = factory.create(
        simulation=None,
        robot=robot,
        scene_registry=registry,
        engine=SimpleNamespace(robot=robot),
    )

    assert type(lowerer).call_id == f"simulation.{kind}"
    assert type(lowerer).target_descriptor == skill.descriptor()


def test_cartesian_routes_lower_owned_batch_poses_and_reject_unknown_selectors() -> (
    None
):
    """Transit selectors expose closed contracts and retain immutable waypoints."""
    from embodichain.lab.task_program.integrations._configured_services import (
        _MoveEndEffectorLowererFactory,
    )

    first = torch.eye(4)
    first[:3, 3] = torch.tensor([-0.4, -0.2, 0.7])
    second = first.clone()
    second[2, 3] = 0.5
    factory = _decode_registered_lowerer(
        {
            "kind": "move_end_effector",
            "routes": [
                {
                    "target_id": "outside",
                    "poses": [first.flatten().tolist(), second.flatten().tolist()],
                }
            ],
        },
        path="lowerer",
    )
    assert type(factory) is _MoveEndEffectorLowererFactory
    contract = factory.argument_contract.to_metadata()
    assert contract["required"]["target"] == ["outside"]
    assert contract["preconditions"] == ["primary_free"]
    robot = object()
    lowerer = factory.create(
        simulation=None,
        robot=robot,
        scene_registry=None,
        engine=SimpleNamespace(robot=robot),
    )
    context = SimpleNamespace(
        robot=SimpleNamespace(qpos=torch.zeros(2, 6)), batch_size=2
    )
    call = RegisteredSemanticCall(
        call_id="simulation.move_end_effector", arguments={"target": "outside"}
    )
    result = lowerer.lower(
        call, context=context, bound=None, option_template=MoveEndEffectorOptions()
    )
    assert result.goal.xpos.shape == (2, 2, 4, 4)
    torch.testing.assert_close(
        result.goal.xpos[:, 0, :3, 3],
        torch.tensor([[-0.4, -0.2, 0.7], [-0.4, -0.2, 0.7]]),
    )
    result.goal.xpos[0, 0, 0, 3] = 99.0
    again = lowerer.lower(
        call, context=context, bound=None, option_template=MoveEndEffectorOptions()
    )
    assert float(again.goal.xpos[0, 0, 0, 3]) == pytest.approx(-0.4)
    with pytest.raises(ValueError, match="configured target"):
        lowerer.lower(
            RegisteredSemanticCall(
                call_id=call.call_id, arguments={"target": "unknown"}
            ),
            context=context,
            bound=None,
            option_template=MoveEndEffectorOptions(),
        )
    with pytest.raises(ValueError, match="unique"):
        _MoveEndEffectorLowererFactory(
            pose_routes=(factory.pose_routes[0], factory.pose_routes[0])
        )


def test_integration_tuning_detaches_yaml_aliases() -> None:
    import yaml
    from embodichain.lab.task_program.integrations._configured_composition import (
        _apply_integration_overrides,
    )

    source = yaml.safe_load("""
requires: {embodiment_contract: dual}
profile:
  defaults:
    pick_up: &resources {primary: left}
    place: *resources
  skill_options:
    pick: &options {kind: pick_up, lift_height: 0.1}
    other_pick: *options
""")
    original = deepcopy(source)
    result = _apply_integration_overrides(
        source,
        {
            "profile": {
                "defaults": {"pick_up": {"primary": "right"}},
                "skill_options": {"pick": {"lift_height": 0.2}},
            }
        },
    )
    assert result["profile"]["defaults"] == {
        "pick_up": {"primary": "right"},
        "place": {"primary": "left"},
    }
    assert result["profile"]["skill_options"] == {
        "pick": {"kind": "pick_up", "lift_height": 0.2},
        "other_pick": {"kind": "pick_up", "lift_height": 0.1},
    }
    assert source == original


def test_integration_tuning_is_owned_and_closed() -> None:
    from embodichain.lab.task_program.integrations._configured_composition import (
        _apply_integration_overrides,
    )

    source = {
        "requires": {"embodiment_contract": "single"},
        "profile": {
            "defaults": {"pick_up": {"primary": "left"}},
            "skill_options": {"pick": {"kind": "pick_up", "lift_height": 0.15}},
        },
    }
    original = deepcopy(source)
    result = _apply_integration_overrides(
        source,
        {
            "profile": {
                "defaults": {"pick_up": {"primary": "right"}},
                "skill_options": {"pick": {"lift_height": 0.08}},
            }
        },
    )
    assert result["profile"]["skill_options"]["pick"] == {
        "kind": "pick_up",
        "lift_height": 0.08,
    }
    assert source == original
    assert result["profile"]["defaults"] == {"pick_up": {"primary": "right"}}
    for patch in (
        {"scene_binding": {}},
        {"requires": {"scene_contract": "other"}},
        {"profile": {"skill_options": {"unknown": {}}}},
        {"profile": {"skill_options": {"pick": {"kind": "place"}}}},
        {"profile": {"defaults": {"unknown": {"primary": "right"}}}},
        {"profile": {"defaults": {"pick_up": {"unknown": "right"}}}},
    ):
        with pytest.raises((ValueError, TypeError)):
            _apply_integration_overrides(source, patch)


@pytest.mark.parametrize("legacy", [False, True])
def test_integration_selector_matches_explicit_configuration(
    tmp_path: Path, legacy: bool
) -> None:
    """Selector tuning reaches the same registration as an explicit integration."""
    path = _config_path("repeated_pick_place")
    config = _gym_config("repeated_pick_place")
    physical = _physical_components(path, config)
    _, original, _ = _resolve_task_program_components(
        config["task_program"], base_dir=path.parent
    )
    from embodichain.utils.utility import save_config

    component = deepcopy(original)
    if legacy:
        component_profile = component.setdefault("profile", {})
        component_profile.setdefault(
            "skill_options",
            {"pick": {"kind": "pick_up"}, "place": {"kind": "place"}},
        )
        component_profile["action_options"] = component_profile.pop("skill_options")
    save_config(tmp_path / "integration.yaml", component)
    selection = deepcopy(config["task_program"])
    selection["integration"] = {
        "component": str(tmp_path / "integration.yaml"),
        "overrides": {"profile": {"skill_options": {"pick": {"lift_height": 0.08}}}},
    }
    tuned = _load_configured_task_program_deployment(
        task_program=selection,
        skill_profile=physical.embodiment_skill_profile,
        base_dir=path.parent,
    )
    explicit = deepcopy(original)
    explicit_profile = explicit.setdefault("profile", {})
    explicit_profile.setdefault(
        "skill_options",
        {"pick": {"kind": "pick_up"}, "place": {"kind": "place"}},
    )
    explicit_profile["skill_options"]["pick"]["lift_height"] = 0.08
    selection["integration"] = {"inline": explicit}
    expected = _load_configured_task_program_deployment(
        task_program=selection,
        skill_profile=physical.embodiment_skill_profile,
        base_dir=path.parent,
    )
    assert (
        tuned.integration.registration.fingerprint_payload()
        == expected.integration.registration.fingerprint_payload()
    )
    assert load_config(tmp_path / "integration.yaml") == component
    selection["integration"] = {
        "component": str(tmp_path / "integration.yaml"),
        "overrides": {"profile": {"skill_options": {"pick": {"lift_height": -1.0}}}},
    }
    with pytest.raises((ValueError, TypeError)):
        _load_configured_task_program_deployment(
            task_program=selection,
            skill_profile=physical.embodiment_skill_profile,
            base_dir=path.parent,
        )
    selection["integration"]["overrides"] = {
        "profile": {"defaults": {"pick_up": {"primary": "undeclared_resource"}}}
    }
    with pytest.raises((ValueError, TypeError)):
        invalid = _load_configured_task_program_deployment(
            task_program=selection,
            skill_profile=physical.embodiment_skill_profile,
            base_dir=path.parent,
        )
        invalid.integration.registration.catalog.preflight(invalid.load_program())


def test_contact_path_options_decode_and_keep_inactive_identity() -> None:
    from embodichain.lab.task_program.integrations.catalog import _canonical_value
    from embodichain.lab.sim.atomic_skills import HandOverOptions

    pick = _decode_skill_options(
        {"kind": "pick_up", "cartesian_lift": True}, path="options"
    )
    handover = _decode_skill_options(
        {"kind": "hand_over", "grasp_retract_distance": 0.01}, path="options"
    )
    assert pick.cartesian_lift is True
    assert handover.grasp_retract_distance == 0.01
    assert "cartesian_lift" not in _canonical_value(PickUpOptions())["fields"]
    from embodichain.lab.sim.atomic_skills import PlaceOptions

    assert "cartesian_approach" not in _canonical_value(PlaceOptions())["fields"]
    assert _decode_skill_options(
        {"kind": "place", "cartesian_approach": True}, path="options"
    ).cartesian_approach
    assert "grasp_retract_distance" not in _canonical_value(HandOverOptions())["fields"]
    assert _canonical_value(pick)["fields"]["cartesian_lift"] is True
    for declaration in (
        {"kind": "pick_up", "cartesian_lift": 1},
        {"kind": "hand_over", "grasp_retract_distance": -0.01},
    ):
        with pytest.raises((ValueError, TypeError)):
            _decode_skill_options(declaration, path="options")


def test_least_joint_motion_options_decode_and_keep_inactive_identity() -> None:
    from embodichain.lab.task_program.integrations.catalog import _canonical_value
    from embodichain.lab.sim.atomic_skills import HandOverOptions

    pick = _decode_skill_options(
        {
            "kind": "pick_up",
            "prefer_least_joint_motion": True,
            "prefer_least_joint_motion_within_pair": True,
            "least_motion_candidates": 8,
            "grasp_variant": "original",
            "joint_motion_weights": [2.0, 2.0, 1.0, 1.0, 1.0, 1.0],
        },
        path="options",
    )
    handover = _decode_skill_options(
        {
            "kind": "hand_over",
            "receive_prefer_least_joint_motion": True,
            "receive_prefer_least_joint_motion_within_pair": True,
        },
        path="options",
    )
    assert pick.prefer_least_joint_motion is True
    assert pick.prefer_least_joint_motion_within_pair is True
    assert pick.least_motion_candidates == 8
    assert pick.grasp_variant == "original"
    assert pick.joint_motion_weights == (2.0, 2.0, 1.0, 1.0, 1.0, 1.0)
    # An empty list keeps every weight at 1, as PickUpOptions' empty tuple does.
    assert (
        _decode_skill_options(
            {"kind": "pick_up", "joint_motion_weights": []}, path="options"
        ).joint_motion_weights
        == ()
    )
    assert handover.receive_prefer_least_joint_motion is True
    assert handover.receive_prefer_least_joint_motion_within_pair is True
    inactive_pick = _canonical_value(PickUpOptions())["fields"]
    for name in (
        "prefer_least_joint_motion",
        "prefer_least_joint_motion_within_pair",
        "least_motion_candidates",
        "joint_motion_weights",
    ):
        assert name not in inactive_pick
    inactive_handover = _canonical_value(HandOverOptions())["fields"]
    pickup_preference = "pickup_prefer_least_joint_motion_within_pair"
    pickup_only = _decode_skill_options(
        {"kind": "hand_over", pickup_preference: True}, path="options"
    )
    assert pickup_preference not in inactive_handover
    assert _canonical_value(pickup_only)["fields"] == inactive_handover | {
        pickup_preference: True
    }
    for name in (
        "receive_prefer_least_joint_motion",
        "receive_prefer_least_joint_motion_within_pair",
    ):
        assert name not in inactive_handover
        assert _canonical_value(handover)["fields"][name] is True
    assert _canonical_value(pick)["fields"]["prefer_least_joint_motion"] is True
    assert (
        _canonical_value(pick)["fields"]["prefer_least_joint_motion_within_pair"]
        is True
    )
    for declaration in (
        {"kind": "pick_up", "prefer_least_joint_motion": 1},
        {"kind": "pick_up", "prefer_least_joint_motion_within_pair": "yes"},
        {"kind": "pick_up", "least_motion_candidates": 0},
        {"kind": "pick_up", "joint_motion_weights": [-1.0]},
        {"kind": "axis_align", "prefer_least_joint_motion": True},
        {"kind": "hand_over", "pickup_prefer_least_joint_motion_within_pair": "yes"},
        {"kind": "hand_over", "receive_prefer_least_joint_motion": "yes"},
        {"kind": "hand_over", "receive_prefer_least_joint_motion_within_pair": 1},
    ):
        with pytest.raises((ValueError, TypeError)):
            _decode_skill_options(declaration, path="options")


@pytest.mark.parametrize("orientation", ["quaternion_xyzw", "rotation_matrix"])
def test_compact_pose_keeps_legacy_integration_identity(orientation: str) -> None:
    """Authoring shape must not change the resolved transform or registration."""
    path = _CONFIG_DIRECTORY / "repeated_pick_place/task.tianji_marvin.yaml"
    config = load_config(path)
    physical = _physical_components(path, config)
    _, declaration, _ = _resolve_task_program_components(
        config["task_program"], base_dir=path.parent
    )
    legacy = [
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        0.05,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    compact = {
        "position": [0.0, 0.0, 0.05],
        orientation: (
            [1.0, 0.0, 0.0, 0.0]
            if orientation == "quaternion_xyzw"
            else [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
        ),
    }
    fingerprints = []
    for value in (legacy, compact):
        source = deepcopy(declaration)
        source["profile"]["skill_options"]["pick"]["fixed_object_to_eef"] = value
        selection = {**config["task_program"], "integration": {"inline": source}}
        deployment = _load_configured_task_program_deployment(
            task_program=selection,
            skill_profile=physical.embodiment_skill_profile,
            base_dir=path.parent,
        )
        fingerprints.append(deployment.integration.integration_fingerprint)
        options = _decode_skill_options(
            {"kind": "pick_up", "fixed_object_to_eef": value}, path="pick"
        )
        torch.testing.assert_close(
            options.fixed_object_to_eef,
            torch.tensor(legacy, dtype=torch.float32).reshape(4, 4),
            rtol=0,
            atol=0,
        )
    assert fingerprints[0] == fingerprints[1]


def test_compact_matrix_preserves_rounded_calibration_numbers() -> None:
    from embodichain.lab.task_program.integrations.configured import _pose_matrix
    import struct

    rotation = [
        [0.307720125, 0.0, 0.951476812],
        [0.0, -1.0, -0.0],
        [0.951476812, 0.0, -0.307720125],
    ]
    expected = [
        0.307720125,
        0.0,
        0.951476812,
        0.025,
        0.0,
        -1.0,
        -0.0,
        0.0,
        0.951476812,
        0.0,
        -0.307720125,
        -0.025,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    actual = _pose_matrix(
        {"position": [0.025, 0.0, -0.025], "rotation_matrix": rotation}, path="pose"
    )
    assert struct.pack("16d", *actual) == struct.pack("16d", *expected)


@pytest.mark.parametrize(
    "pose",
    [
        {"position": [0, 0, 0]},
        {"position": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 0]},
        {"position": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1], "frame": "world"},
        {
            "position": [0, 0, 0],
            "quaternion_xyzw": [0, 0, 0, 1],
            "rotation_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        },
        {"position": [0, 0, 0], "rotation_matrix": [[1, 0, 0], [0, 1, 0]]},
        {"position": [0, 0, 0], "rotation_matrix": [[2, 0, 0], [0, 1, 0], [0, 0, 1]]},
    ],
)
def test_compact_pose_rejects_ambiguous_or_invalid_orientation(
    pose: dict[str, object],
) -> None:
    from embodichain.lab.task_program.integrations.configured import _pose_matrix

    with pytest.raises((TypeError, ValueError)):
        _pose_matrix(pose, path="pose")


def test_inspector_rejects_mixed_expert_and_rl(evaluation_deployment) -> None:
    import yaml
    from embodichain.cli.task_program import _inspect_deployment

    path, *_ = evaluation_deployment
    config = load_config(path)
    config["rl_task"] = {}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="rl_task and task_program"):
        _inspect_deployment(path)


def test_inspector_explains_backend_parameter_owners_and_monitor_defaults(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import runpy

    inspector = runpy.run_path(
        str(
            _REPOSITORY_ROOT
            / ".agents/skills/add-task-program/scripts/inspect_deployment.py"
        )
    )
    path = _CONFIG_DIRECTORY / "repeated_pick_place/task.tianji_marvin.yaml"
    registered_before = dict(REGISTERED_ENVS)
    summary = inspector["inspect_deployment"](path, explain=True)
    view = summary["resolved_configuration"]
    assert summary["physics"] == view["physics"]["value"] == "default"
    assert view["physics"]["source"]["file"].endswith("envs/tabletop.default.yaml")
    left = next(r for r in view["resources"] if r["resource_id"] == "left")
    assert (
        next(e for e in left["endpoints"] if e["endpoint_id"] == "motion")[
            "control_part"
        ]
        == "left_arm"
    )
    assert view["resource_source"]["file"].endswith("embodiments/tianji_marvin.yaml")
    assert (
        view["runtime_services"]["values"]["control_part_evidence"][
            "minimum_displacement"
        ]
        == 0.004
    )
    entries = {(p["scope"], tuple(p["path"])): p for p in view["parameters"]}
    speed = entries["execution_policy", ("motion", "velocity_limit")]
    assert speed["value"] == 0.2
    assert speed["source"]["kind"] == "component"
    assert speed["source"]["file"].endswith("sequential_ik_verified.yaml")
    lift = entries["integration", ("profile", "skill_options", "pick", "lift_height")]
    assert lift["value"] == 0.05
    assert lift["source"]["kind"] == "deployment_override"
    assert lift["source"]["file"] == str(path.resolve())
    monitors = {(p["monitor"], p["parameter"]): p for p in view["monitor_parameters"]}
    assert monitors["place", "attached_translation_threshold"]["value"] == 0.01
    assert monitors["place", "attached_translation_threshold"]["source"][
        "file"
    ].endswith("integration.tabletop.yaml")
    assert monitors["place", "attached_rotation_threshold"]["value"] == 0.2
    assert (
        monitors["place", "attached_rotation_threshold"]["source"]["kind"]
        == "sdk_default"
    )
    assert dict(REGISTERED_ENVS) == registered_before
    assert inspector["main"]([str(path), "--explain"]) == 0
    text = capsys.readouterr().out
    assert "physics=default" in text
    assert "SDK default (CompositeEffectMonitorCfg)" in text


def test_inspector_explains_named_demo_skill_registry(evaluation_deployment) -> None:
    import runpy
    import yaml

    path, _, _ = evaluation_deployment
    config = load_config(path)
    integration = load_config(config["task_program"]["integration"])
    integration.setdefault("runtime_services", {})["demo_skills"] = {}
    config["task_program"]["integration"] = {"inline": integration}
    path.write_text(yaml.safe_dump(config))
    inspect = runpy.run_path(
        str(
            _REPOSITORY_ROOT
            / ".agents/skills/add-task-program/scripts/inspect_deployment.py"
        )
    )["inspect_deployment"]
    summary = inspect(path, explain=True)
    assert summary["call_count"] > 0
    assert (
        "demo_skills"
        not in summary["resolved_configuration"]["runtime_services"]["values"]
    )


def test_compact_quaternion_normalization_has_one_rotation_identity() -> None:
    from embodichain.lab.task_program.integrations.configured import _pose_matrix
    import struct

    expected = (
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    for quaternion in ([2.0, 0.0, 0.0, 0.0], [-2.0, 0.0, 0.0, 0.0]):
        actual = _pose_matrix(
            {"position": [0, 0, 0], "quaternion_xyzw": quaternion}, path="pose"
        )
        assert struct.pack("16d", *actual) == struct.pack("16d", *expected)


@pytest.mark.parametrize("style", ["inline", "component_override"])
def test_inspector_tracks_policy_inline_and_override_origins(
    evaluation_deployment, style: str
) -> None:
    import runpy
    import yaml

    path, _, _ = evaluation_deployment
    config = load_config(path)
    component = config["task_program"]["execution_policy"]
    original = load_config(component)
    if style == "inline":
        tuned = deepcopy(original)
        tuned["motion"]["velocity_limit"] = 0.3
        tuned["recovery"].pop("skill_timeout", None)
        tuned["recovery"]["action_timeout"] = 120.0
        tuned["recovery"].pop("max_skill_retries", None)
        tuned["recovery"]["max_action_retries"] = 2
        tuned["planner"] = {"type": "toppra"}
        config["task_program"]["execution_policy"] = {"inline": tuned}
        expected_path = [
            "task_program",
            "execution_policy",
            "inline",
            "motion",
            "velocity_limit",
        ]
    else:
        config["task_program"]["execution_policy"] = {
            "component": component,
            "overrides": {
                "motion": {"velocity_limit": 0.3},
                "recovery": {"action_timeout": 120.0},
            },
        }
        expected_path = [
            "task_program",
            "execution_policy",
            "overrides",
            "motion",
            "velocity_limit",
        ]
    path.write_text(yaml.safe_dump(config))
    inspector = runpy.run_path(
        str(
            _REPOSITORY_ROOT
            / ".agents/skills/add-task-program/scripts/inspect_deployment.py"
        )
    )
    summary = inspector["inspect_deployment"](path, explain=True)
    parameter = next(
        p
        for p in summary["resolved_configuration"]["parameters"]
        if p["scope"] == "execution_policy"
        and p["path"] == ["motion", "velocity_limit"]
    )
    assert parameter["value"] == 0.3
    assert parameter["source"]["file"] == str(path.resolve())
    assert parameter["source"]["path"] == expected_path
    timeout = next(
        p
        for p in summary["resolved_configuration"]["parameters"]
        if p["scope"] == "execution_policy"
        and p["path"] == ["recovery", "skill_timeout"]
    )
    assert timeout["value"] == 120.0
    assert timeout["source"]["path"] == [
        *expected_path[:-2],
        "recovery",
        "action_timeout",
    ]
    assert timeout["source"]["kind"] == (
        "inline" if style == "inline" else "deployment_override"
    )
    assert load_config(component) == original
    if style == "inline":
        retries = next(
            p
            for p in summary["resolved_configuration"]["parameters"]
            if p["scope"] == "execution_policy"
            and p["path"] == ["recovery", "max_skill_retries"]
        )
        assert retries["value"] == 2
        assert retries["source"]["path"] == [
            *expected_path[:-2],
            "recovery",
            "max_action_retries",
        ]
        derived = next(
            p
            for p in summary["resolved_configuration"]["parameters"]
            if p["scope"] == "execution_policy" and p["path"] == ["planner", "config"]
        )
        assert derived["value"] == {}
        assert derived["source"]["kind"] == "derived"
        assert derived["source"]["path"] == [
            "task_program",
            "execution_policy",
            "inline",
            "planner",
        ]


def test_inspector_reports_newton_from_selected_environment() -> None:
    import runpy

    inspector = runpy.run_path(
        str(
            _REPOSITORY_ROOT
            / ".agents/skills/add-task-program/scripts/inspect_deployment.py"
        )
    )
    path = _CONFIG_DIRECTORY / "cloth_fold/task.w1.yaml"
    summary = inspector["inspect_deployment"](path, explain=True)
    assert summary["physics"] == "newton"
    assert summary["resolved_configuration"]["physics"]["source"]["file"] == str(
        path.parent / "env.yaml"
    )


def test_inspector_json_stdout_contains_only_the_result(tmp_path: Path) -> None:
    import json
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            str(
                _REPOSITORY_ROOT
                / ".agents/skills/add-task-program/scripts/inspect_deployment.py"
            ),
            str(_CONFIG_DIRECTORY / "repeated_pick_place/task.tianji_marvin.yaml"),
            "--explain",
            "--json",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(result.stdout)
    assert data["errors"] == []
    assert data["deployments"][0]["physics"] == "default"
    assert data["deployments"][0]["resolved_configuration"]["components"][
        "integration"
    ].endswith("integration.tabletop.yaml")


def test_boundary_policy_decoding_keeps_existing_tracking_requirements():
    from embodichain.lab.task_program.integrations.configured import (
        _decode_tracking_policy,
    )

    raw = {
        "kind": "timed",
        "settle_duration": 0.4,
        "boundary_stop": True,
        "boundary_timeout": 2.0,
    }
    policy = _decode_tracking_policy(raw, path="tracking")
    assert policy.boundary_stop and policy.boundary_timeout == 2.0
    assert policy.terminal.settle_duration == 0.4
    assert raw["boundary_stop"] is True
    assert not _decode_tracking_policy({"kind": "timed"}, path="tracking").boundary_stop


def test_observed_feedback_factories_are_closed_and_fingerprint_their_qualification():
    from embodichain.lab.task_program.integrations.extensions import (
        declare_registered_semantic_lowerer_factory,
    )
    from embodichain.lab.sim.atomic_skills import ObservedCartesianControl, SkillOptions

    for kind in ("stack_cube_feedback", "push_cube_feedback"):
        factory = _decode_registered_lowerer({"kind": kind}, path="test.feedback")
        declaration = declare_registered_semantic_lowerer_factory(factory)
        assert (
            declaration.feedback_contract
            == "observed_cartesian.current_state_receipts@1"
        )
        assert factory.target_descriptor == ObservedCartesianControl.descriptor()
        with pytest.raises(ValueError, match="unsupported fields"):
            _decode_registered_lowerer(
                {"kind": kind, "unqualified": True}, path="test.feedback"
            )
    assert (
        type(
            _decode_skill_options(
                {"kind": "observed_cartesian_control"}, path="test.options"
            )
        )
        is SkillOptions
    )


def test_feedback_contract_preserves_legacy_identity_and_seals_active_qualification():
    from dataclasses import replace
    from embodichain.lab.task_program.integrations.catalog import (
        _canonical_value,
        _digest,
    )
    from embodichain.lab.task_program.integrations._configured_services import (
        _ParkLowererFactory,
    )
    from embodichain.lab.task_program.integrations.extensions import (
        declare_registered_semantic_lowerer_factory,
    )

    # The existing Park declaration had exactly these three identity fields
    # before optional feedback qualification was introduced.
    factory = _ParkLowererFactory()
    legacy = _canonical_value(declare_registered_semantic_lowerer_factory(factory))
    assert legacy["fields"] == {
        "factory_type": {
            "type": f"{type(factory).__module__}.{type(factory).__qualname__}"
        },
        "call_id": factory.call_id,
        "revision": factory.revision,
    }
    active = declare_registered_semantic_lowerer_factory(
        _decode_registered_lowerer(
            {"kind": "stack_cube_feedback"}, path="test.feedback"
        )
    )
    token = "observed_cartesian.current_state_receipts@1"
    assert _canonical_value(active)["fields"]["feedback_contract"] == token
    changed = replace(
        active, feedback_contract="observed_cartesian.current_state_receipts@2"
    )
    assert _digest(active) != _digest(changed)


def test_named_components_minimal_integration_and_arm_agnostic_policies(
    tmp_path: Path,
) -> None:
    """Short component names, minimal integrations, and contract-agnostic policies compose cleanly."""
    import yaml

    from embodichain.cli._task_catalog import _config_embodiment_names
    from embodichain.cli.task_program import _inspect_deployment
    from embodichain.utils.config_paths import resolve_component_path

    env_path = _CONFIG_DIRECTORY / "repeated_pick_place" / "envs" / "default.yaml"
    (tmp_path / "env.yaml").write_text(env_path.read_text(encoding="utf-8"))
    (tmp_path / "task_program").mkdir()
    (tmp_path / "task_program" / "program.yaml").write_text(
        yaml.safe_dump(
            {
                "program_id": "minimal_pick_place",
                "targets": {"drop_pose": {"position": [-0.42, -0.08, 0.05]}},
                "program": [
                    {"pick": {"object": "cube"}},
                    {"place": {"object": "cube", "at": "drop_pose"}},
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "task_program" / "integration.yaml").write_text(
        yaml.safe_dump(
            {
                "program_id": "minimal_pick_place",
                "scene_binding": {
                    "rigid_objects": [
                        {
                            "entity_id": "cube",
                            "dynamics": "dynamic",
                            "affordances": [
                                {"entity_id": "cube_grasp", "kind": "antipodal_grasp"}
                            ],
                        }
                    ]
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    for embodiment, policy_name, expected_assurance in (
        ("franka_panda", "open_loop", "projected"),
        ("dual_ur5_dh_pgi_140_80", "open_loop", "projected"),
        ("franka_panda", "verified_motion_gen", "verified"),
        ("dual_ur5_dh_pgi_140_80", "verified_motion_gen", "verified"),
    ):
        deploy_path = tmp_path / f"task.{embodiment}.{policy_name}.yaml"
        deploy_doc = {
            "id": f"MinimalTest-{embodiment}-{policy_name}-v1",
            "environment": {"component": "env.yaml"},
            "embodiment": embodiment,
            "task_program": {
                "program": "task_program/program.yaml",
                "integration": "task_program/integration.yaml",
                "execution_policy": policy_name,
            },
        }
        assert _config_embodiment_names(deploy_doc) == (embodiment,)
        deploy_path.write_text(yaml.safe_dump(deploy_doc, sort_keys=False))
        summary = _inspect_deployment(deploy_path, explain=True)
        assert summary["call_count"] == 2
        assert summary["semantic_calls"] == ["pick", "place"]
        preset = summary["resolved_configuration"]["runtime_presets"][0]
        assert preset["effect_assurance"]["value"] == expected_assurance
        monitors = preset["_effect_monitors"]
        if expected_assurance == "verified":
            assert set(monitors) == {"pick", "place"}
        else:
            assert monitors == {}

    with pytest.raises(FileNotFoundError, match="Available embodiments"):
        resolve_component_path("nonexistent_robot", category="embodiments")


def test_shorthand_slide_integration_matches_explicit_registered_fingerprint(
    tmp_path: Path,
) -> None:
    """Shorthand slide call and kind-inferred skill_options match canonical open_drawer identity."""
    import yaml

    from embodichain.cli.task_program import _inspect_deployment

    official = _CONFIG_DIRECTORY / "open_drawer" / "task.ur5.yaml"
    baseline = _inspect_deployment(official, explain=True)

    (tmp_path / "task_program").mkdir()
    (tmp_path / "task_program" / "program.yaml").write_text(
        yaml.safe_dump(
            {
                "program_id": "slide_open_drawer",
                "instruction": "Open the drawer.",
                "program": {
                    "segment": "open_drawer",
                    "instruction": "Grasp the drawer handle and pull the drawer open.",
                    "steps": {"slide": {"handle": "drawer_handle"}},
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "task_program" / "integration.yaml").write_text(
        yaml.safe_dump(
            {
                "program_id": "slide_open_drawer",
                "scene_binding": {
                    "registry_id": "task_program_open_drawer",
                    "articulations": [{"entity_id": "drawer", "dynamics": "dynamic"}],
                    "links": [
                        {
                            "entity_id": "drawer_handle",
                            "articulation_id": "drawer",
                            "native_link_name": "large_handle_bar",
                            "dynamics": "dynamic",
                        }
                    ],
                },
                "profile": {
                    "skill_options": {
                        "slide": {
                            "direction": "pull",
                            "hand_interp_steps": 12,
                            "approach_distance": 0.1,
                            "translation_distance": 0.18,
                        }
                    }
                },
                "runtime_services": {
                    "registered_semantic_lowerers": [
                        {
                            "kind": "articulation_link_slide",
                            "articulation_id": "drawer",
                            "articulation_simulation_uid": "drawer",
                            "link_entity_id": "drawer_handle",
                            "target_pose_mode": "snapshot",
                        }
                    ]
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    deploy = tmp_path / "task.ur5.yaml"
    deploy.write_text(
        yaml.safe_dump(
            {
                "id": "ShorthandOpenDrawer-v1",
                "environment": {
                    "component": str(
                        (
                            _CONFIG_DIRECTORY / "open_drawer" / "envs" / "default.yaml"
                        ).resolve()
                    )
                },
                "embodiment": "ur5_dh_pgi_140_80",
                "task_program": {
                    "program": "task_program/program.yaml",
                    "integration": "task_program/integration.yaml",
                    "execution_policy": "open_loop",
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    shorthand = _inspect_deployment(deploy, explain=True)
    assert shorthand["semantic_calls"] == ["simulation.articulation_link_slide"]
    assert shorthand["program_fingerprint"] == baseline["program_fingerprint"]


def test_compact_pose_accepts_yaw_deg_and_euler_xyz_deg_matching_quaternion() -> None:
    """Integration pose transforms accept yaw_deg and euler_xyz_deg with exact parity."""
    from embodichain.lab.task_program.integrations.configured import _pose_matrix
    import math

    by_yaw = _pose_matrix({"position": [0.1, -0.2, 0.3], "yaw_deg": 90.0}, path="pose")
    by_quat = _pose_matrix(
        {
            "position": [0.1, -0.2, 0.3],
            "quaternion_xyzw": [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)],
        },
        path="pose",
    )
    assert by_yaw == pytest.approx(by_quat, abs=1e-12)

    by_euler = _pose_matrix(
        {"position": [0.0, 0.0, 0.05], "euler_xyz_deg": [180.0, 0.0, 0.0]}, path="pose"
    )
    by_rot_x = _pose_matrix(
        {"position": [0.0, 0.0, 0.05], "quaternion_xyzw": [1.0, 0.0, 0.0, 0.0]},
        path="pose",
    )
    assert by_euler == pytest.approx(by_rot_x, abs=1e-12)

    with pytest.raises(ValueError, match="exactly one"):
        _pose_matrix(
            {"position": [0, 0, 0], "yaw_deg": 45.0, "euler_xyz_deg": [0, 0, 45.0]},
            path="pose",
        )


def test_stateless_park_auto_registers_and_incremental_skill_options_fill_defaults() -> (
    None
):
    """Stateless park lowerer and omitted program-used skill_options auto-fill with parity."""
    path = _config_path("repeated_pick_place")
    config = _gym_config("repeated_pick_place")
    physical = _physical_components(path, config)
    _, original, _ = _resolve_task_program_components(
        config["task_program"], base_dir=path.parent
    )
    program_with_park = {
        "program_id": original["program_id"],
        "targets": {"drop": {"position": [-0.42, -0.08, 0.05]}},
        "program": [
            {"pick": {"object": "cube"}},
            {"place": {"object": "cube", "at": "drop"}},
            {"park": {"preset": "home"}},
        ],
    }
    explicit_integ = deepcopy(original)
    explicit_integ["profile"] = {
        "skill_options": {
            "pick": {"kind": "pick_up", "lift_height": 0.08},
            "place": {"kind": "place"},
            "simulation.park": {"kind": "move_joints"},
        }
    }
    explicit_integ["runtime_services"] = {
        "registered_semantic_lowerers": [{"kind": "park"}]
    }

    concise_integ = deepcopy(original)
    concise_integ["profile"] = {"skill_options": {"pick": {"lift_height": 0.08}}}
    concise_integ.pop("runtime_services", None)

    skill_profile = deepcopy(physical.embodiment_skill_profile)
    skill_profile["resources"][0]["endpoints"][0]["capabilities"].append(
        "motion.joint_position"
    )

    dep_explicit = _load_configured_task_program_deployment(
        task_program={
            "program": {"inline": program_with_park},
            "integration": {"inline": explicit_integ},
            "execution_policy": "open_loop",
        },
        skill_profile=skill_profile,
        base_dir=path.parent,
    )
    dep_concise = _load_configured_task_program_deployment(
        task_program={
            "program": {"inline": program_with_park},
            "integration": {"inline": concise_integ},
            "execution_policy": "open_loop",
        },
        skill_profile=skill_profile,
        base_dir=path.parent,
    )
    assert (
        dep_concise.integration.integration_fingerprint
        == dep_explicit.integration.integration_fingerprint
    )


def test_verified_builtin_move_held_object_preflights_without_skill_options() -> None:
    """Omitting profile/skill_options still wires built-in move_held_object under verified policies."""
    path = _config_path("repeated_pick_place")
    config = _gym_config("repeated_pick_place")
    physical = _physical_components(path, config)
    _, original, _ = _resolve_task_program_components(
        config["task_program"], base_dir=path.parent
    )

    prog_with_transport = {
        "program_id": original["program_id"],
        "targets": {
            "mid_pose": {"position": [-0.35, 0.0, 0.15]},
            "drop_pose": {"position": [-0.42, 0.08, 0.05]},
        },
        "program": [
            {"pick": {"object": "cube"}},
            {"move_held_object": {"object": "cube", "at": "mid_pose"}},
            {"place": {"object": "cube", "at": "drop_pose"}},
        ],
    }
    minimal_integ = deepcopy(original)
    minimal_integ.pop("profile", None)

    dep = _load_configured_task_program_deployment(
        task_program={
            "program": {"inline": prog_with_transport},
            "integration": {"inline": minimal_integ},
            "execution_policy": "verified_motion_gen",
        },
        skill_profile=physical.embodiment_skill_profile,
        base_dir=path.parent,
    )
    compiled = dep.integration.registration.catalog.preflight(dep.load_program())
    calls = [c.call.semantic_id for seg in compiled.iter_segments() for c in seg.calls]
    assert calls == ["pick", "move_held_object", "place"]
