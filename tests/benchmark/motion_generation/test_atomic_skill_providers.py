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

"""Tests for the OpenDoor, Pour, AxisAlign and PushObject benchmark providers."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from embodichain.lab.sim.atomic_skills import (
    SkillBinding,
    SkillInvocation,
    AxisAlign,
    JointPositionGoal,
    MotionPolicy,
    OpenDoor,
    OpenDoorAffordance,
)
from embodichain.lab.sim.atomic_skills.primitives._helpers import (
    find_symmetric_nearest_xpos,
)
from embodichain.lab.sim.motion.planners import MoveType, ToppraPlanOptions
from embodichain.lab.sim.motion.planners.utils import TrajectorySampleMethod
from embodichain.utils.math import axis_angle_to_rotation_matrix, pose_inv
from embodichain.extensions.benchmarks.motion_generation.config import (
    PlannerSpecCfg,
    load_suite,
)
from embodichain.extensions.benchmarks.motion_generation.contracts import (
    ReplayObservationTrace,
    ReplayObservationWindow,
)
from embodichain.extensions.benchmarks.motion_generation.models import (
    AlgorithmRole,
    BenchmarkCase,
    CaseOutcome,
)
from embodichain.extensions.benchmarks.motion_generation.planners.base import (
    PlannerContext,
)
from embodichain.extensions.benchmarks.motion_generation.planners.toppra import (
    ToppraAdapter,
)
from embodichain.extensions.benchmarks.motion_generation.scenarios import (
    atomic_skill_providers as providers,
)
from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_skill import (
    AtomicSkillScenario,
)
from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_grasps import (
    ActiveCaseGraspPoseGenerator,
)
from embodichain.extensions.benchmarks.motion_generation.contracts import (
    ExecutionObservation,
)
from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_evaluation import (
    signed_rotation_about_axis,
)
from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_policy import (
    with_plan_options,
)
from embodichain.extensions.benchmarks.motion_generation.atomic_skill import (
    create_atomic_skill_provider,
)

CPU = torch.device("cpu")


@pytest.mark.parametrize("mount_yaw", [0.0, math.pi, 0.7])
def test_radial_pre_pick_preserves_tool_tilt_in_the_mounted_base(mount_yaw):
    from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_case_utils import (
        _pre_pick_pose,
    )

    root = torch.eye(4).repeat(3, 1, 1)
    root[:, :3, :3] = _rotation_z(mount_yaw)
    root[:, :3, 3] = torch.tensor([1.0, -2.0, 0.15])
    ready_local = torch.eye(4).repeat(3, 1, 1)
    ready_local[:, :3, :3] = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    )
    ready_local[:, :3, 3] = torch.tensor([0.5, 0.0, 0.4])
    ready = root @ ready_local
    objects_local = torch.eye(4).repeat(3, 1, 1)
    objects_local[:, :3, 3] = torch.tensor(
        [[0.3, 0.0, -0.12], [0.0, 0.3, -0.12], [0.0, -0.3, -0.12]]
    )
    objects = root @ objects_local
    original_ready, original_objects = ready.clone(), objects.clone()
    actual = _pre_pick_pose(
        ready, objects, {"pre_pick_orientation": "base_radial"}, root_pose=root
    )
    for row, yaw in enumerate([0.0, math.pi / 2, -math.pi / 2]):
        expected = _rotation_z(mount_yaw + yaw) @ ready_local[row, :3, :3]
        assert torch.allclose(actual[row, :3, :3], expected, atol=1e-6)
    assert torch.equal(actual[:, :2, 3], objects[:, :2, 3])
    assert torch.allclose(actual[:, 2, 3], torch.full((3,), 0.36))
    assert torch.equal(ready, original_ready)
    assert torch.equal(objects, original_objects)


def test_pre_pick_default_keeps_world_orientation_and_validates_opt_in():
    from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_case_utils import (
        _pre_pick_pose,
    )

    ready = torch.eye(4)[None]
    ready[:, :3, :3] = _rotation_z(0.4)
    objects = torch.eye(4)[None]
    objects[:, :3, 3] = torch.tensor([0.0, 0.4, 0.03])
    actual = _pre_pick_pose(ready, objects, {"pre_pick_height_m": 0.5})
    assert torch.equal(actual[:, :3, :3], ready[:, :3, :3])
    assert torch.equal(actual[0, :3, 3], torch.tensor([0.0, 0.4, 0.5]))
    with pytest.raises(ValueError, match="mounted root pose"):
        _pre_pick_pose(ready, objects, {"pre_pick_orientation": "base_radial"})
    with pytest.raises(ValueError, match="pre_pick_orientation"):
        _pre_pick_pose(ready, objects, {"pre_pick_orientation": "guessed"})
    # A TCP on the base axis has no defined azimuth; retain its orientation.
    axis = _pre_pick_pose(
        ready,
        objects,
        {"pre_pick_orientation": "base_radial"},
        root_pose=torch.eye(4)[None],
    )
    assert torch.equal(axis[:, :3, :3], ready[:, :3, :3])


def test_empty_grasp_geometry_pool_is_a_typed_input_rejection(monkeypatch):
    from embodichain.extensions.benchmarks.motion_generation import _atomic_fixtures
    from embodichain.extensions.benchmarks.motion_generation.scenarios._case_qualification import (
        _CaseQualificationError,
    )

    scenario = AtomicSkillScenario()
    scenario.robot = SimpleNamespace(device=CPU)
    scenario.grasp_model = lambda: None
    scenario.grasp_root_from_tcp = lambda: None
    generator = Mock()
    generator.validated_labels.ranked_world_poses.return_value = [
        (torch.eye(4)[None], torch.tensor([torch.inf]))
    ]
    monkeypatch.setattr(
        _atomic_fixtures,
        "create_parallel_jaw_grasp_pose_generator",
        lambda **kwargs: generator,
    )
    monkeypatch.setattr(
        _atomic_fixtures,
        "create_antipodal_semantics",
        lambda *args, **kwargs: SimpleNamespace(
            affordance=SimpleNamespace(
                validation_attrs=None,
                mesh_vertices=torch.zeros(3, 3),
                mesh_triangles=torch.zeros(1, 3),
            )
        ),
    )
    pose = torch.eye(4)[None]
    with pytest.raises(_CaseQualificationError) as caught:
        scenario._ranked_antipodal_grasp_pools(
            SimpleNamespace(object_id="cube", entity=object()),
            pose,
            torch.tensor([0.0, 0.0, -1.0]),
            seed=17,
            n_sample=10,
            max_candidates=2,
        )
    assert caught.value.qualification_diagnostics == {
        "kind": "grasp_geometry",
        "object_id": "cube",
        "rows": [0],
        "proposal_seed": 17,
        "object_poses": pose.tolist(),
    }


def _contact_trace(*, contact_distances=None, contact_target="cube", **channels):
    """Fixture contacts are 1 mm on both fingers, independent of joint values."""
    if contact_distances is None:
        contact_distances = {
            part: torch.full((*qpos.shape[:2], 2), 0.001)
            for part, qpos in channels.get("gripper_qpos", {}).items()
        }
    return ReplayObservationTrace(
        **channels,
        gripper_contact_distances=contact_distances,
        gripper_contact_targets={part: contact_target for part in contact_distances},
    )


def _case(skill_id: str, batch_size: int, **parameters: object) -> BenchmarkCase:
    return BenchmarkCase(
        suite_version="test_v1",
        track="atomic-skill",
        scenario_id=skill_id,
        case_id=f"atomic-skill:{skill_id}:case:b{batch_size}:s11",
        seed=11,
        batch_size=batch_size,
        num_waypoints=1,
        path_shape="test",
        start_state_bin="pre_action",
        start_qpos=torch.zeros(batch_size, 7),
        target_waypoints=torch.eye(4).repeat(batch_size, 1, 1, 1),
        reference_qpos=torch.zeros(batch_size, 1, 7),
        robot_id="franka_pgi",
        skill_id=skill_id,
        object_id="cube",
        task_difficulty="simple",
        primary_success="task_success",
        full_start_qpos=torch.zeros(batch_size, 9),
        case_parameters=dict(parameters),
    )


def _outcomes(batch_size: int, *, motion_valid: bool = True) -> tuple[CaseOutcome, ...]:
    return tuple(
        CaseOutcome(
            env_index=index,
            planning_success=True,
            finite=True,
            ordered_waypoints_reached=motion_valid,
            motion_valid=motion_valid,
            completed_waypoint_ratio=1.0,
            final_translation_err_mm=0.0,
            final_rotation_err_deg=0.0,
            waypoint_translation_err_mm_mean=0.0,
            waypoint_translation_err_mm_p95=0.0,
            waypoint_translation_err_mm_max=0.0,
            waypoint_rotation_err_deg_mean=0.0,
            waypoint_rotation_err_deg_p95=0.0,
            waypoint_rotation_err_deg_max=0.0,
            joint_limit_violation=False,
            max_normalized_joint_violation=0.0,
            joint_path_length_rad=0.0,
            cartesian_path_length_m=0.0,
            path_efficiency=1.0,
        )
        for index in range(batch_size)
    )


def _observation(batch_size: int, **values: object) -> ExecutionObservation:
    return ExecutionObservation(
        execution_success=torch.ones(batch_size, dtype=torch.bool),
        final_tcp_pose=torch.eye(4).repeat(batch_size, 1, 1),
        joint_tracking_rmse_rad=torch.zeros(batch_size),
        execution_time_ms=1.0,
        task_completion_time_s=0.1,
        **values,
    )


def _rotation_z(angle: float) -> torch.Tensor:
    return axis_angle_to_rotation_matrix(torch.tensor([0.0, 0.0, angle]))


def test_open_door_physical_evaluator_uses_hinge_and_release_windows() -> None:
    case = _case("open_door", 2, target_joint_position=0.5)
    observation = _observation(
        2,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "door_grasp": _contact_trace(
                gripper_qpos={"hand": torch.full((2, 2, 1), 0.5)}
            ),
            "door_actuation": ReplayObservationTrace(
                articulation_joint=torch.tensor([[0.0, 0.0], [0.5, 0.5], [0.5, 0.3]])
            ),
            "door_release": ReplayObservationTrace(
                gripper_qpos={"hand": torch.tensor([[[1.0], [1.0]], [[0.0], [0.0]]])}
            ),
        },
    )

    evaluator = create_atomic_skill_provider("open_door").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(case, observation, _outcomes(2))

    assert [result.task_success for result in results] == [True, False]
    assert results[1].failure_stage == "opened"
    missing = evaluator.evaluate(case, _observation(2), _outcomes(2))
    assert all(result.failure_code == "evidence_unavailable" for result in missing)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize(
    "pickup_offset, peak_angles, expected_errors",
    [(0.0, (0.5, 0.2), (0.0, 0.3)), (0.09, (0.41, 0.68), (0.09, 0.18))],
)
def test_pour_physical_evaluator_uses_frozen_object_reference(
    sign: float,
    pickup_offset: float,
    peak_angles: tuple[float, float],
    expected_errors: tuple[float, float],
) -> None:
    initial = torch.eye(4).repeat(2, 1, 1)
    initial[:, :3, :3] = axis_angle_to_rotation_matrix(torch.tensor([0.0, 0.4, 0.0]))
    poses = initial.unsqueeze(0).repeat(3, 1, 1, 1)
    poses[:, :, 2, 3] = 0.1
    poses[0, :, :3, :3] = initial[:, :3, :3] @ _rotation_z(sign * pickup_offset)
    poses[1, :, :3, :3] = initial[:, :3, :3] @ axis_angle_to_rotation_matrix(
        torch.tensor([[0.0, 0.0, angle * sign] for angle in peak_angles])
    )
    case = _case(
        "pour",
        2,
        object_initial_pose=initial.tolist(),
        object_rotation_axis=[0.0, 0.0, 1.0],
        object_rotation_sign=sign,
        rotate_angle_rad=0.5 * sign,
    )
    settle = poses[-1:].repeat(2, 1, 1, 1)
    observation = _observation(
        2,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "pour_actuation": ReplayObservationTrace(object_pose=poses),
            "pour_settle": _contact_trace(
                object_pose=settle,
                gripper_qpos={"hand": torch.full((2, 2, 1), 0.5)},
            ),
        },
    )

    evaluator = create_atomic_skill_provider("pour").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(case, observation, _outcomes(2))

    assert [result.task_success for result in results] == [True, False]
    assert [
        result.stages[0].measurements["peak_signed_axis_angle_error_rad"]
        for result in results
    ] == pytest.approx(expected_errors, abs=1.0e-6)


def test_pour_requires_terminal_lift_and_retention() -> None:
    initial = torch.eye(4).repeat(2, 1, 1)
    actuation = torch.eye(4).repeat(3, 2, 1, 1)
    actuation[:, :, 2, 3] = 0.1
    actuation[1, :, :3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, 0.5]])
    )
    settle = torch.eye(4).repeat(2, 2, 1, 1)
    settle[:, 1, 2, 3] = 0.1
    terminal_gripper = torch.full((2, 2, 1), 0.5)
    terminal_gripper[:, 1] = 1.0
    case = _case(
        "pour",
        2,
        object_initial_pose=initial.tolist(),
        object_rotation_axis=[0.0, 0.0, 1.0],
        object_rotation_sign=1.0,
        rotate_angle_rad=0.5,
    )
    observation = _observation(
        2,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "pour_actuation": ReplayObservationTrace(object_pose=actuation),
            "pour_settle": _contact_trace(
                object_pose=settle,
                gripper_qpos={"hand": terminal_gripper},
                contact_distances={
                    "hand": torch.tensor(
                        [[[0.001, 0.001], [float("inf"), float("inf")]]]
                    ).repeat(2, 1, 1)
                },
            ),
        },
    )

    evaluator = create_atomic_skill_provider("pour").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(case, observation, _outcomes(2))

    assert [result.failure_stage for result in results] == ["settled", "held"]


def test_axis_align_physical_evaluator_keeps_terminal_retention_separate() -> None:
    initial = torch.eye(4).repeat(2, 1, 1)
    actuation = torch.eye(4).repeat(2, 2, 1, 1)
    actuation[:, :, 2, 3] = 0.1
    actuation[-1, :, :3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([[0.0, 0.0, math.pi / 2], [0.0, 0.0, math.pi / 4]])
    )
    settle = actuation[-1:].clone().repeat(2, 1, 1, 1)
    case = _case(
        "axis_align",
        2,
        object_initial_pose=initial.tolist(),
        internal_axis=[1.0, 0.0, 0.0],
        target_axis=[0.0, 1.0, 0.0],
    )
    observation = _observation(
        2,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "axis_align_grasp": _contact_trace(
                gripper_qpos={"hand": torch.full((2, 2, 1), 0.5)},
            ),
            "axis_align_actuation": ReplayObservationTrace(object_pose=actuation),
            "axis_align_settle": _contact_trace(
                object_pose=settle,
                gripper_qpos={"hand": torch.full((2, 2, 1), 0.5)},
            ),
        },
    )

    evaluator = create_atomic_skill_provider("axis_align").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(case, observation, _outcomes(2))

    assert [result.task_success for result in results] == [True, False]
    assert results[0].stages[-1].stage_id == "held"
    assert results[1].failure_stage == "aligned"


def test_axis_align_requires_lift_and_terminal_alignment() -> None:
    initial = torch.eye(4).repeat(2, 1, 1)
    actuation = torch.eye(4).repeat(2, 2, 1, 1)
    actuation[-1, :, :3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([[0.0, 0.0, math.pi / 2], [0.0, 0.0, math.pi / 2]])
    )
    actuation[:, 1, 2, 3] = 0.1
    settle = actuation[-1:].repeat(2, 1, 1, 1)
    settle[:, 1, :3, :3] = torch.eye(3)
    case = _case(
        "axis_align",
        2,
        object_initial_pose=initial.tolist(),
        internal_axis=[1.0, 0.0, 0.0],
        target_axis=[0.0, 1.0, 0.0],
    )
    observation = _observation(
        2,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "axis_align_grasp": _contact_trace(
                gripper_qpos={"hand": torch.full((2, 2, 1), 0.5)},
            ),
            "axis_align_actuation": ReplayObservationTrace(object_pose=actuation),
            "axis_align_settle": _contact_trace(
                object_pose=settle,
                gripper_qpos={"hand": torch.full((2, 2, 1), 0.5)},
            ),
        },
    )

    evaluator = create_atomic_skill_provider("axis_align").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(case, observation, _outcomes(2))

    assert [result.failure_stage for result in results] == ["aligned", "settled"]


def test_push_object_physical_evaluator_uses_contact_and_support_windows() -> None:
    initial = torch.eye(4).repeat(2, 1, 1)
    target = initial.clone()
    target[:, 1, 3] = 0.1
    contact = initial.unsqueeze(0).repeat(2, 1, 1, 1)
    contact[-1, 0, 1, 3] = 0.001
    actuation = initial.unsqueeze(0).repeat(2, 1, 1, 1)
    actuation[-1] = target
    settle = target.unsqueeze(0).repeat(2, 1, 1, 1)
    case = _case(
        "push_object",
        2,
        object_initial_pose=initial.tolist(),
        target_object_pose=target.tolist(),
        contact_motion_threshold_m=1.0e-5,
        support_plane_tolerance_m=0.01,
    )
    observation = _observation(
        2,
        replay_traces={
            "push_contact": ReplayObservationTrace(object_pose=contact),
            "push_actuation": ReplayObservationTrace(object_pose=actuation),
            "push_settle": ReplayObservationTrace(object_pose=settle),
        },
    )

    evaluator = create_atomic_skill_provider("push_object").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(case, observation, _outcomes(2))

    assert [result.task_success for result in results] == [True, False]
    assert results[0].stages[0].evidence_source == (
        "measured_proxy:object_motion_during_contact"
    )
    assert results[1].failure_stage == "contacted"


def test_push_object_rechecks_in_plane_goal_after_settle() -> None:
    initial = torch.eye(4).reshape(1, 4, 4)
    target = initial.clone()
    target[:, 1, 3] = 0.1
    contact = initial.unsqueeze(0).repeat(2, 1, 1, 1)
    contact[-1, :, 1, 3] = 0.001
    actuation = torch.stack((initial, target))
    settle = target.unsqueeze(0).repeat(2, 1, 1, 1)
    settle[:, :, 0, 3] = 0.05
    case = _case(
        "push_object",
        1,
        object_initial_pose=initial.tolist(),
        target_object_pose=target.tolist(),
        contact_motion_threshold_m=1.0e-5,
        support_plane_tolerance_m=0.01,
    )
    observation = _observation(
        1,
        replay_traces={
            "push_contact": ReplayObservationTrace(object_pose=contact),
            "push_actuation": ReplayObservationTrace(object_pose=actuation),
            "push_settle": ReplayObservationTrace(object_pose=settle),
        },
    )

    evaluator = create_atomic_skill_provider("push_object").physical_evaluator()
    assert evaluator is not None
    result = evaluator.evaluate(case, observation, _outcomes(1))[0]

    assert not result.task_success
    assert result.failure_stage == "on_support_plane"


def _door_affordance() -> OpenDoorAffordance:
    """A handle at local +X around a local +Z hinge through the origin."""
    return OpenDoorAffordance(
        mesh_vertices=torch.tensor(
            [[0.9, -0.1, 0.0], [1.1, -0.1, 0.0], [1.0, 0.2, 0.0]]
        ),
        mesh_triangles=torch.tensor([[0, 1, 2]]),
        rotation_axis=torch.tensor([0.0, 0.0, 1.0]),
        axis_origin=(0.0, 0.0, 0.0),
        joint_name="door_hinge",
        joint_limits=(0.0, math.pi / 2),
    )


def test_registry_exposes_the_four_added_skills() -> None:
    for skill_id in ("open_door", "pour", "axis_align", "push_object"):
        provider = create_atomic_skill_provider(skill_id)
        assert provider.skill_id == skill_id
        assert provider.requires_gripper


def test_door_geometry_matches_the_open_door_primitive() -> None:
    affordance = _door_affordance()
    link_pose = torch.eye(4).repeat(2, 1, 1)
    link_pose[1, :3, 3] = torch.tensor([0.2, -0.1, 0.3])
    grasp_pose = link_pose.clone()
    grasp_pose[:, :3, 3] += torch.tensor([1.0, 0.0, 0.0])
    rotation = torch.tensor([math.pi / 6, math.pi / 3])
    action = SimpleNamespace(device=CPU)
    action._opened_link_and_eef_poses_at_fractions = lambda *args: (
        OpenDoor._opened_link_and_eef_poses_at_fractions(action, *args)
    )

    expected_link, expected_eef = OpenDoor._opened_link_and_eef_poses(
        action,
        link_pose,
        grasp_pose,
        affordance.rotation_axis,
        (0.0, 0.0, 0.0),
        rotation,
        5,
    )
    opened_link, opened_eef = providers._door_opened_poses(
        link_pose, grasp_pose, affordance.rotation_axis, (0.0, 0.0, 0.0), rotation, 5
    )

    assert torch.allclose(opened_link, expected_link, atol=1.0e-6)
    assert torch.allclose(opened_eef, expected_eef, atol=1.0e-6)
    assert torch.allclose(
        providers._door_approach_direction_local(affordance),
        OpenDoor._approach_direction_local(affordance),
    )


def test_door_poses_cover_approach_grasp_every_arc_keyframe_and_retract() -> None:
    from embodichain.lab.sim.atomic_skills import OpenDoorOptions

    affordance = _door_affordance()
    link_pose = torch.eye(4).unsqueeze(0)
    grasp_pose = link_pose.clone()
    grasp_pose[:, 0, 3] = 1.0
    options = OpenDoorOptions(
        hand_interp_steps=3,
        door_waypoint_count=4,
        approach_distance=0.1,
        retract_distance=0.1,
    )

    poses = providers._door_poses(
        link_pose, grasp_pose, affordance, torch.tensor([math.pi / 6]), options
    )

    assert poses.shape == (1, 4 + 3, 4, 4)
    assert torch.allclose(poses[0, 0, :3, 3], torch.tensor([1.0, 0.0, -0.1]), atol=1e-6)
    assert torch.allclose(poses[0, 1], grasp_pose[0])
    angle = math.pi / 6
    assert torch.allclose(
        poses[0, -2, :3, 3],
        torch.tensor([math.cos(angle), math.sin(angle), 0.0]),
        atol=1.0e-6,
    )
    assert torch.allclose(
        poses[0, -1, :3, 3],
        torch.tensor(
            [
                math.cos(angle) - 0.1 * math.sin(angle),
                math.sin(angle) + 0.1 * math.cos(angle),
                0.0,
            ]
        ),
        atol=1.0e-6,
    )
    screened = providers._door_screening_poses(poses)
    assert len(screened) == 5
    assert torch.equal(screened[-2], poses[:, -2])


@pytest.mark.parametrize("twist", [0.0, torch.tensor([0.4, -0.7])])
@pytest.mark.parametrize(
    "offset", [None, torch.tensor([[0.1, -0.02, 0.0], [-0.05, 0.03, 0.02]])]
)
def test_axis_align_geometry_matches_the_axis_align_primitive(twist, offset) -> None:
    object_pose = torch.eye(4).repeat(2, 1, 1)
    object_pose[:, :3, 3] = torch.tensor([-0.4, 0.0, 0.03])
    object_pose[1, :3, :3] = _rotation_z(0.3)
    internal = torch.tensor([1.0, 0.0, 0.0])
    action = SimpleNamespace(device=CPU, num_envs=2)
    action._axis_alignment_parameters = (
        lambda *args: AxisAlign._axis_alignment_parameters(action, *args)
    )

    for target in (
        -object_pose[1, :3, 0],
        torch.tensor([0.0, 0.0, 1.0]),
        torch.tensor([0.0, 1.0, 0.0]),
    ):
        expected = AxisAlign._axis_alignment_parameters(
            action, object_pose, internal, target
        )
        actual = providers._axis_alignment_parameters(object_pose, internal, target)
        for left, right in zip(actual, expected, strict=True):
            assert torch.allclose(left, right, atol=1.0e-6)

    grasp = object_pose.clone()
    grasp[:, :3, :3] = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    reference = grasp.clone()
    reference[:, :3, :3] = torch.diag(torch.tensor([-1.0, 1.0, -1.0]))
    assert torch.allclose(
        providers.nearest_half_turn_pose(grasp, reference),
        find_symmetric_nearest_xpos(grasp, reference),
    )

    upright = torch.tensor([0.0, 0.0, 1.0])
    _, _, rotation_axis, _ = providers._axis_alignment_parameters(
        object_pose, internal, upright
    )
    expected_grasp = AxisAlign._apply_upright_grasp_pre_rotation(
        SimpleNamespace(_UPRIGHT_GRASP_PRE_ROTATION=math.pi / 4),
        grasp,
        rotation_axis,
        torch.ones(2, dtype=torch.bool),
    )
    poses = providers._axis_align_poses(
        object_pose,
        grasp,
        pre_grasp_distance=0.15,
        lift_height=0.16,
        internal_axis=internal,
        target_axis=upright,
        alignment_twist_rad=twist,
        alignment_offset_m=offset,
    )
    assert torch.allclose(poses[:, 1], expected_grasp, atol=1.0e-6)
    torch.testing.assert_close(
        poses[:, 1, :3, 3] - poses[:, 0, :3, 3], 0.15 * expected_grasp[:, :3, 2]
    )
    object_to_eef = torch.bmm(pose_inv(object_pose), expected_grasp)
    lifted_object = torch.bmm(poses[:, 2], pose_inv(object_to_eef))
    expected_aligned = AxisAlign._axis_alignment_eef_keyframes(
        action,
        lifted_object,
        object_to_eef,
        internal,
        upright,
        waypoint_count=1,
        alignment_twist_rad=twist,
        alignment_offset_m=offset,
    )[:, -1]
    assert torch.allclose(poses[:, 3], expected_aligned, atol=1.0e-5)
    aligned_object = torch.bmm(poses[:, 3], pose_inv(object_to_eef))
    expected_position = lifted_object[:, :3, 3] + (0 if offset is None else offset)
    torch.testing.assert_close(aligned_object[:, :3, 3], expected_position)
    assert torch.allclose(
        aligned_object[:, :3, :3] @ internal, upright.expand(2, -1), atol=1.0e-5
    )


@pytest.mark.parametrize("early_filter", [False, True])
@pytest.mark.parametrize("cartesian", [False, True])
def test_axis_offset_rule_keeps_original_envs_and_first_reachable_offset(
    early_filter,
    cartesian,
) -> None:
    """Two independent rows select literal minimal offsets in one shared batch."""
    objects = torch.eye(4).repeat(2, 1, 1)
    objects[:, :3, 3] = torch.tensor([[2.0, 1.0, 0.03], [-1.0, 3.0, 0.03]])
    base = torch.eye(4).repeat(2, 1, 1)
    base[:, :3, 3] = torch.tensor([[1.0, 1.0, 0.0], [-1.0, 2.0, 0.0]])
    grasps = objects.clone()
    grasps[:, :3, :3] = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    calls = []

    def solve(*, pose, joint_seed, **kwargs):
        assert "env_ids" not in kwargs
        success = torch.ones(2, dtype=torch.bool)
        aligned = pose[:, 1, 2].abs() > 0.9
        distance = (pose[:, :2, 3] - objects[:, :2, 3]).norm(dim=-1)
        success &= ~aligned | (distance >= torch.tensor([0.024, 0.099]))
        if aligned.any():
            calls.append(distance.clone())
        return success, joint_seed + 0.01

    scenario = AtomicSkillScenario()
    scenario.robot = SimpleNamespace(
        device=CPU,
        get_control_part_base_pose=lambda **kwargs: base,
        compute_ik=solve,
    )
    scenario.control_part = "arm"
    sampler = Mock(return_value=[grasps[i : i + 1].clone() for i in range(2)])
    scenario._ranked_antipodal_grasp_pools = sampler

    def poses(obj, grasp, *, alignment_offset_m):
        return providers._axis_align_poses(
            obj,
            grasp,
            pre_grasp_distance=0.15,
            lift_height=0.16,
            internal_axis=torch.tensor([0.0, 0.0, 1.0]),
            target_axis=torch.tensor([0.0, 1.0, 0.0]),
            alignment_offset_m=alignment_offset_m,
        )

    chosen, offsets, evidence = providers._select_axis_grasp(
        scenario,
        SimpleNamespace(object_id="cube"),
        objects,
        torch.tensor([0.0, 0.0, -1.0]),
        torch.zeros(2, 7),
        grasps,
        torch.tensor([[-1.0, 0.0, 0.0]]).repeat(2, 1),
        None if cartesian else (0.0, 0.025, 0.1),
        **(
            {
                "offset_candidates": (
                    (0.0, 0.0, 0.0),
                    (-0.025, 0.0, 0.0),
                    (0.0, -0.1, 0.0),
                )
            }
            if cartesian
            else {}
        ),
        grasp_parameters={
            "grasp_sample_count": 10000,
            "grasp_max_candidates": 128,
            "grasp_alignment_max_angle_deg": 10.0,
            "grasp_filter_before_ranking": early_filter,
        },
        build_poses=poses,
        seed=43001,
    )
    sampler.assert_called_once()
    assert sampler.call_args.kwargs["alignment_max_angle_deg"] == 10.0
    assert sampler.call_args.kwargs["filter_alignment_before_ranking"] is early_filter
    torch.testing.assert_close(chosen, grasps)
    torch.testing.assert_close(
        offsets, torch.tensor([[-0.025, 0.0, 0.0], [0.0, -0.1, 0.0]])
    )
    if cartesian:
        assert [row["selected_offset_m"] for row in evidence["rows"]] == [
            [-0.025, 0.0, 0.0],
            [0.0, -0.1, 0.0],
        ]
    else:
        assert [row["selected_inward_distance_m"] for row in evidence["rows"]] == [
            0.025,
            0.1,
        ]
    assert [len(row["rejected"]) for row in evidence["rows"]] == [1, 2]
    # Earlier accepted rows retain their own offset while another row searches.
    torch.testing.assert_close(calls[-1], torch.tensor([0.025, 0.1]))
    final = poses(objects, chosen, alignment_offset_m=offsets)[:, -1]
    aligned = final @ pose_inv(pose_inv(objects) @ chosen)
    torch.testing.assert_close(
        aligned[:, :3, 3], torch.tensor([[1.975, 1.0, 0.19], [-1.0, 2.9, 0.19]])
    )
    torch.testing.assert_close(
        aligned[:, :3, 2],
        torch.tensor([[0.0, 1.0, 0.0]]).repeat(2, 1),
        atol=1e-6,
        rtol=0,
    )


@pytest.mark.parametrize("backend_error", [False, True])
def test_axis_inward_rule_retains_unknowns_and_propagates_backend_errors(
    backend_error,
) -> None:
    objects = torch.eye(4)[None]
    objects[:, 0, 3] = 1.0
    grasps = objects.clone()
    grasps[:, :3, :3] = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    calls = []

    def solve(**kwargs):
        calls.append(kwargs["pose"])
        if backend_error:
            raise RuntimeError("broken backend")
        return torch.zeros(1, dtype=torch.bool), kwargs["joint_seed"]

    scenario = AtomicSkillScenario()
    scenario.robot = SimpleNamespace(
        device=CPU,
        get_control_part_base_pose=lambda **kwargs: torch.eye(4)[None],
        compute_ik=solve,
    )
    scenario.control_part = "arm"
    scenario._ranked_antipodal_grasp_pools = Mock(return_value=[grasps])
    expected = RuntimeError if backend_error else providers._AntipodalGraspSearchError
    match = "broken backend" if backend_error else "environment rows.*0.*0.0, 0.1"
    with pytest.raises(expected, match=match):
        providers._select_axis_grasp(
            scenario,
            SimpleNamespace(object_id="cube"),
            objects,
            torch.tensor([0.0, 0.0, -1.0]),
            torch.zeros(1, 7),
            grasps,
            torch.tensor([[-1.0, 0.0, 0.0]]),
            (0.0, 0.1),
            grasp_parameters={
                "grasp_sample_count": 10000,
                "grasp_max_candidates": 128,
                "grasp_alignment_max_angle_deg": 10.0,
            },
            build_poses=lambda obj, grasp, **kwargs: grasp[:, None],
            seed=43001,
        )
    assert len(calls) == (1 if backend_error else 2)


@pytest.mark.parametrize("values", [[0.1], [0.0, 0.1, 0.1], [0.0, float("nan")]])
def test_axis_inward_rule_requires_an_explicit_ordered_bounded_search(values) -> None:
    with pytest.raises(ValueError, match="alignment_inward_candidates_m"):
        providers._axis_align_inward_distances(
            {"alignment_inward_candidates_m": values}
        )
    with pytest.raises(ValueError, match="Choose"):
        providers._axis_align_inward_distances(
            {
                "alignment_inward_candidates_m": [0.0, 0.1],
                "alignment_offset_m": [0, 0, 0],
            }
        )


class _StopAfterSampling(Exception):
    """Stop case generation once the grasp pool request is observed."""


@pytest.mark.parametrize(
    "target_axis,upright_row_zero",
    [([0.0, 0.0, 1.0], True), ([0.0, 1.0, 0.0], False)],
)
@pytest.mark.parametrize("search", [True, False])
def test_axis_align_screen_closes_upright_rows_at_the_pre_rotated_grasp(
    monkeypatch, target_axis, upright_row_zero, search
) -> None:
    """GraspKit qualifies closure at the TCP rotation AxisAlign executes."""
    objects = torch.eye(4).repeat(2, 1, 1)
    objects[:, :3, 3] = torch.tensor([[-0.4, 0.0, 0.025], [-0.4, 0.1, 0.025]])
    # Row 1 already points its internal X up, so it is never an upright row.
    objects[1, :3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([[0.0, -math.pi / 2, 0.0]])
    )[0]
    scenario = AtomicSkillScenario()
    sample = Mock(side_effect=_StopAfterSampling)
    monkeypatch.setattr(scenario, "_ranked_antipodal_grasp_pools", sample)
    scenario.robot = SimpleNamespace(
        device=CPU,
        cfg=SimpleNamespace(solver_cfg={"arm": SimpleNamespace(tcp=torch.eye(4))}),
        get_qpos=lambda name=None: torch.zeros(2, 7 if name else 9),
        get_joint_ids=lambda name: list(range(7)),
        compute_fk=lambda *args, **kwargs: torch.eye(4).repeat(2, 1, 1),
        compute_ik=lambda *, pose, joint_seed, name: (
            torch.ones(2, dtype=torch.bool),
            joint_seed,
        ),
        get_control_part_base_pose=lambda **kwargs: torch.eye(4).repeat(2, 1, 1),
    )
    handle = SimpleNamespace(object_id="cube", entity=Mock(), config={})
    scenario.activate_object = lambda object_id: handle
    scenario.restore_base_robot = lambda: None
    scenario.randomize_object_pose = lambda *args, **kwargs: objects.clone()
    scenario.set_robot_start = lambda *args, **kwargs: None
    config = {
        "name": "closure_rotation",
        "object": "cube",
        "grasp_source": "antipodal",
        "approach_direction": [0.0, 0.0, -1.0],
        "internal_axis": [1.0, 0.0, 0.0],
        "target_axis": target_axis,
        "alignment_inward_candidates_m": [0.0, 0.05],
        "pre_action_settle_steps": 0,
    }

    if not search:
        del config["alignment_inward_candidates_m"]
    with pytest.raises(_StopAfterSampling):
        create_atomic_skill_provider("axis_align").generate_case(
            scenario,
            SimpleNamespace(
                suite_version="test_v1", robot=SimpleNamespace(id="franka_robotiq")
            ),
            SimpleNamespace(id="atomic-test"),
            config,
            seed=43001,
            batch_size=2,
        )

    rotation = sample.call_args.kwargs["closure_tcp_rotation"]
    expected = torch.eye(3).repeat(2, 1, 1)
    if upright_row_zero:
        # Internal X to world Z turns about -Y; the grasp leads by 45 degrees.
        expected[0] = axis_angle_to_rotation_matrix(
            torch.tensor([[0.0, math.pi / 4, 0.0]])
        )[0]
    torch.testing.assert_close(rotation, expected, atol=1e-6, rtol=0)
    # The screen rotation is exactly the one the planned grasp waypoint applies.
    grasp = objects.clone()
    grasp[:, :3, :3] = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    planned = providers._axis_align_poses(
        objects,
        grasp,
        pre_grasp_distance=0.15,
        lift_height=0.16,
        internal_axis=torch.tensor([1.0, 0.0, 0.0]),
        target_axis=torch.tensor(target_axis),
    )[:, 1]
    torch.testing.assert_close(
        planned[:, :3, :3], rotation @ grasp[:, :3, :3], atol=1e-6, rtol=0
    )
    torch.testing.assert_close(planned[:, :3, 3], grasp[:, :3, 3])


@pytest.mark.parametrize(
    "config",
    [
        {"alignment_offset_candidates_m": []},
        {"alignment_offset_candidates_m": [[0.0, 0.1]]},
        {"alignment_offset_candidates_m": [[0.0, 0.1, float("nan")]]},
        {
            "alignment_offset_candidates_m": [[0.0, 0.1, 0.2]],
            "alignment_offset_m": [0, 0, 0],
        },
        {
            "alignment_offset_candidates_m": [[0.0, 0.1, 0.2]],
            "alignment_inward_candidates_m": [0, 0.1],
        },
    ],
)
def test_axis_cartesian_rule_requires_finite_offsets_and_one_position_rule(config):
    with pytest.raises(ValueError, match="alignment_offset_candidates_m"):
        providers._axis_align_offset_candidates(config)


@pytest.mark.parametrize("use_arrival_region", [False, True])
def test_grasp_screen_qualifies_original_targets_with_declared_arrival_region(
    use_arrival_region,
):
    """A bounded prismatic chain reaches 1.005 within 1 cm, but not 1.03."""
    from embodichain.extensions.benchmarks.motion_generation.config import ProtocolCfg

    def ik(*, pose, joint_seed, **kwargs):
        x = pose[:, 0, 3]
        return (x >= 0) & (x <= 1), x[:, None].clamp(0, 1)

    def fk(*, qpos, **kwargs):
        pose = torch.eye(4).repeat(len(qpos), 1, 1)
        pose[:, 0, 3] = qpos[:, 0]
        return pose

    scenario = AtomicSkillScenario()
    scenario.robot = SimpleNamespace(
        device=CPU,
        compute_ik=ik,
        compute_fk=fk,
        get_qpos_limits=lambda **kwargs: torch.tensor([[[0.0, 1.0]]]),
    )
    grasp = torch.eye(4).repeat(2, 1, 1)
    targets = grasp[:, None].repeat(1, 4, 1, 1)
    targets[:, :, 0, 3] = torch.tensor(
        [[0.25, 0.5, 0.75, 1.005], [0.25, 0.5, 0.75, 1.03]]
    )
    original = targets.clone()
    _, found = scenario._screen_antipodal_grasp_rows(
        [grasp[i : i + 1] for i in range(2)],
        torch.tensor([0.0, 0.0, 1.0]),
        torch.zeros(2, 1),
        alignment_max_angle_deg=10.0,
        waypoint_poses=lambda _: targets.unbind(1),
        **(
            {
                "reference_protocol": ProtocolCfg(
                    position_threshold_m=0.01, rotation_threshold_rad=0.1
                )
            }
            if use_arrival_region
            else {}
        ),
    )
    assert found.tolist() == ([True, False] if use_arrival_region else [False, False])
    torch.testing.assert_close(targets, original, rtol=0, atol=0)


def test_pour_approach_choices_preserve_elevation_budget_and_frozen_rows() -> None:
    objects = torch.eye(4).repeat(2, 1, 1)
    objects[:, 0, 3] = torch.tensor([0.3, 0.4])
    base = torch.tensor([-1.0, 0.0, -1.0]) / math.sqrt(2)
    direction90 = torch.tensor([0.0, -1.0, -1.0]) / math.sqrt(2)

    def make_grasp(direction, position):
        x = (
            torch.tensor([0.0, 1.0, 0.0])
            if abs(float(direction[0])) > 0.5
            else torch.tensor([1.0, 0.0, 0.0])
        )
        result = torch.eye(4)
        result[:3, :3] = torch.stack(
            (x, torch.linalg.cross(direction, x), direction), dim=1
        )
        result[:3, 3] = position
        return result

    first = make_grasp(base, objects[0, :3, 3])
    second = make_grasp(direction90, objects[1, :3, 3])
    samples = []

    def pools(handle, pose, directions, **kwargs):
        torch.testing.assert_close(pose, objects)
        samples.append((directions.clone(), kwargs["max_candidates"]))
        if len(samples) == 1:
            return [first[None], first.new_empty((0, 4, 4))]
        return [second.new_empty((0, 4, 4)), second[None]]

    scenario = AtomicSkillScenario()
    scenario.control_part = "arm"
    scenario.robot = SimpleNamespace(
        device=CPU,
        compute_ik=lambda **kw: (
            torch.ones(2, dtype=torch.bool),
            kw["joint_seed"] + 0.01,
        ),
    )
    scenario._ranked_antipodal_grasp_pools = pools

    def build(obj, grasp):
        return providers._pour_poses(
            obj,
            grasp,
            pre_grasp_distance=0.15,
            lift_height=0.16,
            internal_axis=torch.tensor([1.0, 0.0, 0.0]),
            rotate_angle=math.pi / 4,
        )

    grasp, directions, evidence = providers._select_pour_approach_grasp(
        scenario,
        SimpleNamespace(object_id="cube"),
        objects,
        base,
        torch.zeros(2, 7),
        ((0.0, 2), (math.pi / 2, 1)),
        grasp_parameters={
            "grasp_sample_count": 10000,
            "grasp_alignment_max_angle_deg": 10.0,
            "grasp_filter_before_ranking": True,
        },
        build_poses=build,
        seed=43001,
    )
    torch.testing.assert_close(grasp, torch.stack((first, second)))
    torch.testing.assert_close(
        directions, torch.stack((base, direction90)), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(directions[:, 2], torch.full((2,), -1 / math.sqrt(2)))
    assert [n for _, n in samples] == [2, 1] and evidence[
        "total_candidate_allocation"
    ] == 3
    torch.testing.assert_close(samples[1][0][0], base)
    assert [r["selected_yaw_offset_rad"] for r in evidence["rows"]] == [
        0.0,
        math.pi / 2,
    ]
    assert evidence["rows"][1]["rejected"][0]["available_candidates"] == 0
    targets = build(objects, grasp)
    relative = pose_inv(objects) @ grasp
    poured = targets[:, 3] @ pose_inv(relative)
    returned = targets[:, 4] @ pose_inv(relative)
    expected = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1 / math.sqrt(2), -1 / math.sqrt(2)],
            [0.0, 1 / math.sqrt(2), 1 / math.sqrt(2)],
        ]
    )
    torch.testing.assert_close(
        poured[:, :3, :3], expected.expand(2, -1, -1), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        returned[:, :3, :3], torch.eye(3).expand(2, -1, -1), atol=1e-6, rtol=0
    )


def test_pour_approach_choices_rotate_each_rows_yaw_following_direction() -> None:
    objects = torch.eye(4).repeat(2, 1, 1)
    base = torch.tensor([-1.0, 0.0, -1.0]) / math.sqrt(2)
    yaws = torch.tensor([math.pi / 6, -math.pi / 9])
    rows = torch.stack(
        (
            torch.cos(yaws) * base[0] - torch.sin(yaws) * base[1],
            torch.sin(yaws) * base[0] + torch.cos(yaws) * base[1],
            base[2].expand(2),
        ),
        dim=1,
    )
    # Row 1 rotated a quarter turn about world Z: (x, y, z) -> (-y, x, z).
    turned = torch.stack((-rows[1, 1], rows[1, 0], rows[1, 2]))
    samples = []

    def pools(handle, pose, directions, **kwargs):
        samples.append(directions.clone())
        empty = pose.new_empty((0, 4, 4))
        if len(samples) == 1:
            return [torch.eye(4)[None], empty]
        return [empty, torch.eye(4)[None]]

    def screen(pools, directions, start, *, initial_selection, initial_found, **kw):
        solved = torch.tensor([len(pool) > 0 for pool in pools])
        return initial_selection, initial_found | solved

    scenario = AtomicSkillScenario()
    scenario._ranked_antipodal_grasp_pools = pools
    scenario._screen_antipodal_grasp_rows = screen

    _, directions, evidence = providers._select_pour_approach_grasp(
        scenario,
        SimpleNamespace(object_id="cube"),
        objects,
        rows,
        torch.zeros(2, 7),
        ((0.0, 1), (math.pi / 2, 1)),
        grasp_parameters={
            "grasp_sample_count": 10,
            "grasp_alignment_max_angle_deg": 10.0,
        },
        build_poses=lambda *args, **kwargs: None,
        seed=1,
    )
    torch.testing.assert_close(samples[0], rows)
    torch.testing.assert_close(
        samples[1], torch.stack((rows[0], turned)), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        directions, torch.stack((rows[0], turned)), atol=1e-6, rtol=0
    )
    assert [r["selected_yaw_offset_rad"] for r in evidence["rows"]] == [
        0.0,
        math.pi / 2,
    ]


@pytest.mark.parametrize(
    "choices,total",
    [
        ([{"yaw_offset_rad": 0.0, "max_candidates": 4}], 3),
        (
            [
                {"yaw_offset_rad": 0.0, "max_candidates": 1},
                {"yaw_offset_rad": 0.0, "max_candidates": 1},
            ],
            3,
        ),
        ([{"yaw_offset_rad": math.pi / 2, "max_candidates": 1}], 3),
    ],
)
def test_pour_approach_choices_require_nominal_priority_and_total_budget(
    choices, total
) -> None:
    with pytest.raises(ValueError):
        providers._pour_approach_candidates(
            {"grasp_approach_candidates": choices, "grasp_max_candidates": total}
        )


def test_pour_poses_rotate_the_held_object_about_its_axis_and_return() -> None:
    object_pose = torch.eye(4).unsqueeze(0)
    object_pose[:, :3, :3] = _rotation_z(0.4)
    grasp = object_pose.clone()
    grasp[:, :3, 3] += torch.tensor([0.0, 0.0, 0.02])
    internal = torch.tensor([1.0, 0.0, 0.0])

    poses = providers._pour_poses(
        object_pose,
        grasp,
        pre_grasp_distance=0.15,
        lift_height=0.16,
        internal_axis=internal,
        rotate_angle=-0.7,
    )

    assert poses.shape == (1, 5, 4, 4)
    assert torch.allclose(poses[:, 4], poses[:, 2])
    object_to_eef = torch.bmm(pose_inv(object_pose), grasp)
    lifted = torch.bmm(poses[:, 2], pose_inv(object_to_eef))
    poured = torch.bmm(poses[:, 3], pose_inv(object_to_eef))
    world_axis = lifted[0, :3, :3] @ internal
    assert torch.allclose(poured[0, :3, :3] @ internal, world_axis, atol=1.0e-6)
    assert signed_rotation_about_axis(
        lifted[:, :3, :3], poured[:, :3, :3], world_axis.unsqueeze(0)
    ).item() == pytest.approx(-0.7, abs=1.0e-5)
    assert torch.allclose(poured[:, :3, 3], lifted[:, :3, 3], atol=1.0e-6)


def test_push_poses_can_keep_the_contact_behind_the_nearest_target_face() -> None:
    yaw = math.radians(20.0)
    rotation = torch.tensor(
        [
            [math.cos(yaw), -math.sin(yaw), 0.0],
            [math.sin(yaw), math.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    object_pose = torch.eye(4)[None]
    object_pose[:, :3, :3] = rotation
    target_pose = object_pose.clone()
    target_pose[:, 1, 3] += 0.10
    arguments = dict(
        contact_distance=0.04,
        approach_height=0.1,
        retract_height=0.1,
        push_overshoot=0.0,
        contact_frame_to_eef=torch.eye(4),
        object_contact_offset=torch.zeros(3),
    )

    along_push = providers._push_poses(object_pose, target_pose, **arguments)
    along_face = providers._push_poses(
        object_pose, target_pose, contact_along_target_face=True, **arguments
    )

    direction = torch.tensor([0.0, 1.0, 0.0])
    torch.testing.assert_close(along_push[0, 1, :3, 3], -direction * 0.04)
    # The target's +y face is nearest the push; the contact sits behind it.
    torch.testing.assert_close(along_face[0, 1, :3, 3], -rotation[:, 1] * 0.04)
    torch.testing.assert_close(
        along_face[0, 2, :3, 3] - along_face[0, 1, :3, 3], direction * 0.10
    )
    torch.testing.assert_close(along_face[0, 1, :3, :3], along_push[0, 1, :3, :3])


def test_push_contact_distance_from_face_follows_the_pushed_side() -> None:
    yaw = math.radians(20.0)
    object_pose = torch.eye(4).repeat(2, 1, 1)
    object_pose[:, :3, :3] = torch.tensor(
        [
            [math.cos(yaw), -math.sin(yaw), 0.0],
            [math.sin(yaw), math.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    half = torch.tensor([0.035, 0.021, 0.021])
    corners = torch.tensor(
        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)],
        dtype=torch.float32,
    )
    vertices = corners * half
    arguments = dict(
        face_distance=0.0155,
        object_contact_offset=torch.tensor([0.0, 0.0, 0.005]),
        contact_along_target_face=True,
    )
    lateral = object_pose.clone()
    lateral[:, 1, 3] += 0.10
    toward_base = object_pose.clone()
    toward_base[:, 0, 3] += 0.08

    # The nearest face of a yawed box is pushed, so its own half-extent counts.
    assert providers._push_contact_distance_from_face(
        vertices, object_pose, lateral, **arguments
    ) == pytest.approx(0.021 + 0.0155)
    assert providers._push_contact_distance_from_face(
        vertices, object_pose, toward_base, **arguments
    ) == pytest.approx(0.035 + 0.0155)
    with pytest.raises(ValueError, match="same rear-face extent"):
        providers._push_contact_distance_from_face(
            torch.stack((vertices, vertices * 1.2)),
            object_pose,
            lateral,
            **arguments,
        )


def test_push_poses_place_the_tcp_behind_the_object_and_push_to_target() -> None:
    object_pose = torch.eye(4).repeat(2, 1, 1)
    object_pose[:, 0, 3] = torch.tensor([0.4, 0.5])
    target_pose = object_pose.clone()
    target_pose[:, 1, 3] += torch.tensor([0.12, -0.12])

    poses = providers._push_poses(
        object_pose,
        target_pose,
        contact_distance=0.03,
        approach_height=0.1,
        retract_height=0.08,
        push_overshoot=0.0,
        contact_frame_to_eef=torch.eye(4),
        object_contact_offset=torch.tensor([0.0, 0.0, -0.01]),
    )

    direction = torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    contact = object_pose[:, :3, 3] - direction * 0.03 + torch.tensor([0.0, 0.0, -0.01])
    assert torch.allclose(poses[:, 0, :3, 3], contact + torch.tensor([0.0, 0.0, 0.1]))
    assert torch.allclose(poses[:, 1, :3, 3], contact)
    assert torch.allclose(poses[:, 2, :3, 3], contact + direction * 0.12)
    assert torch.allclose(
        poses[:, 3, :3, 3], contact + direction * 0.12 + torch.tensor([0.0, 0.0, 0.08])
    )
    assert torch.allclose(
        poses[:, 1, :3, 2], torch.tensor([0.0, 0.0, -1.0]).expand(2, -1)
    )
    with pytest.raises(ValueError, match="non-zero in-plane displacement"):
        providers._push_poses(
            object_pose,
            object_pose,
            contact_distance=0.03,
            approach_height=0.1,
            retract_height=0.1,
            push_overshoot=0.0,
            contact_frame_to_eef=torch.eye(4),
            object_contact_offset=torch.zeros(3),
        )


def test_signed_rotation_about_axis_recovers_both_directions() -> None:
    reference = _rotation_z(0.2).unsqueeze(0).repeat(3, 1, 1)
    current = torch.stack(
        (_rotation_z(0.2 + 1.1), _rotation_z(0.2 - 2.5), _rotation_z(0.2))
    )
    axis = torch.tensor([0.0, 0.0, 1.0]).expand(3, -1)

    angle = signed_rotation_about_axis(reference, current, axis)

    assert torch.allclose(angle, torch.tensor([1.1, -2.5, 0.0]), atol=1.0e-5)
    assert torch.allclose(
        signed_rotation_about_axis(reference, current, -axis),
        torch.tensor([-1.1, 2.5, 0.0]),
        atol=1.0e-5,
    )


def test_frozen_validated_grasps_keep_one_physical_tcp_per_row() -> None:
    generator = ActiveCaseGraspPoseGenerator()
    target = torch.eye(4).repeat(2, 1, 1)
    target[:, 2, 3] = 0.5
    grasp = target.clone()
    grasp[:, 2, 3] += torch.tensor([0.008, -0.018])
    generator.activate(target, grasp, validated_cache="physical")
    labels = generator.validated_labels
    assert labels is not None
    local, order, key = labels(None, None, None, target, None, middle_gap=0.2)
    assert key == "physical" and order.tolist() == [[0], [1]]
    torch.testing.assert_close(target @ local[order[:, 0]], grasp)
    with pytest.raises(ValueError, match="Frozen label batch"):
        labels(None, None, None, target[:1], None)
    generator.deactivate()
    assert generator.validated_labels is None
    generator.activate(target, grasp)
    assert generator.validated_labels is None


def test_active_case_grasp_generator_replays_the_frozen_target_local_grasp() -> None:
    fallback = Mock()
    generator = ActiveCaseGraspPoseGenerator(fallback)
    target = torch.eye(4).unsqueeze(0)
    grasp = target.clone()
    grasp[:, :3, 3] = torch.tensor([0.1, 0.0, 0.0])
    moved_target = target.clone()
    moved_target[:, :3, :3] = _rotation_z(math.pi / 2)
    moved_target[:, :3, 3] = torch.tensor([1.0, 0.0, 0.0])

    generator.activate(target, grasp)
    rows = generator.get_valid_grasp_poses(
        mesh_vertices=torch.zeros(3, 3),
        mesh_triangles=torch.zeros(1, 3, dtype=torch.long),
        obj_poses=moved_target.repeat(2, 1, 1),
        approach_direction=torch.tensor([0.0, 0.0, -1.0]),
    )
    success, best, cost = generator.get_best_grasp_poses(
        mesh_vertices=torch.zeros(3, 3),
        mesh_triangles=torch.zeros(1, 3, dtype=torch.long),
        obj_poses=moved_target,
        approach_direction=torch.tensor([0.0, 0.0, -1.0]),
    )

    assert len(rows) == 2
    assert torch.allclose(
        rows[1][0][0, :3, 3], torch.tensor([1.0, 0.1, 0.0]), atol=1e-6
    )
    assert success.tolist() == [True] and cost.tolist() == [0.0]
    assert torch.allclose(best[0, :3, 3], torch.tensor([1.0, 0.1, 0.0]), atol=1e-6)
    fallback.get_valid_grasp_poses.assert_not_called()

    generator.deactivate()
    generator.get_valid_grasp_poses(
        mesh_vertices=torch.zeros(3, 3),
        mesh_triangles=torch.zeros(1, 3, dtype=torch.long),
        obj_poses=target,
        approach_direction=torch.tensor([0.0, 0.0, -1.0]),
    )
    fallback.get_valid_grasp_poses.assert_called_once()
    with pytest.raises(RuntimeError, match="No frozen benchmark grasp"):
        ActiveCaseGraspPoseGenerator().get_best_grasp_poses(
            mesh_vertices=torch.zeros(3, 3),
            mesh_triangles=torch.zeros(1, 3, dtype=torch.long),
            obj_poses=target,
            approach_direction=torch.tensor([0.0, 0.0, -1.0]),
        )


def test_backend_plan_options_fill_only_unset_motion_generation_policies() -> None:
    options = ToppraPlanOptions(sample_interval=40)
    explicit = ToppraPlanOptions(sample_interval=10)

    def invocation(policy: MotionPolicy) -> SkillInvocation:
        return SkillInvocation(
            skill_id="move_joints",
            goal=JointPositionGoal(torch.zeros(1, 7)),
            binding=Mock(spec=SkillBinding),
            motion_policy=policy,
        )

    filled = with_plan_options(invocation(MotionPolicy(strategy="motion_gen")), options)
    kept = with_plan_options(
        invocation(
            MotionPolicy(
                strategy="motion_gen", plan_opts=explicit, acceleration_limit=0.7
            )
        ),
        options,
    )
    interpolated = with_plan_options(invocation(MotionPolicy()), options)

    assert filled.motion_policy.plan_opts.sample_interval == 40
    assert filled.motion_policy.acceleration_limit is None
    assert kept.motion_policy.plan_opts.sample_interval == 10
    assert kept.motion_policy.acceleration_limit == 0.7
    assert interpolated.motion_policy.plan_opts is None


def test_toppra_adapter_serves_atomic_skills_and_joint_cases() -> None:
    robot = Mock()
    robot.get_qvel_limits.return_value = torch.ones(1, 7)
    adapter = ToppraAdapter(
        PlannerSpecCfg(
            id="toppra",
            adapter="toppra",
            role=AlgorithmRole.DIAGNOSTIC_BASELINE.value,
            config={},
        ),
        PlannerContext(
            robot=robot,
            control_part="arm",
            device=CPU,
            sample_interval=40,
            joint_velocity_limit_rad_s=0.3,
            joint_acceleration_limit_rad_s2=0.6,
        ),
    )
    adapter.motion_generator = Mock()
    case = replace(
        _case("move_joints", 1, motion_validity="ordered_joint_waypoints"),
        reference_qpos=torch.full((1, 1, 7), 0.25),
    )

    adapter.plan(case)

    targets, options = adapter.motion_generator.generate.call_args.args
    assert {"atomic_skill", "joint_waypoint"} <= adapter.capabilities
    assert targets[0].move_type is MoveType.JOINT_MOVE
    assert torch.equal(targets[0].qpos, case.reference_qpos[:, 0])
    assert options.plan_opts.constraints == {
        "velocity": [0.3] * 7,
        "acceleration": [0.6] * 7,
    }
    atomic = adapter.atomic_plan_options()
    on_clock = adapter.atomic_plan_options(control_dt=0.04)
    assert atomic.stop_at_waypoints is False
    assert on_clock.stop_at_waypoints is True
    assert on_clock.sample_method is TrajectorySampleMethod.TIME
    assert on_clock.sample_interval == 0.04
    assert on_clock.constraints == atomic.constraints
    with pytest.raises(ValueError, match="control_dt"):
        adapter.atomic_plan_options(control_dt=0.0)
    assert atomic.sample_method is TrajectorySampleMethod.QUANTITY
    assert atomic.sample_interval == 40
    assert atomic.constraints == {"velocity": [0.3] * 7, "acceleration": [0.6] * 7}


def test_replay_measures_hinge_at_segment_end_and_peak_object_rotation() -> None:
    state = {"step": 0}
    scenario = AtomicSkillScenario()
    scenario.simulation = Mock()
    scenario.simulation.update.side_effect = lambda step: state.update(
        step=state["step"] + step
    )
    scenario.robot = Mock()
    scenario.robot.get_qpos.side_effect = lambda: torch.zeros(1, 7)
    scenario.robot.get_joint_ids.return_value = list(range(7))
    scenario.robot.joint_names = [f"joint_{index}" for index in range(7)]
    scenario.track = Mock(
        config={
            "physics": {"steps_per_waypoint": 1, "hold_steps": 0, "hold_sim_steps": 1}
        }
    )
    entity = Mock()
    initial = torch.eye(4).unsqueeze(0)
    initial[:, :3, :3] = _rotation_z(0.2)

    def object_pose(to_matrix: bool) -> torch.Tensor:
        pose = initial.clone()
        pose[:, :3, :3] = _rotation_z(0.2 - 0.1 * state["step"])
        return pose

    entity.get_local_pose.side_effect = object_pose
    scenario._objects = {"cube": SimpleNamespace(entity=entity)}
    compiled = SimpleNamespace(
        trajectory=SimpleNamespace(positions=torch.zeros(1, 5, 7), velocities=None),
        plan_success=torch.tensor([True]),
    )
    provider = Mock()
    provider.lift_segment_start.return_value = None
    provider.object_rotation_segment.return_value = (1, 3)
    provider.replay_observation_windows.return_value = (
        ReplayObservationWindow("pour_trace", 1, 3, frozenset({"object_pose"})),
    )
    case = _case(
        "pour",
        1,
        object_initial_pose=initial.tolist(),
        object_rotation_axis=[0.0, 0.0, 1.0],
        object_rotation_sign=-1.0,
    )

    metrics = scenario._replay_runtime().replay_physics(
        compiled, case, provider, collect_metrics=True
    )

    # Include the pickup rotation before the pour window in the frozen-frame tilt.
    assert metrics.object_rotation_peak_signed_rad.item() == pytest.approx(
        -0.3, abs=1e-5
    )
    assert metrics.replay_traces["pour_trace"].object_pose.shape == (3, 1, 4, 4)

    state["step"] = 0
    articulation = Mock()
    articulation.joint_qpos.side_effect = lambda name: torch.tensor(
        [0.1 * state["step"]]
    )
    scenario._objects = {}
    scenario._articulations = {"microwave": articulation}
    compiled.segment = Mock(return_value=SimpleNamespace(start=1, stop=3))
    provider.articulation_effect_segment.return_value = "open"
    provider.replay_observation_windows.return_value = ()
    door_case = replace(
        _case("open_door", 1, target_joint="door_hinge"), object_id="microwave"
    )

    metrics = scenario._replay_runtime().replay_physics(
        compiled, door_case, provider, collect_metrics=True
    )

    compiled.segment.assert_called_once_with(0, "open")
    assert metrics.articulation_joint_effect_end.item() == pytest.approx(0.3)
    assert metrics.articulation_joint_final.item() == pytest.approx(0.5)


def test_door_pour_align_push_suite_declares_the_four_skills() -> None:
    suite = load_suite("atomic_franka_robotiq_door_pour_align_push")
    track = suite.enabled_tracks()[0]

    assert [spec.id for spec in suite.planners if spec.enabled] == ["curobo", "toppra"]
    assert [skill["id"] for skill in track.config["skills"]] == [
        "open_door",
        "pour",
        "axis_align",
        "push_object",
    ]
    assert track.config["physics"]["steps_per_waypoint"] == 16
    assert track.config["axis_align_rotation_waypoints"] == 8
    assert track.config["pour_rotation_waypoints"] == 8
    assert suite.protocol.validation_samples == 512
    assert all(
        "fit_type" not in spec.config.get("auto_gen", {}) for spec in suite.planners
    )


def test_axis_align_accepts_already_aligned_measured_grasp() -> None:
    """A correctly grasped/lifted object need not rotate to be aligned."""
    initial = torch.eye(4).reshape(1, 4, 4)
    lifted = initial.clone()
    lifted[:, 2, 3] = 0.1
    poses = lifted.unsqueeze(0).repeat(2, 1, 1, 1)
    holding = torch.full((2, 1, 1), 0.5)
    case = _case(
        "axis_align",
        1,
        object_initial_pose=initial.tolist(),
        internal_axis=[1.0, 0.0, 0.0],
        target_axis=[1.0, 0.0, 0.0],
    )
    observation = _observation(
        1,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "axis_align_grasp": _contact_trace(gripper_qpos={"hand": holding}),
            "axis_align_actuation": ReplayObservationTrace(object_pose=poses),
            "axis_align_settle": _contact_trace(
                object_pose=poses, gripper_qpos={"hand": holding}
            ),
        },
    )
    result = (
        create_atomic_skill_provider("axis_align")
        .physical_evaluator()
        .evaluate(case, observation, ())[0]
    )
    assert result.task_success
    assert result.stages[0].measurements["grasp_established"] is True


def test_push_succeeds_when_contact_starts_during_planar_motion() -> None:
    """The clearance/descent prefix can leave the object stationary."""
    initial = torch.eye(4).reshape(1, 4, 4)
    target = initial.clone()
    target[:, 1, 3] = 0.1
    case = _case(
        "push_object",
        1,
        object_initial_pose=initial.tolist(),
        target_object_pose=target.tolist(),
    )
    observation = _observation(
        1,
        replay_traces={
            "push_contact": ReplayObservationTrace(
                object_pose=torch.stack((initial, initial, target))
            ),
            "push_actuation": ReplayObservationTrace(
                object_pose=torch.stack((initial, target))
            ),
            "push_settle": ReplayObservationTrace(
                object_pose=torch.stack((target, target))
            ),
        },
    )
    result = (
        create_atomic_skill_provider("push_object")
        .physical_evaluator()
        .evaluate(case, observation, ())[0]
    )
    assert result.task_success


def test_custom_gripper_provider_initializes_configured_commands(monkeypatch):
    from embodichain.extensions.benchmarks.motion_generation import (
        atomic_skill as registry,
    )
    from embodichain.extensions.benchmarks.motion_generation.config import (
        SuiteCfg,
        TrackCfg,
    )
    from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_skill import (
        AtomicSkillScenario,
    )

    class Custom(registry.AtomicSkillCaseProvider):
        skill_id = "custom_gripper_regression"
        requires_gripper = True

        def generate_case(self, *args, **kwargs):
            raise NotImplementedError

        def build_invocation(self, *args, **kwargs):
            raise NotImplementedError

    monkeypatch.setitem(registry._ATOMIC_SKILL_PROVIDERS, Custom.skill_id, Custom)
    scenario = AtomicSkillScenario()
    simulation = Mock()
    robot = Mock()
    robot.get_qpos.return_value = torch.zeros(1, 9)
    scenario.simulation = simulation
    scenario._runtime_entities_created = True
    expected_open, expected_grasp = torch.zeros(1, 2), torch.ones(1, 2)
    resolve = Mock(return_value=("custom_hand", expected_open, expected_grasp))
    monkeypatch.setattr(scenario, "_resolve_gripper", resolve)
    track = TrackCfg(
        id="custom",
        scenario="atomic_skill",
        config={
            "skills": [{"id": Custom.skill_id}],
            "gripper": {"control_part": "custom_hand"},
        },
    )
    scenario.configure_runtime(simulation, robot, SuiteCfg(), track, "arm")
    resolve.assert_called_once()
    assert scenario.end_effector_part == "custom_hand"
    torch.testing.assert_close(
        scenario._configured_grippers()["custom_hand"][0], expected_open
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA unavailable"
                ),
            ],
        ),
    ],
)
def test_door_approach_uses_mesh_device_for_axis_and_origin(device):
    affordance = SimpleNamespace(
        mesh_vertices=torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 1.0]], device=device),
        rotation_axis=torch.tensor([0.0, 0.0, 1.0]),
        axis_origin=[0.0, 0.0, 0.0],
        opening_direction=1,
    )
    actual = providers._door_approach_direction_local(affordance)
    assert actual.device == torch.device(device)
    assert torch.allclose(actual, torch.tensor([0.0, -1.0, 0.0], device=device))


@pytest.mark.parametrize(
    "skill_id,waypoint_count,early_filter,approach_search,start_pose_mode,cartesian",
    [
        ("pour", 5, False, False, None, False),
        ("pour", 5, True, False, None, False),
        ("pour", 5, True, True, None, False),
        ("axis_align", 4, False, False, None, False),
        ("axis_align", 4, True, False, None, False),
        ("axis_align", 4, False, False, "pre_grasp", False),
        ("axis_align", 4, True, False, "pre_grasp", False),
        ("axis_align", 4, False, False, "pre_grasp", True),
        ("axis_align", 4, True, False, "pre_grasp", True),
    ],
)
def test_object_rotation_providers_screen_every_pose_row(
    monkeypatch,
    skill_id,
    waypoint_count,
    early_filter,
    approach_search,
    start_pose_mode,
    cartesian,
):
    """Freeze independently feasible row grasps and match their reference chains."""
    from types import MethodType

    from embodichain.extensions.benchmarks.motion_generation import _atomic_fixtures

    from embodichain.lab.sim.objects.robot import Robot

    batch_size = 8
    object_pose = torch.eye(4).repeat(batch_size, 1, 1)
    object_pose[:, 0, 3] = torch.arange(batch_size) * 0.03
    object_pose[:, 2, 3] = 0.03
    object_pose[:, :3, :3] = torch.stack(
        [_rotation_z(i * 0.25) for i in range(batch_size)]
    )
    candidate = object_pose[0].clone()
    candidate[:3, :3] = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    alternative = candidate.clone()
    alternative[0, 3] += 0.02
    generator = Mock()
    pools = []
    for row in range(batch_size):
        row_candidate = object_pose[row].clone()
        row_candidate[:3, :3] = object_pose[row, :3, :3] @ candidate[:3, :3]
        row_candidate[1, 3] += row * 0.001
        row_alternative = row_candidate.clone()
        row_alternative[0, 3] += 0.02
        pools.append(
            (torch.stack([row_candidate, row_alternative]), torch.tensor([0.1, 0.2]))
        )
    generator.validated_labels.ranked_world_poses.return_value = pools
    generator.validated_labels.qualify = None
    generator_factory = Mock(return_value=generator)
    monkeypatch.setattr(
        _atomic_fixtures, "create_parallel_jaw_grasp_pose_generator", generator_factory
    )
    monkeypatch.setattr(
        _atomic_fixtures,
        "create_antipodal_semantics",
        lambda *args, **kwargs: SimpleNamespace(
            affordance=SimpleNamespace(
                validation_attrs=None,
                mesh_vertices=torch.zeros(3, 3),
                mesh_triangles=torch.zeros(1, 3),
            )
        ),
    )
    full_qpos = torch.zeros(batch_size, 9)
    initial = torch.arange(batch_size).unsqueeze(1).expand(-1, 7) * 0.01
    full_qpos[:, :7] = initial
    inside_screen = False
    calls = []

    def solve(*, target_xpos, qpos_seed, **kwargs):
        if start_pose_mode == "pre_grasp" and torch.all(target_xpos[:, 2, 3] == 0.36):
            raise RuntimeError("The unrelated fixed-height start is unreachable.")
        success = torch.ones(len(qpos_seed), dtype=torch.bool)
        if inside_screen:
            assert target_xpos.shape[0] == batch_size
            # Environment four alone rejects both half-turns of the cheapest
            # candidate. The second candidate passes every requested waypoint.
            if (
                torch.linalg.vector_norm(target_xpos[4, :2, 3] - object_pose[4, :2, 3])
                < 0.01
            ):
                success[4] = False
        calls.append((inside_screen, target_xpos.clone(), qpos_seed.clone(), success))
        return success, qpos_seed + 0.01

    robot = SimpleNamespace(
        cfg=SimpleNamespace(
            solver_cfg={
                "arm": SimpleNamespace(
                    tcp=[
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.15],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                )
            }
        ),
        device=CPU,
        _all_indices=torch.arange(batch_size),
        _solvers={"arm": SimpleNamespace(root_link_name="base", get_ik=solve)},
        get_link_pose=lambda **kwargs: torch.eye(4).repeat(
            len(kwargs["env_ids"]), 1, 1
        ),
        get_qpos=lambda name=None: (
            full_qpos[:, :7].clone() if name else full_qpos.clone()
        ),
        get_joint_ids=lambda name: list(range(7)),
        compute_fk=lambda *args, **kwargs: candidate.unsqueeze(0).repeat(
            batch_size, 1, 1
        ),
    )
    robot.compute_ik = MethodType(Robot.compute_ik, robot)
    scenario = AtomicSkillScenario()
    scenario.robot = robot
    handle = SimpleNamespace(object_id="cube", entity=Mock(), config={})
    scenario.activate_object = lambda object_id: handle
    scenario.restore_base_robot = lambda: None
    scenario.randomize_object_pose = lambda *args, **kwargs: object_pose.clone()

    def set_start(qpos, **kwargs):
        full_qpos[:, :7] = qpos

    scenario.set_robot_start = set_start
    screen = scenario._screen_antipodal_grasp_rows

    def checked_screen(*args, **kwargs):
        nonlocal inside_screen
        inside_screen = True
        try:
            return screen(*args, **kwargs)
        finally:
            inside_screen = False

    scenario._screen_antipodal_grasp_rows = checked_screen
    sample_pools = scenario._ranked_antipodal_grasp_pools

    def checked_pools(*args, **kwargs):
        if skill_id == "axis_align":
            ranking_probes = torch.stack([candidate, candidate.clone()])
            ranking_probes[1, :3, :3] = _rotation_z(torch.pi / 2) @ candidate[:3, :3]
            costs = torch.tensor([0.1, 0.2])
            assert kwargs["row_rank"](0, ranking_probes, costs).tolist() == [1, 0]
            assert kwargs["row_rank"](7, ranking_probes, costs).tolist() == [0, 1]
        return sample_pools(*args, **kwargs)

    scenario._ranked_antipodal_grasp_pools = checked_pools
    config = {
        "name": "batched_rotation",
        "object": "cube",
        "grasp_source": "antipodal",
        "grasp_sample_count": 321,
        "grasp_max_candidates": 2,
        "approach_direction": [0.0, 0.0, -1.0],
        "internal_axis": [1.0, 0.0, 0.0],
        "target_axis": [0.0, 0.0, 1.0],
        "pre_action_settle_steps": 0,
    }
    protocol = object()
    if cartesian:
        from embodichain.extensions.benchmarks.motion_generation.scenarios import (
            atomic_skill,
        )

        def qualified_ik(robot, pose, seed, **kwargs):
            assert kwargs["protocol"] is protocol
            return robot.compute_ik(pose=pose, joint_seed=seed, name="arm")

        monkeypatch.setattr(atomic_skill, "_qualified_reference_ik", qualified_ik)
        config["alignment_offset_candidates_m"] = [[0.05, -0.02, 0.03]]
    if start_pose_mode is not None:
        config["start_pose_mode"] = start_pose_mode
    if early_filter:
        config["grasp_filter_before_ranking"] = True
    if approach_search:
        config["grasp_approach_candidates"] = [
            {"yaw_offset_rad": 0.0, "max_candidates": 2}
        ]
    case = create_atomic_skill_provider(skill_id).generate_case(
        scenario,
        SimpleNamespace(
            suite_version="test_v1",
            robot=SimpleNamespace(id="franka_pgi"),
            protocol=protocol,
        ),
        SimpleNamespace(id="atomic-test"),
        config,
        seed=43001,
        batch_size=batch_size,
    )
    screening = [call for call in calls if call[0]]
    assert len(screening) == 2 * waypoint_count
    # The first candidate finishes for seven rows even though row four fails.
    # Those seven frozen choices survive evaluation of the next validated candidate.
    accepted = screening[:waypoint_count]
    last_accepted = screening[-waypoint_count:]
    accepted_poses = torch.stack([call[1] for call in accepted], dim=1)
    accepted_poses[4] = torch.stack([call[1][4] for call in last_accepted])
    torch.testing.assert_close(accepted_poses, case.target_waypoints)
    for index, call in enumerate(accepted):
        torch.testing.assert_close(call[2][0], accepted[0][2][0] + index * 0.01)
    for index, call in enumerate(last_accepted):
        torch.testing.assert_close(call[2][4], last_accepted[0][2][4] + index * 0.01)
    references = [call for call in calls if not call[0]][-waypoint_count:]
    torch.testing.assert_close(
        torch.stack([call[1] for call in references], dim=1), case.target_waypoints
    )
    if skill_id == "pour":
        engine = SimpleNamespace(
            make_invocation=lambda skill, goal, **kwargs: SimpleNamespace(goal=goal)
        )
        invocation = create_atomic_skill_provider("pour").build_invocation(
            SimpleNamespace(
                robot=robot,
                control_part="arm",
                end_effector_part="eef",
                require_engine=lambda: engine,
            ),
            case,
            None,
        )
        initial_pose = torch.tensor(case.case_parameters["object_initial_pose"])
        grasp_pose = torch.tensor(case.case_parameters["grasp_pose"])
        object_to_eef = pose_inv(initial_pose) @ grasp_pose
        torch.testing.assert_close(
            invocation.goal.reference_object_pose @ object_to_eef,
            case.target_waypoints[:, -1],
        )
    for index, call in enumerate(references):
        torch.testing.assert_close(call[2], case.start_qpos + index * 0.01)
    generator_factory.assert_called_once_with(
        gripper_data=None,
        root_from_tcp=robot.cfg.solver_cfg["arm"].tcp,
        n_sample=321,
        force_refresh=False,
        max_candidates=2,
        **({"approach_alignment_angle": math.radians(10)} if early_filter else {}),
        ray_deviation_angle=None,
    )
    assert case.seed == 43001 and case.batch_size == 8
    if cartesian:
        torch.testing.assert_close(
            torch.tensor(case.case_parameters["alignment_offset_m"]),
            torch.tensor([[0.05, -0.02, 0.03]]).expand(batch_size, -1),
        )
        assert (
            case.case_parameters["alignment_realisation"]["kind"]
            == "ordered_offsets_then_grasp"
        )
    if start_pose_mode == "pre_grasp":
        assert case.start_state_bin == "pre_grasp"
        assert case.case_parameters["start_pose_mode"] == "pre_grasp"
        start_reference = [call for call in calls if not call[0]][0]
        torch.testing.assert_close(start_reference[1], case.target_waypoints[:, 0])
        torch.testing.assert_close(case.start_qpos, initial + 0.01)

    assert (
        case.case_parameters.get("grasp_filter_before_ranking", False) is early_filter
    )

    if approach_search:
        assert (
            case.case_parameters["approach_realisation"]["total_candidate_allocation"]
            == 2
        )
        torch.testing.assert_close(
            torch.tensor(case.case_parameters["approach_direction"]),
            torch.tensor([[0.0, 0.0, -1.0]]).repeat(batch_size, 1),
        )


def test_pour_approach_follows_object_yaw_onto_nearest_face() -> None:
    """Yawed cubes keep the configured approach relative to their nearest face."""
    approach = torch.tensor([-math.sqrt(0.5), 0.0, -math.sqrt(0.5)])
    yaws = torch.tensor([0.0, 0.3, math.pi / 2 + 0.3, -0.6])
    poses = torch.eye(4).repeat(len(yaws), 1, 1)
    poses[:, :3, :3] = axis_angle_to_rotation_matrix(
        torch.stack([torch.zeros_like(yaws), torch.zeros_like(yaws), yaws], dim=1)
    )

    directions = providers._yaw_following_approach(approach, poses)

    assert torch.equal(directions[0], approach)
    # A quarter turn is the same box, so it folds onto the same face offset.
    torch.testing.assert_close(directions[2], directions[1])
    folded = torch.tensor([0.0, 0.3, 0.3, -0.6])
    expected = torch.stack(
        [
            approach[0] * torch.cos(folded),
            approach[0] * torch.sin(folded),
            approach[2].expand(len(folded)),
        ],
        dim=1,
    )
    torch.testing.assert_close(directions, expected)


def test_pour_requires_full_return_orientation_after_successful_tilt() -> None:
    initial = torch.eye(4).repeat(2, 1, 1)
    actuation = torch.eye(4).repeat(3, 2, 1, 1)
    actuation[:, :, 2, 3] = 0.1
    actuation[1, :, :3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    )
    settle = actuation[-1:].repeat(2, 1, 1, 1)
    # A drift around another axis must fail full return despite correct peak,
    # terminal lift and retention.
    settle[:, 1, :3, :3] = _rotation_z(0.3)
    case = _case(
        "pour",
        2,
        object_initial_pose=initial.tolist(),
        object_rotation_axis=[1.0, 0.0, 0.0],
        object_rotation_sign=1.0,
        rotate_angle_rad=0.5,
    )
    observation = _observation(
        2,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "pour_actuation": ReplayObservationTrace(object_pose=actuation),
            "pour_settle": _contact_trace(
                object_pose=settle,
                gripper_qpos={"hand": torch.full((2, 2, 1), 0.5)},
            ),
        },
    )
    evaluator = create_atomic_skill_provider("pour").physical_evaluator()
    results = evaluator.evaluate(case, observation, _outcomes(2))
    assert [result.task_success for result in results] == [True, False]
    assert results[1].failure_stage == "settled"
    assert results[1].stages[1].measurements[
        "return_rotation_error_rad"
    ] == pytest.approx(0.3)


def test_franka_robotiq_calibration_couples_linkage_and_bounds_grip() -> None:
    """Robotiq fixtures hold a rigid linkage; the PGI fixture is unchanged."""
    from embodichain.lab.sim.cfg import MimicComplianceCfg
    from embodichain.extensions.benchmarks.motion_generation._atomic_fixtures import (
        _ROBOTIQ_HAND_JOINTS,
        _create_franka_pgi_cfg,
        _create_franka_robotiq_cfg,
        create_dual_tutorial_robot_cfg,
    )

    rigid = MimicComplianceCfg(0.0, 0.0)
    single = _create_franka_robotiq_cfg({})
    assert single.mimic_compliance == {"finger_joint": rigid}
    drives = single.joint_drive_props
    assert {drives.max_effort[name] for name in _ROBOTIQ_HAND_JOINTS} == {5.0}
    assert drives.stiffness["fr3_joint[1-7]"] == 1e5
    assert drives.friction == {"fr3_joint[1-7]": 0.0}

    pgi = _create_franka_pgi_cfg({})
    assert pgi.mimic_compliance is None
    assert pgi.joint_drive_props.stiffness["fr3_joint[1-7]"] == 1e4

    names = {"uid": "calibration_probe", "urdf_name": "calibration_probe"}
    dual = create_dual_tutorial_robot_cfg(
        robot_type="franka", gripper="robotiq_2f_140", **names
    )
    assert dual.mimic_compliance == {
        "left_finger_joint": rigid,
        "right_finger_joint": rigid,
    }
    assert {
        value
        for name, value in dual.joint_drive_props.max_effort.items()
        if "finger" in name or "knuckle" in name
    } == {5.0}
    assert dual.joint_drive_props.friction == {
        "left_fr3_joint[1-7]": 0.0,
        "right_fr3_joint[1-7]": 0.0,
    }
    explicit = create_dual_tutorial_robot_cfg(
        robot_type="franka", gripper="robotiq_2f_140", hand_max_effort=20.0, **names
    )
    assert explicit.joint_drive_props.max_effort["left_finger_joint"] == 20.0


def test_robotiq_axis_align_inward_search_restores_franka_edge_reachability() -> None:
    """The longer hand loses a PGI-valid target; the declared inner target restores it."""
    from embodichain.robot_registry import resolve_gripper_defaults
    from embodichain.extensions.benchmarks.motion_generation._atomic_fixtures import (
        _create_franka_pgi_cfg,
        _create_franka_robotiq_cfg,
    )

    skill_configs = []
    for name in (
        "atomic_franka_robotiq_door_pour_align_push",
        "atomic_franka_robotiq_spatial_generalization",
    ):
        suite = load_suite(name)
        skill_configs.append(
            next(
                skill
                for track in suite.tracks
                for skill in track.config["skills"]
                if skill["id"] == "axis_align"
            )
        )
    distances = providers._axis_align_inward_distances(skill_configs[0])
    assert distances is not None
    assert providers._axis_align_inward_distances(skill_configs[1]) == distances
    # One ordinary object and one formerly PGI-valid target near the workspace edge.
    objects = torch.eye(4).repeat(2, 1, 1)
    objects[:, :3, 3] = torch.tensor([[-0.48, -0.08, 0.027], [-0.57, -0.08, 0.027]])
    contact_poses = objects.clone()
    contact_poses[:, :3, :3] = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    world_from_base = torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0]))
    inward = torch.nn.functional.normalize(-objects[:, :2, 3], dim=-1)
    for catalog, factory in (
        ("DHPGI14080", _create_franka_pgi_cfg),
        ("RobotiqArg2F140", _create_franka_robotiq_cfg),
    ):
        cfg = factory({})
        solver_cfg = cfg.solver_cfg["arm"]
        solver_cfg.urdf_path = cfg._pk_urdf_path
        solver_cfg.joint_names = cfg.control_parts["arm"]
        solver = solver_cfg.init_solver(device=CPU)
        root_from_contact = torch.tensor(
            resolve_gripper_defaults(catalog)["root_from_contact_frame"]
        )
        grasps = (
            contact_poses @ pose_inv(root_from_contact) @ torch.tensor(solver_cfg.tcp)
        )
        for distance in distances[:2]:
            offsets = torch.zeros(2, 3)
            offsets[:, :2] = inward * distance
            poses = providers._axis_align_poses(
                objects,
                grasps,
                pre_grasp_distance=skill_configs[0]["pre_grasp_distance_m"],
                lift_height=skill_configs[0]["lift_height_m"],
                internal_axis=torch.tensor([1.0, 0.0, 0.0]),
                target_axis=torch.tensor([0.0, 0.0, 1.0]),
                alignment_offset_m=offsets,
            )
            joints = torch.tensor(cfg.init_qpos[:7]).repeat(2, 1)
            valid = torch.ones(2, dtype=torch.bool)
            for target in poses.unbind(dim=1):
                success, solved = solver.get_ik(
                    world_from_base @ target, qpos_seed=joints
                )
                valid &= success
                joints = torch.where(success[:, None], solved, joints)
            expected = (
                [True, False]
                if catalog == "RobotiqArg2F140" and distance == 0
                else [True, True]
            )
            assert valid.tolist() == expected
            if valid.all():
                torch.testing.assert_close(
                    world_from_base @ solver.get_fk(joints),
                    poses[:, -1],
                    atol=2e-5,
                    rtol=0,
                )


def test_robotiq_door_full_opening_retains_reachable_release_retreat() -> None:
    """A frozen native handle grasp reaches 90 degrees with the shorter retreat."""
    from embodichain.lab.sim.atomic_skills import OpenDoorOptions
    from embodichain.robot_registry import resolve_gripper_defaults
    from embodichain.extensions.benchmarks.motion_generation._atomic_fixtures import (
        _create_franka_pgi_cfg,
        _create_franka_robotiq_cfg,
    )

    for suite_name in (
        "atomic_franka_robotiq_door_pour_align_push",
        "atomic_franka_robotiq_spatial_generalization",
    ):
        suite = load_suite(suite_name)
        skill = next(
            skill
            for track in suite.tracks
            for skill in track.config["skills"]
            if skill["id"] == "open_door"
        )
        case = next(case for case in skill["cases"] if case["name"].endswith("90deg"))
        assert case["open_angle_rad"] == pytest.approx(math.pi / 2, abs=4e-6)
        assert case["retract_distance_m"] == 0.05

    # Frozen seed-11 native grasp, original microwave placement and measured arm
    # state. Only the mesh centroid enters the approach tangent; preserve that
    # centroid in a small triangle instead of copying the complete handle mesh.
    centre = torch.tensor([3.63577e-6, 0.02924815, -3.57606e-5])
    affordance = OpenDoorAffordance(
        mesh_vertices=centre
        + torch.tensor(
            [[-0.001, -0.001, 0.0], [0.001, -0.001, 0.0], [0.0, 0.002, 0.0]]
        ),
        mesh_triangles=torch.tensor([[0, 1, 2]]),
        rotation_axis=torch.tensor([0.0, 0.0, -1.0]),
        axis_origin=(-0.367, 0.069, -0.001),
        joint_name="door_hinge",
        joint_limits=(0.0, 1.91986215),
    )
    link_pose = torch.tensor(
        [
            [
                [0.0, -1.0, 0.0, -0.739],
                [1.0, 0.0, 0.0, 0.228],
                [0.0, 0.0, 1.0, 0.551],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ]
    )
    robotiq_grasp = torch.tensor(
        [
            [
                [-0.09863508, -0.01445477, -0.99501872, -0.74964237],
                [-0.98602945, -0.13345146, 0.09968267, 0.22906944],
                [-0.13422759, 0.99094993, -0.00108983, 0.54902762],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ]
    )
    start = torch.tensor([[0.0001, -0.5681, 0.0001, -2.8116, -0.0001, 3.0368, 0.741]])
    world_from_base = torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0]))
    robotiq_cfg = _create_franka_robotiq_cfg({})
    world_from_contact = (
        robotiq_grasp
        @ pose_inv(torch.tensor(robotiq_cfg.solver_cfg["arm"].tcp))
        @ torch.tensor(
            resolve_gripper_defaults("RobotiqArg2F140")["root_from_contact_frame"]
        )
    )
    for catalog, factory, retreats in (
        ("DHPGI14080", _create_franka_pgi_cfg, (0.1,)),
        (
            "RobotiqArg2F140",
            _create_franka_robotiq_cfg,
            (0.1, case["retract_distance_m"]),
        ),
    ):
        cfg = factory({})
        solver_cfg = cfg.solver_cfg["arm"]
        solver_cfg.urdf_path = cfg._pk_urdf_path
        solver_cfg.joint_names = cfg.control_parts["arm"]
        solver = solver_cfg.init_solver(device=CPU)
        grasp = (
            world_from_contact
            @ pose_inv(
                torch.tensor(
                    resolve_gripper_defaults(catalog)["root_from_contact_frame"]
                )
            )
            @ torch.tensor(solver_cfg.tcp)
        )
        original = None
        for retreat in retreats:
            poses = providers._door_poses(
                link_pose,
                grasp,
                affordance,
                torch.tensor([case["open_angle_rad"]]),
                OpenDoorOptions(
                    door_waypoint_count=20,
                    approach_distance=0.1,
                    retract_distance=retreat,
                ),
            )
            if original is not None:
                torch.testing.assert_close(poses[:, :-1], original[:, :-1])
            original = poses
            joints = start.clone()
            successes = []
            for target in poses.unbind(dim=1):
                success, solved = solver.get_ik(
                    world_from_base @ target, qpos_seed=joints
                )
                successes.append(bool(success.item()))
                if bool(success.item()):
                    joints = solved
                    torch.testing.assert_close(
                        world_from_base @ solver.get_fk(joints),
                        target,
                        atol=2e-5,
                        rtol=0,
                    )
            expected = [True] * 23
            if catalog == "RobotiqArg2F140" and retreat == 0.1:
                expected[-1] = False
            assert successes == expected
