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

"""Pure-logic tests for the planner-oriented Atomic Skill benchmark track."""

from __future__ import annotations

import numpy as np
import xml.etree.ElementTree as ET
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.extensions.robots import FrankaPandaCfg
from embodichain.extensions.benchmarks.motion_generation._atomic_fixtures import (
    _FrankaPgiCfg,
)

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from embodichain.lab.sim.atomic_skills import (
    SkillBinding,
    SkillInvocation,
    ArticulationAffordanceGeometry,
    JointPositionGoal,
    MotionPolicy,
)
from embodichain.lab.sim.atomic_skills.plans import CompiledTrajectory, TimedTrajectory
from embodichain.lab.sim.motion.planners import ToppraPlanOptions
from embodichain.lab.sim.motion.planners.utils import PlanResult
from embodichain.utils.math import axis_angle_to_rotation_matrix
from embodichain.extensions.benchmarks.motion_generation.aggregation import (
    aggregate_results,
)
from embodichain.extensions.benchmarks.motion_generation.artifacts import (
    TrialJsonlWriter,
    write_case_manifest,
)
from embodichain.extensions.benchmarks.motion_generation.config import load_suite
from embodichain.extensions.benchmarks.motion_generation.contracts import (
    ReplayObservationTrace,
)
from embodichain.extensions.benchmarks.motion_generation.metrics.trajectory import (
    compute_case_outcomes,
)
from embodichain.extensions.benchmarks.motion_generation.models import (
    AlgorithmRole,
    BenchmarkCase,
    CaseOutcome,
    PlannerMetadata,
    TrialPhase,
    TrialRecord,
)
from embodichain.extensions.benchmarks.motion_generation.registry import (
    create_robot_provider,
)
from embodichain.extensions.benchmarks.motion_generation.runner import BenchmarkRunner
from embodichain.extensions.benchmarks.motion_generation import (  # noqa: F401 - registration
    robots as _robots,
)
from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_objects import (
    atomic_object_kind_names,
    create_atomic_object,
)
from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_skill import (
    AtomicSkillScenario,
)
from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_replay import (
    AtomicReplayRuntime,
)
from embodichain.extensions.benchmarks.motion_generation.contracts import (
    ExecutionObservation,
)
from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_case_utils import (
    TOP_DOWN_ROTATION,
    atomic_case_id,
    canonical_case_qpos,
    case_generation_seed,
    randomization_parameters,
    seeded_jitter,
    snapshot_case_qpos,
)
from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_policy import (
    benchmark_motion_attribution,
    benchmark_motion_policy_strategy,
)
from embodichain.extensions.benchmarks.motion_generation.atomic_skill import (
    atomic_skill_provider_names,
    create_atomic_skill_provider,
)
from embodichain.extensions.benchmarks.motion_generation.scenarios.base import (
    ScenarioProvider,
)
from embodichain.extensions.benchmarks.motion_generation.scenarios.free_space import (
    FreeSpaceScenario,
)
from embodichain.extensions.benchmarks.motion_generation.video import (
    VideoRecordCfg,
    build_video_path,
    record_with_window,
    should_record_case,
    summarize_video_recording,
    video_cfg_from_args,
)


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


def _atomic_case() -> BenchmarkCase:
    target = torch.eye(4).reshape(1, 1, 4, 4)
    return BenchmarkCase(
        suite_version="atomic_test_v1",
        track="atomic-skill",
        scenario_id="move_end_effector",
        case_id="atomic-skill:move_end_effector:simple:s11",
        seed=11,
        batch_size=1,
        num_waypoints=1,
        path_shape="robot_relative_waypoints",
        start_state_bin="pre_action",
        start_qpos=torch.zeros(1, 7),
        target_waypoints=target,
        reference_qpos=torch.zeros(1, 1, 7),
        robot_id="franka_robotiq",
        skill_id="move_end_effector",
        task_difficulty="simple",
        primary_success="task_success",
        full_start_qpos=torch.zeros(1, 9),
        case_parameters={"sample_count": 80, "target_offsets_m": [[0.1, 0.0, 0.0]]},
    )


def _atomic_outcome() -> CaseOutcome:
    return CaseOutcome(
        env_index=0,
        planning_success=True,
        finite=True,
        ordered_waypoints_reached=True,
        motion_valid=True,
        completed_waypoint_ratio=1.0,
        final_translation_err_mm=1.0,
        final_rotation_err_deg=1.0,
        waypoint_translation_err_mm_mean=1.0,
        waypoint_translation_err_mm_p95=1.0,
        waypoint_translation_err_mm_max=1.0,
        waypoint_rotation_err_deg_mean=1.0,
        waypoint_rotation_err_deg_p95=1.0,
        waypoint_rotation_err_deg_max=1.0,
        joint_limit_violation=False,
        max_normalized_joint_violation=0.0,
        joint_path_length_rad=0.2,
        cartesian_path_length_m=0.1,
        path_efficiency=1.0,
        execution_success=True,
        task_success=True,
        task_completion_time_s=1.5,
        joint_tracking_rmse_rad=0.002,
        replan_count=0,
        articulation_joint_initial=0.0,
        articulation_joint_final=0.001,
        articulation_joint_delta=0.001,
        articulation_joint_peak_signed_delta=0.006,
    )


def test_atomic_case_identity_includes_simulator_batch_size() -> None:
    case_b1 = atomic_case_id("atomic-skill", "pick_up", "cube", batch_size=1, seed=11)
    case_b8 = atomic_case_id("atomic-skill", "pick_up", "cube", batch_size=8, seed=11)

    assert case_b1 == "atomic-skill:pick_up:cube:b1:s11"
    assert case_b8 == "atomic-skill:pick_up:cube:b8:s11"
    assert case_b1 != case_b8


@pytest.mark.parametrize(
    ("skill_id", "parameters", "expected_ids"),
    [
        (
            "pick_up",
            {},
            ("pickup_grasp", "pickup_lift", "pickup_settle"),
        ),
        (
            "move_held_object",
            {},
            ("held_object_transport", "held_object_settle"),
        ),
        ("place", {}, ("place_release", "place_settle")),
        ("press", {}, ("press_actuation",)),
        (
            "slide",
            {"direction": "pull"},
            ("slide_grasp", "slide_actuation", "slide_release"),
        ),
        ("twist", {}, ("twist_grasp", "twist_actuation", "twist_release")),
        ("open_door", {}, ("door_grasp", "door_actuation", "door_release")),
        ("pour", {}, ("pour_actuation", "pour_settle")),
        (
            "axis_align",
            {},
            ("axis_align_grasp", "axis_align_actuation", "axis_align_settle"),
        ),
        (
            "hand_over",
            {},
            (
                "handover_pickup",
                "handover_transfer",
                "handover_exchange",
                "handover_settle",
            ),
        ),
        (
            "push_object",
            {},
            ("push_contact", "push_actuation", "push_settle"),
        ),
        (
            "coordinated_pickment",
            {},
            (
                "dual_pick_grasp",
                "dual_pick_lift",
                "dual_pick_move",
                "dual_pick_settle",
            ),
        ),
        (
            "coordinated_placement",
            {"support_object_id": "support"},
            (
                "coordinated_place_alignment",
                "coordinated_place_release",
                "coordinated_place_settle",
            ),
        ),
    ],
)
def test_migrated_skill_providers_declare_replay_observation_windows(
    skill_id: str,
    parameters: dict[str, object],
    expected_ids: tuple[str, ...],
) -> None:
    segments = {
        name: SimpleNamespace(start=index * 5, stop=(index + 1) * 5)
        for index, name in enumerate(
            (
                "press",
                "pull",
                "open",
                "twist",
                "release",
                "pour",
                "manipulate",
                "pickup_close",
                "pickup_transport",
                "receive_close",
                "handover_release",
                "close",
                "lift",
                "transport",
                "contact",
                "push",
                "move",
                "approach",
            )
        )
    }
    compiled = Mock(trajectory=SimpleNamespace(waypoint_count=60))
    compiled.segment.side_effect = lambda action, name: segments[name]
    case = replace(
        _atomic_case(),
        scenario_id=skill_id,
        skill_id=skill_id,
        case_parameters=parameters,
    )

    windows = create_atomic_skill_provider(skill_id).replay_observation_windows(
        compiled, case
    )

    assert tuple(window.observation_id for window in windows) == expected_ids


def test_every_atomic_skill_provider_uses_the_versioned_physical_evaluator() -> None:
    assert all(
        create_atomic_skill_provider(skill_id).physical_evaluator() is not None
        for skill_id in atomic_skill_provider_names()
    )


def test_move_end_effector_provider_uses_settled_tcp_standard_evidence() -> None:
    case = replace(
        _atomic_case(),
        batch_size=2,
        target_waypoints=torch.eye(4).repeat(2, 1, 1, 1),
    )
    final_tcp = torch.eye(4).repeat(2, 1, 1)
    final_tcp[:, 0, 3] = torch.tensor([0.009, 0.011])
    observation = ExecutionObservation(
        execution_success=torch.ones(2, dtype=torch.bool),
        final_tcp_pose=final_tcp,
        joint_tracking_rmse_rad=torch.zeros(2),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
    )
    outcomes = (_atomic_outcome(), replace(_atomic_outcome(), env_index=1))

    evaluator = create_atomic_skill_provider("move_end_effector").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(case, observation, outcomes)

    assert [result.task_success for result in results] == [True, False]
    from embodichain.extensions.benchmarks.motion_generation.evaluation import (
        STANDARD_VERSION,
    )

    assert results[0].protocol_version == STANDARD_VERSION
    assert results[0].stages[0].evidence_source == (
        "simulation_state:terminal_tcp_pose"
    )


def test_move_end_effector_rejects_wrong_terminal_orientation() -> None:
    case = replace(
        _atomic_case(),
        target_waypoints=torch.eye(4).reshape(1, 1, 4, 4),
    )
    final_tcp = torch.eye(4).reshape(1, 4, 4)
    final_tcp[:, :3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([[0.0, 0.0, math.pi]])
    )
    observation = ExecutionObservation(
        execution_success=torch.ones(1, dtype=torch.bool),
        final_tcp_pose=final_tcp,
        joint_tracking_rmse_rad=torch.zeros(1),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
    )

    evaluator = create_atomic_skill_provider("move_end_effector").physical_evaluator()
    assert evaluator is not None
    result = evaluator.evaluate(case, observation, (_atomic_outcome(),))[0]

    assert not result.task_success
    assert result.failure_stage == "reached"


def test_move_end_effector_keeps_non_finite_failures_row_local() -> None:
    case = replace(
        _atomic_case(),
        batch_size=2,
        target_waypoints=torch.eye(4).repeat(2, 1, 1, 1),
    )
    final_tcp = torch.eye(4).repeat(2, 1, 1)
    final_tcp[1, 0, 3] = torch.nan
    observation = ExecutionObservation(
        execution_success=torch.ones(2, dtype=torch.bool),
        final_tcp_pose=final_tcp,
        joint_tracking_rmse_rad=torch.zeros(2),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
    )

    evaluator = create_atomic_skill_provider("move_end_effector").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(
        case,
        observation,
        (_atomic_outcome(), replace(_atomic_outcome(), env_index=1)),
    )

    assert results[0].task_success
    assert results[1].failure_code == "evidence_unavailable"


def test_move_joints_provider_uses_l2_settled_joint_error() -> None:
    case = replace(
        _atomic_case(),
        batch_size=2,
        scenario_id="move_joints",
        skill_id="move_joints",
        case_parameters={
            "sample_count": 80,
            "target_qpos": [[[0.0, 0.0]], [[0.0, 0.0]]],
        },
    )
    observation = ExecutionObservation(
        execution_success=torch.ones(2, dtype=torch.bool),
        final_tcp_pose=torch.eye(4).repeat(2, 1, 1),
        joint_tracking_rmse_rad=torch.zeros(2),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
        final_arm_qpos=torch.tensor([[0.06, 0.06], [0.08, 0.08]]),
    )
    outcomes = (_atomic_outcome(), replace(_atomic_outcome(), env_index=1))

    evaluator = create_atomic_skill_provider("move_joints").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(case, observation, outcomes)

    assert [result.task_success for result in results] == [True, False]
    assert results[1].failure_code == "task_goal_miss"
    assert results[0].stages[0].measurements["joint_error_l2_rad"] == pytest.approx(
        2**0.5 * 0.06
    )


def test_move_joints_missing_terminal_observation_is_unavailable() -> None:
    case = replace(
        _atomic_case(),
        scenario_id="move_joints",
        skill_id="move_joints",
        case_parameters={"target_qpos": [[[0.0, 0.0]]]},
    )
    observation = ExecutionObservation(
        execution_success=torch.ones(1, dtype=torch.bool),
        final_tcp_pose=torch.eye(4).reshape(1, 4, 4),
        joint_tracking_rmse_rad=torch.zeros(1),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
    )

    evaluator = create_atomic_skill_provider("move_joints").physical_evaluator()
    assert evaluator is not None
    result = evaluator.evaluate(case, observation, (_atomic_outcome(),))[0]

    assert result.stages[0].status == "unavailable"
    assert result.failure_code == "evidence_unavailable"


def test_pick_up_provider_uses_grasp_lift_and_retention_windows() -> None:
    case = replace(
        _atomic_case(),
        object_id="cube",
        batch_size=2,
        scenario_id="pick_up",
        skill_id="pick_up",
        case_parameters={"object_initial_pose": torch.eye(4).repeat(2, 1, 1).tolist()},
    )
    lift = torch.eye(4).repeat(2, 2, 1, 1)
    lift[-1, :, 2, 3] = torch.tensor([0.05, 0.03])
    held = torch.full((2, 2, 1), 0.5)
    observation = ExecutionObservation(
        execution_success=torch.ones(2, dtype=torch.bool),
        final_tcp_pose=torch.eye(4).repeat(2, 1, 1),
        joint_tracking_rmse_rad=torch.zeros(2),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "pickup_grasp": _contact_trace(gripper_qpos={"hand": held}),
            "pickup_lift": ReplayObservationTrace(object_pose=lift, tcp_pose=lift),
            "pickup_settle": _contact_trace(
                object_pose=lift[-1:].repeat(2, 1, 1, 1),
                tcp_pose=lift[-1:].repeat(2, 1, 1, 1),
                gripper_qpos={"hand": held},
            ),
        },
    )

    evaluator = create_atomic_skill_provider("pick_up").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(
        case,
        observation,
        (_atomic_outcome(), replace(_atomic_outcome(), env_index=1)),
    )

    assert [result.task_success for result in results] == [True, False]
    assert results[1].failure_stage == "lifted"
    assert results[0].stages[0].evidence_source == (
        "contact_sensor:target_finger_contacts"
    )


def test_move_held_object_provider_uses_measured_transport_pose() -> None:
    target = torch.eye(4).repeat(2, 1, 1)
    target[:, 2, 3] = 0.1
    transport = target.unsqueeze(0).repeat(2, 1, 1, 1)
    poses = target.unsqueeze(0).repeat(2, 1, 1, 1)
    poses[-1, :, 0, 3] = torch.tensor([0.005, 0.02])
    case = replace(
        _atomic_case(),
        object_id="cube",
        batch_size=2,
        scenario_id="move_held_object",
        skill_id="move_held_object",
        case_parameters={
            "object_initial_pose": torch.eye(4).repeat(2, 1, 1).tolist(),
            "target_object_pose": target.tolist(),
        },
    )
    observation = ExecutionObservation(
        execution_success=torch.ones(2, dtype=torch.bool),
        final_tcp_pose=torch.eye(4).repeat(2, 1, 1),
        joint_tracking_rmse_rad=torch.zeros(2),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "held_object_transport": ReplayObservationTrace(object_pose=transport),
            "held_object_settle": _contact_trace(
                object_pose=poses,
                gripper_qpos={"hand": torch.full((2, 2, 1), 0.5)},
            ),
        },
    )

    evaluator = create_atomic_skill_provider("move_held_object").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(
        case,
        observation,
        (_atomic_outcome(), replace(_atomic_outcome(), env_index=1)),
    )

    assert [result.task_success for result in results] == [True, False]
    assert results[1].failure_stage == "settled"


def test_move_held_object_requires_terminal_retention() -> None:
    target = torch.eye(4).reshape(1, 4, 4)
    target[:, 2, 3] = 0.1
    poses = target.unsqueeze(0).repeat(2, 1, 1, 1)
    case = replace(
        _atomic_case(),
        object_id="cube",
        scenario_id="move_held_object",
        skill_id="move_held_object",
        case_parameters={
            "object_initial_pose": torch.eye(4).reshape(1, 4, 4).tolist(),
            "target_object_pose": target.tolist(),
        },
    )
    observation = ExecutionObservation(
        execution_success=torch.ones(1, dtype=torch.bool),
        final_tcp_pose=torch.eye(4).reshape(1, 4, 4),
        joint_tracking_rmse_rad=torch.zeros(1),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "held_object_transport": ReplayObservationTrace(object_pose=poses),
            "held_object_settle": _contact_trace(
                object_pose=poses,
                gripper_qpos={"hand": torch.ones(2, 1, 1)},
                contact_distances={"hand": torch.full((2, 1, 2), torch.inf)},
            ),
        },
    )

    evaluator = create_atomic_skill_provider("move_held_object").physical_evaluator()
    assert evaluator is not None
    result = evaluator.evaluate(case, observation, (_atomic_outcome(),))[0]

    assert not result.task_success
    assert result.failure_stage == "held"
    assert result.failure_code == "object_dropped"


def test_place_provider_separates_release_goal_and_stability() -> None:
    target = torch.eye(4).repeat(2, 1, 1)
    target[:, 2, 3] = 0.02
    settle = target.unsqueeze(0).repeat(3, 1, 1, 1)
    settle[-1, :, 0, 3] = torch.tensor([0.005, 0.02])
    released = torch.zeros(2, 2, 1)
    case = replace(
        _atomic_case(),
        batch_size=2,
        scenario_id="place",
        skill_id="place",
        case_parameters={
            "object_initial_pose": torch.eye(4).repeat(2, 1, 1).tolist(),
            "target_object_pose": target.tolist(),
        },
    )
    observation = ExecutionObservation(
        execution_success=torch.ones(2, dtype=torch.bool),
        final_tcp_pose=torch.eye(4).repeat(2, 1, 1),
        joint_tracking_rmse_rad=torch.zeros(2),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "place_release": ReplayObservationTrace(gripper_qpos={"hand": released}),
            "place_settle": ReplayObservationTrace(object_pose=settle),
        },
    )

    evaluator = create_atomic_skill_provider("place").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(
        case,
        observation,
        (_atomic_outcome(), replace(_atomic_outcome(), env_index=1)),
    )

    assert [result.task_success for result in results] == [True, False]
    assert results[1].failure_stage == "placed"


def test_place_rejects_wrong_terminal_height_and_orientation() -> None:
    target = torch.eye(4).repeat(2, 1, 1)
    settle = target.unsqueeze(0).repeat(2, 1, 1, 1)
    settle[:, 0, 2, 3] = 0.1
    settle[:, 1, :3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([[math.pi / 2, 0.0, 0.0]])
    )
    released = torch.zeros(2, 2, 1)
    case = replace(
        _atomic_case(),
        batch_size=2,
        scenario_id="place",
        skill_id="place",
        case_parameters={
            "object_initial_pose": torch.eye(4).repeat(2, 1, 1).tolist(),
            "target_object_pose": target.tolist(),
        },
    )
    observation = ExecutionObservation(
        execution_success=torch.ones(2, dtype=torch.bool),
        final_tcp_pose=torch.eye(4).repeat(2, 1, 1),
        joint_tracking_rmse_rad=torch.zeros(2),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "place_release": ReplayObservationTrace(gripper_qpos={"hand": released}),
            "place_settle": ReplayObservationTrace(object_pose=settle),
        },
    )

    evaluator = create_atomic_skill_provider("place").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(
        case,
        observation,
        (_atomic_outcome(), replace(_atomic_outcome(), env_index=1)),
    )

    assert [result.task_success for result in results] == [False, False]
    assert [result.failure_stage for result in results] == ["placed", "placed"]


def test_press_provider_scores_peak_stroke_within_actuation_trace() -> None:
    case = replace(
        _atomic_case(),
        batch_size=2,
        scenario_id="press",
        skill_id="press",
        case_parameters={
            "articulation_joint_stroke": 0.006,
            "effect_joint_sign": 1.0,
        },
    )
    observation = ExecutionObservation(
        execution_success=torch.ones(2, dtype=torch.bool),
        final_tcp_pose=torch.eye(4).repeat(2, 1, 1),
        joint_tracking_rmse_rad=torch.zeros(2),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
        replay_traces={
            "press_actuation": ReplayObservationTrace(
                articulation_joint=torch.tensor(
                    [[0.0, 0.0], [0.005, 0.004], [0.0, 0.0]]
                )
            )
        },
    )
    outcomes = (_atomic_outcome(), replace(_atomic_outcome(), env_index=1))

    evaluator = create_atomic_skill_provider("press").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(case, observation, outcomes)

    assert [result.task_success for result in results] == [True, False]
    assert results[1].failure_stage == "pressed"


def test_slide_provider_uses_actuation_and_release_windows() -> None:
    case = replace(
        _atomic_case(),
        object_id="cube",
        batch_size=2,
        scenario_id="slide",
        skill_id="slide",
        case_parameters={
            "translation_distance_m": 0.1,
            "direction": "pull",
            "effect_joint_sign": 1.0,
        },
    )
    observation = ExecutionObservation(
        execution_success=torch.ones(2, dtype=torch.bool),
        final_tcp_pose=torch.eye(4).repeat(2, 1, 1),
        joint_tracking_rmse_rad=torch.zeros(2),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "slide_grasp": _contact_trace(
                gripper_qpos={"hand": torch.full((2, 2, 1), 0.5)}
            ),
            "slide_actuation": ReplayObservationTrace(
                articulation_joint=torch.tensor([[0.0, 0.0], [0.1, 0.07]])
            ),
            "slide_release": ReplayObservationTrace(
                gripper_qpos={"hand": torch.tensor([[[1.0], [1.0]], [[0.0], [0.0]]])}
            ),
        },
    )
    outcomes = (_atomic_outcome(), replace(_atomic_outcome(), env_index=1))

    evaluator = create_atomic_skill_provider("slide").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(case, observation, outcomes)

    assert [result.task_success for result in results] == [True, False]
    assert results[0].stages[-1].stage_id == "released"
    assert results[1].failure_stage == "slid"


def test_slide_rejects_opposite_joint_direction() -> None:
    case = replace(
        _atomic_case(),
        object_id="cube",
        scenario_id="slide",
        skill_id="slide",
        case_parameters={
            "translation_distance_m": 0.1,
            "direction": "pull",
            "effect_joint_sign": 1.0,
        },
    )
    observation = ExecutionObservation(
        execution_success=torch.ones(1, dtype=torch.bool),
        final_tcp_pose=torch.eye(4).reshape(1, 4, 4),
        joint_tracking_rmse_rad=torch.zeros(1),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "slide_grasp": _contact_trace(
                gripper_qpos={"hand": torch.full((2, 1, 1), 0.5)}
            ),
            "slide_actuation": ReplayObservationTrace(
                articulation_joint=torch.tensor([[0.0], [-0.1]])
            ),
            "slide_release": ReplayObservationTrace(
                gripper_qpos={"hand": torch.tensor([[[1.0]], [[0.0]]])}
            ),
        },
    )

    evaluator = create_atomic_skill_provider("slide").physical_evaluator()
    assert evaluator is not None
    result = evaluator.evaluate(case, observation, (_atomic_outcome(),))[0]

    assert not result.task_success
    assert result.failure_stage == "slid"


def test_twist_provider_scores_executed_tcp_rotation_not_knob_angle() -> None:
    case = replace(
        _atomic_case(),
        object_id="cube",
        batch_size=2,
        scenario_id="twist",
        skill_id="twist",
        case_parameters={
            "twist_target_pose": torch.eye(4).repeat(2, 1, 1).tolist(),
            "twist_axis": [0.0, 0.0, 1.0],
            "twist_angle_rad": 0.5,
        },
    )
    tcp = torch.eye(4).repeat(2, 2, 1, 1)
    tcp[-1, :, :3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, 0.2]])
    )
    observation = ExecutionObservation(
        execution_success=torch.ones(2, dtype=torch.bool),
        final_tcp_pose=torch.eye(4).repeat(2, 1, 1),
        joint_tracking_rmse_rad=torch.zeros(2),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "twist_grasp": _contact_trace(
                gripper_qpos={"hand": torch.full((2, 2, 1), 0.5)}
            ),
            "twist_actuation": ReplayObservationTrace(
                tcp_pose=tcp,
                articulation_joint=torch.tensor([[0.0, 0.0], [0.1, 0.1]]),
            ),
            "twist_release": ReplayObservationTrace(
                gripper_qpos={"hand": torch.tensor([[[1.0], [1.0]], [[0.0], [0.0]]])}
            ),
        },
    )
    outcomes = (_atomic_outcome(), replace(_atomic_outcome(), env_index=1))

    evaluator = create_atomic_skill_provider("twist").physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(case, observation, outcomes)

    assert [result.task_success for result in results] == [True, False]
    assert results[1].failure_stage == "twisted"


def test_twist_rejects_opposite_tcp_rotation() -> None:
    case = replace(
        _atomic_case(),
        object_id="cube",
        scenario_id="twist",
        skill_id="twist",
        case_parameters={
            "twist_target_pose": torch.eye(4).reshape(1, 4, 4).tolist(),
            "twist_axis": [0.0, 0.0, 1.0],
            "twist_angle_rad": -0.5,
        },
    )
    tcp = torch.eye(4).repeat(2, 1, 1, 1)
    tcp[-1, :, :3, :3] = axis_angle_to_rotation_matrix(torch.tensor([[0.0, 0.0, 0.5]]))
    observation = ExecutionObservation(
        execution_success=torch.ones(1, dtype=torch.bool),
        final_tcp_pose=torch.eye(4).reshape(1, 4, 4),
        joint_tracking_rmse_rad=torch.zeros(1),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "twist_grasp": _contact_trace(
                gripper_qpos={"hand": torch.full((2, 1, 1), 0.5)}
            ),
            "twist_actuation": ReplayObservationTrace(
                tcp_pose=tcp,
                articulation_joint=torch.tensor([[0.0], [0.1]]),
            ),
            "twist_release": ReplayObservationTrace(
                gripper_qpos={"hand": torch.tensor([[[1.0]], [[0.0]]])}
            ),
        },
    )

    evaluator = create_atomic_skill_provider("twist").physical_evaluator()
    assert evaluator is not None
    result = evaluator.evaluate(case, observation, (_atomic_outcome(),))[0]

    assert not result.task_success
    assert result.failure_stage == "twisted"


def _fake_articulation_geometry(*, joint_type: str) -> dict[str, torch.Tensor]:
    """Build non-degenerate link-local geometry for articulation providers."""
    target_points = torch.tensor(
        [
            [-0.01, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.0, -0.01, 0.0],
            [0.0, 0.01, 0.0],
            [0.0, 0.0, -0.01],
            [0.0, 0.0, 0.01],
        ],
        dtype=torch.float32,
    )
    non_target_points = torch.tensor(
        [
            [-0.002, 0.0, 0.018],
            [0.002, 0.0, 0.018],
            [0.0, -0.002, 0.018],
            [0.0, 0.002, 0.018],
        ],
        dtype=torch.float32,
    )
    kwargs: dict[str, torch.Tensor] = {}
    if joint_type == "prismatic":
        kwargs["prismatic_joint_axis"] = torch.tensor([0.0, 0.0, 1.0])
    elif joint_type == "revolute":
        kwargs["revolute_joint_axis"] = torch.tensor([0.0, 0.0, 1.0])
        kwargs["revolute_axis_origin"] = torch.zeros(3)
    else:
        raise ValueError(f"Unsupported fake articulation joint type: {joint_type}")
    return ArticulationAffordanceGeometry(
        target_link_point_cloud=target_points,
        articulation_point_cloud=torch.cat((target_points, non_target_points)),
        non_target_articulation_point_cloud=non_target_points,
        **kwargs,
    ).to_object_geometry()


def test_atomic_suite_is_franka_robotiq_and_curobo_only():
    suite = load_suite("atomic_franka_robotiq_smoke")

    assert suite.suite_version == "atomic_franka_robotiq_smoke_v14"
    assert suite.robot.id == "franka_robotiq"
    assert suite.robot.provider == "franka_robotiq"
    assert [spec.id for spec in suite.planners if spec.enabled] == ["curobo"]
    assert [(track.id, track.scenario) for track in suite.enabled_tracks()] == [
        ("atomic-skill", "atomic_skill")
    ]
    skills = suite.enabled_tracks()[0].config["skills"]
    assert [item["id"] for item in skills] == [
        "move_end_effector",
        "move_joints",
        "pick_up",
        "move_held_object",
        "place",
        "press",
        "slide",
        "twist",
    ]
    skills_by_id = {item["id"]: item for item in skills}
    assert {
        key: skills_by_id["press"][key]
        for key in (
            "sample_count",
            "hand_interp_steps",
            "approach_distance_m",
            "press_distance_m",
        )
    } == {
        "sample_count": 256,
        "hand_interp_steps": 12,
        "approach_distance_m": 0.12,
        "press_distance_m": 0.008,
    }
    assert {
        key: skills_by_id["slide"][key]
        for key in (
            "sample_count",
            "hand_interp_steps",
            "approach_distance_m",
            "translation_distance_m",
            "direction",
        )
    } == {
        "sample_count": 140,
        "hand_interp_steps": 12,
        "approach_distance_m": 0.10,
        "translation_distance_m": 0.18,
        "direction": "pull",
    }
    assert {
        key: skills_by_id["twist"][key]
        for key in (
            "sample_count",
            "hand_interp_steps",
            "twist_waypoint_count",
            "pre_grasp_distance_m",
            "twist_angle_rad",
        )
    } == {
        "sample_count": 256,
        "hand_interp_steps": 20,
        "twist_waypoint_count": 8,
        "pre_grasp_distance_m": 0.12,
        "twist_angle_rad": pytest.approx(-0.7853981634),
    }
    gripper = suite.enabled_tracks()[0].config["gripper"]
    assert gripper == {
        "control_part": "eef",
        "open_qpos": [0.0] * 6,
        "grasp_qpos": [0.7, -0.7, 0.7, -0.7, -0.7, 0.7],
        "finger_links": ["left_inner_finger_pad", "right_inner_finger_pad"],
    }
    articulations = {
        item["id"]: item for item in suite.enabled_tracks()[0].config["articulations"]
    }
    assert set(articulations) == {"microwave", "drawer"}
    assert articulations["microwave"] == {
        "id": "microwave",
        "asset_path": "Microwave/microwave.urdf",
        "position": [-1.0, -0.30, 0.4],
        "rotation_deg": [0.0, 0.0, 90.0],
        "init_qpos": [0.0, 0.0, 0.0, 0.0],
        "drive": {
            "stiffness": 0.001,
            "damping": 100.0,
            "max_effort": 0.01,
            "friction": 0.0,
            "drive_type": "force",
        },
        "fix_base": True,
        "settle_steps": 10,
    }
    assert articulations["drawer"] == {
        "id": "drawer",
        "asset_path": "Drawer/model_split_links_with_inertials.urdf",
        "position": [-1.1, 0.0, 0.0],
        "rotation_deg": [0.0, 0.0, 90.0],
        "init_qpos": [0.0],
        "drive": {"drive_type": "none", "friction": 0.0},
        "attrs": {"material_props": {"static_friction": 1.0, "dynamic_friction": 1.0}},
        "fix_base": True,
        "settle_steps": 10,
        "reset_settle_steps": 0,
    }
    assert {
        key: skills_by_id["press"][key]
        for key in ("articulation", "target_link", "target_joint")
    } == {
        "articulation": "microwave",
        "target_link": "button_link",
        "target_joint": "button_joint",
    }
    assert {
        key: skills_by_id["slide"][key]
        for key in ("articulation", "target_link", "target_joint")
    } == {
        "articulation": "drawer",
        "target_link": "large_handle_bar",
        "target_joint": "cabinet_to_drawer",
    }
    assert {
        key: skills_by_id["twist"][key]
        for key in ("articulation", "target_link", "target_joint")
    } == {
        "articulation": "microwave",
        "target_link": "knob_link",
        "target_joint": "knob_joint",
    }


def test_randomized_atomic_suite_covers_four_interaction_skills_with_fixed_seed_sweep():
    suite = load_suite("atomic_franka_robotiq_randomized")
    track = suite.enabled_tracks()[0]

    assert suite.suite_version == "atomic_franka_robotiq_randomized_v11"
    assert track.id == "atomic-skill-randomized"
    assert track.config["seeds"] == list(range(101, 117))
    assert [item["id"] for item in track.config["skills"]] == [
        "pick_up",
        "move_held_object",
        "place",
        "press",
    ]
    assert all(
        any(str(key).endswith(("_jitter_m", "_jitter_rad")) for key in item)
        for item in track.config["skills"]
    )
    assert track.config["articulations"][0]["id"] == "microwave"
    assert track.config["articulations"][0]["asset_path"] == "Microwave/microwave.urdf"
    press = next(item for item in track.config["skills"] if item["id"] == "press")
    assert press["sample_count"] == 256
    assert press["hand_interp_steps"] == 12
    assert {
        key: press[key] for key in ("articulation", "target_link", "target_joint")
    } == {
        "articulation": "microwave",
        "target_link": "button_link",
        "target_joint": "button_joint",
    }
    assert press["articulation_position_jitter_m"] == [0.03, 0.03, 0.015]


def test_ur5_atomic_suite_loads_nmg_and_four_interaction_skills():
    suite = load_suite("atomic_ur5_pgi_randomized")
    track = suite.enabled_tracks()[0]

    assert suite.robot.id == "ur5_pgi"
    assert suite.robot.provider == "ur5_pgi"
    assert [spec.id for spec in suite.planners if spec.enabled] == ["nmg"]
    assert track.scenario == "atomic_skill"
    assert [item["id"] for item in track.config["skills"]] == [
        "pick_up",
        "move_held_object",
        "place",
        "press",
    ]


def test_ur5_pgi_robot_provider_exposes_six_joint_arm_and_hand():
    suite = load_suite("atomic_ur5_pgi_randomized")
    cfg = create_robot_provider(suite.robot).build_cfg()

    assert cfg.uid == "benchmark_ur5_pgi"
    assert cfg.control_parts["arm"] == [f"joint{index}" for index in range(1, 7)]
    assert cfg.control_parts["eef"] == ["gripper_finger1_joint_1"]
    assert cfg.solver_cfg["arm"].end_link_name == "ee_link"
    assert cfg.solver_cfg["arm"].tcp[2][3] == pytest.approx(0.17)
    assert len(cfg.init_qpos) == 8


def test_seeded_jitter_is_reproducible_bounded_and_stream_separated():
    kwargs = {
        "amplitude": (0.1, 0.2, 0.0),
        "seed": 107,
        "dtype": torch.float64,
        "device": torch.device("cpu"),
    }
    first = seeded_jitter(stream=5, **kwargs)
    repeated = seeded_jitter(stream=5, **kwargs)
    different_seed = seeded_jitter(stream=5, **{**kwargs, "seed": 108})
    different_stream = seeded_jitter(stream=6, **kwargs)

    assert torch.equal(first, repeated)
    assert not torch.equal(first, different_seed)
    assert not torch.equal(first, different_stream)
    assert torch.all(torch.abs(first) <= torch.tensor((0.1, 0.2, 0.0)))
    assert first.dtype == torch.float64


def test_case_generation_seed_is_stable_and_stratified():
    value = case_generation_seed(107, skill_index=2, case_index=3)

    assert value == case_generation_seed(107, skill_index=2, case_index=3)
    assert value != case_generation_seed(108, skill_index=2, case_index=3)
    assert value != case_generation_seed(107, skill_index=3, case_index=3)
    assert value != case_generation_seed(107, skill_index=2, case_index=4)


def test_case_qpos_canonicalization_removes_sub_resolution_noise():
    first = torch.tensor([[0.123421, -0.456779]], dtype=torch.float32)
    second = torch.tensor([[0.123419, -0.456781]], dtype=torch.float32)

    assert torch.equal(canonical_case_qpos(first), canonical_case_qpos(second))


def test_randomization_manifest_records_contract_and_seed():
    parameters = randomization_parameters(
        {
            "target_offset_jitter_m": [0.03, 0.02, 0.01],
            "object_yaw_jitter_rad": 0.4,
            "sample_count": 80,
        },
        seed=113,
    )

    assert parameters == {
        "enabled": True,
        "seed": 113,
        "distribution": "independent_uniform",
        "ranges": {
            "target_offset_jitter_m": [0.03, 0.02, 0.01],
            "object_yaw_jitter_rad": 0.4,
        },
    }


def test_franka_robotiq_robot_provider_exposes_arm_hand_and_tcp(tmp_path):
    suite = load_suite("atomic_franka_robotiq_smoke")
    cfg = create_robot_provider(suite.robot).build_cfg()

    assert isinstance(cfg, RobotCfg)
    assert cfg.uid == "benchmark_franka_robotiq"
    # The suites were authored with the tutorial scenes' rotated base.
    assert list(cfg.init_rot) == [0.0, 0.0, 180.0]
    assert len(cfg.control_parts["arm"]) == 7
    assert len(cfg.control_parts["eef"]) == 6
    assert cfg.solver_cfg["arm"].end_link_name == "fr3_link8"
    # Suite overrides still apply on top of the shared configuration.
    assert cfg.solver_cfg["arm"].tcp[2][3] == pytest.approx(0.21)
    assert cfg.attrs.material_props.static_friction == pytest.approx(1.0)
    assert len(cfg.init_qpos) == 13
    # The Robotiq assembly uses its own pads for contact overrides.
    assert all(
        "fr3_leftfinger" not in str(override.link_names_expr)
        for override in cfg.link_attrs.values()
    )
    contacts = cfg.link_attrs["newton_gripper_contacts"]
    assert set(contacts.link_names_expr) == {
        "left_inner_finger_pad",
        "right_inner_finger_pad",
    }
    assert contacts.attrs.collision_props.condim == 4
    assert contacts.attrs.material_props.ke == pytest.approx(40000.0)
    assert contacts.attrs.material_props.kd == pytest.approx(400.0)
    assert contacts.attrs.material_props.torsional_friction == pytest.approx(0.1)
    assert contacts.attrs.material_props.rolling_friction == pytest.approx(0.01)

    cfg.urdf_cfg.fpath = str(tmp_path / "franka_robotiq.urdf")
    links, joints = _assembled_link_and_joint_names(cfg)
    from embodichain.utils.string import resolve_matching_names

    assert set(contacts.link_names_expr) <= set(links)
    assert len(joints) == len(cfg.init_qpos)
    assert not any("fr3_finger" in name for name in joints)
    for rules in (
        cfg.joint_drive_props.stiffness,
        cfg.joint_drive_props.damping,
        cfg.joint_drive_props.max_effort,
    ):
        resolve_matching_names(list(rules), joints)
    declared_joints = resolve_matching_names(cfg.control_parts["eef"], joints)[1]
    tree = ET.parse(cfg.urdf_cfg.fpath)
    joint_nodes = {joint.get("name"): joint for joint in tree.findall("joint")}
    gripper = suite.enabled_tracks()[0].config["gripper"]
    assert gripper["open_qpos"] == [0.0] * 6
    for name, command in zip(declared_joints, gripper["grasp_qpos"], strict=True):
        joint = joint_nodes[name]
        limits = joint.find("limit")
        assert float(limits.get("lower")) <= command <= float(limits.get("upper"))
        mimic = joint.find("mimic")
        if mimic is not None:
            assert mimic.get("joint") == declared_joints[0]
            assert command == pytest.approx(
                gripper["grasp_qpos"][0] * float(mimic.get("multiplier"))
                + float(mimic.get("offset", "0"))
            )
    # The flange chain and assembled solver must agree after mounting the hand.
    solver_cfg = cfg.solver_cfg["arm"]
    solver_cfg.urdf_path = cfg.urdf_cfg.fpath
    solver_cfg.joint_names = cfg.control_parts["arm"]
    qpos = torch.tensor([cfg.init_qpos[:7]])
    torch.testing.assert_close(
        solver_cfg.init_solver(device=torch.device("cpu")).get_fk(qpos),
        cfg.build_pk_serial_chain()["arm"].forward_kinematics(qpos).get_matrix()
        @ torch.tensor(solver_cfg.tcp),
    )


def test_atomic_invocation_uses_motion_generator_policy():
    provider = create_atomic_skill_provider("move_end_effector")
    scenario = Mock(control_part="manipulator")

    provider.build_invocation(
        scenario,
        _atomic_case(),
        Mock(),
    )

    args, kwargs = scenario.require_engine().make_invocation.call_args
    assert args[0] == "move_end_effector"
    assert kwargs["motion_policy"].strategy == "motion_gen"
    assert kwargs["control_parts"] == {"primary": {"motion": "manipulator"}}


@pytest.mark.parametrize(
    "skill_id", ["open_door", "press", "push_object", "slide", "twist"]
)
def test_contact_benchmarks_use_attributed_ik_interpolation(skill_id: str) -> None:
    assert benchmark_motion_policy_strategy(skill_id) == "ik_interp"
    expected = {
        "motion_policy_strategy": "ik_interp",
        "selected_planner_backend_used": False,
        "effective_motion_algorithm": "sequential_ik_interpolation",
    }
    assert benchmark_motion_attribution(skill_id) == expected
    assert AtomicSkillScenario().trial_metadata(
        replace(_atomic_case(), skill_id=skill_id)
    ) == {**expected, "timing_scope": "atomic_skill_compile", "timing_is_solved": True}


def test_noncontact_benchmarks_retain_selected_planner_attribution() -> None:
    assert benchmark_motion_policy_strategy("move_end_effector") == "motion_gen"
    assert benchmark_motion_attribution("move_end_effector") == {
        "motion_policy_strategy": "motion_gen",
        "selected_planner_backend_used": True,
        "effective_motion_algorithm": "selected_planner_backend",
    }


@pytest.mark.parametrize(
    "skill_id", ["open_door", "press", "push_object", "slide", "twist"]
)
def test_atomic_scenario_accepts_required_contact_strategy(skill_id: str) -> None:
    case = replace(
        _atomic_case(),
        case_id=f"atomic-skill:{skill_id}:simple:s11",
        scenario_id=skill_id,
        skill_id=skill_id,
    )
    motion_generator = Mock()
    adapter = Mock()
    adapter.require_motion_generator.return_value = motion_generator
    adapter.atomic_plan_options.return_value = None
    invocation = SimpleNamespace(
        motion_policy=MotionPolicy(strategy="ik_interp", sample_count=80)
    )
    provider = Mock(samples_grasps=False)
    provider.build_invocation.return_value = invocation
    provider.initial_task_state.return_value = None
    provider.prefix_invocations.return_value = ()
    provider.initial_scene.return_value = None
    provider.frozen_grasps.return_value = {}
    compiled = object()
    engine = Mock(motion_generator=motion_generator)
    engine.compile.return_value = compiled
    scenario = AtomicSkillScenario()
    scenario.simulation = SimpleNamespace(sim_config=SimpleNamespace(physics_dt=0.01))
    scenario.robot = SimpleNamespace(device=torch.device("cpu"))
    scenario._engine = engine
    scenario._case_providers[case.case_id] = provider

    assert scenario.plan_case(adapter, case) is compiled
    engine.compile.assert_called_once()


@pytest.mark.parametrize("clock_aware", [False, True])
@pytest.mark.parametrize("hook_fails", [False, True])
def test_atomic_scenario_supports_existing_adapter_options_hooks(
    clock_aware: bool, hook_fails: bool
) -> None:
    case = replace(_atomic_case(), skill_id="move_joints")
    options = ToppraPlanOptions(sample_interval=17)
    calls: list[float | None] = []
    hook_error = TypeError("adapter options failed")

    def legacy_options() -> ToppraPlanOptions:
        calls.append(None)
        if hook_fails:
            raise hook_error
        return options

    def clock_options(*, control_dt: float) -> ToppraPlanOptions:
        calls.append(control_dt)
        if hook_fails:
            raise hook_error
        return options

    adapter = Mock()
    adapter.atomic_plan_options = clock_options if clock_aware else legacy_options
    invocation = SkillInvocation(
        skill_id="move_joints",
        goal=JointPositionGoal(torch.zeros(1, 7)),
        binding=Mock(spec=SkillBinding),
        motion_policy=MotionPolicy(strategy="motion_gen"),
    )
    provider = Mock(samples_grasps=False)
    provider.build_invocation.return_value = invocation
    provider.prefix_invocations.return_value = ()
    provider.frozen_grasps.return_value = {}
    engine = Mock(motion_generator=adapter.require_motion_generator())
    scenario = AtomicSkillScenario()
    scenario.simulation = SimpleNamespace(sim_config=SimpleNamespace(physics_dt=0.01))
    scenario.track = SimpleNamespace(
        config={"physics": {"clock": "compiled", "steps_per_waypoint": 4}}
    )
    scenario._engine = engine
    scenario._case_providers[case.case_id] = provider

    if hook_fails:
        with pytest.raises(TypeError) as raised:
            scenario.plan_case(adapter, case)
        assert raised.value is hook_error
        engine.compile.assert_not_called()
    else:
        assert scenario.plan_case(adapter, case) is engine.compile.return_value
        compiled_invocation = engine.compile.call_args.args[0][0]
        assert compiled_invocation.motion_policy.plan_opts.sample_interval == 17
        assert engine.initial_context.call_args.kwargs["control_dt"] == 0.04
    assert calls == [0.04 if clock_aware else None]


def test_atomic_skill_and_object_extensions_are_registry_driven():
    assert atomic_skill_provider_names() == (
        "axis_align",
        "coordinated_pickment",
        "coordinated_placement",
        "hand_over",
        "move_end_effector",
        "move_held_object",
        "move_joints",
        "open_door",
        "pick_up",
        "place",
        "pour",
        "press",
        "push_object",
        "slide",
        "twist",
    )
    assert atomic_object_kind_names() == ("cube", "mesh")
    with pytest.raises(ValueError, match="Unknown atomic object kind"):
        create_atomic_object(Mock(), {"id": "new_object", "kind": "not_registered"})


def test_atomic_cube_uses_current_rigid_object_physics_api():
    simulation = Mock()
    simulation.device = torch.device("cpu")
    simulation.num_envs = 1
    entity = Mock()
    simulation.add_rigid_object.return_value = entity

    handle = create_atomic_object(
        simulation,
        {"id": "cube", "kind": "cube", "size": [0.05, 0.05, 0.05]},
        initialize=False,
    )

    cfg = simulation.add_rigid_object.call_args.kwargs["cfg"]
    assert handle.entity is entity
    assert cfg.asset_physics_mode == "overlay"


@pytest.mark.parametrize(
    ("skill_id", "config", "joint_type", "expected_waypoints"),
    [
        (
            "press",
            {
                "name": "microwave_start_button",
                "sample_count": 256,
                "hand_interp_steps": 12,
                "approach_distance_m": 0.12,
                "press_distance_m": 0.03,
                "articulation": "microwave",
                "target_link": "button_link",
                "target_joint": "button_joint",
            },
            "prismatic",
            4,
        ),
        (
            "press",
            {
                "name": "calibrated_microwave_start_button",
                "sample_count": 256,
                "hand_interp_steps": 12,
                "approach_distance_m": 0.12,
                "press_distance_m": 0.006,
                "press_tcp_offset_m": -0.02316,
                "articulation": "microwave",
                "target_link": "button_link",
                "target_joint": "button_joint",
            },
            "prismatic",
            4,
        ),
        (
            "slide",
            {
                "name": "drawer_pull",
                "sample_count": 140,
                "hand_interp_steps": 12,
                "approach_distance_m": 0.10,
                "translation_distance_m": 0.18,
                "direction": "pull",
                "articulation": "drawer",
                "target_link": "large_handle_bar",
                "target_joint": "cabinet_to_drawer",
            },
            "prismatic",
            3,
        ),
        (
            "twist",
            {
                "name": "microwave_power_knob",
                "sample_count": 256,
                "hand_interp_steps": 20,
                "twist_waypoint_count": 8,
                "pre_grasp_distance_m": 0.12,
                "twist_angle_rad": -0.7853981634,
                "articulation": "microwave",
                "target_link": "knob_link",
                "target_joint": "knob_joint",
            },
            "revolute",
            11,
        ),
    ],
)
def test_new_atomic_skill_cases_freeze_reference_waypoints(
    skill_id,
    config,
    joint_type,
    expected_waypoints,
):
    batch_size = 8
    robot = Mock(device=torch.device("cpu"))
    raw_start = torch.full((batch_size, 7), 0.002798617584630847)
    robot.get_qpos.return_value = raw_start
    robot.get_joint_ids.return_value = list(range(7))
    robot.compute_fk.return_value = torch.eye(4).repeat(batch_size, 1, 1)
    scenario = Mock(robot=robot, control_part="arm")
    entity = Mock(uid=f"benchmark_{config['articulation']}")
    entity.joint_names = [config["target_joint"]]
    entity.get_qpos_limits.return_value = torch.tensor([[[0.0, 0.006]]])
    articulation_dof = 4 if config["articulation"] == "microwave" else 1
    articulation_pose = torch.eye(4).repeat(batch_size, 1, 1)
    if config.get("press_tcp_offset_m") is not None:
        rotations = torch.zeros(batch_size, 3)
        rotations[:, 0] = torch.linspace(-0.4, 0.4, batch_size)
        articulation_pose[:, :3, :3] = axis_angle_to_rotation_matrix(rotations)
        articulation_pose[:, :3, 3] = torch.linspace(-0.03, 0.03, batch_size)[:, None]
    articulation_qpos = torch.zeros(batch_size, articulation_dof)
    entity.get_qpos.return_value = articulation_qpos
    handle = Mock(
        object_id=config["articulation"],
        entity=entity,
        initial_pose=articulation_pose,
        initial_qpos=articulation_qpos,
    )
    handle.link_pose.return_value = articulation_pose
    handle.link_mesh.return_value = (
        torch.tensor(
            [
                [-0.01, -0.01, -0.01],
                [0.01, -0.01, -0.01],
                [0.0, 0.01, 0.01],
            ],
            dtype=torch.float32,
        ),
        torch.tensor([[0, 1, 2]], dtype=torch.long),
    )
    scenario.activate_articulation.return_value = handle
    scenario.randomize_articulation_pose.return_value = articulation_pose
    scenario.sample_articulation_geometry.return_value = _fake_articulation_geometry(
        joint_type=joint_type
    )
    scenario.resolve_articulation_grasp.return_value = articulation_pose
    scenario.solve_reference_qpos.side_effect = lambda start, targets: torch.zeros(
        start.shape[0], targets.shape[1], start.shape[1]
    )
    suite = Mock(
        suite_version="test_v1",
        robot=Mock(id="franka_robotiq"),
        protocol=Mock(rotation_threshold_rad=0.1),
    )
    track = Mock(id="atomic-skill")

    case = create_atomic_skill_provider(skill_id).generate_case(
        scenario,
        suite,
        track,
        config,
        seed=11,
        batch_size=batch_size,
    )

    assert case.skill_id == skill_id
    assert case.case_id == f"atomic-skill:{skill_id}:{config['name']}:b8:s11"
    assert torch.equal(case.full_start_qpos, canonical_case_qpos(raw_start))
    assert torch.equal(case.start_qpos, case.full_start_qpos[:, list(range(7))])
    assert not torch.equal(case.start_qpos, raw_start)
    assert case.num_waypoints == expected_waypoints
    assert case.target_waypoints.shape == (batch_size, expected_waypoints, 4, 4)
    assert case.reference_qpos.shape == (batch_size, expected_waypoints, 7)
    assert torch.isfinite(case.target_waypoints).all()
    assert case.case_parameters["sample_count"] == config["sample_count"]
    assert case.case_parameters["hand_interp_steps"] == config["hand_interp_steps"]
    if skill_id == "press":
        # The fake button's outward surface is z=-.01; its press axis is +Z.
        expected_position = [0.0, 0.0, -0.01 + config.get("press_tcp_offset_m", 0.0)]
        assert case.case_parameters["press_position"] == pytest.approx(
            expected_position
        )
        assert case.case_parameters["press_surface_position"] == pytest.approx(
            [0.0, 0.0, -0.01]
        )
        torch.testing.assert_close(
            case.target_waypoints[:, 1, :3, 3],
            (articulation_pose[:, :3, :3] @ torch.tensor(expected_position))
            + articulation_pose[:, :3, 3],
        )
        torch.testing.assert_close(
            case.target_waypoints[:, 2, :3, 3] - case.target_waypoints[:, 1, :3, 3],
            articulation_pose[:, :3, 2] * config["press_distance_m"],
        )
        create_atomic_skill_provider(skill_id).build_invocation(scenario, case, Mock())
        goal = scenario.require_engine.return_value.make_invocation.call_args.args[1]
        assert goal.semantics.affordance.press_position == pytest.approx(
            expected_position
        )
    assert case.object_id == config["articulation"]
    assert case.case_parameters["target_link"] == config["target_link"]
    assert case.case_parameters["target_joint"] == config["target_joint"]
    assert case.case_parameters["target_entity_id"] == (
        f"benchmark_{config['articulation']}:{config['target_link']}"
    )
    scenario.validate_articulation_target.assert_called_once_with(
        handle,
        target_link=config["target_link"],
        target_joint=config["target_joint"],
        joint_type=joint_type,
    )
    scenario.randomize_articulation_pose.assert_called_once_with(
        handle,
        config,
        seed=11,
        stream={"press": 32, "slide": 42, "twist": 52}[skill_id],
    )
    assert len(case.case_parameters["articulation_translation_offsets_m"]) == (
        batch_size
    )


def test_fixed_held_object_case_keeps_pickup_and_transport_at_table_pose() -> None:
    """Pre-pick composite cases must not reuse the legacy held-height offset."""
    batch_size = 2
    table_pose = torch.eye(4).repeat(batch_size, 1, 1)
    table_pose[:, :3, 3] = torch.tensor(
        [[-0.42, -0.08, 0.05], [-0.38, -0.04, 0.05]], dtype=torch.float32
    )

    robot = Mock(device=torch.device("cpu"))
    robot.get_qpos.side_effect = lambda name=None: torch.zeros(batch_size, 7)
    robot.get_joint_ids.return_value = list(range(7))
    robot.compute_ik.side_effect = lambda pose, joint_seed, name: (
        torch.ones(batch_size, dtype=torch.bool),
        joint_seed.clone(),
    )
    handle = Mock(
        object_id="cube",
        entity=Mock(),
        initial_pose=table_pose.clone(),
        config={"id": "cube"},
    )
    scenario = Mock(
        robot=robot,
        control_part="arm",
        simulation=None,
    )
    scenario.activate_object.return_value = handle
    scenario.randomize_object_pose.return_value = table_pose.clone()
    scenario.solve_reference_qpos.side_effect = lambda start, targets: torch.zeros(
        targets.shape[0], targets.shape[1], start.shape[-1]
    )
    suite = Mock(
        suite_version="test_v1",
        robot=Mock(id="franka_robotiq"),
        protocol=Mock(rotation_threshold_rad=0.1),
    )
    track = Mock(id="atomic-skill")
    config = {
        "name": "fixed_table_pick",
        "object": "cube",
        "grasp_source": "fixed",
        # This legacy value used to move the object and TCP up by 18 cm.
        "held_object_offset_m": [0.0, 0.0, 0.18],
        "target_object_offset_m": [0.10, 0.10, 0.0],
        "lift_height_m": 0.16,
        "pre_action_settle_steps": 0,
    }

    case = create_atomic_skill_provider("move_held_object").generate_case(
        scenario,
        suite,
        track,
        config,
        seed=11,
        batch_size=batch_size,
    )

    object_initial = torch.tensor(case.case_parameters["object_initial_pose"])
    grasp_pose = torch.tensor(case.case_parameters["grasp_pose"])
    target_object = torch.tensor(case.case_parameters["target_object_pose"])
    torch.testing.assert_close(object_initial, table_pose)
    torch.testing.assert_close(grasp_pose[:, 2, 3], table_pose[:, 2, 3])
    torch.testing.assert_close(target_object[:, 2, 3], table_pose[:, 2, 3] + 0.16)
    assert case.target_waypoints.shape == (batch_size, 1, 4, 4)


def _about_z(angles_deg: list[float]) -> torch.Tensor:
    """Return world-Z rotations ``(B, 3, 3)`` for angles in degrees."""
    angles = torch.deg2rad(torch.tensor(angles_deg, dtype=torch.float32))
    axis_angles = torch.zeros(len(angles_deg), 3)
    axis_angles[:, 2] = angles
    return axis_angle_to_rotation_matrix(axis_angles)


def _fixed_grasp_case(skill_id: str, object_pose: torch.Tensor, **config_values):
    """Generate one fixed-grasp case over mocked kinematics and a settled cube."""
    batch_size = object_pose.shape[0]
    robot = Mock(device=torch.device("cpu"))
    robot.get_qpos.side_effect = lambda name=None: torch.zeros(batch_size, 7)
    robot.get_joint_ids.return_value = list(range(7))
    robot.compute_fk.return_value = torch.eye(4).repeat(batch_size, 1, 1)
    robot.compute_ik.side_effect = lambda pose, joint_seed, name: (
        torch.ones(batch_size, dtype=torch.bool),
        joint_seed.clone(),
    )
    handle = Mock(object_id="cube", entity=Mock(), config={"id": "cube"})
    scenario = Mock(robot=robot, control_part="arm", simulation=None)
    scenario.activate_object.return_value = handle
    scenario.randomize_object_pose.return_value = object_pose.clone()
    scenario.solve_reference_qpos.side_effect = lambda start, targets: torch.zeros(
        targets.shape[0], targets.shape[1], start.shape[-1]
    )
    config = {
        "name": "fixed_cube",
        "object": "cube",
        "grasp_source": "fixed",
        "pre_action_settle_steps": 0,
        **config_values,
    }
    case = create_atomic_skill_provider(skill_id).generate_case(
        scenario,
        Mock(
            suite_version="test_v1",
            robot=Mock(id="franka_robotiq"),
            protocol=Mock(rotation_threshold_rad=0.1),
        ),
        Mock(id="atomic-skill"),
        config,
        seed=11,
        batch_size=batch_size,
    )
    return case


def _yawed_cubes(yaws_deg: list[float]) -> torch.Tensor:
    """Return settled cube poses ``(B, 4, 4)`` yawed about world Z."""
    poses = torch.eye(4).repeat(len(yaws_deg), 1, 1)
    poses[:, :3, :3] = _about_z(yaws_deg)
    poses[:, :3, 3] = torch.tensor([-0.42, -0.08, 0.025]) + torch.tensor(
        [[0.0, 0.0, 0.0], [0.02, -0.01, 0.0], [-0.01, 0.03, 0.0]]
    )
    return poses


@pytest.mark.parametrize("skill_id", ["pick_up", "move_held_object", "place"])
def test_fixed_grasp_follows_object_yaw_folded_onto_nearest_face(skill_id) -> None:
    """Opted-in fixed grasps turn about world Z by each cube's folded yaw."""
    object_pose = _yawed_cubes([12.4, -40.0, 50.0])
    case = _fixed_grasp_case(skill_id, object_pose, grasp_follows_object_yaw=True)

    grasp = torch.tensor(case.case_parameters["grasp_pose"])
    # A quarter turn repeats the box, so 50 degrees folds onto -40 degrees.
    expected = _about_z([12.4, -40.0, -40.0]) @ torch.tensor(TOP_DOWN_ROTATION)
    torch.testing.assert_close(grasp[:, :3, :3], expected)
    torch.testing.assert_close(grasp[:, :3, 3], object_pose[:, :3, 3])
    if skill_id == "pick_up":
        torch.testing.assert_close(case.target_waypoints[:, 1], grasp)
    else:
        torch.testing.assert_close(
            torch.tensor(case.case_parameters["object_to_eef"]),
            torch.linalg.inv(object_pose) @ grasp,
        )


@pytest.mark.parametrize("skill_id", ["pick_up", "move_held_object", "place"])
def test_fixed_grasp_without_yaw_opt_in_keeps_world_rotation(skill_id) -> None:
    """Without the opt-in every yawed row keeps the configured world rotation."""
    case = _fixed_grasp_case(skill_id, _yawed_cubes([12.4, -40.0, 50.0]))

    grasp = torch.tensor(case.case_parameters["grasp_pose"])
    assert torch.equal(
        grasp[:, :3, :3], torch.tensor(TOP_DOWN_ROTATION).expand(3, -1, -1)
    )


@pytest.mark.parametrize("skill_id", ["pick_up", "move_held_object", "place"])
@pytest.mark.parametrize(
    ("config_values", "error"),
    [
        ({"grasp_follows_object_yaw": "true"}, TypeError),
        ({"grasp_follows_object_yaw": 1}, TypeError),
        (
            {"grasp_follows_object_yaw": True, "grasp_source": "antipodal"},
            ValueError,
        ),
    ],
)
def test_fixed_grasp_yaw_opt_in_is_validated_before_scene_work(
    skill_id, config_values, error
) -> None:
    """A malformed or ineffective opt-in fails before any object is activated."""
    scenario = Mock()

    with pytest.raises(error, match="grasp_follows_object_yaw"):
        create_atomic_skill_provider(skill_id).generate_case(
            scenario,
            Mock(suite_version="test_v1"),
            Mock(id="atomic-skill"),
            {
                "name": "fixed_cube",
                "object": "cube",
                "grasp_source": "fixed",
                **config_values,
            },
            seed=11,
            batch_size=1,
        )
    scenario.activate_object.assert_not_called()


def test_held_object_composites_clear_dynamics_at_pickup_lift() -> None:
    """Composite transport/place reuses the PickUp lift boundary."""
    compiled = Mock()
    compiled.segment.return_value = Mock(start=17)


def test_physical_replay_preserves_object_momentum_across_lift() -> None:
    """A skill boundary must not erase motion generated by contact dynamics."""
    linear = torch.tensor([1.0, -2.0, 3.0])
    angular = torch.tensor([0.4, 0.5, -0.6])
    initial_linear, initial_angular = linear.clone(), angular.clone()
    displacement = torch.zeros(3)
    rotation = torch.zeros(3)

    def clear_dynamics() -> None:
        linear.zero_()
        angular.zero_()

    def advance(*, step: int) -> None:
        displacement.add_(linear * (step * 0.01))
        rotation.add_(angular * (step * 0.01))

    entity = Mock(clear_dynamics=Mock(side_effect=clear_dynamics))
    runtime = AtomicReplayRuntime(
        simulation=SimpleNamespace(
            sim_config=SimpleNamespace(physics_dt=0.01), update=advance
        ),
        robot=Mock(),
        control_part="arm",
        track_config={
            "physics": {"steps_per_waypoint": 1, "hold_steps": 1, "hold_sim_steps": 1}
        },
        objects={"cube": SimpleNamespace(entity=entity)},
        articulations={},
        gripper_states={},
    )
    provider = Mock()
    provider.lift_segment_start.return_value = 1
    provider.replay_observation_windows.return_value = ()

    runtime.replay_physics(
        _compiled_replay_batch([True]),
        replace(_atomic_case(), batch_size=1, object_id="cube"),
        provider,
        collect_metrics=False,
    )

    entity.clear_dynamics.assert_not_called()
    torch.testing.assert_close(linear, initial_linear)
    torch.testing.assert_close(angular, initial_angular)
    torch.testing.assert_close(displacement, 0.03 * initial_linear)
    torch.testing.assert_close(rotation, 0.03 * initial_angular)


def _compiled_replay_batch(
    plan_success: list[bool], positions: torch.Tensor | None = None
) -> CompiledTrajectory:
    """Build a small finite compiled batch for replay-mask tests."""
    batch_size = len(plan_success)
    if positions is None:
        positions = torch.zeros(batch_size, 2, 7)
    trajectory = TimedTrajectory.from_uniform_step(
        positions,
        env_ids=torch.arange(batch_size, dtype=torch.long),
        step_dt=0.01,
    )
    return CompiledTrajectory(
        plan_success=torch.tensor(plan_success, dtype=torch.bool),
        trajectory=trajectory,
        skill_plans=(),
        projected_context=Mock(),
    )


def test_partial_compiled_batch_is_replayable() -> None:
    """One successful row should not be blocked by another failed row."""
    assert AtomicReplayRuntime.is_replayable(_compiled_replay_batch([True, False]))
    assert not AtomicReplayRuntime.is_replayable(_compiled_replay_batch([False, False]))


@pytest.mark.parametrize("with_velocity_targets", [True, False])
def test_replay_holds_failed_rows_at_their_frozen_start(
    with_velocity_targets: bool,
) -> None:
    """Replay preserves authored targets and zeros velocity for failed/held rows."""
    positions = torch.tensor(
        [
            [[1.0] * 7, [2.0] * 7],
            [[8.0] * 7, [9.0] * 7],
        ]
    )
    compiled = _compiled_replay_batch([True, False], positions)
    velocities = torch.tensor([[[0.1] * 7, [0.2] * 7], [[0.8] * 7, [0.9] * 7]])
    compiled = replace(
        compiled,
        trajectory=replace(
            compiled.trajectory,
            velocities=velocities if with_velocity_targets else None,
        ),
    )
    start_qpos = torch.tensor([[0.0] * 7, [0.25] * 7])
    case = replace(
        _atomic_case(),
        batch_size=2,
        full_start_qpos=start_qpos,
    )
    scenario = AtomicSkillScenario()
    velocity_target = torch.full((2, 7), -3.0)
    velocities_during_physics = []

    def set_velocity(value: torch.Tensor, *, target: bool) -> None:
        assert target
        velocity_target.copy_(value)

    def advance(*, step: int) -> None:
        velocities_during_physics.extend(velocity_target.clone() for _ in range(step))

    scenario.simulation = Mock(
        sim_config=SimpleNamespace(physics_dt=0.01), update=advance
    )
    scenario.robot = Mock()
    scenario.robot.set_qvel.side_effect = set_velocity
    scenario.track = Mock(
        config={
            "physics": {
                "steps_per_waypoint": 1,
                "hold_steps": 1,
                "hold_sim_steps": 1,
            }
        }
    )

    scenario._replay_runtime().replay_physics(
        compiled, case, None, collect_metrics=False
    )

    commands = [item.args[0] for item in scenario.robot.set_qpos.call_args_list]
    assert len(commands) == 3
    assert torch.equal(commands[0][0], positions[0, 0])
    assert torch.equal(commands[1][0], positions[0, 1])
    assert torch.equal(commands[0][1], start_qpos[1])
    assert torch.equal(commands[1][1], start_qpos[1])
    torch.testing.assert_close(commands[2], commands[1])
    expected_velocities = torch.zeros(3, 2, 7)
    if with_velocity_targets:
        expected_velocities[:2, 0] = velocities[0]
    torch.testing.assert_close(
        torch.stack(velocities_during_physics), expected_velocities
    )


def test_execute_masks_failed_plan_rows_from_execution_success() -> None:
    """Controller tracking cannot turn a planner-failed row into success."""
    batch_size = 2
    scenario = AtomicSkillScenario()
    scenario.simulation = Mock(sim_config=Mock(physics_dt=0.01))
    scenario.robot = Mock(device=torch.device("cpu"))
    scenario.robot.get_qpos.side_effect = lambda name=None: torch.zeros(batch_size, 7)
    scenario.robot.compute_fk.return_value = torch.eye(4).repeat(batch_size, 1, 1)
    scenario.track = Mock(
        config={
            "physics": {
                "steps_per_waypoint": 1,
                "hold_steps": 0,
                "hold_sim_steps": 1,
                "joint_tracking_tolerance_rad": 0.05,
            }
        }
    )
    scenario.control_part = "arm"
    runtime = scenario._replay_runtime()
    runtime.replay_physics = Mock(
        return_value=Mock(
            squared_tracking_error=torch.zeros(batch_size),
            tracking_value_count=7,
            joint_tracking_metadata={},
            physics_steps=None,
            articulation_joint_initial=None,
            articulation_joint_final=None,
            articulation_joint_peak_signed_delta=None,
        )
    )
    case = replace(
        _atomic_case(),
        batch_size=batch_size,
        start_qpos=torch.zeros(batch_size, 7),
        target_waypoints=torch.eye(4).repeat(batch_size, 1, 1, 1),
        reference_qpos=torch.zeros(batch_size, 1, 7),
        full_start_qpos=torch.zeros(batch_size, 9),
    )

    observation = runtime.execute(_compiled_replay_batch([True, False]), case, Mock())

    assert observation is not None
    assert observation.execution_success.tolist() == [True, False]


def test_execution_tracking_checks_both_arms_without_contact_limited_grippers() -> None:
    """A blocked gripper is not arm error; either moving arm can fail tracking."""
    positions = torch.zeros(3, 2, 4)
    positions[:, :, 2:] = torch.tensor([0.7, -0.7])
    errors = torch.tensor(
        [[0.0, 0.0, -0.3, 0.3], [0.1, 0.0, -0.3, 0.3], [0.0, 0.1, -0.3, 0.3]]
    )
    state = {"qpos": torch.zeros(3, 4)}
    parts = {"left_arm": [0], "right_arm": [1]}

    def set_qpos(command: torch.Tensor, *, target: bool) -> None:
        assert target
        state["qpos"] = command + errors

    robot = SimpleNamespace(
        joint_names=["left_joint", "right_joint", "left_finger", "right_finger"],
        get_joint_ids=lambda name: parts[name],
        set_qpos=set_qpos,
        set_qvel=Mock(),
        get_qpos=lambda name=None: (
            state["qpos"] if name is None else state["qpos"][:, parts[name]]
        ),
        compute_fk=lambda *args, **kwargs: torch.eye(4).repeat(3, 1, 1),
    )
    runtime = AtomicReplayRuntime(
        simulation=Mock(sim_config=Mock(physics_dt=0.01)),
        robot=robot,
        control_part="left_arm",
        track_config={
            "physics": {"steps_per_waypoint": 1, "hold_steps": 1, "hold_sim_steps": 1}
        },
        objects={},
        articulations={},
        gripper_states={},
    )
    case = replace(
        _atomic_case(),
        batch_size=3,
        case_parameters={"arm_waypoints": {"left_arm": [], "right_arm": []}},
    )
    provider = Mock()
    provider.lift_segment_start.return_value = None
    provider.replay_observation_windows.return_value = ()

    observation = runtime.execute(
        _compiled_replay_batch([True] * 3, positions), case, provider
    )

    assert observation is not None
    assert observation.execution_success.tolist() == [True, False, False]
    torch.testing.assert_close(
        observation.joint_tracking_rmse_rad, torch.tensor([0.0, 0.005**0.5, 0.005**0.5])
    )
    assert observation.joint_tracking_metadata == {
        "scope": "motion_control_parts",
        "control_parts": ["left_arm", "right_arm"],
        "joint_names": ["left_joint", "right_joint"],
        "joint_indices": [0, 1],
        "sample_weighting": "command_ends_and_terminal_holds",
    }


@pytest.mark.parametrize("skill_id", ["move_held_object", "place"])
def test_target_yaw_domain_requires_measured_full_rotation(skill_id: str) -> None:
    """A target-yaw case rejects a yaw miss even when object tilt is zero."""
    provider = create_atomic_skill_provider(skill_id)
    target_pose = torch.eye(4).repeat(2, 1, 1)
    target_pose[:, 2, 3] = 0.1
    final_pose = target_pose.clone()
    yaw = torch.tensor(0.20)
    final_pose[1, 0, 0] = torch.cos(yaw)
    final_pose[1, 0, 1] = -torch.sin(yaw)
    final_pose[1, 1, 0] = torch.sin(yaw)
    final_pose[1, 1, 1] = torch.cos(yaw)
    case = replace(
        _atomic_case(),
        object_id="cube",
        batch_size=2,
        skill_id=skill_id,
        case_parameters={
            "object_initial_pose": torch.eye(4).repeat(2, 1, 1).tolist(),
            "target_object_pose": target_pose.tolist(),
            **({"object_rotation_threshold_rad": 0.10} if skill_id == "place" else {}),
        },
    )
    observation = ExecutionObservation(
        execution_success=torch.ones(2, dtype=torch.bool),
        final_tcp_pose=torch.eye(4).repeat(2, 1, 1),
        joint_tracking_rmse_rad=torch.zeros(2),
        execution_time_ms=1.0,
        task_completion_time_s=0.1,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "held_object_transport": ReplayObservationTrace(
                object_pose=target_pose.unsqueeze(0).repeat(2, 1, 1, 1)
            ),
            "held_object_settle": _contact_trace(
                object_pose=final_pose.unsqueeze(0).repeat(2, 1, 1, 1),
                gripper_qpos={"hand": torch.full((2, 2, 1), 0.5)},
            ),
            "place_release": ReplayObservationTrace(
                gripper_qpos={"hand": torch.zeros(2, 2, 1)}
            ),
            "place_settle": ReplayObservationTrace(
                object_pose=final_pose.unsqueeze(0).repeat(2, 1, 1, 1)
            ),
        },
    )
    outcomes = tuple(replace(_atomic_outcome(), env_index=index) for index in range(2))

    evaluator = provider.physical_evaluator()
    assert evaluator is not None
    results = evaluator.evaluate(case, observation, outcomes)

    assert [result.task_success for result in results] == [True, False]


def test_case_outcome_records_articulation_joint_measurements():
    outcome = _atomic_outcome()

    assert outcome.articulation_joint_initial == pytest.approx(0.0)
    assert outcome.articulation_joint_final == pytest.approx(0.001)
    assert outcome.articulation_joint_delta == pytest.approx(0.001)
    assert outcome.articulation_joint_peak_signed_delta == pytest.approx(0.006)


def test_atomic_primary_success_and_execution_efficiency_aggregate():
    case = _atomic_case()
    metadata = [
        PlannerMetadata(
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            adapter="curobo",
            config_hash="abc",
            capabilities=frozenset({"eef_waypoint", "atomic_skill"}),
            supported_robots=("franka_robotiq",),
        )
    ]
    record = TrialRecord(
        suite_version=case.suite_version,
        track=case.track,
        scenario_id=case.scenario_id,
        case_id=case.case_id,
        algorithm_id="curobo",
        algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
        model_revision="curobo-v2",
        planner_config_hash="abc",
        seed=case.seed,
        repeat=0,
        batch_size=1,
        waypoint_count=1,
        path_shape=case.path_shape,
        start_state_bin=case.start_state_bin,
        phase=TrialPhase.MEASURED,
        cost_time_ms=20.0,
        robot_id=case.robot_id,
        skill_id=case.skill_id,
        task_difficulty=case.task_difficulty,
        primary_success=case.primary_success,
        execution_time_ms=30.0,
        end_to_end_time_ms=50.0,
        trajectory_duration_s=1.5,
        trajectory_waypoints=80,
        outcomes=(_atomic_outcome(),),
    )

    aggregates = aggregate_results(
        [record],
        metadata,
        [case],
        measured_trials=1,
        track_scenarios={case.track: "atomic_skill"},
    )
    metrics = aggregates["atomic_skills_success_and_metrics"][0]
    performance = aggregates["atomic_skills_time_and_memory"][0]
    leaderboard = aggregates["atomic_skills_leaderboard"][0]

    assert metrics["primary_success"] == "task_success"
    assert metrics["success_rate"] == pytest.approx(1.0)
    assert metrics["execution_success_rate"] == pytest.approx(1.0)
    assert metrics["task_success_rate"] == pytest.approx(1.0)
    assert metrics["articulation_joint_delta"] == pytest.approx(0.001)
    assert metrics["articulation_joint_peak_signed_delta"] == pytest.approx(0.006)
    assert performance["execution_time_ms"] == pytest.approx(30.0)
    assert performance["end_to_end_time_ms"] == pytest.approx(50.0)
    assert leaderboard["overall_success_rate"] == pytest.approx(1.0)
    assert leaderboard["task_success_rate"] == pytest.approx(1.0)


def test_planner_aggregates_report_bypassed_cases_under_effective_algorithm():
    selected_case = _atomic_case()
    bypassed_case = replace(
        selected_case,
        scenario_id="press",
        case_id="atomic-skill:press:simple:s11",
        skill_id="press",
    )
    metadata = [
        PlannerMetadata(
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            adapter="curobo",
            config_hash="abc",
            capabilities=frozenset({"eef_waypoint", "atomic_skill"}),
            supported_robots=("franka_robotiq",),
        )
    ]
    selected_record = TrialRecord(
        suite_version=selected_case.suite_version,
        track=selected_case.track,
        scenario_id=selected_case.scenario_id,
        case_id=selected_case.case_id,
        algorithm_id="curobo",
        algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
        model_revision="curobo-v2",
        planner_config_hash="abc",
        seed=selected_case.seed,
        repeat=0,
        batch_size=selected_case.batch_size,
        waypoint_count=selected_case.num_waypoints,
        path_shape=selected_case.path_shape,
        start_state_bin=selected_case.start_state_bin,
        phase=TrialPhase.MEASURED,
        cost_time_ms=20.0,
        robot_id=selected_case.robot_id,
        skill_id=selected_case.skill_id,
        task_difficulty=selected_case.task_difficulty,
        primary_success=selected_case.primary_success,
        metadata=benchmark_motion_attribution(selected_case.skill_id),
        outcomes=(replace(_atomic_outcome(), task_success=False),),
    )
    bypassed_record = replace(
        selected_record,
        scenario_id=bypassed_case.scenario_id,
        case_id=bypassed_case.case_id,
        skill_id=bypassed_case.skill_id,
        cost_time_ms=1.0,
        metadata=benchmark_motion_attribution(bypassed_case.skill_id),
        outcomes=(_atomic_outcome(),),
    )

    aggregates = aggregate_results(
        [selected_record, bypassed_record],
        metadata,
        [selected_case, bypassed_case],
        measured_trials=1,
        track_scenarios={
            case.track: "atomic_skill" for case in [selected_case, bypassed_case]
        },
    )

    performance = aggregates["atomic_skills_time_and_memory"]
    metrics = aggregates["atomic_skills_success_and_metrics"]
    leaderboard = next(
        row
        for row in aggregates["atomic_skills_leaderboard"]
        if row["algorithm"] == "curobo"
    )
    assert {row["skill"] for row in performance} == {"move_end_effector", "press"}
    effective_performance = next(
        row for row in performance if row["algorithm"] == "sequential_ik_interpolation"
    )
    assert effective_performance["compile_time_ms"] == pytest.approx(1.0)
    assert {row["skill"] for row in metrics} == {"move_end_effector", "press"}
    planner_metrics = next(row for row in metrics if row["algorithm"] == "curobo")
    assert planner_metrics["skill"] == "move_end_effector"
    assert planner_metrics["success_rate"] == pytest.approx(0.0)
    effective_metrics = next(
        row for row in metrics if row["algorithm"] == "sequential_ik_interpolation"
    )
    assert effective_metrics["algorithm_role"] == "effective_motion_algorithm"
    assert effective_metrics["skill"] == "press"
    assert effective_metrics["coverage_rate"] == pytest.approx(1.0)
    assert effective_metrics["success_rate"] == pytest.approx(1.0)
    assert leaderboard["attributed_cases"] == 1
    assert leaderboard["bypassed_cases"] == 1
    assert leaderboard["coverage_rate"] == pytest.approx(1.0)
    assert leaderboard["overall_success_rate"] == pytest.approx(0.0)
    assert leaderboard["latency_p95_ms"] is None
    assert leaderboard["compile_latency_p95_ms"] == pytest.approx(20.0)

    bypass_only = aggregate_results(
        [bypassed_record],
        metadata,
        [bypassed_case],
        measured_trials=1,
        track_scenarios={case.track: "atomic_skill" for case in [bypassed_case]},
    )
    bypass_leaderboard = next(
        row
        for row in bypass_only["atomic_skills_leaderboard"]
        if row["algorithm"] == "curobo"
    )
    bypass_metrics = bypass_only["atomic_skills_success_and_metrics"]
    assert len(bypass_metrics) == 1
    assert bypass_metrics[0]["algorithm"] == "sequential_ik_interpolation"
    assert bypass_metrics[0]["skill"] == "press"
    assert bypass_metrics[0]["success_rate"] == pytest.approx(1.0)
    assert bypass_leaderboard["eligible"] is False
    assert bypass_leaderboard["attributed_cases"] == 0
    assert bypass_leaderboard["bypassed_cases"] == 1
    assert bypass_leaderboard["coverage_rate"] == pytest.approx(0.0)
    assert bypass_leaderboard["overall_success_rate"] is None
    assert bypass_leaderboard["rank"] is None
    assert bypass_leaderboard["latency_p95_ms"] is None


def test_runner_preserves_preplan_attribution_after_planner_error(tmp_path):
    case = replace(
        _atomic_case(),
        scenario_id="press",
        case_id="atomic-skill:press:simple:s11",
        skill_id="press",
    )
    provider = Mock(spec=ScenarioProvider)
    provider.trial_metadata.return_value = benchmark_motion_attribution(case.skill_id)
    provider.plan_case.side_effect = RuntimeError("planner failed")
    provider.failure_outcomes.return_value = ()
    runner = object.__new__(BenchmarkRunner)
    runner.capture_trajectories = False
    runner.execution = {"timing_comparable": True}
    runner.control_part = "arm"
    runner.suite = Mock()
    runner.video = VideoRecordCfg()
    runner.records = []
    runner._run_dir = None
    runner._video_paths = []
    planner_metadata = PlannerMetadata(
        algorithm_id="curobo",
        algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
        adapter="curobo",
        config_hash="abc",
        capabilities=frozenset({"eef_waypoint", "atomic_skill"}),
    )

    runner._run_plan_call(
        TrialJsonlWriter(tmp_path / "trials.jsonl"),
        Mock(),
        Mock(),
        Mock(),
        planner_metadata,
        case,
        provider,
        TrialPhase.MEASURED,
        repeat=0,
    )

    record = runner.records[0]
    assert record.status == "error"
    assert record.failure_code == "planner_exception"
    assert record.metadata["selected_planner_backend_used"] is False
    assert (
        record.metadata["effective_motion_algorithm"] == "sequential_ik_interpolation"
    )


def test_axis_align_rejects_manifest_with_pre_tcp_axis_waypoints(tmp_path):
    from embodichain.extensions.benchmarks.motion_generation.embodiments import (
        resolve_embodiment,
    )

    name = "atomic_franka_robotiq_door_pour_align_push"
    suite = load_suite(name)
    previous = load_suite(name)
    previous.suite_version = f"{name}_v4"
    cases = [
        replace(
            _atomic_case(),
            suite_version=previous.suite_version,
            track=track.id,
            skill_id="axis_align",
            scenario_id="axis_align",
            case_id=f"{track.id}:cube_upright",
        )
        for track in previous.evaluation_tracks()
    ]
    frozen = write_case_manifest(
        tmp_path / "case_manifest.json",
        cases,
        suite=previous,
        embodiment_resolution=resolve_embodiment(
            previous.embodiment, previous.robot, base_dir=tmp_path
        ),
    )
    with pytest.raises(ValueError, match="conflicts with suite tracks or version"):
        BenchmarkRunner(
            suite,
            suite.planners,
            case_manifest=frozen,
            device="cpu",
            output_root=tmp_path,
        )


def test_atomic_case_manifest_retains_robot_skill_object_and_parameters(tmp_path):
    case = _atomic_case()
    path = write_case_manifest(tmp_path / "case_manifest.json", [case])
    payload = json.loads(path.read_text(encoding="utf-8"))
    serialized = payload["cases"][0]

    assert payload["case_schema_version"] == 3
    assert serialized["domain"] is None
    assert serialized["robot_id"] == "franka_robotiq"
    assert serialized["skill_id"] == "move_end_effector"
    assert serialized["primary_success"] == "task_success"
    assert serialized["case_parameters"]["sample_count"] == 80
    assert serialized["validity_evidence"]["method"] == "independent_sequential_ik"


def test_should_record_case_respects_enable_failure_and_limit():
    disabled = VideoRecordCfg()
    enabled = VideoRecordCfg(enabled=True)
    with_failed = VideoRecordCfg(enabled=True, record_failed=True)
    limited = VideoRecordCfg(enabled=True, case_limit=1)

    assert should_record_case(disabled, 0, True) is False
    assert should_record_case(enabled, 0, True) is True
    assert should_record_case(enabled, 0, False) is False
    assert should_record_case(with_failed, 0, False) is True
    assert should_record_case(limited, 0, True) is True
    assert should_record_case(limited, 1, True) is False


def test_build_video_path_sanitizes_case_id(tmp_path):
    path = build_video_path(
        tmp_path,
        "curobo",
        "pick_up",
        "atomic-skill:pick_up:cube_top_center:s11",
    )

    assert path.parent == tmp_path
    assert path.name == "curobo_pick_up_atomic-skill_pick_up_cube_top_center_s11.mp4"
    assert tmp_path.is_dir()


def test_default_scenario_record_replay_is_noop(tmp_path):
    provider = FreeSpaceScenario()
    path = provider.record_replay(
        None,
        _atomic_case(),
        None,
        output_dir=tmp_path,
        algorithm_id="curobo",
        video=VideoRecordCfg(enabled=True),
    )

    assert path is None
    assert isinstance(provider, ScenarioProvider)


def test_atomic_record_replay_without_runtime_returns_none(tmp_path):
    scenario = AtomicSkillScenario()
    path = scenario.record_replay(
        None,
        _atomic_case(),
        None,
        output_dir=tmp_path,
        algorithm_id="curobo",
        video=VideoRecordCfg(enabled=True),
    )
    assert path is None


def test_record_with_window_swallows_exceptions_and_does_not_raise(tmp_path):
    sim = Mock()
    sim.sim_config.width = 64
    sim.sim_config.height = 64
    sim.start_window_record.side_effect = RuntimeError("recorder failed")
    sim.is_window_recording.return_value = False

    path = record_with_window(
        sim,
        VideoRecordCfg(enabled=True),
        tmp_path / "failed.mp4",
        lambda: None,
    )

    assert path is None
    sim.wait_window_record_saves.assert_called()


def test_atomic_record_replay_swallows_recorder_errors(tmp_path):
    scenario = AtomicSkillScenario()
    sim = Mock()
    sim.sim_config.width = 64
    sim.sim_config.height = 64
    sim.start_window_record.side_effect = RuntimeError("boom")
    sim.is_window_recording.return_value = False
    scenario.simulation = sim
    scenario.robot = Mock()
    scenario.track = Mock(config={})
    scenario.reset_case = Mock()

    path = scenario.record_replay(
        None,
        _atomic_case(),
        None,
        output_dir=tmp_path,
        algorithm_id="curobo",
        video=VideoRecordCfg(enabled=True, record_failed=True),
    )

    assert path is None
    scenario.reset_case.assert_called_once()


def test_atomic_failed_plan_records_static_hold(tmp_path):
    scenario = AtomicSkillScenario()
    sim = Mock()
    sim.sim_config.width = 64
    sim.sim_config.height = 64
    sim.start_window_record.return_value = True
    sim.is_window_recording.return_value = True
    sim.stop_window_record.return_value = True
    scenario.simulation = sim
    scenario.robot = Mock()
    scenario.track = Mock(
        config={
            "physics": {"hold_steps": 2, "hold_sim_steps": 1, "steps_per_waypoint": 4}
        }
    )
    scenario.reset_case = Mock()

    path = scenario.record_replay(
        None,
        _atomic_case(),
        None,
        output_dir=tmp_path,
        algorithm_id="curobo",
        video=VideoRecordCfg(enabled=True, record_failed=True),
    )

    assert path is not None
    assert path.name.startswith("curobo_move_end_effector_")
    assert sim.update.call_count == 2


def test_video_cfg_from_args_and_summary_notes():
    args = argparse.Namespace(
        record_video=True,
        record_failed_video=False,
        video_case_limit=0,
        video_fps=20,
        video_width=640,
        video_height=480,
        video_max_memory=2048,
        video_dir=None,
    )
    cfg = video_cfg_from_args(args)
    notes = summarize_video_recording(cfg, ())

    assert cfg.enabled is True
    assert cfg.record_failed is False
    assert cfg.output_dir is None
    assert "Video policy: disabled." not in notes
    assert "videos=0" in notes
    assert summarize_video_recording(VideoRecordCfg(), ()) == [
        "Video policy: disabled."
    ]
    with pytest.raises(ValueError, match="case_limit"):
        VideoRecordCfg(enabled=True, case_limit=-1)


def test_runner_skips_video_outside_measured_phase(tmp_path):
    suite = load_suite("atomic_franka_robotiq_smoke")
    specs = [spec for spec in suite.planners if spec.enabled]
    runner = BenchmarkRunner(
        suite,
        specs,
        device="cpu",
        output_root=tmp_path,
        video=VideoRecordCfg(enabled=True, record_failed=True),
    )
    runner._run_dir = tmp_path
    provider = Mock()
    provider.record_replay.return_value = tmp_path / "should_not_write.mp4"

    path = runner._maybe_record_replay(
        provider,
        None,
        _atomic_case(),
        None,
        "curobo",
        TrialPhase.WARMUP,
    )

    assert path is None
    provider.record_replay.assert_not_called()


@pytest.mark.parametrize(
    "execution_ok,motion_ok,planning_ok,expected_failure",
    [
        (True, True, True, None),
        (False, True, True, "controller_tracking_failure"),
        (True, False, True, "motion_failed"),
        (False, True, False, "planner_reported_failure"),
    ],
)
def test_physical_evaluator_dispatch_preserves_row_results_and_execution_gates(
    monkeypatch,
    execution_ok: bool,
    motion_ok: bool,
    planning_ok: bool,
    expected_failure: str | None,
) -> None:
    """Row-local physical evidence preserves rejected plans' failure causes."""
    from embodichain.extensions.benchmarks.motion_generation import contracts
    from embodichain.extensions.benchmarks.motion_generation.scenarios import (
        atomic_skill,
    )

    case = replace(
        _atomic_case(), batch_size=2, target_waypoints=torch.eye(4).repeat(2, 1, 1, 1)
    )
    motion = (
        replace(
            _atomic_outcome(),
            planning_success=planning_ok,
            planner_failure_code=None if planning_ok else "planner_reported_failure",
            motion_valid=motion_ok,
            failure_code=None if motion_ok else "motion_failed",
        ),
        replace(_atomic_outcome(), env_index=1),
    )
    monkeypatch.setattr(
        atomic_skill, "compute_case_outcomes", lambda *args, **kwargs: motion
    )
    observation = contracts.ExecutionObservation(
        execution_success=torch.tensor([execution_ok, True]),
        final_tcp_pose=torch.eye(4).repeat(2, 1, 1),
        joint_tracking_rmse_rad=torch.zeros(2),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
        object_lift_delta_m=torch.tensor([0.1, 0.0]),
    )

    class LiftEvaluator:
        def evaluate(self, case, observation, motion_outcomes):
            # Only measured evidence is available; the compiled plan has no input slot.
            return tuple(
                contracts.PhysicalEvaluation(
                    env_index=index,
                    stages=(
                        contracts.StageOutcome(
                            stage_id="lift",
                            status="passed" if height > 0.05 else "failed",
                            failure_code=None if height > 0.05 else "object_not_lifted",
                            measurements={"height_m": height},
                        ),
                    ),
                )
                for index, height in reversed(
                    list(enumerate(observation.object_lift_delta_m.tolist()))
                )
            )

    provider = create_atomic_skill_provider("pick_up")
    monkeypatch.setattr(provider, "physical_evaluator", lambda: LiftEvaluator())

    def forbid_legacy(*args, **kwargs):
        raise AssertionError("A physical evaluator must bypass legacy task_result")

    monkeypatch.setattr(provider, "task_result", forbid_legacy)
    scenario = AtomicSkillScenario()
    scenario._case_providers[case.case_id] = provider
    monkeypatch.setattr(
        scenario,
        "_replay_runtime",
        lambda: SimpleNamespace(execute=lambda *args: observation),
    )
    robot = Mock(device=torch.device("cpu"))
    robot.get_joint_ids.return_value = list(range(7))
    batch_trace = {
        "stages": ["approach"],
        "control_parts": ["left_arm", "right_arm"],
        "scene_batch_size": 2,
        "control_part_count": 2,
        "actor_batch_size": 4,
        "policy_forward_calls": 7,
    }
    compiled = replace(
        _compiled_replay_batch([planning_ok, True]),
        skill_plans=(
            SimpleNamespace(
                skill_id="pick_up",
                diagnostics=SimpleNamespace(
                    metadata={"packed_motion_groups": [batch_trace]}
                ),
            ),
        ),
    )
    result = scenario.evaluate_case(
        compiled,
        case,
        robot,
        "arm",
        load_suite("atomic_franka_robotiq_smoke"),
        planning_time_ms=2.0,
    )
    assert [row.task_success for row in result.outcomes] == [
        execution_ok and motion_ok,
        False,
    ]
    assert result.outcomes[1].failure_code == "object_not_lifted"
    assert result.outcomes[1].failure_stage == "lift"
    assert result.metadata["packed_motion_groups"] == [
        {"skill_index": 0, "skill_id": "pick_up", **batch_trace}
    ]
    assert result.outcomes[0].stages[0].measurements["height_m"] == pytest.approx(0.1)
    assert result.outcomes[0].planning_success is planning_ok
    assert result.outcomes[0].geometry_valid is True
    assert result.outcomes[0].motion_valid is motion_ok
    assert result.outcomes[0].execution_success is execution_ok
    assert result.outcomes[0].failure_code == expected_failure


def test_runner_freezes_domain_manifest_before_each_planner(
    monkeypatch, tmp_path
) -> None:
    """The same case population and provenance reach all candidate records."""
    from embodichain.extensions.benchmarks.motion_generation import (
        runner as runner_module,
    )
    from embodichain.extensions.benchmarks.motion_generation.config import DomainCfg

    suite = load_suite("atomic_franka_robotiq_smoke")
    suite.tracks = [suite.enabled_tracks()[0]]
    suite.tracks[0].domain = DomainCfg(id="nominal", version="v1", kind="nominal")
    specs = [suite.planners[0], replace(suite.planners[0], id="second")]
    runner = BenchmarkRunner(suite, specs, device="cpu", output_root=tmp_path)
    provider = Mock()
    provider.batch_sizes.return_value = [1]
    provider.generate_cases.return_value = [_atomic_case()]
    provider.required_capabilities = frozenset()
    monkeypatch.setattr(
        runner_module, "create_scenario_provider", lambda name: provider
    )
    monkeypatch.setattr(runner_module, "environment_metadata", lambda: {})
    monkeypatch.setattr(
        runner_module.SimulationManager, "flush_cleanup_queue", lambda: None
    )
    monkeypatch.setattr(
        runner, "_create_simulation", lambda batch_size: (Mock(), Mock())
    )
    manifests = []

    def run_adapter(writer, sim, robot, spec, cases, capabilities, scenario):
        manifest = json.loads((runner._run_dir / "case_manifest.json").read_text())
        manifests.append(manifest)
        assert manifest["cases"][0]["domain"] == {
            "id": "nominal",
            "version": "v1",
            "kind": "nominal",
        }
        metadata = PlannerMetadata(
            algorithm_id=spec.id,
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            adapter=spec.adapter,
            config_hash=spec.id,
            capabilities=frozenset(),
        )
        runner.metadata[spec.id] = metadata
        runner._append(
            writer,
            TrialRecord(
                **runner._base_record(
                    metadata, cases[0], TrialPhase.MEASURED, repeat=0
                ),
                outcomes=(_atomic_outcome(),),
            ),
        )

    monkeypatch.setattr(runner, "_run_adapter", run_adapter)
    result = runner.run()
    assert len(manifests) == 2
    assert manifests[0] == manifests[1]
    assert all(record.domain.version == "v1" for record in result.records)
    assert provider.generate_cases.return_value[0].domain is None
    aggregate_payload = json.loads(
        (result.run_dir / "aggregates.json").read_text(encoding="utf-8")
    )
    assert aggregate_payload["report_schema_version"] == "3"
    assert "- report_schema_version: `3`" in result.report_path.read_text(
        encoding="utf-8"
    )


def test_case_snapshot_uses_one_read_and_runtime_joint_order() -> None:
    """Arm/full states share a snapshot, including batched noncontiguous joints."""
    raw = torch.tensor(
        [[0.123421, 0.4, -0.456779, 0.8], [0.234521, 0.5, -0.567879, 0.9]],
        dtype=torch.float32,
    )
    before = raw.clone()
    robot = Mock()
    robot.get_qpos.return_value = raw
    robot.get_joint_ids.return_value = [2, 0]

    start, full = snapshot_case_qpos(robot, "noncontiguous_arm")

    robot.get_qpos.assert_called_once_with()
    robot.get_joint_ids.assert_called_once_with(name="noncontiguous_arm")
    assert torch.equal(full, canonical_case_qpos(before))
    assert torch.equal(start, full[:, [2, 0]])
    full.fill_(9.0)
    assert torch.equal(raw, before)
    assert torch.equal(start, canonical_case_qpos(before)[:, [2, 0]])


@pytest.mark.parametrize(
    ("configured_threshold", "motion_valid"),
    [(None, True), (0.01, False), (0.03, True)],
)
def test_atomic_move_joints_case_preserves_joint_motion_threshold(
    configured_threshold: float | None, motion_valid: bool
) -> None:
    suite = load_suite("atomic_ur5_pgi_randomized")
    track = suite.enabled_tracks()[0]
    # Keep provider coverage independent of the interaction-only randomized suite.
    config = {
        "name": "joint_reach",
        "target_offsets_rad": [[0.1, -0.1, 0.1, -0.1, 0.1, -0.1]],
        "sample_count": 80,
    }
    if configured_threshold is not None:
        config["joint_threshold_rad"] = configured_threshold
    robot = Mock(device=torch.device("cpu"))
    robot.get_qpos.return_value = torch.zeros(1, 8)  # Six arm and two hand joints.
    robot.get_joint_ids.return_value = list(range(6))
    robot.get_qpos_limits.return_value = torch.tensor([[[-6.28, 6.28]] * 6])
    robot.compute_fk.return_value = torch.eye(4).unsqueeze(0)
    robot.get_qvel_limits.return_value = torch.full((1, 6), float("inf"))
    robot.compute_batch_fk.side_effect = lambda qpos, **kwargs: torch.eye(4).repeat(
        *qpos.shape[:2], 1, 1
    )
    scenario = Mock(robot=robot, control_part="arm")

    case = create_atomic_skill_provider("move_joints").generate_case(
        scenario, suite, track, config, seed=101, batch_size=1
    )

    robot.get_qpos.assert_called_once_with()
    robot.get_joint_ids.assert_called_once_with(name="arm")
    assert case.robot_id == "ur5_pgi"
    assert case.start_qpos.shape == (1, 6)
    assert case.full_start_qpos.shape == (1, 8)
    assert case.reference_qpos.shape == (1, 1, 6)

    expected_threshold = 0.02 if configured_threshold is None else configured_threshold
    assert case.case_parameters["joint_threshold_rad"] == expected_threshold
    # The final joint error lies between the strict and default motion thresholds.
    endpoint = case.reference_qpos[:, -1] - 0.015
    result = PlanResult(
        success=True,
        positions=torch.stack((case.start_qpos, endpoint), dim=1),
        dt=torch.tensor([[0.0, 1.0]]),
    )
    outcome = compute_case_outcomes(
        result,
        case,
        robot,
        "arm",
        validation_samples=8,
        position_threshold_m=0.003,
        rotation_threshold_rad=0.08727,
        joint_limit_tolerance_rad=1.0e-5,
    )[0]
    assert outcome.ordered_waypoints_reached is motion_valid
    assert outcome.motion_valid is motion_valid


def test_move_joints_case_uses_canonical_snapshot_for_targets(tmp_path: Path) -> None:
    """The generated case, FK inputs and manifest share one rounded start."""
    joint_ids = [6, 0, 4, 2, 7, 1, 5]
    raw = torch.tensor(
        [
            [
                0.0027986176,
                0.123421,
                -0.456779,
                0.02,
                -0.0193351433,
                0.003220673,
                0.234521,
                -0.345621,
                0.03,
            ]
        ],
        dtype=torch.float32,
    ).repeat(2, 1)
    raw[1] += 0.001
    alternate = torch.nextafter(raw, torch.full_like(raw, float("inf")))
    canonical = canonical_case_qpos(raw)
    assert torch.equal(canonical, canonical_case_qpos(alternate))
    config = {
        "name": "canonical_joint_offsets",
        "target_offsets_rad": [[0.1] * 7, [-0.05] * 7],
    }
    expected_start = canonical[:, joint_ids]
    expected_targets = expected_start[:, None] + torch.cumsum(
        torch.tensor(config["target_offsets_rad"], dtype=raw.dtype), dim=0
    )
    manifests = []
    for index, observed in enumerate((raw, alternate)):
        robot = Mock(device=torch.device("cpu"))
        robot.get_qpos.return_value = observed
        robot.get_joint_ids.return_value = joint_ids
        robot.get_qpos_limits.return_value = torch.tensor(
            [[[-3.0, 3.0]] * len(joint_ids)], dtype=torch.float32
        )
        robot.compute_fk.return_value = torch.eye(4).repeat(2, 1, 1)
        scenario = Mock(robot=robot, control_part="arm")
        case = create_atomic_skill_provider("move_joints").generate_case(
            scenario,
            Mock(suite_version="snapshot_test_v1", robot=Mock(id="franka_robotiq")),
            Mock(id="atomic-skill"),
            config,
            seed=103,
            batch_size=2,
        )
        robot.get_qpos.assert_called_once_with()
        assert torch.equal(case.full_start_qpos, canonical)
        assert torch.equal(case.start_qpos, expected_start)
        assert torch.equal(case.reference_qpos, expected_targets)
        assert all(
            torch.equal(call.args[0], expected_targets[:, waypoint])
            for waypoint, call in enumerate(robot.compute_fk.call_args_list)
        )
        manifest = write_case_manifest(tmp_path / f"case-{index}.json", [case])
        manifests.append(json.loads(manifest.read_text()))
    assert manifests[0] == manifests[1]


@pytest.mark.parametrize(
    ("object_x", "object_z", "tcp_x", "expected"),
    [(0.0, 0.0, 0.0, False), (0.03, 0.1, 0.0, False), (0.03, 0.1, 0.03, True)],
)
def test_pickup_retention_tracks_the_target_object(
    object_x: float,
    object_z: float,
    tcp_x: float,
    expected: bool,
) -> None:
    """Reject falling/slipping objects, while allowing rigid hand/object motion."""
    initial = torch.eye(4).reshape(1, 4, 4)
    lifted = initial.clone()
    lifted[:, 2, 3] = 0.1
    final = lifted.clone()
    final[:, 0, 3], final[:, 2, 3] = object_x, object_z
    final_tcp = lifted.clone()
    final_tcp[:, 0, 3] = tcp_x
    holding = torch.full((2, 1, 1), 0.5)
    case = replace(
        _atomic_case(),
        object_id="cube",
        skill_id="pick_up",
        case_parameters={"object_initial_pose": initial.tolist()},
    )
    observation = ExecutionObservation(
        execution_success=torch.ones(1, dtype=torch.bool),
        final_tcp_pose=final_tcp,
        joint_tracking_rmse_rad=torch.zeros(1),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
        gripper_open_qpos={"hand": torch.tensor([0.0])},
        gripper_grasp_qpos={"hand": torch.tensor([1.0])},
        replay_traces={
            "pickup_grasp": _contact_trace(gripper_qpos={"hand": holding}),
            "pickup_lift": ReplayObservationTrace(
                object_pose=torch.stack((initial, lifted)),
                tcp_pose=torch.stack((initial, lifted)),
            ),
            "pickup_settle": _contact_trace(
                object_pose=torch.stack((lifted, final)),
                tcp_pose=torch.stack((lifted, final_tcp)),
                gripper_qpos={"hand": holding},
            ),
        },
    )
    result = (
        create_atomic_skill_provider("pick_up")
        .physical_evaluator()
        .evaluate(case, observation, ())[0]
    )
    assert result.task_success is expected
    if not expected:
        assert result.failure_stage == "held"
        assert result.failure_code == "object_dropped"


@pytest.mark.parametrize(
    "invalid_channel", ["gripper", "open_command", "grasp_command"]
)
def test_nonfinite_grasp_evidence_is_unavailable_per_row(invalid_channel: str) -> None:
    """Invalid raw measurements must not become a measured grasp failure."""
    initial = torch.eye(4).repeat(2, 1, 1)
    lifted = initial.clone()
    lifted[:, 2, 3] = 0.1
    holding = torch.full((2, 2, 1), 0.5)
    opened = torch.zeros(2, 1)
    grasped = torch.ones(2, 1)
    if invalid_channel == "gripper":
        holding[-1, 1, 0] = torch.nan
    elif invalid_channel == "open_command":
        opened[1, 0] = torch.inf
    else:
        grasped[1, 0] = torch.nan
    case = replace(
        _atomic_case(),
        object_id="cube",
        batch_size=2,
        skill_id="pick_up",
        case_parameters={"object_initial_pose": initial.tolist()},
    )
    observation = ExecutionObservation(
        execution_success=torch.ones(2, dtype=torch.bool),
        final_tcp_pose=lifted,
        joint_tracking_rmse_rad=torch.zeros(2),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
        gripper_open_qpos={"hand": opened},
        gripper_grasp_qpos={"hand": grasped},
        replay_traces={
            "pickup_grasp": _contact_trace(gripper_qpos={"hand": holding}),
            "pickup_lift": ReplayObservationTrace(
                object_pose=torch.stack((initial, lifted)),
                tcp_pose=torch.stack((initial, lifted)),
            ),
            "pickup_settle": _contact_trace(
                object_pose=torch.stack((lifted, lifted)),
                tcp_pose=torch.stack((lifted, lifted)),
                gripper_qpos={"hand": holding},
            ),
        },
    )
    results = (
        create_atomic_skill_provider("pick_up")
        .physical_evaluator()
        .evaluate(case, observation, ())
    )
    assert results[0].task_success
    assert results[1].stages[0].status == "unavailable"
    assert results[1].failure_code == "evidence_unavailable"


def test_push_contact_window_includes_contact_made_during_push() -> None:
    provider = create_atomic_skill_provider("push_object")
    compiled = Mock(trajectory=SimpleNamespace(waypoint_count=30))
    segments = {
        "contact": SimpleNamespace(start=5, stop=10),
        "push": SimpleNamespace(start=10, stop=20),
    }
    compiled.segment.side_effect = lambda index, name: segments[name]
    window = provider.replay_observation_windows(compiled, _atomic_case())[0]
    assert (window.start, window.stop) == (5, 20)


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf")])
def test_nonfinite_press_joint_evidence_does_not_count_as_contact_failure(
    invalid_value: float,
) -> None:
    """A corrupt sample in one environment cannot become a false contact label."""
    case = replace(
        _atomic_case(),
        batch_size=2,
        skill_id="press",
        case_parameters={"articulation_joint_stroke": 0.006},
    )
    observation = ExecutionObservation(
        execution_success=torch.ones(2, dtype=torch.bool),
        final_tcp_pose=torch.eye(4).repeat(2, 1, 1),
        joint_tracking_rmse_rad=torch.zeros(2),
        execution_time_ms=1.0,
        task_completion_time_s=0.5,
        replay_traces={
            "press_actuation": ReplayObservationTrace(
                articulation_joint=torch.tensor(
                    [[0.0, 0.0], [0.003, invalid_value], [0.006, 0.006]]
                )
            ),
        },
    )
    results = (
        create_atomic_skill_provider("press")
        .physical_evaluator()
        .evaluate(case, observation, ())
    )
    assert results[0].task_success
    assert results[1].stages[0].status == "unavailable"
    assert results[1].stages[1].status == "not_reached"
    assert results[1].failure_code == "evidence_unavailable"


def test_compiled_replay_clock_preserves_intervals_and_zero_time_boundaries():
    from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_replay import (
        _PhysicsReplaySettings,
    )

    runtime = AtomicReplayRuntime(
        simulation=Mock(sim_config=Mock(physics_dt=0.01)),
        robot=Mock(),
        control_part="arm",
        track_config={},
        objects={},
        articulations={},
        gripper_states={},
    )
    compiled = SimpleNamespace(
        trajectory=SimpleNamespace(
            positions=torch.zeros(2, 5, 7),
            dt=torch.tensor(
                [[0.0, 0.025, 0.0, 0.025, 0.0], [0.0, 0.025, 0.0, 0.025, 0.0]]
            ),
        )
    )
    settings = _PhysicsReplaySettings(
        steps_per_waypoint=16,
        hold_steps=0,
        hold_sim_steps=1,
        joint_tracking_tolerance_rad=0.05,
        clock="compiled",
    )
    assert runtime._arrival_steps(compiled, settings) == [0, 3, 0, 2, 0]
    # The two 25 ms intervals occupy five physics ticks, independent of the
    # historical sixteen-ticks-per-sample setting.
    settings = replace(settings, clock="fixed_samples")
    assert runtime._arrival_steps(compiled, settings) == [16] * 5


def test_compiled_replay_uses_scheduled_ticks_for_completion_time():
    scenario = AtomicSkillScenario()
    scenario.simulation = Mock(sim_config=Mock(physics_dt=0.01))
    scenario.robot = Mock()
    scenario.robot.get_qpos.return_value = torch.zeros(1, 7)
    scenario.robot.compute_fk.return_value = torch.eye(4).unsqueeze(0)
    scenario.track = Mock(
        config={
            "physics": {
                "clock": "compiled",
                "steps_per_waypoint": 16,
                "hold_steps": 0,
                "hold_sim_steps": 1,
            }
        }
    )
    runtime = scenario._replay_runtime()
    runtime.replay_physics = Mock(
        return_value=SimpleNamespace(
            squared_tracking_error=torch.zeros(1),
            tracking_value_count=7,
            physics_steps=5,
            articulation_joint_initial=None,
            articulation_joint_final=None,
            articulation_joint_peak_signed_delta=None,
            articulation_joint_effect_end=None,
            object_rotation_peak_signed_rad=None,
            replay_traces={},
            replay_diagnostics={"samples": [{"phase": "settled"}]},
            gripper_contact_thresholds_m={},
            grasp_contact_metadata={},
            joint_tracking_metadata={"scope": "motion_control_parts"},
        )
    )
    observation = runtime.execute(
        _compiled_replay_batch([True]), _atomic_case(), Mock()
    )
    assert observation.task_completion_time_s == pytest.approx(0.05)
    assert observation.replay_diagnostics == {"samples": [{"phase": "settled"}]}
    assert observation.joint_tracking_metadata == {"scope": "motion_control_parts"}


def test_compiled_clock_synchronizes_unequal_row_intervals():
    from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_replay import (
        _PhysicsReplaySettings,
    )

    runtime = AtomicReplayRuntime(
        simulation=Mock(sim_config=Mock(physics_dt=0.01)),
        robot=Mock(),
        control_part="arm",
        track_config={},
        objects={},
        articulations={},
        gripper_states={},
    )
    compiled = SimpleNamespace(
        trajectory=SimpleNamespace(
            positions=torch.zeros(2, 3, 7),
            dt=torch.tensor([[0.0, 0.01, 0.03], [0.0, 0.03, 0.01]]),
        )
    )
    settings = _PhysicsReplaySettings(
        steps_per_waypoint=4,
        hold_steps=0,
        hold_sim_steps=1,
        joint_tracking_tolerance_rad=0.05,
        clock="compiled",
    )
    # Both rows reach each indexed command before the next shared phase.
    assert runtime._arrival_steps(compiled, settings) == [0, 3, 3]


def test_atomic_reset_restores_frozen_robot_state_after_settling() -> None:
    case = _atomic_case()
    frozen_qpos = case.full_start_qpos.clone()
    state = {"qpos": frozen_qpos.clone(), "target": frozen_qpos.clone()}
    events = []

    def set_qpos(qpos: torch.Tensor, *, target: bool) -> None:
        state["target" if target else "qpos"] = qpos.clone()
        events.append(("set_qpos", target))

    def settle(*, step: int) -> None:
        # Model the observed driven-joint drift during the reset window.
        state["qpos"].add_(0.002)
        events.append(("settle", step))

    robot = SimpleNamespace(
        set_qpos=set_qpos,
        clear_dynamics=lambda: events.append(("clear_dynamics",)),
        device=torch.device("cpu"),
    )
    simulation = SimpleNamespace(update=settle)
    scenario = AtomicSkillScenario()
    scenario.reset_case(simulation, robot, case, "arm")

    torch.testing.assert_close(state["qpos"], frozen_qpos, rtol=0, atol=0)
    torch.testing.assert_close(state["target"], frozen_qpos, rtol=0, atol=0)
    torch.testing.assert_close(case.full_start_qpos, frozen_qpos, rtol=0, atol=0)
    assert events[-3:] == [
        ("set_qpos", False),
        ("set_qpos", True),
        ("clear_dynamics",),
    ]
    assert ("settle", 2) in events


def test_loaded_cases_bind_atomic_providers_without_regeneration(monkeypatch):
    scenario = AtomicSkillScenario()
    case = _atomic_case()
    provider = Mock()
    factory = Mock(return_value=provider)
    monkeypatch.setattr(
        "embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_skill.create_atomic_skill_provider",
        factory,
    )
    monkeypatch.setattr(scenario, "restore_base_robot", Mock())
    scenario.bind_cases([case])
    factory.assert_called_once_with(case.skill_id)
    assert scenario._case_providers == {case.case_id: provider}
    assert scenario._cases_by_id == {case.case_id: case}
    provider.generate_case.assert_not_called()
    scenario.bind_cases([case])
    factory.assert_called_once()


@pytest.mark.parametrize("control_part", [None, "right_arm"])
def test_atomic_reference_ik_recovery_preserves_rows_and_original_targets(control_part):
    """An IK success near a probe must still satisfy the original arrival ball."""
    from embodichain.extensions.benchmarks.motion_generation.config import ProtocolCfg

    batch = 3
    targets = torch.eye(4).repeat(batch, 1, 1)
    targets[:, 0, 3] = torch.tensor([0.0, 1.0, 2.0])
    saved = targets.clone()
    attempts = []
    row_two_attempts = 0
    robot = Mock()
    expected_arm = "arm" if control_part is None else control_part

    def inverse(*, pose, joint_seed, name, env_ids=None):
        nonlocal row_two_attempts
        assert name == expected_arm
        if env_ids is None:
            return torch.tensor([True, False, False]), torch.zeros(batch, 1)
        attempts.append(list(env_ids))
        assert 0 not in env_ids
        assert pose.shape[0] == joint_seed.shape[0] == len(env_ids)
        qpos = []
        for row in env_ids:
            if row == 1:
                qpos.append([1.0])
            else:
                row_two_attempts += 1
                qpos.append([2.0 if row_two_attempts == 1 else 3.0])
        return torch.ones(len(env_ids), dtype=torch.bool), torch.tensor(qpos)

    def forward(*, qpos, name, env_ids, to_matrix):
        assert to_matrix and name == expected_arm
        poses = targets[env_ids].clone()
        for index, value in enumerate(qpos[:, 0].tolist()):
            if value == 1.0:
                poses[index, :3, :3] = axis_angle_to_rotation_matrix(
                    torch.tensor([0.05, 0.0, 0.0])
                )
            elif value == 2.0:
                # Inside the first 0.04 rad probe's tolerance, but OUTSIDE
                # the ORIGINAL request's 0.1 rad tolerance: must be rejected.
                poses[index, :3, :3] = axis_angle_to_rotation_matrix(
                    torch.tensor([0.12, 0.0, 0.0])
                )
            else:
                poses[index, 1, 3] += 0.005
        return poses

    robot.compute_ik.side_effect = inverse
    robot.compute_fk.side_effect = forward
    robot.get_qpos_limits.side_effect = lambda *, name, env_ids: torch.tensor(
        [[[-10.0, 10.0]]]
    ).repeat(batch if env_ids is None else len(env_ids), 1, 1)
    scenario = AtomicSkillScenario()
    scenario.robot = robot
    scenario.suite = SimpleNamespace(protocol=ProtocolCfg())
    references = scenario.solve_reference_qpos(
        torch.zeros(batch, 1), targets[:, None], control_part=control_part
    )
    assert torch.equal(references[:, 0], torch.tensor([[0.0], [1.0], [3.0]]))
    assert torch.equal(targets, saved)
    assert sum(1 in ids for ids in attempts) == 1
    assert row_two_attempts >= 2


@pytest.mark.parametrize("failure", ["joint_bounds", "nonfinite", "unreachable"])
def test_atomic_reference_ik_recovery_keeps_unqualified_rows_failed(failure):
    from embodichain.extensions.benchmarks.motion_generation.config import ProtocolCfg

    robot = Mock()
    calls = 0

    def inverse(*, pose, joint_seed, name, env_ids=None):
        nonlocal calls
        calls += 1
        if env_ids is None or failure == "unreachable":
            return torch.tensor([False]), torch.zeros(1, 1)
        value = float("nan") if failure == "nonfinite" else 2.0
        return torch.tensor([True]), torch.tensor([[value]])

    robot.compute_ik.side_effect = inverse
    robot.get_qpos_limits.return_value = torch.tensor([[[-1.0, 1.0]]])
    scenario = AtomicSkillScenario()
    scenario.robot = robot
    scenario.suite = SimpleNamespace(protocol=ProtocolCfg())
    with pytest.raises(RuntimeError, match="Independent IK rejected atomic target"):
        scenario.solve_reference_qpos(torch.zeros(1, 1), torch.eye(4)[None, None])
    assert calls <= 91  # One exact call plus the bounded arrival-window grid.
    robot.compute_fk.assert_not_called()


def test_atomic_reference_exact_success_retains_existing_path_without_probes():
    from embodichain.extensions.benchmarks.motion_generation.config import ProtocolCfg

    robot = Mock()
    robot.compute_ik.return_value = (torch.tensor([True]), torch.tensor([[0.123456]]))
    robot.get_qpos_limits.return_value = torch.tensor([[[-1.0, 1.0]]])
    robot.compute_fk.return_value = torch.eye(4)[None]
    scenario = AtomicSkillScenario()
    scenario.robot = robot
    scenario.suite = SimpleNamespace(protocol=ProtocolCfg())
    reference = scenario.solve_reference_qpos(
        torch.zeros(1, 1), torch.eye(4)[None, None]
    )
    assert torch.equal(reference, canonical_case_qpos(torch.tensor([[[0.123456]]])))
    robot.compute_ik.assert_called_once()
    robot.compute_fk.assert_called_once()
    torch.testing.assert_close(
        robot.compute_fk.call_args.kwargs["qpos"], reference[:, 0], rtol=0, atol=0
    )


@pytest.mark.parametrize("failure", ["wrong_fk", "joint_bounds", "nonfinite"])
def test_atomic_reference_rejects_false_positive_exact_ik(failure):
    from embodichain.extensions.benchmarks.motion_generation.config import ProtocolCfg
    from embodichain.extensions.benchmarks.motion_generation.scenarios._case_qualification import (
        _CaseQualificationError,
    )

    robot = Mock()
    value = {"wrong_fk": 0.0, "joint_bounds": 2.0, "nonfinite": float("nan")}[failure]
    robot.compute_ik.return_value = (torch.tensor([True]), torch.tensor([[value]]))
    robot.get_qpos_limits.return_value = torch.tensor([[[-1.0, 1.0]]])
    wrong_pose = torch.eye(4)[None]
    wrong_pose[:, 0, 3] = 0.02  # Twice the unchanged 1 cm arrival threshold.
    robot.compute_fk.return_value = wrong_pose
    scenario = AtomicSkillScenario()
    scenario.robot = robot
    scenario.suite = SimpleNamespace(protocol=ProtocolCfg())
    with pytest.raises(_CaseQualificationError) as caught:
        scenario.solve_reference_qpos(torch.zeros(1, 1), torch.eye(4)[None, None])
    assert caught.value.qualification_diagnostics["rows"] == [0]
    assert caught.value.qualification_diagnostics["waypoint"] == 0


def test_atomic_generation_retries_whole_batches_with_reproducible_inputs(monkeypatch):
    from embodichain.extensions.benchmarks.motion_generation.config import TrackCfg
    from embodichain.extensions.benchmarks.motion_generation.scenarios._case_qualification import (
        _CaseQualificationError,
    )

    seed, batch = 11, 8
    track = TrackCfg(
        id="atomic-skill",
        scenario="atomic_skill",
        config={
            "seeds": [seed],
            "case_generation_attempts": 3,
            "skills": [{"id": "move_end_effector", "cases": [{"name": "simple"}]}],
        },
    )
    providers = []
    clean = True

    class Provider:
        def generate_case(self, scenario, suite, track, config, *, seed, batch_size):
            nonlocal clean
            assert clean and "failed_attempt_mutation" not in config
            assert batch_size == batch
            if seed == 11:
                clean = False
                config["failed_attempt_mutation"] = True
                raise _CaseQualificationError(
                    "invalid endpoint", evidence={"rows": [4]}
                )
            rows = torch.rand(batch, 7)
            # Keep distinct row strata instead of composing accepted fragments.
            rows[:, 0] = torch.arange(batch)
            return replace(
                _atomic_case(),
                seed=seed,
                batch_size=batch_size,
                case_id=atomic_case_id(
                    track.id,
                    "move_end_effector",
                    "simple",
                    batch_size=batch_size,
                    seed=seed,
                ),
                start_qpos=rows,
                reference_qpos=rows[:, None].clone(),
                target_waypoints=torch.eye(4).repeat(batch, 1, 1, 1),
                full_start_qpos=torch.zeros(batch, 9),
            )

    def factory(_):
        provider = Provider()
        providers.append(provider)
        return provider

    def restore():
        nonlocal clean
        clean = True

    monkeypatch.setattr(
        "embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_skill.create_atomic_skill_provider",
        factory,
    )
    before_rng = torch.random.get_rng_state().clone()
    results = []
    for _ in range(2):
        scenario = AtomicSkillScenario()
        robot = SimpleNamespace(device=torch.device("cpu"))
        scenario.robot = robot
        monkeypatch.setattr(scenario, "restore_base_robot", restore)
        (case,) = scenario.generate_cases(SimpleNamespace(), track, robot, "arm", batch)
        assert scenario._case_providers[case.case_id] is providers[-1]
        results.append(case)
    first, replay = results
    assert first.seed == seed
    assert first.case_id == atomic_case_id(
        track.id, "move_end_effector", "simple", batch_size=batch, seed=seed
    )
    assert torch.equal(first.start_qpos, replay.start_qpos)
    assert torch.equal(first.start_qpos[:, 0], torch.arange(batch))
    assert torch.equal(torch.random.get_rng_state(), before_rng)
    record = first.case_parameters["input_qualification"]
    assert record == replay.case_parameters["input_qualification"]
    assert record["selected_attempt"] == 1 and record["proposal_seed"] != seed
    assert record["rejected"][0]["evidence"] == {"rows": [4]}


@pytest.mark.parametrize("max_attempts", [1, 3])
def test_input_qualification_exhaustion_retains_evidence(max_attempts):
    from embodichain.extensions.benchmarks.motion_generation.scenarios._case_qualification import (
        _CaseQualificationError,
        _generate_qualified_case,
    )

    calls = []
    error = _CaseQualificationError("no witness", evidence={"rows": [2]})

    def reject(seed):
        calls.append(seed)
        raise error

    with pytest.raises(_CaseQualificationError) as caught:
        _generate_qualified_case(
            reject,
            seed=11,
            identity="case",
            max_attempts=max_attempts,
            reset=lambda: None,
        )
    assert len(calls) == len(set(calls)) == max_attempts
    if max_attempts == 1:
        assert caught.value is error
    else:
        rejected = caught.value.qualification_diagnostics["rejected"]
        assert [item["proposal_seed"] for item in rejected] == calls
        assert all(item["evidence"] == {"rows": [2]} for item in rejected)


def test_input_qualification_propagates_backend_errors_without_retry():
    from embodichain.extensions.benchmarks.motion_generation.scenarios._case_qualification import (
        _generate_qualified_case,
    )

    error = RuntimeError("backend failed")
    factory = Mock(side_effect=error)
    reset = Mock()
    with pytest.raises(RuntimeError) as caught:
        _generate_qualified_case(
            factory,
            seed=11,
            identity="case",
            max_attempts=3,
            reset=reset,
        )
    assert caught.value is error
    factory.assert_called_once_with(11)
    reset.assert_not_called()


def test_nominal_case_cannot_enable_input_resampling():
    from embodichain.extensions.benchmarks.motion_generation.config import (
        DomainCfg,
        TrackCfg,
    )

    scenario = AtomicSkillScenario()
    robot = SimpleNamespace(device=torch.device("cpu"))
    scenario.robot = robot
    track = TrackCfg(
        id="nominal",
        scenario="atomic_skill",
        domain=DomainCfg(kind="nominal"),
        config={"skills": [{"id": "move_end_effector"}], "case_generation_attempts": 2},
    )
    with pytest.raises(ValueError, match="Nominal"):
        scenario.generate_cases(SimpleNamespace(), track, robot, "arm", 1)


class _TargetReferenceRobot:
    """Three independent prismatic axes with a one-sided reachable workspace."""

    def __init__(self, *, incorrect_fk: bool = False):
        self.calls = []
        self.incorrect_fk = incorrect_fk

    def compute_ik(self, *, pose, joint_seed, name, env_ids):
        self.calls.append(list(env_ids))
        return pose[:, 0, 3] >= 0.0, pose[:, :3, 3].clone()

    def compute_fk(self, *, qpos, name, env_ids, to_matrix):
        result = torch.eye(4).repeat(len(qpos), 1, 1)
        result[:, :3, 3] = qpos
        if self.incorrect_fk:
            result[:, 0, 3] += 0.5
        return result

    def get_qpos_limits(self, *, name, env_ids):
        return torch.tensor([[[-1.0, 1.0]]]).repeat(len(env_ids), 3, 1)


def test_held_target_candidates_freeze_successful_rows_and_keep_original_inputs(
    monkeypatch,
):
    from embodichain.extensions.benchmarks.motion_generation.config import ProtocolCfg
    from embodichain.extensions.benchmarks.motion_generation.scenarios import (
        _atomic_targets as targets,
    )

    offsets = {
        321: torch.tensor([[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]]),
        1000324: torch.tensor([[0.4, 0.0, 0.0], [0.3, 0.0, 0.0]]),
    }
    monkeypatch.setattr(
        targets,
        "randomized_vector_batch",
        lambda *a, stream, **k: offsets[stream].clone(),
    )
    robot = _TargetReferenceRobot()
    scenario = SimpleNamespace(
        robot=robot, control_part="arm", suite=SimpleNamespace(protocol=ProtocolCfg())
    )
    objects = torch.eye(4).repeat(2, 1, 1)
    relation = objects.clone()
    start = torch.zeros(2, 3)
    chosen, poses, reference, record = targets._held_target_reference(
        scenario,
        {"target_candidate_count": 2},
        seed=7,
        start=start,
        table_object_pose=objects,
        object_to_eef=relation,
        translation_stream=321,
        rotation_stream=322,
        default_offset=(0.0, 0.0, 0.0),
        height=0.0,
        waypoint_heights=(0.1, 0.0, 0.1),
    )
    torch.testing.assert_close(chosen[:, 0, 3], torch.tensor([0.2, 0.3]))
    torch.testing.assert_close(
        poses[:, :, 2, 3], torch.tensor([[0.1, 0.0, 0.1]]).expand(2, -1)
    )
    torch.testing.assert_close(reference, poses[:, :, :3, 3])
    assert record["target_selection"]["selected_attempts"] == [0, 1]
    assert record["target_selection"]["attempts"][0]["qualified"] == [True, False]
    assert record["target_selection"]["attempts"][1]["environment_rows"] == [1]
    assert sum(0 in ids for ids in robot.calls) == 3  # Once per original waypoint.
    assert torch.equal(objects, torch.eye(4).repeat(2, 1, 1))
    assert torch.equal(relation, objects) and torch.equal(start, torch.zeros(2, 3))


@pytest.mark.parametrize("incorrect_fk", [False, True])
def test_held_target_candidate_exhaustion_is_an_error(monkeypatch, incorrect_fk):
    from embodichain.extensions.benchmarks.motion_generation.config import ProtocolCfg
    from embodichain.extensions.benchmarks.motion_generation.scenarios import (
        _atomic_targets as targets,
    )

    x = 0.2 if incorrect_fk else -0.2
    monkeypatch.setattr(
        targets,
        "randomized_vector_batch",
        lambda *a, **k: torch.tensor([[x, 0.0, 0.0]]),
    )
    scenario = SimpleNamespace(
        robot=_TargetReferenceRobot(incorrect_fk=incorrect_fk),
        control_part="arm",
        suite=SimpleNamespace(protocol=ProtocolCfg()),
    )
    with pytest.raises(RuntimeError, match="exhausted 2 target candidates for rows"):
        targets._held_target_reference(
            scenario,
            {"target_candidate_count": 2},
            seed=7,
            start=torch.zeros(1, 3),
            table_object_pose=torch.eye(4)[None],
            object_to_eef=torch.eye(4)[None],
            translation_stream=321,
            rotation_stream=322,
            default_offset=(0.0, 0.0, 0.0),
            height=0.0,
            waypoint_heights=(0.0,),
        )


def test_reference_recovery_maps_nested_environment_ids():
    from embodichain.extensions.benchmarks.motion_generation.config import ProtocolCfg
    from embodichain.extensions.benchmarks.motion_generation.scenarios._atomic_reference import (
        _recover_reference_ik,
    )

    robot = _TargetReferenceRobot()
    goal = torch.eye(4).repeat(2, 1, 1)
    goal[:, 0, 3] = 0.2
    valid, qpos = _recover_reference_ik(
        robot,
        goal,
        torch.zeros(2, 3),
        torch.tensor([True, False]),
        torch.zeros(2, 3),
        control_part="arm",
        protocol=ProtocolCfg(),
        env_ids=[2, 7],
    )
    assert valid.tolist() == [True, True]
    assert robot.calls == [[7]]
    assert torch.equal(qpos[0], torch.zeros(3))
    torch.testing.assert_close(qpos[1], torch.tensor([0.2, 0.0, 0.0]))


@pytest.mark.parametrize("count", [0, 33, True])
def test_held_target_candidate_count_bounds_precede_sampling(count):
    from embodichain.extensions.benchmarks.motion_generation.scenarios._atomic_targets import (
        _held_target_reference,
    )

    with pytest.raises(ValueError, match="target_candidate_count"):
        _held_target_reference(
            Mock(),
            {"target_candidate_count": count},
            seed=7,
            start=torch.zeros(1, 3),
            table_object_pose=torch.eye(4)[None],
            object_to_eef=torch.eye(4)[None],
            translation_stream=321,
            rotation_stream=322,
            default_offset=(0.0, 0.0, 0.0),
            height=0.0,
            waypoint_heights=(0.0,),
        )


_PGI_FINGER_LINKS = {"gripper_finger1_link_1", "gripper_finger2_link_1"}


def _assembled_link_and_joint_names(cfg: RobotCfg) -> tuple[list[str], list[str]]:
    tree = ET.parse(cfg.urdf_cfg.assemble_urdf())
    links = [link.get("name") for link in tree.findall("link")]
    joints = [
        joint.get("name")
        for joint in tree.findall("joint")
        if joint.get("type") != "fixed"
    ]
    return links, joints


def test_franka_panda_pgi_selectors_resolve_on_the_assembled_robot() -> None:
    from embodichain.utils.string import resolve_matching_names

    cfg = _FrankaPgiCfg.from_dict({})
    links, joints = _assembled_link_and_joint_names(cfg)

    # Spawn rejects any selector that matches nothing; every key must resolve.
    for group in cfg.link_attrs.values():
        resolve_matching_names(group.link_names_expr, links)
    _, contact_links = resolve_matching_names(
        cfg.link_attrs["newton_gripper_contacts"].link_names_expr, links
    )
    assert set(contact_links) == _PGI_FINGER_LINKS
    assert resolve_matching_names(cfg.control_parts["arm"], joints)[1] == [
        f"fr3_joint{i}" for i in range(1, 8)
    ]
    assert resolve_matching_names(cfg.control_parts["eef"], joints)[1] == [
        "gripper_finger1_joint_1"
    ]
    drives = cfg.joint_drive_props
    for rules in (drives.stiffness, drives.damping, drives.max_effort):
        resolve_matching_names(list(rules), joints)
    solver = cfg.solver_cfg["arm"]
    assert {solver.root_link_name, solver.end_link_name} <= set(links)
    assert len(cfg.init_qpos) == len(joints)
    assert cfg.init_qpos[-2:] == [0.0, 0.0]


def test_franka_panda_pgi_roundtrip_keeps_the_assembly_and_other_groups() -> None:
    wrist = {
        "link_names_expr": ["fr3_link7"],
        "attrs": {"material_props": {"static_friction": 0.5}},
    }
    cfg = _FrankaPgiCfg.from_dict(
        {
            "uid": "franka_pgi",
            "init_rot": [0.0, 0.0, 180.0],
            "solver_cfg": {"arm": {"tcp": np.eye(4).tolist()}},
            "link_attrs": {"wrist": wrist},
        }
    )

    restored = _FrankaPgiCfg.from_dict(cfg.to_dict())

    assert restored.to_dict() == cfg.to_dict()
    assert set(restored.link_attrs) == {"newton_gripper_contacts", "wrist"}
    assert restored.link_attrs["wrist"].link_names_expr == ["fr3_link7"]
    assert list(restored.init_rot) == [0.0, 0.0, 180.0]
    assert restored.solver_cfg["arm"].end_link_name == "fr3_link8"
    assert [
        Path(component["urdf_path"]).name
        for component in restored.urdf_cfg.components.values()
    ] == ["Panda.urdf", "DH_PGI_140_80.urdf"]

    # The merge contract removes one group without touching the others.
    without_contacts = _FrankaPgiCfg.from_dict(
        {"link_attrs": {"wrist": wrist, "newton_gripper_contacts": None}}
    )
    assert set(without_contacts.link_attrs) == {"wrist"}


def test_franka_panda_pgi_leaves_the_stock_panda_defaults_intact() -> None:
    before = FrankaPandaCfg.from_dict({}).to_dict()

    _FrankaPgiCfg.from_dict({})
    stock = FrankaPandaCfg.from_dict({})

    assert stock.to_dict() == before
    assert set(stock.control_parts) == {"arm"}
    assert len(stock.init_qpos) == 7
    assert stock.solver_cfg["arm"].end_link_name == "fr3_link8"
    assert not stock.link_attrs
    assert stock._pk_urdf_path.endswith("Panda.urdf")


def test_franka_panda_pgi_kinematic_chain_matches_the_assembled_solver() -> None:
    pytest.importorskip("pytorch_kinematics")
    cfg = _FrankaPgiCfg.from_dict({})
    solver_cfg = cfg.solver_cfg["arm"]
    assert cfg._pk_urdf_path == cfg.urdf_cfg.components["arm"]["urdf_path"]

    chain = cfg.build_pk_serial_chain()["arm"]
    assert chain.get_joint_parameter_names() == cfg.control_parts["arm"]

    # The solver plans on the assembled robot; the chain must end at the same
    # flange so that composing it with the solver TCP gives the same pose.
    solver_cfg.urdf_path = cfg.urdf_cfg.assemble_urdf()
    solver_cfg.joint_names = cfg.control_parts["arm"]
    solver = solver_cfg.init_solver(device=torch.device("cpu"))
    qpos = torch.tensor(
        [cfg.init_qpos[:7], [0.3, -0.2, 0.1, -2.0, 0.2, 2.5, 0.4]],
        dtype=torch.float32,
    )
    tcp = torch.tensor(solver_cfg.tcp, dtype=torch.float32)
    torch.testing.assert_close(
        solver.get_fk(qpos), chain.forward_kinematics(qpos).get_matrix() @ tcp
    )


def test_grasp_closure_sweep_is_limited_to_the_migrated_robotiq_hand() -> None:
    """Only the Robotiq fixture opts into closure support qualification."""
    scenario = AtomicSkillScenario()
    scenario.track = Mock(config={"grasp_model": "RobotiqArg2F140"})
    assert scenario.grasp_closure_sweep()
    scenario.track = Mock(config={"grasp_model": "DHPGI14080"})
    assert not scenario.grasp_closure_sweep()
    scenario.track = Mock(config={})
    assert not scenario.grasp_closure_sweep()


def test_robotiq_grasp_pool_requires_face_normal_closing_axes() -> None:
    """Robotiq's flat pads narrow antipodal ray deviation; PGI keeps defaults."""
    from embodichain.toolkits.graspkit.pg_grasp import (
        AntipodalGraspPoseGeneratorCfg,
    )
    from embodichain.extensions.benchmarks.motion_generation._atomic_fixtures import (
        create_parallel_jaw_grasp_pose_generator,
    )

    scenario = AtomicSkillScenario()
    scenario.track = Mock(config={"grasp_model": "RobotiqArg2F140"})
    angle = scenario.grasp_ray_deviation_angle()
    assert angle == pytest.approx(math.radians(2.0))
    scenario.track = Mock(config={"grasp_model": "DHPGI14080"})
    assert scenario.grasp_ray_deviation_angle() is None

    narrow = create_parallel_jaw_grasp_pose_generator(
        n_sample=64, force_refresh=False, ray_deviation_angle=angle
    )
    default = create_parallel_jaw_grasp_pose_generator(n_sample=64, force_refresh=False)
    assert narrow.algorithm_cfg.ray_deviation_angle == pytest.approx(angle)
    assert (
        default.algorithm_cfg.ray_deviation_angle
        == AntipodalGraspPoseGeneratorCfg().ray_deviation_angle
    )


@pytest.mark.parametrize(
    "key",
    [
        "pick_approach_waypoints",
        "pick_lift_waypoints",
        "axis_align_rotation_waypoints",
        "pour_rotation_waypoints",
    ],
)
def test_track_waypoint_counts_are_opt_in(key: str) -> None:
    scenario = AtomicSkillScenario()
    scenario.track = Mock(config={})
    assert scenario._track_waypoint_count(key) == 0
    scenario.track = Mock(config={key: 5})
    assert scenario._track_waypoint_count(key) == 5
    for invalid in (True, -1, 2.0):
        scenario.track = Mock(config={key: invalid})
        with pytest.raises(ValueError, match=key):
            scenario._track_waypoint_count(key)


def test_track_waypoints_thread_only_into_their_skill_options() -> None:
    from embodichain.lab.sim.atomic_skills import (
        AxisAlignOptions,
        HandOverOptions,
        PickUpOptions,
        PourOptions,
    )
    from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_policy import (
        with_axis_align_rotation_waypoints,
        with_hand_over_approach_waypoints,
        with_pick_lift_waypoints,
        with_pick_reach_waypoints,
        with_pour_rotation_waypoints,
    )

    def invocation(skill_id: str, options: object) -> SkillInvocation:
        return SkillInvocation(
            skill_id=skill_id,
            goal=None,
            binding=SkillBinding(owner_id="test", endpoints={}),
            skill_options=options,
        )

    axis_align = invocation("axis_align", AxisAlignOptions(approach_waypoints=5))
    pour = invocation("pour", PourOptions(rotate_angle=1.0))
    pick = invocation("pick_up", PickUpOptions())
    scenario = AtomicSkillScenario()
    scenario.track = Mock(
        config={
            "pick_reach_waypoints": 3,
            "pick_approach_waypoints": 5,
            "pick_lift_waypoints": 4,
        }
    )
    configured = scenario.with_track_waypoints(pick).skill_options
    assert (
        configured.reach_waypoints,
        configured.approach_waypoints,
        configured.lift_waypoints,
    ) == (3, 5, 4)
    aligned = with_axis_align_rotation_waypoints(axis_align, 8).skill_options
    assert (aligned.alignment_waypoints, aligned.approach_waypoints) == (8, 5)
    poured = with_pour_rotation_waypoints(pour, 8).skill_options
    assert (poured.rotation_waypoints, poured.rotate_angle) == (8, 1.0)
    for item in (axis_align, pour, pick):
        assert with_axis_align_rotation_waypoints(item, 0) is item
        assert with_pour_rotation_waypoints(item, 0) is item
    assert with_axis_align_rotation_waypoints(pour, 8) is pour
    assert with_axis_align_rotation_waypoints(pick, 8) is pick
    assert with_pour_rotation_waypoints(axis_align, 8) is axis_align
    assert with_pour_rotation_waypoints(pick, 8) is pick
    # Lift keyframes reach every PickUpOptions, including AxisAlign's.
    assert with_pick_lift_waypoints(pick, 4).skill_options.lift_waypoints == 4
    lifted = with_pick_lift_waypoints(axis_align, 4).skill_options
    assert (lifted.lift_waypoints, lifted.approach_waypoints) == (4, 5)
    assert with_pick_lift_waypoints(pour, 4) is pour
    assert with_pick_lift_waypoints(pick, 0) is pick
    # Reach keyframes belong to PickUp alone; AxisAlign plans its own approach.
    assert with_pick_reach_waypoints(pick, 5).skill_options.reach_waypoints == 5
    assert with_pick_reach_waypoints(axis_align, 5) is axis_align
    assert with_pick_reach_waypoints(pick, 0) is pick
    hand_over = invocation("hand_over", HandOverOptions())
    handed = with_hand_over_approach_waypoints(hand_over, 5).skill_options
    assert handed.approach_waypoints == 5
    assert with_hand_over_approach_waypoints(pick, 5) is pick
    assert with_hand_over_approach_waypoints(hand_over, 0) is hand_over
    assert with_pick_reach_waypoints(hand_over, 5) is hand_over


def test_atomic_preparation_resumes_cases_without_renumbering_random_streams(
    monkeypatch, tmp_path
):
    """A failed later case cannot discard or regenerate an accepted earlier case."""
    from embodichain.extensions.benchmarks.motion_generation import (
        runner as runner_module,
    )
    from embodichain.extensions.benchmarks.motion_generation import (
        prepare_case_manifest,
    )
    from embodichain.extensions.benchmarks.motion_generation.config import TrackCfg

    suite = load_suite("atomic_franka_robotiq_smoke")
    suite.tracks = [
        TrackCfg(
            id="skills",
            scenario="atomic_skill",
            config={
                "seeds": [11, 12],
                "batch_sizes": [1],
                "skills": [
                    {"id": "move_end_effector", "cases": [{"name": "first"}]},
                    {"id": "move_joints", "cases": [{"name": "second"}]},
                ],
            },
        )
    ]
    fail = True
    calls = []

    class Provider:
        def __init__(self, skill_id):
            self.skill_id = skill_id

        def generate_case(self, scenario, suite, track, config, *, seed, batch_size):
            calls.append((self.skill_id, seed))
            if fail and self.skill_id == "move_joints":
                raise RuntimeError("backend interrupted")
            qpos = torch.rand(1, 7)
            return replace(
                _atomic_case(),
                suite_version=suite.suite_version,
                robot_id=suite.robot.id,
                track=track.id,
                skill_id=self.skill_id,
                case_id=atomic_case_id(
                    track.id, self.skill_id, config["name"], batch_size=1, seed=seed
                ),
                seed=seed,
                start_qpos=qpos,
                reference_qpos=qpos[:, None].clone(),
            )

    def configured(self, simulation, robot, suite, track, control_part):
        self.robot, self.control_part = robot, control_part

    robot = SimpleNamespace(device=torch.device("cpu"))
    monkeypatch.setattr(
        BenchmarkRunner, "_create_simulation", lambda *args: (Mock(), robot)
    )
    monkeypatch.setattr(
        runner_module.SimulationManager, "flush_cleanup_queue", lambda: None
    )
    monkeypatch.setattr(
        AtomicSkillScenario, "create_runtime_entities", lambda *args: None
    )
    monkeypatch.setattr(AtomicSkillScenario, "configure_runtime", configured)
    monkeypatch.setattr(AtomicSkillScenario, "restore_base_robot", lambda *args: None)
    monkeypatch.setattr(
        "embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_skill.create_atomic_skill_provider",
        Provider,
    )
    output, progress = tmp_path / "resumed.json", tmp_path / "progress"
    kwargs = dict(device="cpu", progress=progress, generation_revision="A")
    rng = torch.random.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="backend interrupted"):
        prepare_case_manifest(suite, output, **kwargs)
    assert not output.exists()
    assert len(list(progress.glob("case-*.json"))) == 2
    fail = False
    calls.clear()
    prepare_case_manifest(suite, output, **kwargs)
    assert calls == [("move_joints", 11), ("move_joints", 12)]
    baseline = tmp_path / "uninterrupted.json"
    prepare_case_manifest(suite, baseline, device="cpu")
    assert json.loads(output.read_text()) == json.loads(baseline.read_text())
    assert torch.equal(torch.random.get_rng_state(), rng)
