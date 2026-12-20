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

"""Unit tests for the free-space motion-generation benchmark architecture."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from embodichain.lab.sim.atomic_skills import (
    AtomicSkillEngine,
    ControlPartCommandProfile,
    GraspGoal,
    HeldObjectPoseGoal,
    MoveHeldObjectOptions,
    PressGoal,
    PressOptions,
    SlideGoal,
    SlideOptions,
    TwistGoal,
    TwistOptions,
)
from embodichain.lab.sim.motion.planners.curobo.curobo_planner import CuroboPlanner
from embodichain.lab.sim.motion.planners.utils import MoveType, PlanResult
from embodichain.toolkits.graspkit import GraspPoseGenerator
from embodichain.extensions.benchmarks.motion_generation.aggregation import (
    aggregate_results,
)
from embodichain.extensions.benchmarks.motion_generation.config import (
    DomainCfg,
    load_suite,
)
from embodichain.extensions.benchmarks.motion_generation.metrics.trajectory import (
    _trajectory_derivatives,
    compute_case_outcomes,
    compute_waypoint_errors,
    match_ordered_joint_waypoints,
    match_ordered_waypoints,
)
from embodichain.extensions.benchmarks.motion_generation import (
    scenarios as _scenarios,  # noqa: F401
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
    create_scenario_provider,
    scenario_provider_names,
)
from embodichain.extensions.benchmarks.motion_generation.reporting import (
    write_markdown_report,
)
from embodichain.extensions.benchmarks.motion_generation.cli import (
    _apply_overrides,
)
from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_skill import (
    AtomicSkillScenario,
)
from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_grasps import (
    FrozenArticulationGraspPoseGenerator,
)
from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_evaluation import (
    executed_final_pose_errors,
)
from embodichain.extensions.benchmarks.motion_generation.atomic_skill import (
    create_atomic_skill_provider,
)


def _translated_pose(x: float) -> torch.Tensor:
    pose = torch.eye(4)
    pose[0, 3] = x
    return pose


def test_compute_waypoint_errors_uses_ordered_trajectory_hits():
    waypoints = torch.stack(
        [
            torch.eye(4),
            torch.tensor(
                [
                    [1.0, 0.0, 0.0, 0.1],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            ),
        ]
    )
    errors = compute_waypoint_errors([torch.eye(4), waypoints[1]], waypoints)
    assert errors["mean_waypoint_pos_err_mm"] == pytest.approx(0.0)
    assert errors["max_waypoint_pos_err_mm"] == pytest.approx(0.0)


def test_ordered_waypoints_reject_out_of_order_hits():
    waypoints = torch.stack([_translated_pose(0.1), _translated_pose(0.0)])
    trajectory = torch.stack([_translated_pose(0.0), _translated_pose(0.1)])

    result = match_ordered_waypoints(
        trajectory,
        waypoints,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
    )

    assert result["ordered_waypoints_reached"] is False
    assert result["completed_waypoint_ratio"] == pytest.approx(0.5)


def test_ordered_waypoint_requires_position_and_rotation_at_same_sample():
    target = torch.eye(4)
    target[:3, :3] = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    position_only = torch.eye(4)
    rotation_only = target.clone()
    rotation_only[0, 3] = 0.2

    result = match_ordered_waypoints(
        torch.stack([position_only, rotation_only]),
        target.unsqueeze(0),
        position_threshold_m=0.01,
        rotation_threshold_rad=0.01,
    )

    assert result["ordered_waypoints_reached"] is False
    assert result["arrival_indices"] == []


def test_ordered_joint_waypoints_use_max_error_and_ordered_arrivals():
    waypoints = torch.tensor([[0.1, 0.0], [0.2, -0.1]])
    trajectory = torch.tensor(
        [
            [0.0, 0.0],
            [0.195, -0.095],
            [0.105, 0.005],
            [0.195, -0.095],
        ]
    )

    result = match_ordered_joint_waypoints(
        trajectory,
        waypoints,
        joint_threshold_rad=0.01,
    )

    assert result["ordered_waypoints_reached"] is True
    assert result["arrival_indices"] == [2, 3]
    assert result["joint_errors_rad"] == pytest.approx([0.005, 0.005], abs=2.0e-8)


def test_press_waypoint_validation_accepts_half_turn_about_z_symmetry():
    target = torch.eye(4)
    target[:3, 0] = -target[:3, 0]
    target[:3, 1] = -target[:3, 1]
    positions = torch.zeros(1, 2, 7)
    strict_case = replace(
        _case(),
        scenario_id="press",
        skill_id="press",
        target_waypoints=target.reshape(1, 1, 4, 4),
    )
    symmetric_case = replace(
        strict_case,
        case_parameters={"waypoint_rotation_symmetry": "half_turn_about_z"},
    )

    strict = compute_case_outcomes(
        _timed_plan_result(positions, success=True),
        strict_case,
        _MetricRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
        joint_limit_tolerance_rad=1.0e-5,
    )
    symmetric = compute_case_outcomes(
        _timed_plan_result(positions, success=True),
        symmetric_case,
        _MetricRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
        joint_limit_tolerance_rad=1.0e-5,
    )

    assert strict[0].failure_code == "waypoint_miss"
    assert symmetric[0].motion_valid is True
    assert symmetric[0].final_rotation_err_deg == pytest.approx(0.0)


def test_executed_final_pose_errors_accept_half_turn_about_eef_z_symmetry():
    target = torch.eye(4)
    symmetric_final = target.clone()
    symmetric_final[:3, 0] = -symmetric_final[:3, 0]
    symmetric_final[:3, 1] = -symmetric_final[:3, 1]
    strict_case = replace(
        _case(),
        scenario_id="press",
        skill_id="press",
        target_waypoints=target.reshape(1, 1, 4, 4),
    )
    symmetric_case = replace(
        strict_case,
        case_parameters={"waypoint_rotation_symmetry": "half_turn_about_z"},
    )

    _, strict_rotation = executed_final_pose_errors(
        strict_case,
        symmetric_final.unsqueeze(0),
    )
    translation, symmetric_rotation = executed_final_pose_errors(
        symmetric_case,
        symmetric_final.unsqueeze(0),
    )

    assert translation.item() == pytest.approx(0.0)
    assert strict_rotation.item() == pytest.approx(torch.pi)
    assert symmetric_rotation.item() == pytest.approx(0.0)


def test_waypoint_errors_use_threshold_greedy_arrivals():
    """Continuous errors must come from the same matching as motion_valid."""
    waypoints = torch.stack([_translated_pose(0.0), _translated_pose(0.10)])
    # Sample 0 hits W0 under threshold. Sample 1 is a high-error later pose that
    # unconstrained DP could prefer for W0 while still sequencing W1 later.
    trajectory = torch.stack(
        [
            _translated_pose(0.0),
            _translated_pose(0.04),
            _translated_pose(0.10),
        ]
    )
    result = match_ordered_waypoints(
        trajectory,
        waypoints,
        position_threshold_m=0.05,
        rotation_threshold_rad=0.3,
    )

    assert result["ordered_waypoints_reached"] is True
    assert result["arrival_indices"] == [0, 2]
    assert max(result["position_errors_m"]) <= 0.05 + 1.0e-9


class _MetricRobot:
    """Minimal FK stub: joint xyz maps to TCP translation."""

    device = torch.device("cpu")
    limit_lo = -1.0
    limit_hi = 1.0
    qvel_limit = 1.0e6
    """Permissive by default so geometry fixtures do not trip dynamic limits.

    Dynamic-limit tests set a realistic value explicitly; FR3 publishes 2.62
    rad/s for its slowest joint.
    """

    def get_qpos_limits(self, name: str):  # noqa: ARG002
        limits = torch.tensor([[self.limit_lo, self.limit_hi]]).repeat(7, 1)
        return limits.unsqueeze(0)

    def get_qvel_limits(self, name: str):  # noqa: ARG002
        return torch.full((1, 7), self.qvel_limit)

    def compute_batch_fk(
        self, qpos: torch.Tensor, name: str, to_matrix: bool
    ):  # noqa: ARG002
        poses = torch.eye(4).repeat(qpos.shape[0], qpos.shape[1], 1, 1)
        poses[..., :3, 3] = qpos[..., :3]
        return poses

    def compute_fk(
        self, qpos: torch.Tensor, name: str, to_matrix: bool
    ):  # noqa: ARG002
        poses = torch.eye(4).repeat(qpos.shape[0], 1, 1)
        poses[:, :3, 3] = qpos[:, :3]
        return poses


def _valid_motion_case_and_positions() -> tuple[BenchmarkCase, torch.Tensor]:
    case = _case()
    case.target_waypoints[0, 0, 0, 3] = 0.1
    positions = torch.zeros(1, 2, 7)
    positions[0, 1, 0] = 0.1
    return case, positions


@pytest.mark.parametrize(
    "validity", ["ordered_cartesian_waypoints", "ordered_joint_waypoints"]
)
def test_validity_preserves_threshold_hit_at_an_interior_command(validity):
    # A distance grid of 1024 points omits the actual middle command: its
    # 9.990 mm Cartesian hit becomes a 10.080 mm miss. Joint validity likewise
    # must retain the interior command instead of replacing its sampling grid.
    case, _ = _valid_motion_case_and_positions()
    positions = torch.zeros(1, 3, 7, dtype=torch.float64)
    positions[0, :, :2] = torch.tensor([[-0.2, 0.0], [0.0, 0.09001], [0.2, 0.0]])
    case.target_waypoints[0, 0, :3, 3] = torch.tensor([0.0, 0.1, 0.0])
    case = replace(
        case,
        start_qpos=positions[:, 0].clone(),
        reference_qpos=positions[:, 1:2].clone(),
        case_parameters={
            **case.case_parameters,
            "motion_validity": validity,
            "joint_threshold_rad": 1.0e-6,
        },
    )
    outcome = compute_case_outcomes(
        _timed_plan_result(positions, success=True),
        case,
        _MetricRobot(),
        "arm",
        validation_samples=1024,
        position_threshold_m=0.01,
        rotation_threshold_rad=0.1,
        joint_limit_tolerance_rad=1.0e-6,
        timing_is_solved=False,
    )[0]
    assert outcome.geometry_valid
    assert outcome.ordered_waypoints_reached


@pytest.mark.parametrize("hold_samples", [0, 600])
def test_validity_keeps_distance_grid_hits_between_commands(hold_samples):
    # A native/index grid can miss a legitimate interpolated hit. Long action
    # holds make its motion intervals particularly coarse. Retain the old
    # distance witnesses as well as every actual command, in path order.
    case, _ = _valid_motion_case_and_positions()
    positions = torch.zeros(1, 3 + 2 * hold_samples, 7, dtype=torch.float64)
    positions[0, hold_samples + 1, 0] = 0.2
    positions[0, hold_samples + 2 :, 0] = 1.0
    case.target_waypoints[0, 0, :3, 3] = torch.tensor([512 / 1023, 0.00999, 0.0])
    case = replace(case, start_qpos=positions[:, 0].clone())
    outcome = compute_case_outcomes(
        _timed_plan_result(positions, success=True),
        case,
        _MetricRobot(),
        "arm",
        validation_samples=1024,
        position_threshold_m=0.01,
        rotation_threshold_rad=0.1,
        joint_limit_tolerance_rad=1e-6,
        timing_is_solved=False,
    )[0]
    assert outcome.geometry_valid


@pytest.mark.parametrize("validation_samples", [2, 17])
@pytest.mark.parametrize(
    "validity", ["ordered_cartesian_waypoints", "ordered_joint_waypoints", "semantic"]
)
def test_validity_excludes_terminal_padding_but_keeps_timed_holds(
    validation_samples, validity
):
    positions = torch.zeros(4, 3, 7, dtype=torch.float64)
    positions[:, :, 0] = torch.tensor(
        [[0.0, 1.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]]
    )
    dt = torch.tensor(
        [[0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    targets = positions[:, 1:].clone()
    poses = torch.eye(4).repeat(4, 2, 1, 1)
    poses[..., :3, 3] = targets[..., :3]
    parameters = {"motion_validity": validity, "joint_threshold_rad": 1e-6}
    if validity == "semantic":
        parameters["constraint_modalities"] = ["joint", "joint"]
    case = replace(
        _case(),
        batch_size=4,
        num_waypoints=2,
        start_qpos=positions[:, 0].clone(),
        reference_qpos=targets,
        target_waypoints=poses,
        case_parameters=parameters,
    )
    outcomes = compute_case_outcomes(
        PlanResult(positions=positions, dt=dt, success=False),
        case,
        _MetricRobot(),
        "arm",
        validation_samples=validation_samples,
        position_threshold_m=1e-6,
        rotation_threshold_rad=0.1,
        joint_limit_tolerance_rad=1e-6,
    )
    # No time passes in padding. A timed hold supplies a distinct visit; an
    # illegal zero-time position change must remain visible to validation.
    assert [o.ordered_waypoints_reached for o in outcomes] == [False, True, False, True]
    assert [o.geometry_valid for o in outcomes] == [False, True, False, True]
    assert all(not o.planning_success for o in outcomes)


def test_arrival_grid_union_is_row_local_and_keeps_repeated_visits_ordered():
    from embodichain.compute.trajectory import resample_with_distance
    from embodichain.extensions.benchmarks.motion_generation.metrics.trajectory import (
        _arrival_validation_grid,
    )

    positions = torch.tensor(
        [[[0.0], [0.2], [1.0]], [[0.0], [1.0], [0.0]]], dtype=torch.float64
    )
    distance = resample_with_distance(positions, 5, device="cpu", backend="torch")
    union, lengths = _arrival_validation_grid(positions, distance)
    assert lengths.tolist() == [8, 5]
    torch.testing.assert_close(
        union[0, :8, 0],
        torch.tensor([0.0, 0.1, 0.2, 0.25, 0.5, 0.6, 0.75, 1.0], dtype=torch.float64),
    )
    torch.testing.assert_close(
        union[1, :5, 0], torch.tensor([0.0, 0.5, 1.0, 0.5, 0.0], dtype=torch.float64)
    )

    padded = torch.cat((positions, positions[:, -1:].expand(-1, 4, -1)), dim=1)
    padded_dt = torch.tensor([[0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]]).expand(2, -1)
    padded_distance = resample_with_distance(padded, 5, device="cpu", backend="torch")
    padded_union, padded_lengths = _arrival_validation_grid(
        padded, padded_distance, dt=padded_dt
    )
    torch.testing.assert_close(padded_lengths, lengths)
    for row, length in enumerate(lengths.tolist()):
        torch.testing.assert_close(padded_union[row, :length], union[row, :length])


def _timed_plan_result(
    positions: torch.Tensor,
    *,
    success: bool | torch.Tensor,
) -> PlanResult:
    """Build a synthetic plan with explicit benchmark timing."""
    dt = torch.zeros(positions.shape[:2], device=positions.device)
    if positions.shape[1] > 1:
        dt[:, 1:] = 0.025
    return PlanResult(
        success=success,
        positions=positions,
        dt=dt,
    )


class _DynamicLimitRobot(_MetricRobot):
    """FR3-like stub whose slowest joint bounds velocity at 2.62 rad/s."""

    qvel_limit = 2.62


def _dynamic_outcomes(positions: torch.Tensor | None = None, **overrides):
    """Validate a synthetic path against the configured dynamic limits."""
    case, default_positions = _valid_motion_case_and_positions()
    return compute_case_outcomes(
        _timed_plan_result(
            default_positions if positions is None else positions, success=True
        ),
        case,
        _DynamicLimitRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
        joint_limit_tolerance_rad=1.0e-5,
        **overrides,
    )


def _decelerating_path() -> torch.Tensor:
    """Return a three-sample path that stops, so acceleration is non-zero."""
    positions = torch.zeros(1, 3, 7)
    positions[0, 1, 0] = 0.1
    positions[0, 2, 0] = 0.1
    return positions


def test_velocity_violation_fails_motion_valid_and_reports_utilization():
    # 0.1 rad over 0.025 s is 4 rad/s, which exceeds the 2.62 rad/s joint limit.
    outcome = _dynamic_outcomes()[0]
    assert outcome.ordered_waypoints_reached is True
    assert outcome.joint_limit_violation is False
    assert outcome.velocity_limit_violation is True
    assert outcome.max_joint_velocity_rad_s == pytest.approx(4.0)
    assert outcome.velocity_utilization == pytest.approx(4.0 / 2.62)
    assert outcome.dynamic_limits_satisfied is False
    assert outcome.motion_valid is False
    assert outcome.failure_code == "dynamic_limit_violation"


def test_unset_acceleration_and_jerk_limits_report_not_applicable():
    outcome = _dynamic_outcomes(_decelerating_path())[0]
    # 4 rad/s to rest within one 0.025 s step.
    assert outcome.max_joint_acceleration_rad_s2 == pytest.approx(160.0)
    assert outcome.acceleration_utilization is None
    assert outcome.acceleration_limit_violation is None
    assert outcome.jerk_utilization is None
    assert outcome.jerk_limit_violation is None


def test_dynamics_are_not_smoothed_across_a_reversing_path():
    # A path that reverses every step: each step moves 4 rad/s and the rate
    # flips by 8 rad/s per step. A central difference averages adjacent steps
    # and would read this path as nearly at rest.
    positions = torch.zeros(1, 6, 7)
    positions[0, 1::2, 0] = 0.1
    outcome = _dynamic_outcomes(positions)[0]
    assert outcome.max_joint_velocity_rad_s == pytest.approx(4.0)
    assert outcome.max_joint_acceleration_rad_s2 == pytest.approx(320.0)
    assert outcome.max_joint_jerk_rad_s3 == pytest.approx(25600.0)


def test_jerk_uses_the_effective_spacing_for_unequal_intervals():
    times = torch.tensor([0.0, 1.0, 3.0, 4.0], dtype=torch.float64)
    positions = (0.001 * times.pow(3)).unsqueeze(-1)
    dt = torch.tensor([0.0, 1.0, 2.0, 1.0], dtype=torch.float64)

    _, _, jerk = _trajectory_derivatives(positions, dt)

    assert jerk.item() == pytest.approx(0.006)


def test_zero_interval_duplicates_do_not_change_the_dynamics():
    # A junction sample repeated at zero elapsed time adds no motion.
    case, _ = _valid_motion_case_and_positions()
    positions = torch.zeros(1, 4, 7)
    positions[0, 1:, 0] = 0.1
    positions[0, 3, 0] = 0.2
    dt = torch.tensor([[0.0, 0.025, 0.0, 0.025]])
    outcome = compute_case_outcomes(
        PlanResult(success=True, positions=positions, dt=dt),
        case,
        _DynamicLimitRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
        joint_limit_tolerance_rad=1.0e-5,
    )[0]
    assert outcome.max_joint_velocity_rad_s == pytest.approx(4.0)
    assert outcome.max_joint_acceleration_rad_s2 == pytest.approx(0.0)


def test_a_two_sample_path_does_not_report_a_measured_acceleration():
    # One step resolves a velocity but no change in it. Reporting zero would
    # certify an acceleration limit the samples cannot speak to.
    outcome = _dynamic_outcomes(joint_acceleration_limit_rad_s2=1.0)[0]
    assert outcome.max_joint_velocity_rad_s == pytest.approx(4.0)
    assert outcome.max_joint_acceleration_rad_s2 is None
    assert outcome.acceleration_limit_violation is None


def test_configured_acceleration_limit_is_enforced_per_joint():
    path = _decelerating_path()
    generous = _dynamic_outcomes(path, joint_acceleration_limit_rad_s2=1.0e6)[0]
    assert generous.acceleration_limit_violation is False
    strict = _dynamic_outcomes(path, joint_acceleration_limit_rad_s2=[1.0e-3] * 7)[0]
    assert strict.acceleration_limit_violation is True
    assert strict.dynamic_limits_satisfied is False


def test_dynamic_limits_stay_satisfied_within_configured_limits():
    case, _ = _valid_motion_case_and_positions()
    # Long enough for every derivative up to jerk to be measured.
    positions = torch.zeros(1, 4, 7)
    positions[0, :, 0] = torch.linspace(0.0, 0.1, 4)
    outcome = compute_case_outcomes(
        _timed_plan_result(positions, success=True),
        case,
        _MetricRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
        joint_limit_tolerance_rad=1.0e-5,
        joint_acceleration_limit_rad_s2=1.0e6,
        joint_jerk_limit_rad_s3=1.0e9,
    )[0]
    assert outcome.dynamic_limits_satisfied is True
    assert outcome.motion_valid is True
    assert outcome.failure_code is None


def _dynamic_trial(outcomes) -> TrialRecord:
    """Wrap outcomes in a measured trial for aggregation assertions."""
    return TrialRecord(
        suite_version="test_v1",
        track="free-space-common",
        scenario_id="reach",
        case_id="case-1",
        algorithm_id="curobo",
        algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
        model_revision="curobo-v2",
        planner_config_hash="abc",
        seed=11,
        repeat=0,
        batch_size=1,
        waypoint_count=1,
        path_shape="direct",
        start_state_bin="nominal",
        phase=TrialPhase.MEASURED,
        cost_time_ms=10.0,
        outcomes=outcomes,
    )


def _json_round_tripped_outcomes(trial: TrialRecord) -> tuple[CaseOutcome, ...]:
    """Rebuild outcomes after the strict-JSON artifact boundary."""
    payload = json.loads(json.dumps(trial.to_dict(), allow_nan=False))
    outcomes = []
    for row in payload["outcomes"]:
        row.pop("end_to_end_success")
        outcomes.append(CaseOutcome(**row))
    return tuple(outcomes)


def test_motion_across_a_zero_interval_is_an_unbounded_velocity_violation(tmp_path):
    from embodichain.extensions.benchmarks.motion_generation.artifacts import (
        TrialJsonlWriter,
        write_json,
    )

    case, positions = _valid_motion_case_and_positions()
    dt = torch.zeros(positions.shape[:2], device=positions.device)
    outcome = compute_case_outcomes(
        PlanResult(success=True, positions=positions, dt=dt),
        case,
        _DynamicLimitRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
        joint_limit_tolerance_rad=1.0e-5,
    )[0]
    assert outcome.velocity_limit_violation is True
    assert outcome.max_joint_velocity_rad_s == math.inf
    assert outcome.dynamic_measurement_status == "unbounded"
    assert outcome.dynamic_limits_satisfied is False
    assert outcome.failure_code == "dynamic_limit_violation"

    raw_path = tmp_path / "trials.jsonl"
    TrialJsonlWriter(raw_path).append(_dynamic_trial((outcome,)))
    raw = json.loads(
        raw_path.read_text(),
        parse_constant=lambda value: pytest.fail(f"non-standard JSON: {value}"),
    )
    assert raw["outcomes"][0]["max_joint_velocity_rad_s"] is None
    assert raw["outcomes"][0]["dynamic_measurement_status"] == "unbounded"
    assert raw["outcomes"][0]["velocity_limit_violation"] is True

    aggregate_path = write_json(
        tmp_path / "aggregate.json",
        {
            "max_joint_velocity_rad_s": math.inf,
            "velocity_limit_violation": True,
            "dynamic_measurement_status": "unbounded",
        },
    )
    aggregate = json.loads(
        aggregate_path.read_text(),
        parse_constant=lambda value: pytest.fail(f"non-standard JSON: {value}"),
    )
    assert aggregate == {
        "max_joint_velocity_rad_s": None,
        "velocity_limit_violation": True,
        "dynamic_measurement_status": "unbounded",
    }


class _PlaceholderLimitRobot(_MetricRobot):
    """Backend that reports the float32 maximum instead of a real limit."""

    qvel_limit = float(torch.finfo(torch.float32).max)


def test_placeholder_velocity_limit_leaves_a_zero_interval_move_unjudged():
    # With no velocity limit configured anywhere, an unbounded velocity has
    # nothing to violate; it is reported as a peak, not as a failed check.
    case, positions = _valid_motion_case_and_positions()
    dt = torch.zeros(positions.shape[:2], device=positions.device)
    outcome = compute_case_outcomes(
        PlanResult(success=True, positions=positions, dt=dt),
        case,
        _PlaceholderLimitRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
        joint_limit_tolerance_rad=1.0e-5,
    )[0]
    assert outcome.max_joint_velocity_rad_s == math.inf
    assert outcome.velocity_utilization is None
    assert outcome.velocity_limit_violation is None
    assert outcome.dynamic_limits_satisfied is None


def test_placeholder_asset_velocity_limit_reads_as_not_applicable():
    # A backend that does not carry the URDF's limits reports float32 max.
    # Treating that as a limit would make every velocity check pass.
    case, positions = _valid_motion_case_and_positions()
    outcome = compute_case_outcomes(
        _timed_plan_result(positions, success=True),
        case,
        _PlaceholderLimitRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
        joint_limit_tolerance_rad=1.0e-5,
    )[0]
    assert outcome.max_joint_velocity_rad_s == pytest.approx(4.0)
    assert outcome.velocity_utilization is None
    assert outcome.velocity_limit_violation is None


def test_suite_stated_velocity_limit_overrides_a_placeholder_asset():
    case, positions = _valid_motion_case_and_positions()
    outcome = compute_case_outcomes(
        _timed_plan_result(positions, success=True),
        case,
        _PlaceholderLimitRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
        joint_limit_tolerance_rad=1.0e-5,
        joint_velocity_limit_rad_s=[2.62] * 7,
    )[0]
    assert outcome.velocity_utilization == pytest.approx(4.0 / 2.62)
    assert outcome.velocity_limit_violation is True


def _model_spec(
    joints=7,
    capacity=12,
    modalities=("joint", "position", "orientation", "pose"),
    batch_size_range=(1, 8),
):
    from embodichain.learning.inference.neural_planning import NeuralModelSpec

    return NeuralModelSpec(
        identity="a" * 64,
        joint_names=tuple(f"joint{i}" for i in range(joints)),
        lower=(-2.0,) * joints,
        upper=(2.0,) * joints,
        reference_link="base",
        reference_offset=(0, 0, 0, 0, 0, 0, 1),
        tcp_link="tool",
        tcp_offset=(0, 0, 0, 0, 0, 0, 1),
        modalities=modalities,
        window_capacity=1,
        goal_capacity=capacity,
        batch_size_range=batch_size_range,
    )


def _nmg_adapter(**config):
    """Build an NMG adapter against a stub context, without loading a policy."""
    from embodichain.extensions.benchmarks.motion_generation.config import (
        PlannerSpecCfg,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.base import (
        PlannerContext,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.nmg_onnx import (
        NmgOnnxAdapter,
    )

    robot = Mock(device=torch.device("cpu"))
    robot.get_qvel_limits = Mock(
        return_value=torch.tensor([[2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26]])
    )
    if config.pop("placeholder_velocity", False):
        robot.get_qvel_limits = Mock(
            return_value=torch.full((1, 7), float(torch.finfo(torch.float32).max))
        )
    context = PlannerContext(
        robot=robot,
        control_part="arm",
        device=torch.device("cpu"),
        sample_interval=40,
        joint_velocity_limit_rad_s=config.pop("velocity_limit", None),
        joint_acceleration_limit_rad_s2=config.pop("acceleration_limit", 10.0),
    )
    preflight = config.pop("preflight", True)
    config.setdefault(
        "provider_config", {"bundle_path": "/fixture/bundle", "format": "weights"}
    )
    spec = PlannerSpecCfg(
        id="nmg", adapter="nmg_onnx", role="candidate", enabled=True, config=config
    )
    adapter = NmgOnnxAdapter(spec, context)
    if preflight:
        adapter._provider_preflight = (_model_spec(), None)
    return adapter


def test_nmg_rows_declare_timing_by_whether_they_retime():
    assert _nmg_adapter().timing_is_solved is False
    assert _nmg_adapter(retime=True).timing_is_solved is True


def test_nmg_build_uses_the_adapters_motion_policy_planner(monkeypatch):
    from embodichain.extensions.benchmarks.motion_generation.planners import nmg_onnx

    class CustomAdapter(nmg_onnx.NmgOnnxAdapter):
        @property
        def motion_policy_planner(self) -> str:
            return "custom_neural"

    base = _nmg_adapter()
    adapter = CustomAdapter(base.spec, base.context)
    monkeypatch.setattr(adapter, "availability", lambda: (True, None))
    generator = Mock()
    monkeypatch.setattr(nmg_onnx, "MotionGenerator", generator)
    adapter.build()
    cfg = generator.call_args.args[0].planner_cfg
    assert cfg.planner_type == "custom_neural"
    assert cfg.provider_config["trajectory"]["constraints"] is None


def test_nmg_retimes_against_the_same_limits_the_metrics_check():
    # A self-assigned limit would make a satisfied result meaningless, so the
    # adapter reads velocity from the asset and acceleration from the protocol
    # -- the two sources compute_case_outcomes validates against.
    constraints = _nmg_adapter(retime=True)._retiming_constraints()
    assert constraints["velocity"] == pytest.approx(
        [2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26]
    )
    assert constraints["acceleration"] == pytest.approx([10.0] * 7)


def test_nmg_retiming_refuses_a_placeholder_velocity_limit():
    # Retiming against float32 max would leave velocity unconstrained while
    # reporting the row as limit-respecting.
    adapter = _nmg_adapter(retime=True, placeholder_velocity=True)
    with pytest.raises(ValueError, match="[Nn]o usable joint velocity limit"):
        adapter._retiming_constraints()

    stated = _nmg_adapter(
        retime=True, placeholder_velocity=True, velocity_limit=[2.62] * 7
    )
    assert stated._retiming_constraints()["velocity"] == pytest.approx([2.62] * 7)


def test_nmg_retiming_uses_the_strictest_velocity_limit_across_environments():
    # Planning and metrics share the conservative limit for the whole batch.
    adapter = _nmg_adapter(retime=True)
    differing = torch.tensor([[2.62] * 7, [1.0] * 7])
    adapter.context.robot.get_qvel_limits = Mock(return_value=differing)
    assert adapter._retiming_constraints()["velocity"] == pytest.approx([1.0] * 7)

    shared = _nmg_adapter(retime=True)
    shared.context.robot.get_qvel_limits = Mock(
        return_value=torch.tensor([[2.62] * 7, [2.62] * 7])
    )
    assert shared._retiming_constraints()["velocity"] == pytest.approx([2.62] * 7)

    # A suite budget cannot loosen a valid cap in any environment.
    stated = _nmg_adapter(retime=True, velocity_limit=[2.0] * 7)
    stated.context.robot.get_qvel_limits = Mock(return_value=differing)
    assert stated._retiming_constraints()["velocity"] == pytest.approx([1.0] * 7)


def test_nmg_retiming_requires_a_suite_acceleration_limit():
    adapter = _nmg_adapter(retime=True, acceleration_limit=None)
    with pytest.raises(ValueError, match="joint_acceleration_limit_rad_s2"):
        adapter._retiming_constraints()


def test_nmg_cli_overrides_reach_every_nmg_row():
    # A checkpoint supplied on the command line must reach the paired row too;
    # otherwise its availability check skips it and no comparison runs.
    suite = load_suite("motion_panda_free_space_smoke")
    _apply_overrides(
        suite, nmg_bundle_path="/tmp/bundle", nmg_format="pt2", nmg_pos_eps=0.02
    )
    rows = {
        spec.id: (
            spec.config["provider_config"]["bundle_path"],
            spec.config["provider_config"]["task_config"]["position_tolerance_m"],
        )
        for spec in suite.planners
        if spec.adapter == "nmg_onnx"
    }
    assert set(rows) == {"nmg", "nmg_retimed"}
    assert rows["nmg"] == rows["nmg_retimed"] == ("/tmp/bundle", 0.02)


@pytest.mark.parametrize(
    "suite_name", ["motion_panda_free_space_coverage", "motion_panda_free_space_smoke"]
)
def test_free_space_suites_pair_a_nominal_and_a_retimed_nmg_row(suite_name):
    suite = load_suite(suite_name)
    rows = {
        spec.id: bool(spec.config.get("retime", False))
        for spec in suite.planners
        if spec.adapter == "nmg_onnx"
    }
    assert rows == {"nmg": False, "nmg_retimed": True}
    # The paired arm must not diverge from the baseline anywhere else, or the
    # comparison would measure the configuration difference too.
    specs = {spec.id: dict(spec.config) for spec in suite.planners if spec.id in rows}
    baseline = specs["nmg"]
    retimed = {k: v for k, v in specs["nmg_retimed"].items() if k != "retime"}
    assert retimed == baseline


def test_hold_padded_batch_row_still_evaluates():
    # A batched planner pads a short row by repeating its final pose at a zero
    # interval. Differentiating straight through that hold steps the velocity
    # across zero elapsed time, which the next stage rejects outright.
    case = _case()
    case.target_waypoints[0, 0, 0, 3] = 0.1
    positions = torch.zeros(1, 4, 7)
    positions[0, 1:, 0] = 0.1
    dt = torch.tensor([[0.0, 0.025, 0.0, 0.0]])
    outcome = compute_case_outcomes(
        PlanResult(success=True, positions=positions, dt=dt),
        case,
        _DynamicLimitRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
        joint_limit_tolerance_rad=1.0e-5,
    )[0]
    assert outcome.max_joint_velocity_rad_s == pytest.approx(4.0)
    assert outcome.velocity_limit_violation is True


def test_nominal_timing_reports_dynamics_without_deciding_validity():
    # The same trajectory, judged under a clock the planner solved and under
    # one it merely assumed.
    solved = _dynamic_outcomes()[0]
    nominal = _dynamic_outcomes(timing_is_solved=False)[0]

    # Diagnostics describe the reported timing either way.
    for outcome in (solved, nominal):
        assert outcome.max_joint_velocity_rad_s == pytest.approx(4.0)
        assert outcome.velocity_utilization == pytest.approx(4.0 / 2.62)
        assert outcome.velocity_limit_violation is True

    # Only a solved clock produces a verdict that can fail the trajectory.
    assert solved.dynamic_limits_satisfied is False
    assert solved.motion_valid is False
    assert solved.failure_code == "dynamic_limit_violation"
    assert nominal.dynamic_limits_satisfied is None
    assert nominal.motion_valid is True
    assert nominal.failure_code is None


def test_nominal_timing_planner_reports_no_comparable_duration():
    case = _case()
    metadata = [
        PlannerMetadata(
            algorithm_id="nmg",
            algorithm_role=AlgorithmRole.CANDIDATE,
            adapter="nmg_onnx",
            config_hash="abc",
            capabilities=frozenset({"eef_waypoint"}),
            timing_is_solved=False,
        )
    ]
    trial = replace(
        _dynamic_trial((_outcome(),)),
        algorithm_id="nmg",
        algorithm_role=AlgorithmRole.CANDIDATE,
        trajectory_duration_s=1.5,
    )
    row = aggregate_results(
        [trial],
        metadata,
        [case],
        measured_trials=1,
        track_scenarios={case.track: "free_space"},
    )["motion_planning_time_and_memory"][0]
    assert row["timing_is_solved"] is False
    assert row["trajectory_duration_s"] is None


def test_unset_dynamic_limit_aggregates_to_none_not_a_zero_violation_rate():
    case = _case()
    metadata = [
        PlannerMetadata(
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            adapter="curobo",
            config_hash="abc",
            capabilities=frozenset({"eef_waypoint"}),
        )
    ]
    trial = _dynamic_trial(
        (
            replace(
                _outcome(),
                velocity_limit_violation=True,
                acceleration_limit_violation=None,
            ),
        )
    )
    row = aggregate_results(
        [trial],
        metadata,
        [case],
        measured_trials=1,
        track_scenarios={case.track: "free_space"},
    )["motion_planning_success_and_metrics"][0]
    assert row["velocity_violation_rate"] == pytest.approx(1.0)
    # An unconfigured acceleration limit must not read as a clean result.
    assert row["acceleration_violation_rate"] is None
    assert row["jerk_violation_rate"] is None


def test_an_unbounded_peak_is_not_averaged_away():
    case = _case()
    metadata = [
        PlannerMetadata(
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            adapter="curobo",
            config_hash="abc",
            capabilities=frozenset({"eef_waypoint"}),
            timing_is_solved=True,
        )
    ]
    trial = _dynamic_trial(
        (
            replace(
                _outcome(),
                max_joint_velocity_rad_s=2.0,
                velocity_utilization=0.5,
                dynamic_measurement_status="finite",
            ),
            replace(
                _outcome(),
                max_joint_velocity_rad_s=math.inf,
                velocity_utilization=math.inf,
                velocity_limit_violation=True,
                dynamic_measurement_status="unbounded",
            ),
        )
    )
    round_tripped = replace(trial, outcomes=_json_round_tripped_outcomes(trial))
    for record in (trial, round_tripped):
        row = aggregate_results(
            [record],
            metadata,
            [case],
            measured_trials=1,
            track_scenarios={case.track: "free_space"},
        )["motion_planning_success_and_metrics"][0]
        assert row["max_joint_velocity_rad_s"] == math.inf
        assert row["velocity_utilization"] == math.inf
        assert row["dynamic_measurement_status"] == "unbounded"


def test_json_round_trip_keeps_unbounded_peak_without_a_configured_limit():
    case = _case()
    metadata = [
        PlannerMetadata(
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            adapter="curobo",
            config_hash="abc",
            capabilities=frozenset({"eef_waypoint"}),
            timing_is_solved=True,
        )
    ]
    trial = _dynamic_trial(
        (
            replace(
                _outcome(),
                max_joint_velocity_rad_s=math.inf,
                velocity_utilization=None,
                velocity_limit_violation=None,
                dynamic_measurement_status="unbounded",
            ),
        )
    )
    round_tripped = replace(trial, outcomes=_json_round_tripped_outcomes(trial))

    row = aggregate_results(
        [round_tripped],
        metadata,
        [case],
        measured_trials=1,
        track_scenarios={case.track: "free_space"},
    )["motion_planning_success_and_metrics"][0]

    assert row["max_joint_velocity_rad_s"] == math.inf
    assert row["velocity_utilization"] is None
    assert row["velocity_violation_rate"] is None
    assert row["dynamic_measurement_status"] == "unbounded"


@pytest.mark.parametrize("tolerance", [math.nan, math.inf, -0.1])
def test_dynamic_limit_tolerance_must_be_finite_and_non_negative(tolerance):
    suite = load_suite("motion_panda_free_space_smoke")
    suite.protocol.dynamic_limit_tolerance = tolerance

    with pytest.raises(ValueError, match="dynamic_limit_tolerance"):
        suite.validate_benchmark()


def test_only_planners_that_solve_timing_declare_it():
    from embodichain.extensions.benchmarks.motion_generation.planners.base import (
        PlannerAdapter,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.curobo import (
        CuroboAdapter,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.ik_interpolate import (
        IkInterpolateAdapter,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.toppra import (
        ToppraAdapter,
    )

    # An adapter that declares nothing is not judged on an unsolved clock.
    assert PlannerAdapter.timing_is_solved is False
    assert CuroboAdapter.timing_is_solved is True
    assert ToppraAdapter.timing_is_solved is True
    # Assigns a constant interval that no limit informs.
    assert IkInterpolateAdapter.timing_is_solved is False
    # NMG depends on its row: nominal unless `retime` solves the timing.
    assert _nmg_adapter().timing_is_solved is False
    assert _nmg_adapter(retime=True).timing_is_solved is True


def test_motion_valid_ignores_planner_reported_failure_in_outcomes_and_aggregates():
    case, positions = _valid_motion_case_and_positions()
    outcomes = compute_case_outcomes(
        _timed_plan_result(positions, success=False),
        case,
        _MetricRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
        joint_limit_tolerance_rad=1.0e-5,
    )
    assert outcomes[0].planning_success is False
    assert outcomes[0].motion_valid is True
    assert outcomes[0].failure_code is None
    assert outcomes[0].planner_failure_code == "planner_reported_failure"

    metadata = [
        PlannerMetadata(
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            adapter="curobo",
            config_hash="abc",
            capabilities=frozenset({"eef_waypoint"}),
        )
    ]
    measured = TrialRecord(
        suite_version="test_v1",
        track="free-space-common",
        scenario_id="reach",
        case_id="case-1",
        algorithm_id="curobo",
        algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
        model_revision="curobo-v2",
        planner_config_hash="abc",
        seed=11,
        repeat=0,
        batch_size=1,
        waypoint_count=1,
        path_shape="direct",
        start_state_bin="nominal",
        phase=TrialPhase.MEASURED,
        cost_time_ms=10.0,
        outcomes=outcomes,
    )
    row = aggregate_results(
        [measured],
        metadata,
        [case],
        measured_trials=1,
        track_scenarios={case.track: "free_space"},
    )["motion_planning_success_and_metrics"][0]
    assert row["success_rate"] == pytest.approx(1.0)
    assert row["planning_success_rate"] == pytest.approx(0.0)
    assert row["top_failure"] is None


def test_joint_motion_validity_does_not_require_cartesian_waypoint_accuracy():
    case = _case()
    case.target_waypoints[0, 0, 0, 3] = 0.1
    case.reference_qpos[0, 0, 0] = 0.1
    case.case_parameters.update(
        {
            "motion_validity": "ordered_joint_waypoints",
            "joint_threshold_rad": 0.02,
        }
    )
    positions = torch.zeros(1, 2, 7)
    positions[0, 1, 0] = 0.085

    outcomes = compute_case_outcomes(
        _timed_plan_result(positions, success=True),
        case,
        _MetricRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=0.001,
        rotation_threshold_rad=0.001,
        joint_limit_tolerance_rad=1.0e-5,
    )

    assert outcomes[0].ordered_waypoints_reached is True
    assert outcomes[0].motion_valid is True
    assert outcomes[0].completed_waypoint_ratio == pytest.approx(1.0)
    assert outcomes[0].final_translation_err_mm == pytest.approx(15.0)
    assert outcomes[0].waypoint_translation_err_mm_mean is None


def test_missing_positions_and_joint_limit_violation_fail_motion_valid():
    case = _case()
    missing = compute_case_outcomes(
        PlanResult(success=True, positions=None),
        case,
        _MetricRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
        joint_limit_tolerance_rad=1.0e-5,
    )
    assert missing[0].motion_valid is False
    assert missing[0].failure_code == "non_finite_trajectory"

    # Reach the waypoint at x=2 while joint 0 is outside [-1, 1].
    case.target_waypoints[0, 0, 0, 3] = 2.0
    positions = torch.zeros(1, 2, 7)
    positions[0, -1, 0] = 2.0
    violated = compute_case_outcomes(
        _timed_plan_result(positions, success=True),
        case,
        _MetricRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
        joint_limit_tolerance_rad=1.0e-5,
    )
    assert violated[0].ordered_waypoints_reached is True
    assert violated[0].joint_limit_violation is True
    assert violated[0].motion_valid is False
    assert violated[0].failure_code == "joint_limit_violation"


@pytest.mark.parametrize("point_count", [1, 2])
@pytest.mark.parametrize("invalid", [math.nan, math.inf])
def test_validation_resampling_isolates_non_finite_batch_rows(
    point_count: int, invalid: float
) -> None:
    case = replace(
        _case(),
        batch_size=2,
        start_qpos=torch.zeros(2, 7),
        target_waypoints=torch.eye(4).repeat(2, 1, 1, 1),
        reference_qpos=torch.zeros(2, 1, 7),
    )
    positions = torch.zeros(2, point_count, 7, dtype=torch.float64)
    positions[1, -1, 0] = invalid
    original = positions.clone()

    outcomes = compute_case_outcomes(
        _timed_plan_result(positions, success=True),
        case,
        _MetricRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
        joint_limit_tolerance_rad=1.0e-5,
    )

    assert outcomes[0].geometry_valid is True
    assert outcomes[1].finite is False
    assert outcomes[1].failure_code == "non_finite_trajectory"
    torch.testing.assert_close(positions, original, equal_nan=True)


def test_non_finite_trajectory_skips_joint_limit_metrics():
    case = _case()
    positions = torch.zeros(1, 2, 7)
    positions[0, 1, 0] = float("inf")
    outcomes = compute_case_outcomes(
        _timed_plan_result(positions, success=True),
        case,
        _MetricRobot(),
        "arm",
        validation_samples=8,
        position_threshold_m=1.0e-4,
        rotation_threshold_rad=1.0e-4,
        joint_limit_tolerance_rad=1.0e-5,
    )

    assert outcomes[0].finite is False
    assert outcomes[0].failure_code == "non_finite_trajectory"
    assert outcomes[0].joint_limit_violation is False
    assert outcomes[0].max_normalized_joint_violation is None
    assert outcomes[0].motion_valid is False


def test_nmg_precision_and_external_accuracy_are_independently_configurable():
    suite = load_suite("motion_panda_free_space_smoke")
    _apply_overrides(
        suite,
        position_threshold_m=0.02,
        rotation_threshold_rad=0.10,
        nmg_pos_eps=0.03,
        nmg_rot_eps=0.20,
    )
    nmg = next(spec for spec in suite.planners if spec.id == "nmg")

    assert suite.protocol.position_threshold_m == pytest.approx(0.02)
    assert suite.protocol.rotation_threshold_rad == pytest.approx(0.10)
    assert nmg.config["provider_config"]["task_config"][
        "position_tolerance_m"
    ] == pytest.approx(0.03)
    assert nmg.config["provider_config"]["task_config"][
        "orientation_tolerance_rad"
    ] == pytest.approx(0.20)


def test_nmg_model_revision_is_the_verified_manifest_identity():
    adapter = _nmg_adapter()
    assert adapter.metadata.model_revision == "a" * 64


@pytest.mark.parametrize("format", ["weights", "pt2", "onnx"])
def test_nmg_provider_capabilities_control_case_selection_and_retiming(
    monkeypatch, format
):
    from embodichain.extensions.benchmarks.motion_generation.planners import nmg_onnx

    model = _model_spec(joints=6, capacity=12)
    provider = SimpleNamespace(model_spec=model, close=Mock())
    factory = Mock(return_value=provider)
    monkeypatch.setattr(nmg_onnx, "create_neural_provider", factory)
    generator = Mock(
        return_value=SimpleNamespace(planner=SimpleNamespace(model_spec=model))
    )
    monkeypatch.setattr(nmg_onnx, "MotionGenerator", generator)
    adapter = _nmg_adapter(
        preflight=False,
        retime=True,
        provider="fixture",
        provider_config={"bundle_path": "/fixture/bundle", "format": format},
    )
    adapter.context.robot.get_qvel_limits.return_value = torch.full((1, 6), 2.62)

    def case_with_waypoints(count):
        return replace(
            _case(),
            num_waypoints=count,
            start_qpos=torch.zeros(1, 6),
            target_waypoints=torch.eye(4).repeat(1, count, 1, 1),
            reference_qpos=torch.zeros(1, count, 6),
        )

    assert adapter.supports_case(case_with_waypoints(12)) == (True, None)
    supported, reason = adapter.supports_case(case_with_waypoints(13))
    assert (
        not supported and "at most 12" in reason and "not truncated or split" in reason
    )
    assert adapter.availability() == (True, None)
    adapter.build()
    factory.assert_called_once()
    assert factory.call_args.args[0] == "fixture"
    assert factory.call_args.args[1]["format"] == format
    assert factory.call_args.kwargs["device"] == torch.device("cpu")
    provider.close.assert_called_once()
    config = generator.call_args.args[0].planner_cfg
    assert config.provider == "fixture"
    assert config.provider_config["trajectory"]["constraints"][
        "velocity"
    ] == pytest.approx([2.62] * 6)
    assert "constraints" not in adapter.spec.config["provider_config"].get(
        "trajectory", {}
    )
    assert adapter.fixed_batch_size is None


def test_nmg_missing_provider_is_an_explicit_error(monkeypatch):
    from embodichain.extensions.benchmarks.motion_generation.planners import nmg_onnx

    monkeypatch.setattr(
        nmg_onnx,
        "create_neural_provider",
        Mock(side_effect=RuntimeError("provider package missing")),
    )
    adapter = _nmg_adapter(preflight=False)
    available, reason = adapter.availability()
    assert not available and "provider package missing" in reason
    with pytest.raises(RuntimeError, match="provider package missing"):
        adapter.build()


@pytest.mark.parametrize(
    "modality,supported",
    [("joint", True), ("pose", True), ("position", False), ("orientation", False)],
)
def test_nmg_case_support_uses_declared_provider_modalities(modality, supported):
    adapter = _nmg_adapter()
    adapter._provider_preflight = (_model_spec(modalities=("joint", "pose")), None)
    case = replace(
        _case(),
        case_parameters={
            "motion_validity": "ordered_constraint_waypoints",
            "constraint_modalities": [modality],
        },
    )
    actual, reason = adapter.supports_case(case)
    assert actual is supported
    assert (reason is None) is supported


def test_nmg_forwards_complete_horizon_configuration_without_per_case_truncation(
    monkeypatch,
):
    from embodichain.extensions.benchmarks.motion_generation.planners import nmg_onnx

    generator = Mock(
        return_value=SimpleNamespace(planner=SimpleNamespace(model_spec=_model_spec()))
    )
    monkeypatch.setattr(nmg_onnx, "MotionGenerator", generator)
    task = {"goal_capacity": 12, "steps_per_goal": 30}
    adapter = _nmg_adapter(
        provider_config={"bundle_path": "/fixture/bundle", "task_config": task}
    )
    adapter.build()
    assert (
        generator.call_args.args[0].planner_cfg.provider_config["task_config"] == task
    )
    assert not hasattr(nmg_onnx.NeuralPlanOptions(), "max_steps")


def test_nmg_joint_case_uses_joint_constraint_waypoints():
    from embodichain.extensions.benchmarks.motion_generation.config import (
        PlannerSpecCfg,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.base import (
        PlannerContext,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.nmg_onnx import (
        NmgOnnxAdapter,
    )

    adapter = NmgOnnxAdapter(
        PlannerSpecCfg(
            id="nmg",
            adapter="nmg_onnx",
            role="candidate",
            config={
                "provider_config": {
                    "bundle_path": "/fixture/bundle",
                    "task_config": {"goal_capacity": 5},
                }
            },
        ),
        PlannerContext(
            robot=Mock(),
            control_part="arm",
            device=torch.device("cpu"),
            sample_interval=1,
        ),
    )
    expected = Mock()
    adapter.motion_generator = Mock()
    adapter.motion_generator.generate.return_value = expected
    joint_targets = torch.tensor(
        [[[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], [0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]]]
    )
    joint_case = replace(
        _case(),
        num_waypoints=2,
        target_waypoints=torch.eye(4).reshape(1, 1, 4, 4).repeat(1, 2, 1, 1),
        reference_qpos=joint_targets,
        case_parameters={"motion_validity": "ordered_joint_waypoints"},
    )

    adapter._provider_preflight = (_model_spec(), None)
    supported, reason = adapter.supports_case(joint_case)
    result = adapter.plan(joint_case)

    assert supported is True
    assert reason is None
    assert result is expected
    targets = adapter.motion_generator.generate.call_args.args[0]
    assert [target.move_type for target in targets] == [
        MoveType.JOINT_MOVE,
        MoveType.JOINT_MOVE,
    ]
    assert targets[0].xpos is None
    assert targets[1].xpos is None
    assert torch.equal(targets[0].qpos, joint_targets[:, 0])
    assert torch.equal(targets[1].qpos, joint_targets[:, 1])


def _curobo_adapter():
    from embodichain.extensions.benchmarks.motion_generation.config import (
        PlannerSpecCfg,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.base import (
        PlannerContext,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.curobo import (
        CuroboAdapter,
    )

    adapter = CuroboAdapter(
        PlannerSpecCfg(
            id="curobo",
            adapter="curobo",
            role="primary_baseline",
        ),
        PlannerContext(
            robot=Mock(),
            control_part="arm",
            device=torch.device("cpu"),
            sample_interval=1,
        ),
    )
    adapter.motion_generator = Mock()
    return adapter


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({}, (0.005, 0.05)),
        (
            {"position_tolerance": 0.01, "orientation_tolerance": 0.09995833854135666},
            (0.01, 0.09995833854135666),
        ),
    ],
)
def test_curobo_adapter_forwards_convergence_settings(monkeypatch, settings, expected):
    from embodichain.extensions.benchmarks.motion_generation.planners import curobo

    adapter = _curobo_adapter()
    adapter.spec.config.update(settings)
    adapter.spec.config["use_runtime_tcp"] = bool(settings)
    adapter.context.robot.uid = "robot"
    monkeypatch.setattr(
        adapter,
        "_backend_motion_limits",
        lambda: {"max_velocity": [1.0], "max_acceleration": [2.0]},
    )
    generator = Mock()
    monkeypatch.setattr(curobo, "MotionGenerator", generator)

    adapter.build()

    cfg = generator.call_args.args[0].planner_cfg
    assert (cfg.position_tolerance, cfg.orientation_tolerance) == expected
    assert cfg.use_runtime_tcp is bool(settings)


def _joint_waypoint_case() -> tuple[BenchmarkCase, torch.Tensor]:
    joint_targets = torch.tensor(
        [[[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], [0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]]]
    )
    case = replace(
        _case(),
        num_waypoints=2,
        target_waypoints=torch.eye(4).reshape(1, 1, 4, 4).repeat(1, 2, 1, 1),
        reference_qpos=joint_targets,
        case_parameters={"motion_validity": "ordered_joint_waypoints"},
    )
    return case, joint_targets


def test_curobo_prepares_joint_backend_for_joint_waypoint_case():
    adapter = _curobo_adapter()
    case, _ = _joint_waypoint_case()

    adapter.prepare(case)

    adapter.motion_generator.planner.prepare_backend.assert_called_once_with(
        control_part="arm",
        batch_size=case.batch_size,
        move_type=MoveType.JOINT_MOVE,
    )


def test_curobo_prepares_every_required_planning_mode_once():
    adapter = _curobo_adapter()
    joint_case, _ = _joint_waypoint_case()
    cartesian_case = replace(
        _case(),
        case_parameters={"motion_validity": "ordered_cartesian_waypoints"},
    )
    duplicate_cartesian_case = replace(cartesian_case, case_id="cartesian-duplicate")

    metadata = adapter.prepare_cases(
        [cartesian_case, duplicate_cartesian_case, joint_case]
    )

    calls = adapter.motion_generator.planner.prepare_backend.call_args_list
    assert [call.kwargs["move_type"] for call in calls] == [
        MoveType.EEF_MOVE,
        MoveType.JOINT_MOVE,
    ]
    assert [call.kwargs["batch_size"] for call in calls] == [
        cartesian_case.batch_size,
        joint_case.batch_size,
    ]
    assert len(metadata["backends"]) == 2


def test_curobo_joint_case_uses_reference_joint_waypoints():
    adapter = _curobo_adapter()
    case, joint_targets = _joint_waypoint_case()
    expected = Mock()
    adapter.motion_generator.generate.return_value = expected

    result = adapter.plan(case)

    assert result is expected
    targets = adapter.motion_generator.generate.call_args.args[0]
    assert [target.move_type for target in targets] == [
        MoveType.JOINT_MOVE,
        MoveType.JOINT_MOVE,
    ]
    assert targets[0].xpos is None
    assert targets[1].xpos is None
    assert torch.equal(targets[0].qpos, joint_targets[:, 0])
    assert torch.equal(targets[1].qpos, joint_targets[:, 1])


def test_curobo_prepares_both_named_atomic_arms():
    adapter = _curobo_adapter()
    case = replace(
        _case(),
        case_parameters={
            "control_parts": {
                "source": {"motion": "left_arm", "grasp": "left_eef"},
                "destination": {"motion": "right_arm", "grasp": "right_eef"},
            }
        },
    )
    adapter.prepare_cases([case, replace(case, case_id="duplicate")])
    calls = adapter.motion_generator.planner.prepare_backend.call_args_list
    assert [call.kwargs["control_part"] for call in calls] == ["left_arm", "right_arm"]
    assert all(call.kwargs["move_type"] is MoveType.EEF_MOVE for call in calls)


def test_nmg_rejects_unknown_motion_validity():
    from embodichain.extensions.benchmarks.motion_generation.config import (
        PlannerSpecCfg,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.base import (
        PlannerContext,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.nmg_onnx import (
        NmgOnnxAdapter,
    )

    adapter = NmgOnnxAdapter(
        PlannerSpecCfg(
            id="nmg",
            adapter="nmg_onnx",
            role="candidate",
            config={
                "provider_config": {
                    "bundle_path": "/fixture/bundle",
                    "task_config": {"goal_capacity": 5},
                }
            },
        ),
        PlannerContext(
            robot=Mock(),
            control_part="arm",
            device=torch.device("cpu"),
            sample_interval=1,
        ),
    )
    unknown_case = replace(
        _case(),
        case_parameters={"motion_validity": "unknown_waypoint_space"},
    )

    supported, reason = adapter.supports_case(unknown_case)

    assert supported is False
    assert reason == "unsupported motion_validity mode 'unknown_waypoint_space'"
    adapter.motion_generator = Mock()
    with pytest.raises(ValueError, match="Unsupported motion_validity mode"):
        adapter.plan(unknown_case)


def test_seed_override_applies_to_atomic_tracks():
    suite = load_suite("atomic_franka_robotiq_randomized")

    _apply_overrides(suite, seeds=[104])

    assert suite.tracks[0].config["seeds"] == [104]
    assert suite.enabled_tracks()[0].config["seeds"] == [104]


def test_seed_override_adds_missing_atomic_track_seeds():
    suite = load_suite("atomic_franka_robotiq_randomized")
    atomic_track = suite.enabled_tracks()[0]
    atomic_track.config.pop("seeds", None)

    _apply_overrides(suite, seeds=[104])

    assert atomic_track.config["seeds"] == [104]


def test_free_space_overrides_reach_each_configured_track():
    from embodichain.extensions.benchmarks.motion_generation.config import SuiteCfg

    suite = SuiteCfg.from_dict(
        {
            "planners": [{"id": "baseline", "adapter": "ik_interpolate"}],
            "tracks": [
                {
                    "id": "small",
                    "scenario": "free_space",
                    "config": {
                        "batch_sizes": [1],
                        "path_shapes": ["direct"],
                    },
                },
                {
                    "id": "large",
                    "scenario": "free_space",
                    "config": {
                        "batch_sizes": [8],
                        "path_shapes": ["s_curve"],
                    },
                },
            ],
        }
    )

    _apply_overrides(suite, batch_sizes=[2], seeds=[104])

    assert [track.config["batch_sizes"] for track in suite.tracks] == [[2], [2]]
    assert [track.config["seeds"] for track in suite.tracks] == [[104], [104]]
    assert [track.config["path_shapes"] for track in suite.tracks] == [
        ["direct"],
        ["s_curve"],
    ]


@pytest.mark.parametrize("batch_size,unreachable_row", [(1, None), (8, None), (8, 7)])
def test_atomic_skill_antipodal_grasp_uses_standalone_generator(
    monkeypatch, batch_size, unreachable_row
):
    from contextlib import nullcontext
    from types import MethodType, SimpleNamespace

    from embodichain.extensions.benchmarks.motion_generation import _atomic_fixtures

    from embodichain.lab.sim.objects.robot import Robot

    vertices = torch.tensor(
        [[-0.025, -0.025, -0.025], [0.025, 0.025, 0.025]],
        dtype=torch.float32,
    )
    triangles = torch.tensor([[0, 1, 0]], dtype=torch.int64)
    entity = Mock(uid="atomic_cube")
    entity.get_vertices.return_value = [vertices]
    entity.get_triangles.return_value = [triangles]
    handle = Mock(object_id="cube", entity=entity)

    candidate = torch.eye(4)
    candidate[1, 1] = -1.0
    candidate[2, 2] = -1.0
    alternative = candidate.clone()
    alternative[0, 3] = 0.02
    generator = Mock()
    generator_factory = Mock(return_value=generator)
    monkeypatch.setattr(
        _atomic_fixtures,
        "create_parallel_jaw_grasp_pose_generator",
        generator_factory,
    )
    object_pose = torch.eye(4).repeat(batch_size, 1, 1)
    angles = torch.arange(batch_size) * 0.1
    object_pose[:, 0, 0] = angles.cos()
    object_pose[:, 0, 1] = -angles.sin()
    object_pose[:, 1, 0] = angles.sin()
    object_pose[:, 1, 1] = angles.cos()
    object_pose[:, 0, 3] = torch.arange(batch_size) * 0.1
    pools = []
    for row in range(batch_size):
        row_candidates = object_pose[row] @ torch.stack([candidate, alternative])
        if row == 1:
            row_candidates[1] = row_candidates[0].clone()
            row_candidates[1, :3, :2] *= -1  # A separately validated wrist roll.
        # Row-specific offsets cannot be reconstructed by copying row zero.
        row_candidates[:, 1, 3] += row * 0.001
        pools.append((row_candidates, torch.tensor([0.25, 0.5])))
    generator.validated_labels.ranked_world_poses.return_value = pools
    starts = torch.arange(batch_size).unsqueeze(1).expand(-1, 7) * 0.01
    calls = []

    def solve(*, target_xpos, qpos_seed, return_all_solutions):
        assert bool(torch.isfinite(qpos_seed).all())
        calls.append((target_xpos.clone(), qpos_seed.clone()))
        success = torch.ones(batch_size, dtype=torch.bool)
        solved = qpos_seed + 0.01
        if batch_size > 1:
            # Row one needs the half-turn: its original fails at the middle
            # waypoint and returns NaNs, while other rows must finish the chain.
            original_x = pools[1][0][0, :3, 0]
            if (
                torch.dot(target_xpos[1, :3, 0], original_x) > 0
                and abs(float(target_xpos[1, 2, 3])) < 0.001
            ):
                success[1] = False
                solved[1] = torch.nan
            # The final row needs the next candidate: its first grasp fails
            # only at the lift, after its first two waypoints have succeeded.
            if (
                torch.linalg.vector_norm(
                    target_xpos[-1, :2, 3] - object_pose[-1, :2, 3]
                )
                < 0.01
                and abs(float(target_xpos[-1, 2, 3]) - 0.16) < 0.001
            ):
                success[-1] = False
        if unreachable_row is not None:
            success[unreachable_row] = False
        return success, solved

    tcp = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.15],
        [0.0, 0.0, 0.0, 1.0],
    ]
    robot = SimpleNamespace(
        cfg=SimpleNamespace(solver_cfg={"arm": SimpleNamespace(tcp=tcp)}),
        device=torch.device("cpu"),
        _all_indices=torch.arange(batch_size),
        _solvers={"arm": SimpleNamespace(root_link_name="base", get_ik=solve)},
        get_link_pose=lambda **kwargs: torch.eye(4).repeat(
            len(kwargs["env_ids"]), 1, 1
        ),
    )
    # Keep the real row-count and environment selection boundary, mocking only
    # the native solver/scene. A shape-permissive Mock concealed the B8 bug.
    robot.compute_ik = MethodType(Robot.compute_ik, robot)
    scenario = AtomicSkillScenario()
    scenario.robot = robot
    expectation = (
        nullcontext()
        if unreachable_row is None
        else pytest.raises(RuntimeError, match=r"environment rows \[7\]")
    )
    with expectation:
        result = scenario.resolve_antipodal_grasp(
            handle,
            object_pose,
            torch.tensor([0.0, 0.0, -1.0]),
            seed=11,
            start_qpos=starts,
            pre_grasp_distance=0.15,
            lift_height=0.16,
            n_sample=321,
            max_candidates=8,
            alignment_max_angle_deg=10.0,
        )

    generator_factory.assert_called_once_with(
        n_sample=321,
        force_refresh=False,
        max_candidates=8,
        gripper_data=None,
        root_from_tcp=tcp,
    )
    call = generator.validated_labels.ranked_world_poses.call_args.kwargs
    assert torch.equal(call["mesh_vertices"], vertices)
    assert torch.equal(call["mesh_triangles"], triangles)
    if unreachable_row is not None:
        return
    expected = torch.stack([pool[0][0] for pool in pools])
    if batch_size > 1:
        expected[1] = pools[1][0][1]
        expected[-1] = pools[-1][0][1]
    torch.testing.assert_close(result, expected)
    assert len(calls) == (3 if batch_size == 1 else 6)
    # Every candidate starts from the original per-row seed. Accepted and
    # rejected rows remain isolated while the still-eligible row progresses.
    for index, (_pose, seed) in enumerate(calls[-3:]):
        torch.testing.assert_close(seed[-1], starts[-1] + index * 0.01)
    torch.testing.assert_close(calls[-2][0][-1], expected[-1])


@pytest.mark.parametrize("env_ids", [[3], [3, 1]])
def test_atomic_screen_selects_its_robot_environments(monkeypatch, env_ids):
    from types import MethodType, SimpleNamespace

    from embodichain.extensions.benchmarks.motion_generation import _atomic_fixtures

    from embodichain.lab.sim.objects.robot import Robot

    object_pose = torch.eye(4).repeat(len(env_ids), 1, 1)
    object_pose[:, 0, 3] = torch.tensor(env_ids) * 0.1
    candidates = object_pose.clone()
    candidates[:, 1, 1] = candidates[:, 2, 2] = -1.0
    generator = Mock()
    generator.validated_labels.ranked_world_poses.return_value = [
        (candidate.unsqueeze(0), torch.tensor([0.25])) for candidate in candidates
    ]
    monkeypatch.setattr(
        _atomic_fixtures,
        "create_parallel_jaw_grasp_pose_generator",
        lambda **kw: generator,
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
    selections = []
    solved = []

    def root_pose(*, env_ids, **kwargs):
        selections.append(list(env_ids))
        pose = torch.eye(4).repeat(len(env_ids), 1, 1)
        pose[:, 0, 3] = torch.as_tensor(env_ids) * 0.1
        return pose

    def solve(*, target_xpos, qpos_seed, **kwargs):
        solved.append(target_xpos.clone())
        return torch.ones(len(qpos_seed), dtype=torch.bool), qpos_seed.clone()

    tcp = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.15],
        [0.0, 0.0, 0.0, 1.0],
    ]
    robot = SimpleNamespace(
        cfg=SimpleNamespace(solver_cfg={"arm": SimpleNamespace(tcp=tcp)}),
        device=torch.device("cpu"),
        _all_indices=torch.arange(8),
        _solvers={"arm": SimpleNamespace(root_link_name="base", get_ik=solve)},
        get_link_pose=root_pose,
    )
    robot.compute_ik = MethodType(Robot.compute_ik, robot)
    scenario = AtomicSkillScenario()
    scenario.robot = robot
    result = scenario.screen_antipodal_grasp(
        Mock(object_id="cube"),
        object_pose,
        torch.tensor([0.0, 0.0, -1.0]),
        seed=11,
        start_qpos=torch.zeros(len(env_ids), 7),
        n_sample=321,
        max_candidates=8,
        alignment_max_angle_deg=10.0,
        waypoint_poses=lambda grasp: [grasp],
        env_ids=env_ids,
    )
    assert selections == [env_ids]
    torch.testing.assert_close(result, candidates)
    torch.testing.assert_close(solved[0][:, :3, 3], torch.zeros(len(env_ids), 3))


def test_atomic_skill_pickup_builds_engine_owned_endpoint_binding():
    robot = Mock()
    robot.device = torch.device("cpu")
    robot.dof = 8
    robot.control_parts = {"arm": object(), "hand": object()}
    robot.get_qpos.return_value = torch.zeros(1, 8)
    robot.get_qvel.return_value = torch.zeros(1, 8)
    robot.get_joint_ids.side_effect = lambda name: (
        list(range(7)) if name == "arm" else [7]
    )
    motion_generator = Mock(robot=robot, device=torch.device("cpu"))
    motion_generator.planner.cfg.planner_type = "stub"
    engine = AtomicSkillEngine(
        motion_generator,
        control_profiles={
            "hand": ControlPartCommandProfile.joint_positions(
                open=torch.zeros(1),
                grasp=torch.ones(1),
            )
        },
    )
    entity = Mock(uid="atomic_cube")
    scenario = AtomicSkillScenario()
    scenario.robot = robot
    scenario.control_part = "arm"
    scenario.end_effector_part = "hand"
    scenario._engine = engine
    scenario._objects["cube"] = Mock(object_id="cube", entity=entity)
    poses = torch.eye(4).reshape(1, 1, 4, 4).repeat(1, 3, 1, 1)
    case = BenchmarkCase(
        suite_version="test_v1",
        track="atomic-skill",
        scenario_id="pick_up",
        case_id="atomic-skill:pick_up:cube:s11",
        seed=11,
        batch_size=1,
        num_waypoints=3,
        path_shape="approach_grasp_lift",
        start_state_bin="pre_pick",
        start_qpos=torch.zeros(1, 7),
        target_waypoints=poses,
        reference_qpos=torch.zeros(1, 3, 7),
        skill_id="pick_up",
        object_id="cube",
        case_parameters={
            "sample_count": 12,
            "approach_direction": [0.0, 0.0, -1.0],
            "pre_grasp_distance_m": 0.15,
            "lift_height_m": 0.16,
            "hand_interp_steps": 4,
        },
    )

    invocation = create_atomic_skill_provider("pick_up").build_invocation(
        scenario,
        case,
        Mock(motion_policy_planner="curobo"),
    )

    assert isinstance(invocation.goal, GraspGoal)
    assert invocation.goal.semantics.entity_id == "atomic_cube"
    assert invocation.binding.owner_id == engine.binding_owner_id
    assert set(invocation.binding.endpoint_keys) == {
        ("primary", "motion"),
        ("primary", "grasp"),
    }


def test_atomic_skill_prepare_planner_registers_benchmark_objects_in_scene():
    robot = Mock()
    robot.device = torch.device("cpu")
    robot.dof = 7
    robot.control_parts = {"arm": object()}
    robot.get_qpos.return_value = torch.zeros(1, 7)
    robot.get_qvel.return_value = torch.zeros(1, 7)
    motion_generator = Mock(robot=robot, device=torch.device("cpu"))
    motion_generator.planner.cfg.planner_type = "stub"
    adapter = Mock()
    adapter.require_motion_generator.return_value = motion_generator

    object_pose = torch.eye(4).unsqueeze(0)
    entity = Mock(uid="atomic_cube")
    entity.get_local_pose.return_value = object_pose
    scenario = AtomicSkillScenario()
    scenario._objects["cube"] = Mock(object_id="cube", entity=entity)

    scenario.prepare_planner(adapter, Mock())

    scene = scenario.require_engine().initial_context().scene
    assert tuple(scene.entities) == ("atomic_cube",)
    assert torch.equal(scene.entities["atomic_cube"].pose, object_pose)


def test_atomic_skill_prepare_planner_installs_slide_grasp_service():
    robot = Mock()
    robot.device = torch.device("cpu")
    robot.dof = 8
    robot.control_parts = {"arm": object(), "hand": object()}
    robot.get_qpos.return_value = torch.zeros(1, 8)
    robot.get_qvel.return_value = torch.zeros(1, 8)
    robot.get_joint_ids.side_effect = lambda name: (
        list(range(7)) if name == "arm" else [7]
    )
    motion_generator = Mock(robot=robot, device=torch.device("cpu"))
    motion_generator.planner.cfg.planner_type = "stub"
    adapter = Mock()
    adapter.require_motion_generator.return_value = motion_generator
    scenario = AtomicSkillScenario()
    scenario.end_effector_part = "hand"
    scenario._gripper_open = torch.zeros(1)
    scenario._gripper_grasp = torch.ones(1)
    scenario._case_providers["slide-case"] = create_atomic_skill_provider("slide")
    target_pose = torch.eye(4).unsqueeze(0)
    grasp_pose = target_pose.clone()
    grasp_pose[:, 0, 3] = 0.04
    scenario._cases_by_id["slide-case"] = replace(
        _case(),
        scenario_id="slide",
        case_id="slide-case",
        skill_id="slide",
        case_parameters={
            "slide_target_pose": target_pose.tolist(),
            "grasp_pose": grasp_pose.tolist(),
        },
    )

    scenario.prepare_planner(adapter, Mock())

    generator = scenario.require_engine().grasp_pose_generators["hand"]
    assert isinstance(generator, GraspPoseGenerator)


def test_frozen_articulation_grasp_generator_preserves_batch_shapes():
    target_pose = torch.eye(4).unsqueeze(0)
    grasp_pose = target_pose.clone()
    grasp_pose[:, 0, 3] = 0.04
    generator = FrozenArticulationGraspPoseGenerator([(target_pose, grasp_pose)])
    object_poses = torch.eye(4).repeat(2, 1, 1)
    object_poses[:, 1, 3] = torch.tensor([0.1, 0.2])
    mesh_vertices = torch.zeros(3, 3)
    mesh_triangles = torch.tensor([[0, 1, 2]])

    valid, resolved, costs = generator.get_best_grasp_poses(
        mesh_vertices=mesh_vertices,
        mesh_triangles=mesh_triangles,
        obj_poses=object_poses,
        approach_direction=torch.tensor([0.0, 0.0, 1.0]),
    )
    candidates = generator.get_valid_grasp_poses(
        mesh_vertices=mesh_vertices,
        mesh_triangles=mesh_triangles,
        obj_poses=object_poses,
        approach_direction=torch.tensor([0.0, 0.0, 1.0]),
    )

    assert valid.shape == (2,)
    assert resolved.shape == (2, 4, 4)
    assert costs.shape == (2,)
    assert torch.allclose(resolved[:, 0, 3], torch.tensor([0.04, 0.04]))
    assert torch.allclose(resolved[:, 1, 3], torch.tensor([0.1, 0.2]))
    assert len(candidates) == 2
    assert all(poses.shape == (1, 4, 4) for poses, _ in candidates)
    assert all(cost.shape == (1,) for _, cost in candidates)


def test_frozen_articulation_grasp_generator_replays_batched_manifest_rows():
    batch_size = 3
    target_pose = torch.eye(4).repeat(batch_size, 1, 1)
    target_pose[:, 0, 3] = torch.tensor([-0.82, -0.79, -0.85])
    grasp_pose = target_pose.clone()
    grasp_pose[:, 1, 3] += torch.tensor([0.01, 0.02, 0.03])
    generator = FrozenArticulationGraspPoseGenerator([(target_pose, grasp_pose)])
    replay_target = target_pose.clone()
    replay_target[:, 2, 3] += torch.tensor([0.04, -0.01, 0.02])

    valid, resolved, costs = generator.get_best_grasp_poses(
        mesh_vertices=torch.zeros(3, 3),
        mesh_triangles=torch.tensor([[0, 1, 2]]),
        obj_poses=replay_target,
        approach_direction=torch.tensor([0.0, 0.0, 1.0]).repeat(batch_size, 1),
    )

    expected = replay_target.clone()
    expected[:, 1, 3] += torch.tensor([0.01, 0.02, 0.03])
    assert valid.tolist() == [True, True, True]
    torch.testing.assert_close(resolved, expected)
    torch.testing.assert_close(costs, torch.zeros(batch_size))


def test_frozen_articulation_grasp_generator_rejects_ambiguous_cases():
    target_pose = torch.eye(4).repeat(2, 1, 1)
    first_grasp = target_pose.clone()
    first_grasp[:, 0, 3] += 0.01
    second_grasp = target_pose.clone()
    second_grasp[:, 1, 3] += 0.02

    with pytest.raises(ValueError, match="identical target batches"):
        FrozenArticulationGraspPoseGenerator(
            [(target_pose, first_grasp), (target_pose, second_grasp)]
        )


def test_atomic_skill_press_invocation_uses_articulated_target_manifest():
    robot = Mock()
    robot.device = torch.device("cpu")
    robot.dof = 8
    robot.control_parts = {"arm": object(), "hand": object()}
    robot.get_qpos.return_value = torch.zeros(1, 8)
    robot.get_qvel.return_value = torch.zeros(1, 8)
    robot.get_joint_ids.side_effect = lambda name: (
        list(range(7)) if name == "arm" else [7]
    )
    motion_generator = Mock(robot=robot, device=torch.device("cpu"))
    motion_generator.planner.cfg.planner_type = "stub"
    engine = AtomicSkillEngine(
        motion_generator,
        control_profiles={
            "hand": ControlPartCommandProfile.joint_positions(
                open=torch.zeros(1),
                grasp=torch.ones(1),
            )
        },
    )
    scenario = AtomicSkillScenario()
    scenario.robot = robot
    scenario.control_part = "arm"
    scenario.end_effector_part = "hand"
    scenario._engine = engine
    target_pose = torch.eye(4).unsqueeze(0)
    case = BenchmarkCase(
        suite_version="test_v1",
        track="atomic-skill",
        scenario_id="press",
        case_id="atomic-skill:press:microwave_start_button:s11",
        seed=11,
        batch_size=1,
        num_waypoints=4,
        path_shape="approach_contact_press_retract",
        start_state_bin="pre_action",
        start_qpos=torch.zeros(1, 7),
        target_waypoints=target_pose.unsqueeze(1).repeat(1, 4, 1, 1),
        reference_qpos=torch.zeros(1, 4, 7),
        skill_id="press",
        object_id="microwave",
        case_parameters={
            "sample_count": 140,
            "press_target_pose": target_pose.tolist(),
            "press_axis": [0.0, 0.0, 1.0],
            "press_position": [0.0, 0.0, 0.01],
            "target_entity_id": "benchmark_microwave:button_cap",
            "hand_interp_steps": 12,
            "approach_distance_m": 0.12,
            "press_distance_m": 0.03,
        },
    )

    invocation = create_atomic_skill_provider("press").build_invocation(
        scenario,
        case,
        Mock(),
    )

    assert isinstance(invocation.goal, PressGoal)
    assert invocation.goal.semantics.entity_id == "benchmark_microwave:button_cap"
    assert invocation.motion_policy.strategy == "ik_interp"
    assert invocation.motion_policy.sample_count == 140
    assert type(invocation.skill_options) is PressOptions
    assert invocation.skill_options.hand_interp_steps == 12
    assert invocation.skill_options.approach_distance == pytest.approx(0.12)
    assert invocation.skill_options.press_distance == pytest.approx(0.03)


def test_atomic_skill_slide_invocation_uses_tutorial_options():
    robot = Mock()
    robot.device = torch.device("cpu")
    robot.dof = 8
    robot.control_parts = {"arm": object(), "hand": object()}
    robot.get_qpos.return_value = torch.zeros(1, 8)
    robot.get_qvel.return_value = torch.zeros(1, 8)
    robot.get_joint_ids.side_effect = lambda name: (
        list(range(7)) if name == "arm" else [7]
    )
    motion_generator = Mock(robot=robot, device=torch.device("cpu"))
    motion_generator.planner.cfg.planner_type = "stub"
    engine = AtomicSkillEngine(
        motion_generator,
        control_profiles={
            "hand": ControlPartCommandProfile.joint_positions(
                open=torch.zeros(1),
                grasp=torch.ones(1),
            )
        },
    )
    scenario = AtomicSkillScenario()
    scenario.robot = robot
    scenario.control_part = "arm"
    scenario.end_effector_part = "hand"
    scenario._engine = engine
    target_pose = torch.eye(4).unsqueeze(0)
    case = BenchmarkCase(
        suite_version="test_v1",
        track="atomic-skill",
        scenario_id="slide",
        case_id="atomic-skill:slide:linear_pull:s11",
        seed=11,
        batch_size=1,
        num_waypoints=3,
        path_shape="approach_grasp_pull",
        start_state_bin="pre_action",
        start_qpos=torch.zeros(1, 7),
        target_waypoints=target_pose.unsqueeze(1).repeat(1, 3, 1, 1),
        reference_qpos=torch.zeros(1, 3, 7),
        skill_id="slide",
        object_id="drawer",
        case_parameters={
            "sample_count": 140,
            "slide_target_pose": target_pose.tolist(),
            "translation_axis": [0.0, 0.0, 1.0],
            "mesh_vertices": [
                [-0.01, -0.01, 0.0],
                [0.01, -0.01, 0.0],
                [0.0, 0.01, 0.0],
            ],
            "mesh_triangles": [[0, 1, 2]],
            "grasp_pose": target_pose.tolist(),
            "target_entity_id": "benchmark_drawer:large_handle_bar",
            "direction": "pull",
            "hand_interp_steps": 12,
            "approach_distance_m": 0.10,
            "translation_distance_m": 0.18,
        },
    )

    invocation = create_atomic_skill_provider("slide").build_invocation(
        scenario,
        case,
        Mock(),
    )

    assert isinstance(invocation.goal, SlideGoal)
    assert invocation.goal.semantics.entity_id == "benchmark_drawer:large_handle_bar"
    assert invocation.motion_policy.strategy == "ik_interp"
    assert invocation.motion_policy.sample_count == 140
    assert type(invocation.skill_options) is SlideOptions
    assert invocation.skill_options.direction == "pull"
    assert invocation.skill_options.hand_interp_steps == 12
    assert invocation.skill_options.approach_distance == pytest.approx(0.10)
    assert invocation.skill_options.translation_distance == pytest.approx(0.18)
    assert set(invocation.binding.endpoint_keys) == {
        ("primary", "motion"),
        ("primary", "grasp"),
    }


def test_atomic_skill_twist_invocation_uses_tutorial_options():
    robot = Mock()
    robot.device = torch.device("cpu")
    robot.dof = 8
    robot.control_parts = {"arm": object(), "hand": object()}
    robot.get_qpos.return_value = torch.zeros(1, 8)
    robot.get_qvel.return_value = torch.zeros(1, 8)
    robot.get_joint_ids.side_effect = lambda name: (
        list(range(7)) if name == "arm" else [7]
    )
    motion_generator = Mock(robot=robot, device=torch.device("cpu"))
    motion_generator.planner.cfg.planner_type = "stub"
    engine = AtomicSkillEngine(
        motion_generator,
        control_profiles={
            "hand": ControlPartCommandProfile.joint_positions(
                open=torch.zeros(1),
                grasp=torch.ones(1),
            )
        },
    )
    scenario = AtomicSkillScenario()
    scenario.robot = robot
    scenario.control_part = "arm"
    scenario.end_effector_part = "hand"
    scenario._engine = engine
    target_pose = torch.eye(4).unsqueeze(0)
    case = BenchmarkCase(
        suite_version="test_v1",
        track="atomic-skill",
        scenario_id="twist",
        case_id="atomic-skill:twist:quarter_turn:s11",
        seed=11,
        batch_size=1,
        num_waypoints=11,
        path_shape="approach_grasp_twist_retract",
        start_state_bin="pre_action",
        start_qpos=torch.zeros(1, 7),
        target_waypoints=target_pose.unsqueeze(1).repeat(1, 11, 1, 1),
        reference_qpos=torch.zeros(1, 11, 7),
        skill_id="twist",
        object_id="microwave",
        case_parameters={
            "sample_count": 140,
            "twist_target_pose": target_pose.tolist(),
            "grasp_position": [0.0, 0.0, 0.0],
            "axis_origin": [0.0, 0.0, 0.0],
            "twist_axis": [0.0, 0.0, 1.0],
            "target_entity_id": "benchmark_microwave:cap_1",
            "hand_interp_steps": 12,
            "twist_waypoint_count": 8,
            "pre_grasp_distance_m": 0.12,
            "twist_angle_rad": -0.7853981634,
        },
    )

    invocation = create_atomic_skill_provider("twist").build_invocation(
        scenario,
        case,
        Mock(),
    )

    assert isinstance(invocation.goal, TwistGoal)
    assert invocation.goal.semantics.entity_id == "benchmark_microwave:cap_1"
    assert invocation.motion_policy.strategy == "ik_interp"
    assert invocation.motion_policy.sample_count == 140
    assert type(invocation.skill_options) is TwistOptions
    assert invocation.skill_options.hand_interp_steps == 12
    assert invocation.skill_options.twist_waypoint_count == 8
    assert invocation.skill_options.pre_grasp_distance == pytest.approx(0.12)
    assert invocation.skill_options.twist_angle == pytest.approx(-0.7853981634)
    assert set(invocation.binding.endpoint_keys) == {
        ("primary", "motion"),
        ("primary", "grasp"),
    }


def test_atomic_skill_move_held_object_uses_current_options_contract():
    robot = Mock()
    robot.device = torch.device("cpu")
    robot.dof = 8
    robot.control_parts = {"arm": object(), "hand": object()}
    robot.get_qpos.return_value = torch.zeros(1, 8)
    robot.get_qvel.return_value = torch.zeros(1, 8)
    robot.get_joint_ids.side_effect = lambda name: (
        list(range(7)) if name == "arm" else [7]
    )
    motion_generator = Mock(robot=robot, device=torch.device("cpu"))
    motion_generator.planner.cfg.planner_type = "stub"
    engine = AtomicSkillEngine(
        motion_generator,
        control_profiles={
            "hand": ControlPartCommandProfile.joint_positions(
                open=torch.zeros(1),
                grasp=torch.ones(1),
            )
        },
    )
    scenario = AtomicSkillScenario()
    scenario.robot = robot
    scenario.control_part = "arm"
    scenario.end_effector_part = "hand"
    scenario._engine = engine
    target_object_pose = torch.eye(4).unsqueeze(0)
    case = BenchmarkCase(
        suite_version="test_v1",
        track="atomic-skill",
        scenario_id="move_held_object",
        case_id="atomic-skill:move_held_object:cube:s11",
        seed=11,
        batch_size=1,
        num_waypoints=1,
        path_shape="held_object_transport",
        start_state_bin="object_held",
        start_qpos=torch.zeros(1, 7),
        target_waypoints=target_object_pose.unsqueeze(1),
        reference_qpos=torch.zeros(1, 1, 7),
        skill_id="move_held_object",
        object_id="cube",
        case_parameters={
            "sample_count": 12,
            "target_object_pose": target_object_pose.tolist(),
        },
    )

    invocation = create_atomic_skill_provider("move_held_object").build_invocation(
        scenario,
        case,
        Mock(),
    )

    assert isinstance(invocation.goal, HeldObjectPoseGoal)
    assert type(invocation.skill_options) is MoveHeldObjectOptions


@pytest.mark.parametrize("override", [{"nmg_pos_eps": 0.0}, {"nmg_rot_eps": -0.1}])
def test_nmg_precision_rejects_non_positive_values(override):
    suite = load_suite("motion_panda_free_space_smoke")

    with pytest.raises(ValueError, match="NMG"):
        _apply_overrides(suite, **override)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("goal_capacity", 0),
        ("steps_per_goal", -1),
        ("steps_per_goal", 0),
        ("goal_capacity", 1.5),
        ("steps_per_goal", True),
    ],
)
def test_nmg_rollout_budgets_must_be_positive_integers(field, value):
    suite = load_suite("motion_panda_free_space_smoke")
    nmg = next(spec for spec in suite.planners if spec.adapter == "nmg_onnx")
    nmg.id = "renamed_nmg_candidate"
    nmg.config["provider_config"]["task_config"][field] = value

    with pytest.raises((TypeError, ValueError), match=rf"NMG {field}"):
        suite.validate_benchmark()


class _FrankaLimitRobot(_MetricRobot):
    """FK stub with Franka-like joint limits for free-space case generation."""

    def get_qpos_limits(self, name: str):  # noqa: ARG002
        lower = torch.tensor([-2.8, -1.7, -2.8, -3.0, -2.8, 0.0, -2.8])
        upper = torch.tensor([2.8, 1.7, 2.8, -0.05, 2.8, 3.7, 2.8])
        return torch.stack([lower, upper], dim=-1).unsqueeze(0)


def test_suite_loads_tracks_and_keeps_mutable_track_config():
    suite = load_suite("motion_panda_free_space_smoke")

    assert [track.id for track in suite.enabled_tracks()] == ["free-space-common"]
    assert suite.enabled_tracks()[0].scenario == "free_space"
    assert "free_space" in scenario_provider_names()
    provider = create_scenario_provider("free_space")
    assert provider.batch_sizes(suite, suite.enabled_tracks()[0]) == [1]

    suite.tracks[0].config["batch_sizes"] = [1, 8]
    suite.validate_benchmark()
    assert suite.enabled_tracks()[0].config["batch_sizes"] == [1, 8]


def test_free_space_domain_overrides_change_the_generated_case_matrix():
    suite = load_suite("motion_panda_free_space_smoke")
    suite.tracks[0].config[
        "sampling_method"
    ] = "joint_templates"  # legacy template contract
    suite.tracks[0].config["target_types"] = ["eef"]
    suite.enabled_tracks()[0].domains = [
        DomainCfg(
            id="shifted",
            version="v1",
            kind="held_out",
            overrides={
                "batch_sizes": [2],
                "waypoint_counts": [1],
                "path_shapes": ["orientation_only"],
                "start_state_bins": ["near_limit"],
                "seeds": [23],
            },
        )
    ]
    suite.validate_benchmark()
    track = suite.evaluation_tracks()[0]
    provider = create_scenario_provider("free_space")

    assert provider.batch_sizes(suite, track) == [2]
    cases = provider.generate_cases(
        suite, track, _FrankaLimitRobot(), "arm", batch_size=2
    )
    assert len(cases) == 1
    assert cases[0].seed == 23
    assert cases[0].num_waypoints == 1
    assert cases[0].path_shape == "orientation_only"
    assert cases[0].start_state_bin == "near_limit"


class _Ur5LimitRobot(_MetricRobot):
    """FK stub with six bounded UR5 joints for free-space case generation."""

    def get_qpos_limits(self, name: str):  # noqa: ARG002
        return torch.tensor([[[-6.28, 6.28]] * 6])


def test_motion_ur5_free_space_coverage_suite_generates_six_joint_cases():
    suite = load_suite("motion_ur5_free_space_coverage")
    suite.tracks[0].config[
        "sampling_method"
    ] = "joint_templates"  # legacy template contract
    assert suite.robot.id == "ur5"
    assert suite.tracks[0].config["batch_sizes"] == [1, 8, 64]
    suite.tracks[0].config["seeds"] = [11]
    suite.tracks[0].config["path_shapes"] = ["direct"]
    suite.tracks[0].config["waypoint_counts"] = [1]
    track = suite.enabled_tracks()[0]
    cases = create_scenario_provider("free_space").generate_cases(
        suite, track, _Ur5LimitRobot(), "arm", batch_size=8
    )
    assert {case.start_state_bin for case in cases} == {
        "nominal",
        "random_reachable",
        "near_limit",
        "near_singularity",
    }
    assert all(case.start_qpos.shape == (8, 6) for case in cases)
    assert all(case.reference_qpos.shape == (8, 1, 6) for case in cases)


def test_free_space_manifest_is_seed_stable_and_algorithm_independent():
    suite = load_suite("motion_panda_free_space_smoke")
    suite.tracks[0].config[
        "sampling_method"
    ] = "joint_templates"  # legacy template contract
    robot = _FrankaLimitRobot()
    provider = create_scenario_provider("free_space")
    track = suite.enabled_tracks()[0]

    first = provider.generate_cases(suite, track, robot, "arm", batch_size=1)
    second = provider.generate_cases(suite, track, robot, "arm", batch_size=1)

    assert [case.case_id for case in first] == [case.case_id for case in second]
    assert torch.equal(first[0].start_qpos, second[0].start_qpos)
    assert torch.equal(first[0].target_waypoints, second[0].target_waypoints)
    assert {case.track for case in first} == {"free-space-common"}


def test_free_space_cases_use_one_start_state_bin_each():
    suite = load_suite("motion_panda_free_space_coverage")
    suite.tracks[0].config[
        "sampling_method"
    ] = "joint_templates"  # legacy template contract
    suite.tracks[0].config["target_types"] = ["eef"]
    suite.tracks[0].config["batch_sizes"] = [2]
    suite.tracks[0].config["waypoint_counts"] = [1]
    suite.tracks[0].config["path_shapes"] = ["direct"]
    suite.tracks[0].config["seeds"] = [11]
    suite.tracks[0].config["start_state_bins"] = ["nominal", "near_limit"]
    track = suite.enabled_tracks()[0]
    cases = create_scenario_provider("free_space").generate_cases(
        suite, track, _FrankaLimitRobot(), "arm", batch_size=2
    )

    assert [case.start_state_bin for case in cases] == ["nominal", "near_limit"]
    assert len({case.case_id for case in cases}) == 2


def test_free_space_starts_align_across_path_shape_and_waypoint_count():
    """random_reachable starts must be shared across shapes/W for fair compares."""
    suite = load_suite("motion_panda_free_space_smoke")
    suite.tracks[0].config[
        "sampling_method"
    ] = "joint_templates"  # legacy template contract
    suite.tracks[0].config["target_types"] = ["eef"]
    suite.tracks[0].config["batch_sizes"] = [2]
    suite.tracks[0].config["waypoint_counts"] = [1, 5]
    suite.tracks[0].config["path_shapes"] = ["direct", "s_curve"]
    suite.tracks[0].config["seeds"] = [11]
    suite.tracks[0].config["start_state_bins"] = ["random_reachable"]
    track = suite.enabled_tracks()[0]
    cases = create_scenario_provider("free_space").generate_cases(
        suite, track, _FrankaLimitRobot(), "arm", batch_size=2
    )

    assert len(cases) == 4
    assert {(case.path_shape, case.num_waypoints) for case in cases} == {
        ("direct", 1),
        ("direct", 5),
        ("s_curve", 1),
        ("s_curve", 5),
    }
    reference = cases[0].start_qpos
    for case in cases[1:]:
        assert torch.equal(case.start_qpos, reference)


def test_success_metrics_are_stratified_by_start_state_bin():
    metadata = [
        PlannerMetadata(
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            adapter="curobo",
            config_hash="abc",
            capabilities=frozenset({"eef_waypoint"}),
        )
    ]
    cases = [
        BenchmarkCase(
            suite_version="test_v1",
            track="free-space-common",
            scenario_id="reach",
            case_id="nominal-case",
            seed=11,
            batch_size=1,
            num_waypoints=1,
            path_shape="direct",
            start_state_bin="nominal",
            start_qpos=torch.zeros(1, 7),
            target_waypoints=torch.eye(4).reshape(1, 1, 4, 4),
            reference_qpos=torch.zeros(1, 1, 7),
        ),
        BenchmarkCase(
            suite_version="test_v1",
            track="free-space-common",
            scenario_id="reach",
            case_id="limit-case",
            seed=11,
            batch_size=1,
            num_waypoints=1,
            path_shape="direct",
            start_state_bin="near_limit",
            start_qpos=torch.zeros(1, 7),
            target_waypoints=torch.eye(4).reshape(1, 1, 4, 4),
            reference_qpos=torch.zeros(1, 1, 7),
        ),
    ]
    records = [
        TrialRecord(
            suite_version="test_v1",
            track="free-space-common",
            scenario_id="reach",
            case_id=cases[0].case_id,
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            model_revision="curobo-v2",
            planner_config_hash="abc",
            seed=11,
            repeat=0,
            batch_size=1,
            waypoint_count=1,
            path_shape="direct",
            start_state_bin="nominal",
            phase=TrialPhase.MEASURED,
            cost_time_ms=10.0,
            outcomes=(_outcome(),),
        ),
        TrialRecord(
            suite_version="test_v1",
            track="free-space-common",
            scenario_id="reach",
            case_id=cases[1].case_id,
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            model_revision="curobo-v2",
            planner_config_hash="abc",
            seed=11,
            repeat=0,
            batch_size=1,
            waypoint_count=1,
            path_shape="direct",
            start_state_bin="near_limit",
            phase=TrialPhase.MEASURED,
            cost_time_ms=12.0,
            outcomes=(
                CaseOutcome(
                    env_index=0,
                    planning_success=False,
                    finite=True,
                    ordered_waypoints_reached=False,
                    motion_valid=False,
                    completed_waypoint_ratio=0.0,
                    final_translation_err_mm=None,
                    final_rotation_err_deg=None,
                    waypoint_translation_err_mm_mean=None,
                    waypoint_translation_err_mm_p95=None,
                    waypoint_translation_err_mm_max=None,
                    waypoint_rotation_err_deg_mean=None,
                    waypoint_rotation_err_deg_p95=None,
                    waypoint_rotation_err_deg_max=None,
                    joint_limit_violation=False,
                    max_normalized_joint_violation=0.0,
                    joint_path_length_rad=None,
                    cartesian_path_length_m=None,
                    path_efficiency=None,
                    failure_code="waypoint_miss",
                ),
            ),
        ),
    ]

    rows = aggregate_results(
        records,
        metadata,
        cases,
        measured_trials=1,
        track_scenarios={case.track: "free_space" for case in cases},
    )["motion_planning_success_and_metrics"]
    by_bin = {row["start_state_bin"]: row for row in rows}

    assert set(by_bin) == {"nominal", "near_limit"}
    assert by_bin["nominal"]["success_rate"] == pytest.approx(1.0)
    assert by_bin["near_limit"]["success_rate"] == pytest.approx(0.0)
    assert by_bin["near_limit"]["top_failure"] == "waypoint_miss"


def _case() -> BenchmarkCase:
    return BenchmarkCase(
        suite_version="test_v1",
        track="free-space-common",
        scenario_id="reach",
        case_id="case-1",
        seed=11,
        batch_size=1,
        num_waypoints=1,
        path_shape="direct",
        start_state_bin="nominal",
        start_qpos=torch.zeros(1, 7),
        target_waypoints=torch.eye(4).reshape(1, 1, 4, 4),
        reference_qpos=torch.zeros(1, 1, 7),
    )


def _outcome() -> CaseOutcome:
    return CaseOutcome(
        env_index=0,
        planning_success=True,
        finite=True,
        ordered_waypoints_reached=True,
        motion_valid=True,
        completed_waypoint_ratio=1.0,
        final_translation_err_mm=1.0,
        final_rotation_err_deg=2.0,
        waypoint_translation_err_mm_mean=1.0,
        waypoint_translation_err_mm_p95=1.0,
        waypoint_translation_err_mm_max=1.0,
        waypoint_rotation_err_deg_mean=2.0,
        waypoint_rotation_err_deg_p95=2.0,
        waypoint_rotation_err_deg_max=2.0,
        joint_limit_violation=False,
        max_normalized_joint_violation=0.0,
        joint_path_length_rad=0.2,
        cartesian_path_length_m=0.1,
        path_efficiency=1.0,
    )


def _record(phase: TrialPhase, cost: float) -> TrialRecord:
    return TrialRecord(
        suite_version="test_v1",
        track="free-space-common",
        scenario_id="reach",
        case_id="case-1",
        algorithm_id="curobo",
        algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
        model_revision="curobo-v2",
        planner_config_hash="abc",
        seed=11,
        repeat=0,
        batch_size=1,
        waypoint_count=1,
        path_shape="direct",
        start_state_bin="nominal",
        phase=phase,
        cost_time_ms=cost,
        cpu_delta_mb=1.0,
        gpu_delta_mb=2.0,
        peak_gpu_mb=3.0,
        outcomes=(_outcome(),) if phase is TrialPhase.MEASURED else (),
    )


def test_aggregation_excludes_warmup_and_keeps_unavailable_algorithm():
    metadata = [
        PlannerMetadata(
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            adapter="curobo",
            config_hash="abc",
            capabilities=frozenset({"eef_waypoint"}),
        ),
        PlannerMetadata(
            algorithm_id="nmg",
            algorithm_role=AlgorithmRole.CANDIDATE,
            adapter="neural_stub",
            config_hash="def",
            capabilities=frozenset({"eef_waypoint"}),
        ),
    ]
    aggregates = aggregate_results(
        [_record(TrialPhase.WARMUP, 999.0), _record(TrialPhase.MEASURED, 10.0)],
        metadata,
        [_case()],
        measured_trials=1,
        track_scenarios={case.track: "free_space" for case in [_case()]},
    )

    perf = next(
        row
        for row in aggregates["motion_planning_time_and_memory"]
        if row["algorithm"] == "curobo"
    )
    assert perf["cost_time_ms"] == pytest.approx(10.0)
    leaderboard = aggregates["motion_planning_leaderboard"]
    assert {row["algorithm"] for row in leaderboard} == {"curobo", "nmg"}
    nmg = next(row for row in leaderboard if row["algorithm"] == "nmg")
    assert nmg["eligible"] is False
    assert nmg["coverage_rate"] == pytest.approx(0.0)


def test_leaderboard_uses_case_macro_average_not_env_micro_average():
    """B=64 failures must not dominate a B=1 success on the leaderboard."""
    metadata = [
        PlannerMetadata(
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            adapter="curobo",
            config_hash="abc",
            capabilities=frozenset({"eef_waypoint"}),
        )
    ]
    small = BenchmarkCase(
        suite_version="test_v1",
        track="free-space-common",
        scenario_id="reach",
        case_id="case-b1",
        seed=11,
        batch_size=1,
        num_waypoints=1,
        path_shape="direct",
        start_state_bin="nominal",
        start_qpos=torch.zeros(1, 7),
        target_waypoints=torch.eye(4).reshape(1, 1, 4, 4),
        reference_qpos=torch.zeros(1, 1, 7),
    )
    large = BenchmarkCase(
        suite_version="test_v1",
        track="free-space-common",
        scenario_id="reach",
        case_id="case-b64",
        seed=23,
        batch_size=64,
        num_waypoints=1,
        path_shape="direct",
        start_state_bin="nominal",
        start_qpos=torch.zeros(64, 7),
        target_waypoints=torch.eye(4).reshape(1, 1, 4, 4).expand(64, 1, 4, 4).clone(),
        reference_qpos=torch.zeros(64, 1, 7),
    )
    failed = CaseOutcome(
        env_index=0,
        planning_success=False,
        finite=True,
        ordered_waypoints_reached=False,
        motion_valid=False,
        completed_waypoint_ratio=0.0,
        final_translation_err_mm=None,
        final_rotation_err_deg=None,
        waypoint_translation_err_mm_mean=None,
        waypoint_translation_err_mm_p95=None,
        waypoint_translation_err_mm_max=None,
        waypoint_rotation_err_deg_mean=None,
        waypoint_rotation_err_deg_p95=None,
        waypoint_rotation_err_deg_max=None,
        joint_limit_violation=False,
        max_normalized_joint_violation=0.0,
        joint_path_length_rad=None,
        cartesian_path_length_m=None,
        path_efficiency=None,
        failure_code="waypoint_miss",
    )
    records = [
        TrialRecord(
            suite_version="test_v1",
            track="free-space-common",
            scenario_id="reach",
            case_id=small.case_id,
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            model_revision="curobo-v2",
            planner_config_hash="abc",
            seed=small.seed,
            repeat=0,
            batch_size=1,
            waypoint_count=1,
            path_shape="direct",
            start_state_bin="nominal",
            phase=TrialPhase.MEASURED,
            cost_time_ms=10.0,
            outcomes=(_outcome(),),
        ),
        TrialRecord(
            suite_version="test_v1",
            track="free-space-common",
            scenario_id="reach",
            case_id=large.case_id,
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            model_revision="curobo-v2",
            planner_config_hash="abc",
            seed=large.seed,
            repeat=0,
            batch_size=64,
            waypoint_count=1,
            path_shape="direct",
            start_state_bin="nominal",
            phase=TrialPhase.MEASURED,
            cost_time_ms=40.0,
            outcomes=tuple(
                replace(failed, env_index=env_index) for env_index in range(64)
            ),
        ),
    ]

    row = aggregate_results(
        records,
        metadata,
        [small, large],
        measured_trials=1,
        track_scenarios={case.track: "free_space" for case in [small, large]},
    )["motion_planning_leaderboard"][0]

    # Env micro-average would be 1/65 ≈ 0.015; case macro-average is 0.5.
    assert row["overall_success_rate"] == pytest.approx(0.5)
    assert row["motion_valid_rate"] == pytest.approx(0.5)
    assert row["planning_success_rate"] == pytest.approx(0.5)
    assert row["coverage_rate"] == pytest.approx(1.0)
    assert row["eligible"] is True


def test_leaderboard_latency_p95_uses_case_macro_not_trial_pool():
    """Many fast repeats must not drown a slow case in leaderboard latency_p95."""
    metadata = [
        PlannerMetadata(
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            adapter="curobo",
            config_hash="abc",
            capabilities=frozenset({"eef_waypoint"}),
        )
    ]
    fast = BenchmarkCase(
        suite_version="test_v1",
        track="free-space-common",
        scenario_id="reach",
        case_id="case-fast",
        seed=11,
        batch_size=1,
        num_waypoints=1,
        path_shape="direct",
        start_state_bin="nominal",
        start_qpos=torch.zeros(1, 7),
        target_waypoints=torch.eye(4).reshape(1, 1, 4, 4),
        reference_qpos=torch.zeros(1, 1, 7),
    )
    slow = BenchmarkCase(
        suite_version="test_v1",
        track="free-space-common",
        scenario_id="reach",
        case_id="case-slow",
        seed=23,
        batch_size=64,
        num_waypoints=5,
        path_shape="s_curve",
        start_state_bin="nominal",
        start_qpos=torch.zeros(64, 7),
        target_waypoints=torch.eye(4).reshape(1, 1, 4, 4).expand(64, 1, 4, 4).clone(),
        reference_qpos=torch.zeros(64, 1, 7),
    )

    def _latency_record(
        case: BenchmarkCase, *, cost: float, repeat: int
    ) -> TrialRecord:
        return TrialRecord(
            suite_version="test_v1",
            track="free-space-common",
            scenario_id=case.scenario_id,
            case_id=case.case_id,
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            model_revision="curobo-v2",
            planner_config_hash="abc",
            seed=case.seed,
            repeat=repeat,
            batch_size=case.batch_size,
            waypoint_count=case.num_waypoints,
            path_shape=case.path_shape,
            start_state_bin=case.start_state_bin,
            phase=TrialPhase.MEASURED,
            cost_time_ms=cost,
            outcomes=tuple(
                replace(_outcome(), env_index=env_index)
                for env_index in range(case.batch_size)
            ),
        )

    # 20 fast repeats at 10 ms plus one slow case at 1000 ms.
    # Trial-pooled nearest-rank p95 over 21 values is still 10 ms; case-macro
    # p95 over case means [10, 1000] is 1000 ms.
    records = [
        _latency_record(fast, cost=10.0, repeat=index) for index in range(20)
    ] + [_latency_record(slow, cost=1000.0, repeat=0)]

    row = aggregate_results(
        records,
        metadata,
        [fast, slow],
        measured_trials=1,
        track_scenarios={case.track: "free_space" for case in [fast, slow]},
    )["motion_planning_leaderboard"][0]

    assert row["latency_p95_ms"] == pytest.approx(1000.0)


def test_cold_plan_ms_only_attaches_to_matching_waypoint_row():
    """Cold latency from W=1 must not be copied onto W=5 Time & Memory rows."""
    metadata = [
        PlannerMetadata(
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            adapter="curobo",
            config_hash="abc",
            capabilities=frozenset({"eef_waypoint"}),
        )
    ]
    case_w1 = BenchmarkCase(
        suite_version="test_v1",
        track="free-space-common",
        scenario_id="reach",
        case_id="case-w1",
        seed=11,
        batch_size=1,
        num_waypoints=1,
        path_shape="direct",
        start_state_bin="nominal",
        start_qpos=torch.zeros(1, 7),
        target_waypoints=torch.eye(4).reshape(1, 1, 4, 4),
        reference_qpos=torch.zeros(1, 1, 7),
    )
    case_w5 = BenchmarkCase(
        suite_version="test_v1",
        track="free-space-common",
        scenario_id="reach",
        case_id="case-w5",
        seed=11,
        batch_size=1,
        num_waypoints=5,
        path_shape="direct",
        start_state_bin="nominal",
        start_qpos=torch.zeros(1, 7),
        target_waypoints=torch.eye(4).reshape(1, 1, 4, 4).expand(1, 5, 4, 4).clone(),
        reference_qpos=torch.zeros(1, 5, 7),
    )

    def _measured(case: BenchmarkCase, cost: float) -> TrialRecord:
        return TrialRecord(
            suite_version="test_v1",
            track="free-space-common",
            scenario_id="reach",
            case_id=case.case_id,
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            model_revision="curobo-v2",
            planner_config_hash="abc",
            seed=case.seed,
            repeat=0,
            batch_size=case.batch_size,
            waypoint_count=case.num_waypoints,
            path_shape=case.path_shape,
            start_state_bin=case.start_state_bin,
            phase=TrialPhase.MEASURED,
            cost_time_ms=cost,
            outcomes=(_outcome(),),
        )

    records = [
        TrialRecord(
            suite_version="test_v1",
            track="free-space-common",
            scenario_id="reach",
            case_id=case_w1.case_id,
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            model_revision="curobo-v2",
            planner_config_hash="abc",
            seed=case_w1.seed,
            repeat=-1,
            batch_size=1,
            waypoint_count=1,
            path_shape="direct",
            start_state_bin="nominal",
            phase=TrialPhase.COLD,
            cost_time_ms=123.0,
        ),
        TrialRecord(
            suite_version="test_v1",
            track="free-space-common",
            scenario_id="reach",
            case_id=case_w1.case_id,
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            model_revision="curobo-v2",
            planner_config_hash="abc",
            seed=case_w1.seed,
            repeat=-1,
            batch_size=1,
            waypoint_count=1,
            path_shape="direct",
            start_state_bin="nominal",
            phase=TrialPhase.CONSTRUCT,
            cost_time_ms=50.0,
        ),
        _measured(case_w1, 10.0),
        _measured(case_w5, 20.0),
    ]

    rows = aggregate_results(
        records,
        metadata,
        [case_w1, case_w5],
        measured_trials=1,
        track_scenarios={case.track: "free_space" for case in [case_w1, case_w5]},
    )["motion_planning_time_and_memory"]
    by_waypoints = {row["waypoint_count"]: row for row in rows}

    assert by_waypoints[1]["cold_plan_ms"] == pytest.approx(123.0)
    assert by_waypoints[5]["cold_plan_ms"] is None
    # One-time construct cost remains visible on every batch row.
    assert by_waypoints[1]["planner_construct_ms"] == pytest.approx(50.0)
    assert by_waypoints[5]["planner_construct_ms"] == pytest.approx(50.0)


def test_report_includes_workload_and_measured_difficulty_tables(tmp_path):
    suite = load_suite("motion_panda_free_space_smoke")
    aggregates = {
        "report_views": [{"view": "motion_planning", "title": "Motion Planning"}],
        "motion_timing_leaderboard": [],
        "motion_planning_time_and_memory": [],
        "motion_planning_success_and_metrics": [],
        "motion_planning_leaderboard": [],
        "generalization": [
            {
                "track": "pick",
                "algorithm": "baseline",
                "domain_id": "workspace_shell",
                "domain_version": "v1",
                "domain_kind": "robustness",
                "coverage_rate": 1.0,
                "success_rate": 0.5,
                "spatial_bucket_success_rates": {"near": 1.0, "far": 0.0},
                "spatial_bucket_counts": {"near": 1, "far": 1},
                "spatial_bucket_failure_stages": {"far": {"physical": 1}},
            }
        ],
    }

    report = write_markdown_report(tmp_path / "report.md", suite, aggregates)
    text = report.read_text(encoding="utf-8")

    assert text.count("\n| ---") == 5
    assert "### Workload Success & Uncertainty" in text
    assert "### Measured Start Difficulty" in text
    assert text.count("## Time & Memory") == 1
    assert text.count("## Success & Other Metrics") == 1
    assert text.count("## Leaderboard") == 1
    assert "- report_schema_version: `3`" in text
    assert "motion-validity gate" in text
    assert "n_valid" in text
    assert 'spatial_bucket_success_rates={"far":0.0,"near":1.0}' in text
    assert 'spatial_bucket_failure_stages={"far":{"physical":1}}' in text


def test_curobo_prepare_backend_exposes_actual_graph_mode():
    planner = object.__new__(CuroboPlanner)
    planner.robot = Mock(num_instances=8)
    planner.cfg = Mock(world=Mock(multi_env=False))
    backend = Mock(
        control_part="arm",
        batch_size=8,
        planning_mode=MoveType.EEF_MOVE,
        use_cuda_graph=False,
    )
    planner._get_backend = Mock(return_value=backend)

    result = planner.prepare_backend(
        control_part="arm", batch_size=8, move_type=MoveType.EEF_MOVE
    )

    planner._get_backend.assert_called_once_with("arm", 8, MoveType.EEF_MOVE)
    assert result["use_cuda_graph"] is False
    assert result["batch_size"] == 8


def test_toppra_adapter_close_releases_planner():
    from embodichain.extensions.benchmarks.motion_generation.config import (
        PlannerSpecCfg,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.base import (
        PlannerContext,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.toppra import (
        ToppraAdapter,
    )

    planner = Mock()
    adapter = ToppraAdapter(
        PlannerSpecCfg(
            id="toppra",
            adapter="toppra",
            role=AlgorithmRole.DIAGNOSTIC_BASELINE.value,
        ),
        PlannerContext(
            robot=Mock(),
            control_part="arm",
            device=torch.device("cpu"),
            sample_interval=40,
        ),
    )
    adapter.motion_generator = Mock(planner=planner)

    adapter.close()

    planner.close.assert_called_once_with()
    assert adapter.motion_generator is None


def test_success_table_uses_case_macro_and_counts_cases_not_env_slots():
    metadata = [
        PlannerMetadata(
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            adapter="curobo",
            config_hash="abc",
            capabilities=frozenset({"eef_waypoint"}),
        )
    ]
    case_a = _case()
    case_b = replace(_case(), case_id="case-missing", seed=23)
    records = [
        TrialRecord(
            suite_version="test_v1",
            track="free-space-common",
            scenario_id="reach",
            case_id=case_a.case_id,
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            model_revision="curobo-v2",
            planner_config_hash="abc",
            seed=case_a.seed,
            repeat=0,
            batch_size=1,
            waypoint_count=1,
            path_shape="direct",
            start_state_bin="nominal",
            phase=TrialPhase.MEASURED,
            cost_time_ms=10.0,
            outcomes=(_outcome(),),
        )
    ]
    row = aggregate_results(
        records,
        metadata,
        [case_a, case_b],
        measured_trials=1,
        track_scenarios={case.track: "free_space" for case in [case_a, case_b]},
    )["motion_planning_success_and_metrics"][0]
    assert row["cases"] == 2
    assert row["n_valid"] == 1
    # One measured success + one missing case (counts as 0) → macro 0.5.
    assert row["success_rate"] == pytest.approx(0.5)
    assert row["coverage_rate"] == pytest.approx(0.5)

    large = replace(
        _case(),
        case_id="case-b64",
        seed=23,
        batch_size=64,
        start_qpos=torch.zeros(64, 7),
        target_waypoints=torch.eye(4).reshape(1, 1, 4, 4).expand(64, 1, 4, 4).clone(),
        reference_qpos=torch.zeros(64, 1, 7),
    )
    failed = replace(
        _outcome(),
        planning_success=False,
        ordered_waypoints_reached=False,
        motion_valid=False,
        completed_waypoint_ratio=0.0,
        failure_code="waypoint_miss",
    )
    large_record = TrialRecord(
        suite_version="test_v1",
        track="free-space-common",
        scenario_id="reach",
        case_id=large.case_id,
        algorithm_id="curobo",
        algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
        model_revision="curobo-v2",
        planner_config_hash="abc",
        seed=large.seed,
        repeat=0,
        batch_size=64,
        waypoint_count=1,
        path_shape="direct",
        start_state_bin="nominal",
        phase=TrialPhase.MEASURED,
        cost_time_ms=40.0,
        outcomes=tuple(replace(failed, env_index=i) for i in range(64)),
    )
    large_row = aggregate_results(
        [large_record],
        metadata,
        [large],
        measured_trials=1,
        track_scenarios={case.track: "free_space" for case in [large]},
    )["motion_planning_success_and_metrics"][0]
    assert large_row["cases"] == 1
    assert large_row["n_valid"] == 0
    assert large_row["success_rate"] == pytest.approx(0.0)


def test_timed_call_reports_null_peak_gpu_without_cuda(monkeypatch):
    from embodichain.extensions.benchmarks.motion_generation.metrics import performance

    monkeypatch.setattr(performance.torch.cuda, "is_available", lambda: False)
    measured = performance.timed_call(lambda: 42)
    assert measured.result == 42
    assert measured.peak_gpu_mb is None


def test_runner_capability_gate_and_fake_adapter_lifecycle(tmp_path):
    """Exercise AVAILABILITY gating and MEASURED aggregation without DexSim."""
    from embodichain.extensions.benchmarks.motion_generation.artifacts import (
        TrialJsonlWriter,
    )
    from embodichain.extensions.benchmarks.motion_generation.config import (
        PlannerSpecCfg,
        ProtocolCfg,
        SuiteCfg,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.base import (
        PlannerAdapter,
    )
    from embodichain.extensions.benchmarks.motion_generation.registry import (
        register_planner_adapter,
        unregister_planner_adapter,
    )
    from embodichain.extensions.benchmarks.motion_generation.runner import (
        BenchmarkRunner,
    )

    prepared_case_sets: list[tuple[str, ...]] = []

    class _CapableFake(PlannerAdapter):
        capabilities = frozenset({"eef_waypoint", "batched", "empty_world"})
        separate_prepare = True

        def build(self) -> None:
            return None

        def prepare_cases(self, cases: list[BenchmarkCase]) -> dict[str, object] | None:
            prepared_case_sets.append(tuple(case.case_id for case in cases))
            return None

        def plan(self, case: BenchmarkCase) -> PlanResult:
            steps = max(case.num_waypoints + 1, 2)
            positions = case.start_qpos.unsqueeze(1).expand(-1, steps, -1).clone()
            return _timed_plan_result(positions, success=True)

    class _IncapableFake(PlannerAdapter):
        capabilities = frozenset({"eef_waypoint"})

        def build(self) -> None:
            return None

        def plan(self, case: BenchmarkCase) -> PlanResult:  # noqa: ARG002
            raise AssertionError("incapable adapter must not plan")

    class _RuntimeUnavailableFake(PlannerAdapter):
        capabilities = frozenset({"eef_waypoint", "batched", "empty_world"})

        def availability(self) -> tuple[bool, str | None]:
            return False, "runtime missing"

        def build(self) -> None:
            return None

        def plan(self, case: BenchmarkCase) -> PlanResult:  # noqa: ARG002
            raise AssertionError("unavailable adapter must not plan")

    class _ContractBrokenFake(PlannerAdapter):
        capabilities = frozenset({"eef_waypoint", "batched", "empty_world"})

        def build(self) -> None:
            return None

        def plan(self, case: BenchmarkCase):  # noqa: ARG002
            return "not-a-plan-result"

    names = (
        "fake_capable",
        "fake_incapable",
        "fake_runtime_unavailable",
        "fake_contract_broken",
    )
    register_planner_adapter("fake_capable", _CapableFake)
    register_planner_adapter("fake_incapable", _IncapableFake)
    register_planner_adapter("fake_runtime_unavailable", _RuntimeUnavailableFake)
    register_planner_adapter("fake_contract_broken", _ContractBrokenFake)
    try:
        suite = SuiteCfg(
            name="motion_generation",
            suite_version="test_fake_v1",
            profile="smoke",
            protocol=ProtocolCfg(
                warmup_trials=0,
                measured_trials=1,
                sample_interval=4,
                validation_samples=4,
                position_threshold_m=1.0,
                rotation_threshold_rad=1.0,
            ),
        )
        specs = [
            PlannerSpecCfg(
                id="capable",
                adapter="fake_capable",
                role=AlgorithmRole.DIAGNOSTIC_BASELINE.value,
                enabled=True,
            ),
            PlannerSpecCfg(
                id="incapable",
                adapter="fake_incapable",
                role=AlgorithmRole.CANDIDATE.value,
                enabled=True,
            ),
            PlannerSpecCfg(
                id="runtime_down",
                adapter="fake_runtime_unavailable",
                role=AlgorithmRole.CANDIDATE.value,
                enabled=True,
            ),
            PlannerSpecCfg(
                id="broken",
                adapter="fake_contract_broken",
                role=AlgorithmRole.CANDIDATE.value,
                enabled=True,
            ),
        ]
        runner = BenchmarkRunner(suite, specs, device="cpu", output_root=tmp_path)
        case = replace(_case(), suite_version=suite.suite_version)
        runner.cases = [case]
        writer = TrialJsonlWriter(tmp_path / "trials.jsonl")

        robot = Mock(device=torch.device("cpu"))
        robot.set_qpos = Mock()
        robot.clear_dynamics = Mock()
        robot.get_qpos_limits = Mock(
            return_value=torch.tensor([[-2.0, 2.0]]).repeat(7, 1).unsqueeze(0)
        )
        robot.get_qvel_limits = Mock(return_value=torch.full((1, 7), 1.0e6))
        robot.compute_batch_fk = Mock(
            side_effect=lambda qpos, name, to_matrix: (  # noqa: ARG005
                torch.eye(4).repeat(qpos.shape[0], qpos.shape[1], 1, 1).to(qpos.device)
            )
        )
        sim = Mock()
        sim.update = Mock()
        required = frozenset({"eef_waypoint", "batched", "empty_world"})
        for spec in specs:
            runner._run_adapter(writer, sim, robot, spec, [case], required)

        assert prepared_case_sets == [(case.case_id,)]

        phases = {
            (r.algorithm_id, r.phase, r.status, r.failure_code) for r in runner.records
        }
        assert (
            "incapable",
            TrialPhase.AVAILABILITY,
            "unsupported",
            "unsupported_capability",
        ) in phases
        assert (
            "runtime_down",
            TrialPhase.AVAILABILITY,
            "unsupported",
            "runtime_unavailable",
        ) in phases
        assert any(
            r.algorithm_id == "broken"
            and r.phase is TrialPhase.MEASURED
            and r.failure_code == "planner_contract_error"
            for r in runner.records
        )
        assert any(
            r.algorithm_id == "capable"
            and r.phase is TrialPhase.COLD
            and r.outcomes == ()
            for r in runner.records
        )

        aggregates = aggregate_results(
            runner.records,
            list(runner.metadata.values()),
            [case],
            suite.protocol.measured_trials,
            track_scenarios={case.track: "free_space"},
        )
        capable = next(
            row
            for row in aggregates["motion_planning_leaderboard"]
            if row["algorithm"] == "capable"
        )
        incapable = next(
            row
            for row in aggregates["motion_planning_leaderboard"]
            if row["algorithm"] == "incapable"
        )
        assert capable["eligible"] is True
        assert capable["overall_success_rate"] == pytest.approx(1.0)
        assert incapable["eligible"] is False
        assert any("missing required capabilities" in note for note in runner.notes)

        joint_case = replace(
            case,
            case_id="joint-case",
            case_parameters={"motion_validity": "ordered_joint_waypoints"},
        )
        runner._run_adapter(
            writer,
            sim,
            robot,
            specs[1],
            [joint_case],
            frozenset(),
        )
        joint_records = [
            record for record in runner.records if record.case_id == joint_case.case_id
        ]
        assert any(
            record.failure_code == "unsupported_capability" for record in joint_records
        )
        assert not any(record.phase is TrialPhase.CONSTRUCT for record in joint_records)

        runner.embodiment_resolution = replace(
            runner.embodiment_resolution,
            capabilities=frozenset({"motion.cartesian_pose"}),
        )
        embodiment_case = replace(
            case,
            case_id="embodiment-case",
            required_capabilities=frozenset({"motion.cartesian_pose"}),
        )
        runner._run_adapter(
            writer,
            sim,
            robot,
            specs[0],
            [embodiment_case],
            required,
        )
        embodiment_records = [
            record
            for record in runner.records
            if record.case_id == embodiment_case.case_id
        ]
        assert any(record.phase is TrialPhase.MEASURED for record in embodiment_records)
        assert not any(
            record.failure_code == "unsupported_capability"
            for record in embodiment_records
        )
    finally:
        for name in names:
            unregister_planner_adapter(name)


@pytest.mark.parametrize(
    ("failure_mode", "failure_phase", "failure_code"),
    [
        ("availability", TrialPhase.AVAILABILITY, "runtime_unavailable"),
        ("build", TrialPhase.CONSTRUCT, "planner_exception"),
        ("prepare", TrialPhase.PREPARE, "planner_exception"),
        ("scenario", TrialPhase.PREPARE, "scenario_prepare_error"),
    ],
)
def test_runner_preserves_case_attribution_across_lifecycle_failures(
    tmp_path, failure_mode, failure_phase, failure_code
):
    """Every early exit preserves planner attribution for every case."""
    from embodichain.extensions.benchmarks.motion_generation.artifacts import (
        TrialJsonlWriter,
    )
    from embodichain.extensions.benchmarks.motion_generation.config import (
        PlannerSpecCfg,
        ProtocolCfg,
        SuiteCfg,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.base import (
        PlannerAdapter,
    )
    from embodichain.extensions.benchmarks.motion_generation.registry import (
        register_planner_adapter,
        unregister_planner_adapter,
    )
    from embodichain.extensions.benchmarks.motion_generation.runner import (
        BenchmarkRunner,
    )

    adapter_name = "fake_lifecycle_failure"

    class _LifecycleFailureFake(PlannerAdapter):
        capabilities = frozenset({"eef_waypoint"})
        separate_prepare = True

        def availability(self) -> tuple[bool, str | None]:
            if self.spec.config["failure_mode"] == "availability":
                return False, "runtime missing"
            return True, None

        def build(self) -> None:
            if self.spec.config["failure_mode"] == "build":
                raise RuntimeError("build failed")

        def prepare_cases(self, cases: list[BenchmarkCase]) -> None:
            if self.spec.config["failure_mode"] == "prepare":
                raise RuntimeError("prepare failed")

        def plan(self, case: BenchmarkCase) -> PlanResult:  # noqa: ARG002
            raise AssertionError("lifecycle failure must stop before planning")

    register_planner_adapter(adapter_name, _LifecycleFailureFake)
    try:
        suite = SuiteCfg(
            name="motion_generation",
            suite_version="test_lifecycle_v1",
            profile="smoke",
            protocol=ProtocolCfg(warmup_trials=0, measured_trials=1),
        )
        spec = PlannerSpecCfg(
            id="candidate",
            adapter=adapter_name,
            role=AlgorithmRole.CANDIDATE.value,
            enabled=True,
            config={"failure_mode": failure_mode},
        )
        runner = BenchmarkRunner(suite, [spec], device="cpu", output_root=tmp_path)
        attributed = replace(
            _case(), suite_version=suite.suite_version, case_id="attributed"
        )
        bypassed = replace(attributed, case_id="bypassed", seed=23)
        provider = Mock()
        provider.trial_metadata.side_effect = lambda case: {
            "selected_planner_backend_used": case.case_id == attributed.case_id,
            "effective_motion_algorithm": (
                adapter_name
                if case.case_id == attributed.case_id
                else "sequential_ik_interpolation"
            ),
        }
        provider.prepare_planner.side_effect = (
            RuntimeError("scenario prepare failed")
            if failure_mode == "scenario"
            else None
        )
        writer = TrialJsonlWriter(tmp_path / "trials.jsonl")

        runner._run_adapter(
            writer,
            Mock(),
            Mock(device=torch.device("cpu")),
            spec,
            [attributed, bypassed],
            frozenset({"eef_waypoint"}),
            provider,
        )

        failures = [
            record
            for record in runner.records
            if record.phase is failure_phase and record.failure_code == failure_code
        ]
        assert {record.case_id for record in failures} == {"attributed", "bypassed"}
        assert {
            record.case_id: record.metadata["selected_planner_backend_used"]
            for record in failures
        } == {"attributed": True, "bypassed": False}
        leaderboard = aggregate_results(
            runner.records,
            list(runner.metadata.values()),
            [attributed, bypassed],
            measured_trials=1,
            track_scenarios={
                case.track: "free_space" for case in [attributed, bypassed]
            },
        )["motion_planning_leaderboard"][0]
        assert leaderboard["attributed_cases"] == 1
        assert leaderboard["bypassed_cases"] == 1
    finally:
        unregister_planner_adapter(adapter_name)


@pytest.mark.parametrize("full_state", [True, False])
def test_scenario_reset_publishes_frozen_start_without_stepping(
    full_state: bool,
) -> None:
    from types import SimpleNamespace
    from embodichain.extensions.benchmarks.motion_generation.scenarios.base import (
        ScenarioProvider,
    )

    class Provider(ScenarioProvider):
        def batch_sizes(self, *args):
            return []

        def generate_cases(self, *args):
            return []

    start = torch.tensor([[0.25, 0.5]])
    state = SimpleNamespace(
        qpos=torch.zeros_like(start), velocity=torch.ones_like(start), time=0.0
    )

    def set_qpos(qpos, **kwargs):
        state.qpos.copy_(qpos)

    def clear_dynamics():
        state.velocity.zero_()

    def publish():
        torch.testing.assert_close(state.qpos, start)
        assert not state.velocity.any()

    robot = SimpleNamespace(
        set_qpos=Mock(side_effect=set_qpos), clear_dynamics=clear_dynamics
    )
    sim = SimpleNamespace(
        sync_render_state=Mock(side_effect=publish),
        update=Mock(side_effect=AssertionError("Frozen start stepped")),
    )
    case = SimpleNamespace(
        full_start_qpos=start if full_state else None, start_qpos=start
    )
    Provider().reset_case(sim, robot, case, "arm")
    assert state.time == 0.0
    sim.sync_render_state.assert_called_once()
    sim.update.assert_not_called()


@pytest.mark.parametrize("output_samples,planner_success", [(4, True), (41, False)])
def test_policy_completion_uses_original_steps_and_excludes_hold_padding(
    output_samples, planner_success
):
    trace = torch.zeros(3, 4, 7)
    trace[0, 1:, 0] = 0.1
    trace[1, 1:, 0] = torch.tensor([0.2, 0.1, 0.1])
    trace[2, 1:, 0] = 0.1
    goals = torch.eye(4).repeat(3, 2, 1, 1)
    goals[:, :, 0, 3] = 0.1
    joints = torch.zeros(3, 2, 7)
    joints[:, :, 0] = 0.1
    case = replace(
        _case(),
        batch_size=3,
        num_waypoints=2,
        start_qpos=torch.zeros(3, 7),
        target_waypoints=goals,
        reference_qpos=joints,
        case_parameters={
            "constraint_modalities": ["position", "joint"],
            "joint_threshold_rad": 0.01,
        },
    )
    positions = torch.zeros(3, output_samples, 7)
    result = PlanResult(
        success=planner_success,
        positions=positions,
        dt=torch.zeros(3, output_samples),
        policy_rollout_positions=trace,
        policy_rollout_lengths=torch.tensor([3, 4, 2]),
    )

    def score(plan, current_case=case):
        return compute_case_outcomes(
            plan,
            current_case,
            _MetricRobot(),
            "arm",
            validation_samples=51,
            position_threshold_m=0.01,
            rotation_threshold_rad=0.1,
            joint_limit_tolerance_rad=1e-5,
            timing_is_solved=False,
        )

    outcomes = score(result)
    assert [row.policy_completion_step for row in outcomes] == [2, 3, None]
    assert [row.policy_steps_used for row in outcomes] == [2, 3, 1]
    assert [row.policy_waypoint_arrival_steps for row in outcomes] == [
        (1, 2),
        (2, 3),
        (1, None),
    ]
    # Dense output interpolation and even a retiming/planner failure cannot
    # rewrite an independently successful original policy rollout.
    assert not any(row.geometry_valid for row in outcomes)
    initially_satisfied = replace(
        case,
        num_waypoints=1,
        target_waypoints=torch.eye(4).repeat(3, 1, 1, 1),
        reference_qpos=torch.zeros(3, 1, 7),
        case_parameters={
            "constraint_modalities": ["joint"],
            "joint_threshold_rad": 0.01,
        },
    )
    assert [
        row.policy_completion_step for row in score(result, initially_satisfied)
    ] == [0, 0, 0]
    unavailable = score(
        replace(result, policy_rollout_positions=None, policy_rollout_lengths=None)
    )
    assert all(
        row.policy_completion_step is None and row.policy_steps_used is None
        for row in unavailable
    )
    missing_output = score(replace(result, positions=None, dt=None))
    assert [row.policy_completion_step for row in missing_output] == [2, 3, None]


def test_policy_completion_curve_keeps_failures_and_missing_cases_in_denominator():
    cases = [replace(_case(), case_id=f"case-{index}") for index in range(3)]
    success = replace(_outcome(), policy_steps_used=5, policy_completion_step=2)
    failed = replace(_outcome(), policy_steps_used=5, policy_completion_step=None)
    records = [
        replace(
            _record(TrialPhase.MEASURED, 1.0), case_id=case.case_id, outcomes=(outcome,)
        )
        for case, outcome in zip(cases, (success, failed))
    ]
    metadata = [
        PlannerMetadata(
            algorithm_id="curobo",
            algorithm_role=AlgorithmRole.PRIMARY_BASELINE,
            adapter="curobo",
            config_hash="abc",
            capabilities=frozenset({"eef_waypoint"}),
        )
    ]

    def summarize(trials, population):
        aggregates = aggregate_results(
            trials,
            metadata,
            population,
            measured_trials=1,
            track_scenarios={case.track: "free_space" for case in population},
        )
        return aggregates["motion_planning_success_and_metrics"][0]

    summary = summarize(records, cases)
    assert summary["policy_trace_coverage_rate"] == pytest.approx(2 / 3)
    assert summary["policy_completion_rate"] == pytest.approx(1 / 3)
    assert summary["policy_completion_steps_mean"] == 2
    assert summary["policy_steps_used_mean"] == 5
    assert summary["policy_completion_curve"] == [
        {"step": 0, "completion_rate": 0.0},
        {"step": 2, "completion_rate": 1 / 3},
        {"step": 5, "completion_rate": 1 / 3},
    ]
    # Missing environment rows retain their place in the B=8 denominator.
    large = replace(
        cases[1],
        batch_size=8,
        start_qpos=torch.zeros(8, 7),
        target_waypoints=torch.eye(4).repeat(8, 1, 1, 1),
        reference_qpos=torch.zeros(8, 1, 7),
    )
    partial_record = replace(
        records[0],
        case_id=large.case_id,
        batch_size=8,
        outcomes=(success,),
    )
    partial = summarize([partial_record], [large])
    assert partial["policy_completion_rate"] == pytest.approx(1 / 8)
    assert partial["policy_trace_coverage_rate"] == pytest.approx(1 / 8)


@pytest.mark.parametrize("lengths", [None, torch.tensor([4]), torch.tensor([1.5])])
def test_policy_trace_requires_valid_prefix_lengths(lengths):
    with pytest.raises(ValueError, match="Policy rollout lengths"):
        PlanResult(
            policy_rollout_positions=torch.zeros(1, 3, 7),
            policy_rollout_lengths=lengths,
        )


def test_nmg_supports_case_defers_unavailable_bundle_to_availability() -> None:
    """Missing bundle/provider must not misclassify cases as unsupported_capacity."""
    from embodichain.extensions.benchmarks.motion_generation.config import (
        PlannerSpecCfg,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.base import (
        PlannerContext,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.nmg_onnx import (
        NmgOnnxAdapter,
    )

    adapter = NmgOnnxAdapter(
        PlannerSpecCfg(
            id="nmg",
            adapter="nmg_onnx",
            role="candidate",
            config={"provider_config": {"bundle_path": None}},
        ),
        PlannerContext(
            robot=Mock(),
            control_part="arm",
            device=torch.device("cpu"),
            sample_interval=1,
        ),
    )
    supported, reason = adapter.supports_case(_case())
    assert supported is True and reason is None
    available, avail_reason = adapter.availability()
    assert available is False and "bundle_path" in (avail_reason or "")
